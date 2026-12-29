"""Black-box regression tests for M5 TV2 Part 04 Audit 1 fixes (PT04-L1-01..06, 12)."""

from __future__ import annotations

import copy
import errno
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import psutil
import pytest
from sqlalchemy.exc import OperationalError as SAOperationalError

from m5_forecasting import dataset as ds_mod
from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths, _deep_merge
from m5_forecasting.features import build_feature_pipeline
from m5_forecasting.train import (
    CACHE_ARTIFACT_CONTRACT_VERSION,
    CONTEXT_FINGERPRINT_VERSION,
    ENSEMBLE_SELECTION_VERSION,
    L9_WEIGHT_WINDOW_VERSION,
    RECONCILIATION_VERSION,
    STRUCTURAL_ZERO_RULE_VERSION,
    TEMPORAL_CV_PROTOCOL_VERSION,
    WRMSSE_METRIC_VERSION,
    ExperimentRecord,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _atomic_save_model_file,
    _atomic_save_npy,
    _atomic_write_json,
    _build_lgb_train_params,
    _create_unique_temp_path,
    _csv_row_matches_record,
    _load_fold_checkpoint,
    _resolve_verified_e00_reference,
    _save_fold_checkpoint,
    build_price_matrix,
    compute_file_sha256,
    log_experiment,
    run_optuna_lgbm_experiment,
    run_stage3_sanity_checks,
    run_stage4_suite,
)
from tests.test_audit_02_fixes import (
    _setup_minimal_stage4_workspace,
    _stamp_v4_mock_context_fingerprints,
)
from tests.test_audit_04_fixes import _write_custom_folds_workspace

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _build_optuna_env(
    tmp_path: Path,
    *,
    n_trials: int = 2,
) -> dict[str, Any]:
    """Create a fast synthetic Optuna workspace (1 fold, n_estimators=2)."""
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path,
        n_days=75,
        train_ends=[65],
        horizon=5,
        embargo_days=0,
    )
    cfg["stage4"]["lgbm_ablation"] = {"n_estimators": 2, "early_stopping_rounds": 1}
    cfg["stage4"]["optuna"] = {"n_trials": n_trials, "search_n_estimators": 2}
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    base_lgb_params, _, _ = _build_lgb_train_params(cfg["stage4"]["lgbm_ablation"])
    return {
        "paths": paths,
        "cfg": cfg,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "fold_splits": fold_splits,
        "store": store,
        "ev": ev,
        "spec": spec,
        "base_lgb_params": base_lgb_params,
    }


def _create_golden_2trial_study_db(
    env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Run E09 with target=4 and interrupt cleanly after 2 completed trials."""
    cfg4 = copy.deepcopy(env["cfg"])
    cfg4["stage4"]["optuna"]["n_trials"] = 4
    seen_urls: list[str] = []
    orig_create = optuna.create_study
    orig_set_attr = optuna.Study.set_user_attr

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_urls.append(st_url)
        return orig_create(*args, **kwargs)

    def _interrupt_after_2_complete(
        self: optuna.Study, key: str, value: Any
    ) -> None:
        orig_set_attr(self, key, value)
        if (
            key == "tpe_sampler_state"
            and isinstance(value, dict)
            and int(value.get("completed_trial_count", 0)) >= 2
        ):
            raise KeyboardInterrupt("simulated mid-study interrupt after 2 trials")

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "create_study", _spy_create)
        mp.setattr(optuna.Study, "set_user_attr", _interrupt_after_2_complete)
        with pytest.raises(KeyboardInterrupt, match="simulated mid-study interrupt"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="seed 2-trial golden db",
                spec=env["spec"],
                base_lgb_params=env["base_lgb_params"],
                store=env["store"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg4,
                paths=env["paths"],
                reference_wrmsse=0.9,
                save_models=True,
                log_to_csv=False,
            )
    assert seen_urls
    db_path = Path(seen_urls[0].replace("sqlite:///", ""))
    assert db_path.is_file()
    return db_path


def _prime_optuna_db_path(
    env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Capture the exact Optuna fold DB path and clear fold checkpoint dir."""
    seen_urls: list[str] = []
    orig_create = optuna.create_study

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_urls.append(st_url)
        return orig_create(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "create_study", _spy_create)
        run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="prime db",
            spec=env["spec"],
            base_lgb_params=env["base_lgb_params"],
            store=env["store"],
            evaluator=env["ev"],
            fold_splits=env["fold_splits"],
            cfg=env["cfg"],
            paths=env["paths"],
            reference_wrmsse=0.9,
            save_models=True,
            log_to_csv=False,
        )
    assert seen_urls
    db_path = Path(seen_urls[0].replace("sqlite:///", ""))
    shutil.rmtree(
        env["paths"].models_dir / ".checkpoints" / "e09_lightgbm_tuned",
        ignore_errors=True,
    )
    return db_path


def _read_study_summary(db_path: Path) -> tuple[str, list[tuple[int, str, float | None]]]:
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        studies = conn.execute(
            "SELECT study_id, study_name FROM studies ORDER BY study_id"
        ).fetchall()
        assert len(studies) == 1
        study_id, study_name = int(studies[0][0]), str(studies[0][1])
        rows = conn.execute(
            """
            SELECT t.number, t.state, tv.value
            FROM trials t
            LEFT JOIN trial_values tv ON tv.trial_id = t.trial_id AND tv.objective = 0
            WHERE t.study_id = ?
            ORDER BY t.number
            """,
            (study_id,),
        ).fetchall()
        trials = [
            (int(num), str(state), float(val) if val is not None else None)
            for num, state, val in rows
        ]
        return study_name, trials
    finally:
        conn.close()


def _assert_no_nonce_dbs(paths: M5Paths) -> None:
    ckpt_root = paths.models_dir / ".checkpoints"
    assert not list(ckpt_root.glob("*nonce*"))


def _assert_non_gc_handle_released(db_path: Path) -> None:
    """Prove Windows file lock is explicitly released without calling gc.collect()."""
    moved = db_path.with_suffix(".db.moved_check")
    os.replace(db_path, moved)
    os.replace(moved, db_path)
    resolved = str(db_path.resolve()).lower()
    open_paths = [str(Path(f.path).resolve()).lower() for f in psutil.Process().open_files()]
    assert resolved not in open_paths


def _spawn_sqlite_exclusive_locker(db_path: Path) -> subprocess.Popen[str]:
    code = (
        "import sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], timeout=30.0)\n"
        "conn.execute('BEGIN EXCLUSIVE')\n"
        "print('LOCKED', flush=True)\n"
        "sys.stdin.readline()\n"
        "conn.rollback()\n"
        "conn.close()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(db_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if line != "LOCKED":
        stderr_txt = proc.stderr.read() if proc.stderr else ""
        raise AssertionError(f"Locker failed: {line!r} stderr={stderr_txt}")
    return proc


def _release_locker(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin is not None:
            proc.stdin.write("unlock\n")
            proc.stdin.flush()
            proc.stdin.close()
    finally:
        proc.wait(timeout=10)


def _create_corrupt_sqlite_variant(db_path: Path, variant: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if variant == "400B_garbage":
        db_path.write_bytes((b"GARBAGE_BYTES_NOT_SQLITE_" * 20)[:400])
        return
    if variant == "truncated_lt_100B":
        db_path.write_bytes(b"SQLite format 3\x00" + b"\x00" * 40)
        return
    if variant == "non_optuna_schema":
        if db_path.exists():
            db_path.unlink()
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE custom_app_data (id INTEGER PRIMARY KEY, note TEXT)")
        conn.execute("INSERT INTO custom_app_data VALUES (1, 'not optuna')")
        conn.commit()
        conn.close()
        return
    if variant == "alembic_version_mismatch":
        if db_path.exists():
            db_path.unlink()
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        conn.execute("INSERT INTO alembic_version VALUES ('incompatible_v999')")
        conn.execute("CREATE TABLE studies (study_id INTEGER PRIMARY KEY, study_name TEXT)")
        conn.commit()
        conn.close()
        return
    if variant == "corrupt_page_integrity_fail":
        if db_path.exists():
            db_path.unlink()
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)")
        for idx in range(300):
            conn.execute("INSERT INTO t VALUES (?, ?)", (idx, f"payload_{idx}_" + ("x" * 60)))
        conn.commit()
        conn.close()
        raw = bytearray(db_path.read_bytes())
        assert len(raw) > 4096
        for pos in range(4096, min(len(raw), 8192)):
            raw[pos] ^= 0xFF
        db_path.write_bytes(bytes(raw))
        return
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# Group A — PT04-L1-01, 02, 12 (Optuna Study Safety & R2/R2.7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_kind",
    [
        "sqlite_locked",
        "sqlite_disk_io",
        "sa_operational",
        "permission_error",
        "os_eagain",
        "stat_oserror",
        "study_trials",
        "study_user_attrs",
        "real_subprocess_lock",
    ],
)
def test_group_a_transient_errors_preserve_and_resume_2trial_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_kind: str,
) -> None:
    """2-trial golden study with target 4 runs only 2 remaining trials after transient errors."""
    env = _build_optuna_env(tmp_path / f"ws_{error_kind}", n_trials=4)
    db_path = _create_golden_2trial_study_db(env, monkeypatch)
    golden_sha = compute_file_sha256(db_path)
    study_name, golden_trials = _read_study_summary(db_path)
    assert len(golden_trials) == 2

    cfg4 = copy.deepcopy(env["cfg"])
    cfg4["stage4"]["optuna"]["n_trials"] = 4

    proc: subprocess.Popen[str] | None = None
    with monkeypatch.context() as mp:
        if error_kind == "sqlite_locked":
            def _raise_locked(*_a: Any, **_kw: Any) -> Any:
                raise sqlite3.OperationalError("database is locked")
            mp.setattr(optuna, "create_study", _raise_locked)
        elif error_kind == "sqlite_disk_io":
            def _raise_io(*_a: Any, **_kw: Any) -> Any:
                raise sqlite3.OperationalError("disk I/O error")
            mp.setattr(optuna, "create_study", _raise_io)
        elif error_kind == "sa_operational":
            def _raise_sa(*_a: Any, **_kw: Any) -> Any:
                raise SAOperationalError("SELECT 1", {}, Exception("database is locked"))
            mp.setattr(optuna, "create_study", _raise_sa)
        elif error_kind == "permission_error":
            def _raise_perm(*_a: Any, **_kw: Any) -> Any:
                raise PermissionError("Access is denied")
            mp.setattr(optuna, "create_study", _raise_perm)
        elif error_kind == "os_eagain":
            def _raise_eagain(*_a: Any, **_kw: Any) -> Any:
                raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
            mp.setattr(optuna, "create_study", _raise_eagain)
        elif error_kind == "stat_oserror":
            orig_stat = Path.stat
            target_abs = os.path.abspath(str(db_path))
            def _bad_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
                if os.path.abspath(str(self)) == target_abs:
                    raise OSError(errno.EIO, "transient stat failure")
                return orig_stat(self, *args, **kwargs)
            mp.setattr(Path, "stat", _bad_stat)
        elif error_kind == "study_trials":
            orig_trials = optuna.Study.trials.fget
            def _bad_trials(self: optuna.Study) -> Any:
                if self.study_name == study_name:
                    raise sqlite3.OperationalError("database is locked")
                return orig_trials(self)  # type: ignore[misc]
            mp.setattr(optuna.Study, "trials", property(_bad_trials))
        elif error_kind == "study_user_attrs":
            orig_ua = optuna.Study.user_attrs.fget
            def _bad_ua(self: optuna.Study) -> Any:
                if self.study_name == study_name:
                    raise sqlite3.OperationalError("database is locked")
                return orig_ua(self)  # type: ignore[misc]
            mp.setattr(optuna.Study, "user_attrs", property(_bad_ua))
        elif error_kind == "real_subprocess_lock":
            proc = _spawn_sqlite_exclusive_locker(db_path)

        try:
            with pytest.raises(RuntimeError, match=r"force_fresh_study=True"):
                run_optuna_lgbm_experiment(
                    exp_id="E09",
                    hypothesis="transient error check",
                    spec=env["spec"],
                    base_lgb_params=env["base_lgb_params"],
                    store=env["store"],
                    evaluator=env["ev"],
                    fold_splits=env["fold_splits"],
                    cfg=cfg4,
                    paths=env["paths"],
                    reference_wrmsse=0.9,
                    save_models=True,
                    log_to_csv=False,
                    force_fresh_study=False,
                )
            assert compute_file_sha256(db_path) == golden_sha
            _assert_no_nonce_dbs(env["paths"])
            if proc is None and error_kind != "stat_oserror":
                _assert_non_gc_handle_released(db_path)
        finally:
            if proc is not None:
                _release_locker(proc)
    assert db_path.is_file()
    if error_kind == "stat_oserror":
        _assert_non_gc_handle_released(db_path)

    # Once transient error clears, study resumes and runs ONLY the 2 remaining trials.
    optimize_trials_arg: list[int] = []
    orig_optimize = optuna.Study.optimize

    def _spy_optimize(self: optuna.Study, func: Any, n_trials: int | None = None, **kw: Any) -> Any:
        if n_trials is not None:
            optimize_trials_arg.append(int(n_trials))
        return orig_optimize(self, func, n_trials=n_trials, **kw)

    monkeypatch.setattr(optuna.Study, "optimize", _spy_optimize)
    res4 = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="resume to 4 trials",
        spec=env["spec"],
        base_lgb_params=env["base_lgb_params"],
        store=env["store"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg4,
        paths=env["paths"],
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=False,
    )
    assert np.isfinite(res4["val_wrmsse_mean"])
    assert optimize_trials_arg == [2]
    study_json = json.loads(Path(res4["optuna_study_path"]).read_text(encoding="utf-8"))
    fold0_trials = study_json["fold_studies"][0]["trials"]
    assert len(fold0_trials) == 4
    assert [t["trial"] for t in fold0_trials[:2]] == [gt[0] for gt in golden_trials]
    for gt, ft in zip(golden_trials, fold0_trials[:2]):
        assert ft["status"].upper() == gt[1]
        if gt[2] is not None:
            assert ft["wrmsse"] == pytest.approx(gt[2], abs=1e-12)


@pytest.mark.parametrize(
    "variant",
    [
        "400B_garbage",
        "truncated_lt_100B",
        "corrupt_page_integrity_fail",
        "non_optuna_schema",
        "alembic_version_mismatch",
    ],
)
def test_group_a_corrupt_db_fail_fast_preserve_and_no_handle_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    """Corrupt DBs fail fast with guidance, preserve DB & sidecars, and leak zero handles."""
    env = _build_optuna_env(tmp_path / f"ws_{variant}", n_trials=1)
    db_path = _prime_optuna_db_path(env, monkeypatch)
    _create_corrupt_sqlite_variant(db_path, variant)
    sidecar_wal = Path(f"{db_path}-wal")
    sidecar_wal.write_bytes(b"sidecar_wal_marker")
    db_sha = compute_file_sha256(db_path)
    wal_sha = compute_file_sha256(sidecar_wal)

    with pytest.raises(RuntimeError) as exc_info:
        run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="corrupt fail-fast",
            spec=env["spec"],
            base_lgb_params=env["base_lgb_params"],
            store=env["store"],
            evaluator=env["ev"],
            fold_splits=env["fold_splits"],
            cfg=env["cfg"],
            paths=env["paths"],
            reference_wrmsse=0.9,
            save_models=True,
            log_to_csv=False,
            force_fresh_study=False,
        )
    msg = str(exc_info.value)
    assert str(db_path) in msg
    assert "[E09][fold=" in msg
    assert "force_fresh_study=True" in msg
    assert "back up" in msg.lower() or "backup" in msg.lower()
    assert db_path.is_file() and compute_file_sha256(db_path) == db_sha
    assert sidecar_wal.is_file() and compute_file_sha256(sidecar_wal) == wal_sha
    _assert_no_nonce_dbs(env["paths"])
    _assert_non_gc_handle_released(db_path)


def test_group_a_r27_zero_byte_sidecars_force_and_trial_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test R2.7 0-byte/sidecar, force_fresh lock guard, RUNNING/FAIL/PRUNED & delete fail."""
    env = _build_optuna_env(tmp_path / "ws_r27", n_trials=2)
    db_path = _prime_optuna_db_path(env, monkeypatch)
    ckpt_dir = env["paths"].models_dir / ".checkpoints" / "e09_lightgbm_tuned"

    # 1. 0-byte WITHOUT sidecars -> clean direct init recovers cleanly
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    db_path.write_bytes(b"")
    res_zero = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="zero byte clean init",
        spec=env["spec"],
        base_lgb_params=env["base_lgb_params"],
        store=env["store"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=env["paths"],
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=False,
    )
    assert np.isfinite(res_zero["val_wrmsse_mean"])

    # 2. 0-byte WITH sidecar (-wal/-shm/-journal) -> FAIL-FAST + PRESERVE both DB & sidecar
    for sc_suffix in ("-wal", "-shm", "-journal"):
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        db_path.write_bytes(b"")
        sc_path = Path(f"{db_path}{sc_suffix}")
        sc_path.write_bytes(b"orphan_sidecar_bytes")
        sc_sha = compute_file_sha256(sc_path)
        with pytest.raises(RuntimeError, match=r"force_fresh_study=True"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis=f"zero byte with {sc_suffix}",
                spec=env["spec"],
                base_lgb_params=env["base_lgb_params"],
                store=env["store"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=env["cfg"],
                paths=env["paths"],
                reference_wrmsse=0.9,
                save_models=True,
                log_to_csv=False,
                force_fresh_study=False,
            )
        assert db_path.is_file() and db_path.stat().st_size == 0
        assert sc_path.is_file() and compute_file_sha256(sc_path) == sc_sha
        sc_path.unlink()

    # 3. Missing DB WITH sidecar -> FAIL-FAST + PRESERVE sidecar
    db_path.unlink()
    wal_only = Path(f"{db_path}-wal")
    wal_only.write_bytes(b"orphan_wal_only")
    wal_sha = compute_file_sha256(wal_only)
    with pytest.raises(RuntimeError, match=r"sidecar"):
        run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="missing db with wal",
            spec=env["spec"],
            base_lgb_params=env["base_lgb_params"],
            store=env["store"],
            evaluator=env["ev"],
            fold_splits=env["fold_splits"],
            cfg=env["cfg"],
            paths=env["paths"],
            reference_wrmsse=0.9,
            save_models=True,
            log_to_csv=False,
            force_fresh_study=False,
        )
    assert not db_path.exists()
    assert wal_only.is_file() and compute_file_sha256(wal_only) == wal_sha

    # 4. force_fresh_study=True refuses to unlink DB/sidecars while locked by another process
    _create_corrupt_sqlite_variant(db_path, "non_optuna_schema")
    db_locked_sha = compute_file_sha256(db_path)
    proc = _spawn_sqlite_exclusive_locker(db_path)
    try:
        with pytest.raises(RuntimeError, match=r"locked"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="force fresh refused under lock",
                spec=env["spec"],
                base_lgb_params=env["base_lgb_params"],
                store=env["store"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=env["cfg"],
                paths=env["paths"],
                reference_wrmsse=0.9,
                save_models=True,
                log_to_csv=False,
                force_fresh_study=True,
            )
        assert db_path.is_file() and compute_file_sha256(db_path) == db_locked_sha
    finally:
        _release_locker(proc)

    # 5. force_fresh_study=True unlinks DB + sidecars cleanly when unlocked
    res_fresh = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="force fresh unlocked",
        spec=env["spec"],
        base_lgb_params=env["base_lgb_params"],
        store=env["store"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=env["paths"],
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=True,
    )
    assert np.isfinite(res_fresh["val_wrmsse_mean"])
    assert not wal_only.exists()

    # 6. RUNNING/FAIL triggers delete_study -> if delete_study fails, FAIL-FAST + PRESERVE DB
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    db_path = _create_golden_2trial_study_db(env, monkeypatch)
    cfg4 = copy.deepcopy(env["cfg"])
    cfg4["stage4"]["optuna"]["n_trials"] = 4
    study_name, _ = _read_study_summary(db_path)
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    st = optuna.load_study(study_name=study_name, storage=url)
    st.enqueue_trial({"learning_rate": 0.05})
    _running_trial = st.ask()  # stays RUNNING
    train_mod._dispose_optuna_study_storage(st)
    running_db_sha = compute_file_sha256(db_path)

    with monkeypatch.context() as mp:
        def _fail_delete(*_a: Any, **_kw: Any) -> None:
            raise sqlite3.OperationalError("database is locked during delete_study")
        mp.setattr(optuna, "delete_study", _fail_delete)
        with pytest.raises(RuntimeError, match=r"recreate|force_fresh_study=True"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="delete_study failure",
                spec=env["spec"],
                base_lgb_params=env["base_lgb_params"],
                store=env["store"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg4,
                paths=env["paths"],
                reference_wrmsse=0.9,
                save_models=True,
                log_to_csv=False,
                force_fresh_study=False,
            )
    assert db_path.is_file() and compute_file_sha256(db_path) == running_db_sha
    _assert_no_nonce_dbs(env["paths"])
    _assert_non_gc_handle_released(db_path)

    # Without delete_study failure, RUNNING/FAIL triggers clean recreate
    res_recreated = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="running triggers clean recreate",
        spec=env["spec"],
        base_lgb_params=env["base_lgb_params"],
        store=env["store"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg4,
        paths=env["paths"],
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=False,
    )
    assert np.isfinite(res_recreated["val_wrmsse_mean"])

    # 7. PRUNED trial deterministic resume preserved (remaining trials = 3 - 2 = 1)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    env_pruned = _build_optuna_env(tmp_path / "ws_pruned", n_trials=3)
    # Seed 1 completed trial, inject PRUNED trial with sampler state, then resume to 3 trials
    cfg1 = copy.deepcopy(env_pruned["cfg"])
    cfg1["stage4"]["optuna"]["n_trials"] = 3
    seen_p_urls: list[str] = []
    orig_create_p = optuna.create_study
    orig_set_attr_p = optuna.Study.set_user_attr

    def _spy_create_p(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_p_urls.append(st_url)
        return orig_create_p(*args, **kwargs)

    def _stop_after_1(self: optuna.Study, key: str, value: Any) -> None:
        orig_set_attr_p(self, key, value)
        if (
            key == "tpe_sampler_state"
            and isinstance(value, dict)
            and int(value.get("completed_trial_count", 0)) >= 1
        ):
            raise KeyboardInterrupt("stop after 1 trial")

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "create_study", _spy_create_p)
        mp.setattr(optuna.Study, "set_user_attr", _stop_after_1)
        with pytest.raises(KeyboardInterrupt, match="stop after 1 trial"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="seed 1 trial for pruned",
                spec=env_pruned["spec"],
                base_lgb_params=env_pruned["base_lgb_params"],
                store=env_pruned["store"],
                evaluator=env_pruned["ev"],
                fold_splits=env_pruned["fold_splits"],
                cfg=cfg1,
                paths=env_pruned["paths"],
                reference_wrmsse=0.9,
                save_models=True,
                log_to_csv=False,
            )
    db_pruned = Path(seen_p_urls[0].replace("sqlite:///", ""))
    pruned_name, _ = _read_study_summary(db_pruned)
    pruned_url = f"sqlite:///{db_pruned.resolve().as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=42)
    st_p = optuna.load_study(study_name=pruned_name, storage=pruned_url, sampler=sampler)
    t_pruned = st_p.ask()
    st_p.tell(t_pruned, state=optuna.trial.TrialState.PRUNED)
    hist_sha = train_mod.compute_optuna_trial_history_sha256(st_p.trials)
    st_payload = train_mod.serialize_tpe_sampler_state(
        sampler,
        last_trial_number=int(t_pruned.number),
        completed_trial_count=2,
        trial_history_sha256=hist_sha,
    )
    assert st_payload is not None
    st_p.set_user_attr("tpe_sampler_state", st_payload)
    train_mod._dispose_optuna_study_storage(st_p)

    cfg3 = copy.deepcopy(env_pruned["cfg"])
    cfg3["stage4"]["optuna"]["n_trials"] = 3
    res_p = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="resume after pruned",
        spec=env_pruned["spec"],
        base_lgb_params=env_pruned["base_lgb_params"],
        store=env_pruned["store"],
        evaluator=env_pruned["ev"],
        fold_splits=env_pruned["fold_splits"],
        cfg=cfg3,
        paths=env_pruned["paths"],
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
    )
    assert np.isfinite(res_p["val_wrmsse_mean"])
    study_json = json.loads(Path(res_p["optuna_study_path"]).read_text(encoding="utf-8"))
    p_statuses = [t["status"] for t in study_json["fold_studies"][0]["trials"]]
    assert p_statuses == ["complete", "pruned", "complete"]


# ---------------------------------------------------------------------------
# Group B — PT04-L1-03, 04 (Cache & Artifact Integrity Contract)
# ---------------------------------------------------------------------------


def _build_full_valid_stage4_cache(tmp_path: Path) -> dict[str, Any]:
    """Create a synthetic workspace with valid cached E00..E10, E12, E13 + real SHA-256s."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path, with_e01=True, e01_score=0.90
    )
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    weight_window_days = int(cfg["cv"]["weight_window_days"])
    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])

    # Create valid E00 via real runner
    e00_res = train_mod.run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        log_to_csv=True,
    )

    def _score_oof(
        oof_arr: np.ndarray,
    ) -> tuple[list[float], dict[int, dict[int, float]], float, float]:
        fs: list[float] = []
        fl: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev_res = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=oof_arr[f_pos].astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fs.append(float(ev_res["wrmsse"]))
            fl[int(sp["fold"])] = {int(k): float(v) for k, v in ev_res["level_wrmsse"].items()}
        return fs, fl, float(np.mean(fs)), float(np.std(fs))

    def _write_cached_exp(
        exp_id: str,
        model_name: str,
        fill_val: float,
        *,
        save_models: bool = True,
        meta_filename: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        slug = train_mod._exp_id_slug(exp_id)
        oof_p = paths.models_dir / f"oof_{slug}_{model_name}.npy"
        oof_arr = np.full((n_folds, n_series, horizon), fill_val, dtype=np.float32)
        np.save(oof_p, oof_arr)
        fs, fl, mean_v, std_v = _score_oof(oof_arr)
        payload: dict[str, Any] = {
            "exp_id": exp_id,
            "model_name": model_name,
            "val_wrmsse_mean": mean_v,
            "val_wrmsse_std": std_v,
            "fold_wrmsse": fs,
            "fold_level_wrmsse": fl,
            "decision": "keep",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
            "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
            "oof_path": oof_p.name,
            "oof_sha256": compute_file_sha256(oof_p),
            "save_models": save_models,
        }
        if save_models:
            ext = (
                ".cbm"
                if exp_id == "E07"
                else (".ubj" if exp_id == "E08" else (".pt" if exp_id == "E13" else ".txt"))
            )
            mfiles, mshas = [], []
            for sp in fold_splits:
                fid = int(sp["fold"])
                mf = paths.models_dir / f"{slug}_{model_name}_fold_{fid}{ext}"
                mf.write_text(f"model_{slug}_{fid}", encoding="utf-8")
                mfiles.append(mf.name)
                mshas.append(compute_file_sha256(mf))
            payload["model_files"] = mfiles
            payload["model_files_sha256"] = mshas
        elif exp_id == "E12":
            payload["model_files"] = []
        if extra:
            payload.update(extra)
        meta_p = paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
        meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    for eid, mname, fv in [
        ("E02", "lightgbm_tweedie", 2.0),
        ("E03", "lightgbm_tweedie", 2.1),
        ("E04", "lightgbm_tweedie", 2.2),
        ("E05", "lightgbm_tweedie", 1.9),
        ("E06a", "lightgbm_tweedie_12", 2.0),
        ("E07", "catboost", 2.3),
        ("E08", "xgboost", 1.8),
    ]:
        _write_cached_exp(eid, mname, fv, save_models=True)

    study_p = paths.models_dir / "e09_optuna_study.json"
    study_p.write_text(
        json.dumps({"exp_id": "E09", "n_trials": 2, "best_params": {}}),
        encoding="utf-8",
    )
    _write_cached_exp(
        "E09",
        "lightgbm_tuned",
        1.85,
        save_models=True,
        extra={
            "optuna_study_path": study_p.name,
            "optuna_study_sha256": compute_file_sha256(study_p),
        },
    )

    e05_sha = compute_file_sha256(paths.models_dir / "oof_e05_lightgbm_tweedie.npy")
    e08_sha = compute_file_sha256(paths.models_dir / "oof_e08_xgboost.npy")
    _write_cached_exp(
        "E10",
        "oof_ensemble",
        1.85,
        save_models=False,
        extra={
            "ensemble_selection_version": ENSEMBLE_SELECTION_VERSION,
            "reconciliation_version": RECONCILIATION_VERSION,
            "candidate_names": ["E05_lightgbm_tweedie", "E08_xgboost"],
            "lofo_weights_per_fold": [[0.5, 0.5]] * n_folds,
            "lofo_cat_scales_per_fold": [{}] * n_folds,
            "reconciliation_applied": False,
            "input_oof_fingerprints": {
                "E05_lightgbm_tweedie": e05_sha,
                "E08_xgboost": e08_sha,
            },
        },
    )

    l9_pairs, _ = train_mod._build_l9_metadata(sales_df)
    n_l9 = len(l9_pairs)
    for eid, mname, save_m, mfname in [
        ("E12", "l9_lightgbm_reconciled", False, "e12_l9_reconciled_meta.json"),
        ("E13", "mlp_l9_entity_embeddings", True, "e13_mlp_l9_meta.json"),
    ]:
        raw_p = paths.models_dir / f"oof_{eid.lower()}_l9_raw.npy"
        np.save(raw_p, np.full((n_folds, n_l9, horizon), 4.0, dtype=np.float32))
        _write_cached_exp(
            eid,
            mname,
            1.8,
            save_models=save_m,
            meta_filename=mfname,
            extra={
                "ensemble_selection_version": ENSEMBLE_SELECTION_VERSION,
                "reconciliation_version": RECONCILIATION_VERSION,
                "l9_weight_window_version": L9_WEIGHT_WINDOW_VERSION,
                "raw_oof_path": raw_p.name,
                "raw_oof_sha256": compute_file_sha256(raw_p),
                "nested_lofo_lambdas_e08": [0.0] * n_folds,
                "clip_bounds": [0.75, 1.25],
                "input_oof_fingerprints": {"base_e08": e08_sha},
            },
        )

    _stamp_v4_mock_context_fingerprints(paths, cfg, sync_e01_scores=True)
    return {
        "paths": paths,
        "cfg": cfg,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "fold_splits": fold_splits,
        "evaluator": evaluator,
        "e00_res": e00_res,
    }


def test_group_b_production_rejects_missing_or_tampered_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict production cache/artifact checks reject E02/E09/E01/E00/checkpoint violations."""
    # 1. E02 & E09 cache invalidation cases trigger retrain in run_stage4_suite
    for exp_id, case in [
        ("E02", "missing_mf_sha_and_corrupt_txt"),
        ("E02", "missing_save_models_and_model_files"),
        ("E02", "forged_save_models_false_empty_list"),
        ("E09", "missing_study_sha_and_tampered_json"),
        ("E09", "missing_empty_optuna_study_path"),
    ]:
        env = _build_full_valid_stage4_cache(tmp_path / f"{exp_id}_{case}")
        paths = env["paths"]
        if exp_id == "E02":
            mp = paths.models_dir / "e02_lightgbm_tweedie_meta.json"
            d = json.loads(mp.read_text(encoding="utf-8"))
            if case == "missing_mf_sha_and_corrupt_txt":
                d.pop("model_files_sha256", None)
                (paths.models_dir / d["model_files"][0]).write_text("", encoding="utf-8")
            elif case == "missing_save_models_and_model_files":
                d.pop("save_models", None)
                d.pop("model_files", None)
                d.pop("model_files_sha256", None)
            elif case == "forged_save_models_false_empty_list":
                d["save_models"] = False
                d["model_files"] = []
                d.pop("model_files_sha256", None)
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

            called: list[str] = []
            orig_lgb = train_mod.run_lgbm_experiment
            def _spy_lgb(*args: Any, **kwargs: Any) -> dict[str, Any]:
                called.append(str(kwargs.get("exp_id") or args[0]))
                return orig_lgb(*args, **kwargs)
            with monkeypatch.context() as m:
                m.setattr(train_mod, "run_lgbm_experiment", _spy_lgb)
                run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E02"])
            assert called == ["E02"]
        else:
            mp = paths.models_dir / "e09_lightgbm_tuned_meta.json"
            d = json.loads(mp.read_text(encoding="utf-8"))
            if case == "missing_study_sha_and_tampered_json":
                d.pop("optuna_study_sha256", None)
                (paths.models_dir / "e09_optuna_study.json").write_text(
                    '{"tampered": 1}', encoding="utf-8"
                )
            elif case == "missing_empty_optuna_study_path":
                d["optuna_study_path"] = ""
                d.pop("optuna_study_sha256", None)
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

            called_opt: list[str] = []
            def _stub_opt(*_a: Any, **_kw: Any) -> dict[str, Any]:
                called_opt.append("E09")
                return d
            with monkeypatch.context() as m:
                m.setattr(train_mod, "run_optuna_lgbm_experiment", _stub_opt)
                run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E09"])
            assert called_opt == ["E09"]

    # 2. E01 strict rejections in run_stage4_suite (ValueError)
    for e01_case in (
        "missing_oof_sha",
        "missing_contract_and_oof_sha",
        "tampered_oof_same_score",
        "missing_model_files",
        "corrupt_model_file",
    ):
        env = _build_full_valid_stage4_cache(tmp_path / f"e01_{e01_case}")
        paths = env["paths"]
        e01_mp = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
        d = json.loads(e01_mp.read_text(encoding="utf-8"))
        if e01_case == "missing_oof_sha":
            d.pop("oof_sha256", None)
        elif e01_case == "missing_contract_and_oof_sha":
            d.pop("cache_artifact_contract_version", None)
            d.pop("oof_sha256", None)
        elif e01_case == "tampered_oof_same_score":
            oof_p = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
            arr = np.load(oof_p)
            # Flip sign-invariant / per-element tweak or swap fold/series to keep shape/finite valid
            arr = arr.copy()
            arr[0, 0, 0] = float(arr[0, 0, 0]) + 1e-3
            np.save(oof_p, arr)
        elif e01_case == "missing_model_files":
            d.pop("model_files", None)
            d.pop("model_files_sha256", None)
        elif e01_case == "corrupt_model_file":
            (paths.models_dir / d["model_files"][0]).write_text("tampered_model", encoding="utf-8")
        e01_mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

        with pytest.raises(ValueError):
            run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E02"])

    # 3. E00 fallback OOF verification (_resolve_verified_e00_reference)
    env_e00 = _build_full_valid_stage4_cache(tmp_path / "e00_fb")
    e00_mp = env_e00["paths"].models_dir / "e00_seasonal_naive_meta.json"
    assert (
        _resolve_verified_e00_reference(
            env_e00["paths"].models_dir,
            evaluator=env_e00["evaluator"],
            sales_mat=env_e00["sales_mat"],
            price_mat=env_e00["price_mat"],
            fold_splits=env_e00["fold_splits"],
            weight_window_days=int(env_e00["cfg"]["cv"]["weight_window_days"]),
        )
        is not None
    )
    e00_d = json.loads(e00_mp.read_text(encoding="utf-8"))
    e00_d_no_fb_sha = {k: v for k, v in e00_d.items() if k != "fallback_oof_sha256"}
    e00_mp.write_text(json.dumps(e00_d_no_fb_sha, indent=2), encoding="utf-8")
    assert (
        _resolve_verified_e00_reference(
            env_e00["paths"].models_dir,
            evaluator=env_e00["evaluator"],
            sales_mat=env_e00["sales_mat"],
            price_mat=env_e00["price_mat"],
            fold_splits=env_e00["fold_splits"],
            weight_window_days=int(env_e00["cfg"]["cv"]["weight_window_days"]),
        )
        is None
    )
    # B11: deleting BOTH fallback_oof_path and fallback_oof_sha256 -> None
    e00_d_b11 = {
        k: v
        for k, v in e00_d.items()
        if k not in ("fallback_oof_path", "fallback_oof_sha256")
    }
    e00_mp.write_text(json.dumps(e00_d_b11, indent=2), encoding="utf-8")
    assert (
        _resolve_verified_e00_reference(
            env_e00["paths"].models_dir,
            evaluator=env_e00["evaluator"],
            sales_mat=env_e00["sales_mat"],
            price_mat=env_e00["price_mat"],
            fold_splits=env_e00["fold_splits"],
            weight_window_days=int(env_e00["cfg"]["cv"]["weight_window_days"]),
        )
        is None
    )

    # 4. Fold checkpoint missing pred_sha256 or model_file_sha256 -> None
    ckpt_dir = env_e00["paths"].models_dir / ".checkpoints" / "e02_ckpt_test"
    mf = env_e00["paths"].models_dir / "e02_fold_0.txt"
    mf.write_text("dummy_model", encoding="utf-8")
    pred_arr = np.ones((env_e00["sales_mat"].shape[0], 5), dtype=np.float32)
    _save_fold_checkpoint(
        ckpt_dir,
        0,
        {
            "wrmsse": 0.5,
            "level_wrmsse": {1: 0.5},
            "best_iter": 2,
            "fold_dt": 0.1,
            "model_file": str(mf),
        },
        pred_arr,
    )
    assert _load_fold_checkpoint(ckpt_dir, 0, pred_arr.shape, require_model_file=True) is not None
    ck_json = ckpt_dir / "fold_0.json"
    ck_orig = json.loads(ck_json.read_text(encoding="utf-8"))

    ck_no_mf_sha = {k: v for k, v in ck_orig.items() if k != "model_file_sha256"}
    ck_json.write_text(json.dumps(ck_no_mf_sha), encoding="utf-8")
    assert _load_fold_checkpoint(ckpt_dir, 0, pred_arr.shape, require_model_file=True) is None

    ck_no_pred_sha = {k: v for k, v in ck_orig.items() if k != "pred_sha256"}
    ck_json.write_text(json.dumps(ck_no_pred_sha), encoding="utf-8")
    assert _load_fold_checkpoint(ckpt_dir, 0, pred_arr.shape, require_model_file=False) is None


def test_group_b_positive_controls_rescore_and_hot_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid E01 metric-only rescore, E10, E12 (save_models=False), E13 (save_models=True) hit."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_hot")

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("No retrain should occur on valid hot cache")

    with monkeypatch.context() as mp_hot:
        for fn in (
            "run_lgbm_experiment",
            "run_catboost_experiment",
            "run_xgboost_experiment",
            "run_optuna_lgbm_experiment",
            "run_e10_oof_blend_and_reconciliation",
            "run_e12_l9_reconciliation",
            "run_e13_mlp_l9_reconciliation",
        ):
            mp_hot.setattr(train_mod, fn, _forbid)

        out_hot = run_stage4_suite(
            config=env["cfg"],
            paths=env["paths"],
            experiments=["E02", "E09", "E10", "E12", "E13"],
        )
        for eid in ("E02", "E09", "E10", "E12", "E13"):
            assert eid in out_hot["experiments"]

    # Valid metric-only E01 rescore (weight_window_days changed: 5 -> 6) preserves valid E01 OOF
    e01_oof_p = env["paths"].models_dir / "oof_e01_lightgbm_tweedie.npy"
    e01_meta_p = env["paths"].models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_oof_sha_before = compute_file_sha256(e01_oof_p)
    with monkeypatch.context() as mp_e01:
        mp_e01.setattr(train_mod, "run_e01_lightgbm_baseline", _forbid)
        cfg_rescore = copy.deepcopy(env["cfg"])
        cfg_rescore["cv"]["weight_window_days"] = 6
        out_rescore = run_stage4_suite(
            config=cfg_rescore,
            paths=env["paths"],
            experiments=["E02"],
        )
        e01_meta_after = json.loads(e01_meta_p.read_text(encoding="utf-8"))
        assert np.isfinite(e01_meta_after["val_wrmsse_mean"])
        assert np.isfinite(out_rescore["best_lgbm_wrmsse"])
        assert compute_file_sha256(e01_oof_p) == e01_oof_sha_before


# ---------------------------------------------------------------------------
# Group C — PT04-L1-05 (Atomicity, Temp Cleanup, CSV Consistency)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [KeyboardInterrupt, lambda: OSError(errno.ENOSPC, "No space")],
)
def test_group_c_atomic_write_interruptions_and_temp_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Any,
) -> None:
    """KeyboardInterrupt and ENOSPC across 6 atomic write paths leave 0 .tmp.* & target intact."""
    expected_exc = KeyboardInterrupt if exc_factory is KeyboardInterrupt else OSError

    def _raise_exc() -> None:
        raise exc_factory()

    # 1. _atomic_write_json
    d1 = tmp_path / "json_dir"
    d1.mkdir()
    t_json = d1 / "target.json"
    t_json.write_text('{"old": 1}', encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda *_a: _raise_exc())
        with pytest.raises(expected_exc):
            _atomic_write_json(t_json, {"new": 2})
    assert t_json.read_text(encoding="utf-8") == '{"old": 1}'
    assert not list(d1.glob("*.tmp.*"))

    # 2. _atomic_save_npy
    d2 = tmp_path / "npy_dir"
    d2.mkdir()
    t_npy = d2 / "target.npy"
    np.save(t_npy, np.zeros((2, 2), dtype=np.float32))
    old_npy_sha = compute_file_sha256(t_npy)
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda *_a: _raise_exc())
        with pytest.raises(expected_exc):
            _atomic_save_npy(t_npy, np.ones((2, 2), dtype=np.float32))
    assert compute_file_sha256(t_npy) == old_npy_sha
    assert not list(d2.glob("*.tmp.*"))

    # 3. _atomic_save_model_file
    d3 = tmp_path / "model_dir"
    d3.mkdir()
    t_mod = d3 / "model.txt"
    t_mod.write_text("old_model", encoding="utf-8")
    def _write_model_cb(p: Path) -> None:
        p.write_text("partial_model", encoding="utf-8")
        _raise_exc()
    with pytest.raises(expected_exc):
        _atomic_save_model_file(t_mod, _write_model_cb)
    assert t_mod.read_text(encoding="utf-8") == "old_model"
    assert not list(d3.glob("*.tmp.*"))

    # 4 & 5. log_experiment (replace_existing=True & False)
    d4 = tmp_path / "csv_dir"
    d4.mkdir()
    t_csv = d4 / "experiments.csv"
    rec1 = ExperimentRecord("E01", "h1", "m1", 0.8, 0.0, 1.0, 10.0, "baseline")
    log_experiment(rec1, t_csv, use_mlflow=False, replace_existing=False)
    old_csv_sha = compute_file_sha256(t_csv)
    rec2 = ExperimentRecord("E01", "h2", "m1", 0.5, 0.0, 1.0, 10.0, "baseline")
    for rep in (True, False):
        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", lambda *_a: _raise_exc())
            with pytest.raises(expected_exc):
                log_experiment(rec2, t_csv, use_mlflow=False, replace_existing=rep)
        assert compute_file_sha256(t_csv) == old_csv_sha
        assert not list(d4.glob("*.tmp.*"))

    # 6. dataset.save_folds
    d5 = tmp_path / "folds_dir"
    d5.mkdir()
    t_folds = d5 / "folds.csv"
    folds_df = pd.DataFrame(
        [
            {"fold": 0, "d_num": 1, "split": "train"},
            {"fold": 0, "d_num": 2, "split": "val"},
        ]
    )
    ds_mod.save_folds(folds_df, t_folds)
    old_folds_sha = compute_file_sha256(t_folds)
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda *_a: _raise_exc())
        with pytest.raises(expected_exc):
            ds_mod.save_folds(folds_df, t_folds)
    assert compute_file_sha256(t_folds) == old_folds_sha
    assert not list(d5.glob("*.tmp.*"))

    # 7. run_stage3_sanity_checks atomic report write interruption
    env_s3 = _build_optuna_env(tmp_path / "ws_s3", n_trials=1)
    s3_paths = env_s3["paths"]
    s3_paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report_p = s3_paths.reports_dir / "stage3_sanity_checks.json"
    report_p.write_text('{"old_report": true}', encoding="utf-8")
    cal_df = pd.read_csv(s3_paths.raw_data_dir / "calendar.csv")
    sales_df = pd.read_csv(s3_paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(env_s3["sales_mat"].shape[1])]
    fb = train_mod.E01FeatureBuilder(sales_df, cal_df, env_s3["price_mat"], day_cols)
    e00_r = {
        "fold_wrmsse": [0.9],
        "val_wrmsse_mean": 0.9,
        "all_preds_finite": True,
        "min_pred": 0.0,
        "oof_mean": float(np.mean(env_s3["sales_mat"])),
    }
    e01_r = {
        "fold_wrmsse": [0.85],
        "val_wrmsse_mean": 0.85,
        "all_preds_finite": True,
        "min_pred": 0.0,
        "oof_mean": float(np.mean(env_s3["sales_mat"])),
        "fold0_train_mean": float(np.mean(env_s3["sales_mat"])),
        "fold0_init_pred_mean": float(np.mean(env_s3["sales_mat"])),
        "train_mean_5fold": float(np.mean(env_s3["sales_mat"])),
    }
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda *_a: _raise_exc())
        with pytest.raises(expected_exc):
            run_stage3_sanity_checks(
                sales_df,
                env_s3["sales_mat"],
                env_s3["price_mat"],
                fb,
                env_s3["ev"],
                env_s3["fold_splits"],
                e00_r,
                e01_r,
                env_s3["cfg"],
                s3_paths,
            )
    assert report_p.read_text(encoding="utf-8") == '{"old_report": true}'
    assert not list(s3_paths.reports_dir.glob("*.tmp.*"))

    # 8. Same-PID concurrent temp paths are distinct
    p_a = _create_unique_temp_path(t_json)
    p_b = _create_unique_temp_path(t_json)
    assert p_a != p_b


def test_group_c_csv_desync_recovery_and_log_to_csv_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_stage4_suite recovers experiments.csv idempotently without retrain."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_csv")
    paths = env["paths"]
    csv_path = paths.reports_dir / "experiments.csv"

    # Strip log_to_csv from E02 meta.json and delete experiments.csv completely
    e02_mp = paths.models_dir / "e02_lightgbm_tweedie_meta.json"
    e02_d = json.loads(e02_mp.read_text(encoding="utf-8"))
    e02_d.pop("log_to_csv", None)
    e02_mp.write_text(json.dumps(e02_d, indent=2), encoding="utf-8")
    if csv_path.exists():
        csv_path.unlink()

    monkeypatch.setattr(
        train_mod,
        "run_lgbm_experiment",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not retrain")),
    )
    # Remove E00 meta so E01 loses its verified reference (reference_wrmsse=None),
    # while E02 still references E01; verify CSV recovery for BOTH E02 and E01.
    (paths.models_dir / "e00_seasonal_naive_meta.json").unlink()
    run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E02"])
    assert csv_path.is_file()
    df_csv = pd.read_csv(csv_path)
    assert list(df_csv["exp_id"]).count("E02") == 1
    e02_rec = train_mod._build_experiment_record_from_meta(
        "E02", json.loads(e02_mp.read_text(encoding="utf-8"))
    )
    assert _csv_row_matches_record(csv_path, e02_rec)

    assert list(df_csv["exp_id"]).count("E01") == 1
    e01_mp = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_meta_after = json.loads(e01_mp.read_text(encoding="utf-8"))
    assert e01_meta_after.get("reference_exp_id") is None
    assert e01_meta_after.get("reference_wrmsse") is None
    assert e01_meta_after.get("delta_wrmsse") is None
    assert e01_meta_after.get("decision") == "baseline"
    e01_row = df_csv.loc[df_csv["exp_id"] == "E01"].iloc[0]
    assert pd.isna(e01_row["reference_wrmsse"])
    assert pd.isna(e01_row["delta_wrmsse"])
    assert pd.isna(e01_row["reference_exp_id"]) or str(e01_row["reference_exp_id"]).strip() == ""
    e01_rec = train_mod._build_experiment_record_from_meta("E01", e01_meta_after)
    assert e01_rec.reference_exp_id is None
    assert e01_rec.reference_wrmsse is None
    assert e01_rec.delta_wrmsse is None
    assert _csv_row_matches_record(csv_path, e01_rec)

    # Idempotent second run does not duplicate E02 or E01
    run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E02"])
    df_csv2 = pd.read_csv(csv_path)
    assert list(df_csv2["exp_id"]).count("E02") == 1
    assert list(df_csv2["exp_id"]).count("E01") == 1

    # Direct runner with log_to_csv=False writes NO CSV
    env_direct = _build_optuna_env(tmp_path / "ws_nocsv", n_trials=1)
    direct_csv = env_direct["paths"].reports_dir / "experiments.csv"
    assert not direct_csv.exists()
    run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="no csv",
        spec=env_direct["spec"],
        base_lgb_params=env_direct["base_lgb_params"],
        store=env_direct["store"],
        evaluator=env_direct["ev"],
        fold_splits=env_direct["fold_splits"],
        cfg=env_direct["cfg"],
        paths=env_direct["paths"],
        reference_wrmsse=0.9,
        save_models=False,
        log_to_csv=False,
    )
    assert not direct_csv.exists()


# ---------------------------------------------------------------------------
# Group D — PT04-L1-06 (HYBRID YAML Null Policy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "section_path",
    [
        ("stage4", "e11_e13"),
        ("stage4", "optuna"),
        ("stage4", "optuna", "space"),
        ("stage4", "e11_e13", "l9_dataset"),
        ("stage4", "e11_e13", "l9_lgbm"),
        ("stage4", "e11_e13", "e13_mlp"),
    ],
)
def test_group_d_hybrid_yaml_null_optional_mappings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    section_path: tuple[str, ...],
) -> None:
    """Missing / null / {} normalize identically; wrong-type raises ValueError pre-cache."""
    def _set_nested(cfg: dict[str, Any], path: tuple[str, ...], val: Any) -> dict[str, Any]:
        out = copy.deepcopy(cfg)
        cur = out
        for k in path[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {}
            cur = cur[k]
        cur[path[-1]] = val
        return out

    def _del_nested(cfg: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
        out = copy.deepcopy(cfg)
        cur = out
        for k in path[:-1]:
            if not isinstance(cur.get(k), dict):
                return out
            cur = cur[k]
        cur.pop(path[-1], None)
        return out

    base_cfg = {"project": {"seed": 42}, "cv": {"embargo_days": 0}, "stage4": {}}
    norm_missing = train_mod._normalize_stage4_config(_del_nested(base_cfg, section_path))
    norm_null = train_mod._normalize_stage4_config(_set_nested(base_cfg, section_path, None))
    norm_empty = train_mod._normalize_stage4_config(_set_nested(base_cfg, section_path, {}))
    assert norm_null == norm_empty
    # Semantic equivalence: missing vs null vs {} produce identical normalized Stage 4 values
    s4_m = norm_missing["stage4"]
    s4_n = norm_null["stage4"]
    assert s4_m.get("optuna", {}) == s4_n.get("optuna", {})
    e11_m = s4_m.get("e11_e13", {})
    e11_n = s4_n.get("e11_e13", {})
    assert e11_m.get("l9_dataset", {}) == e11_n.get("l9_dataset", {})
    assert e11_m.get("l9_lgbm", {}) == e11_n.get("l9_lgbm", {})
    assert e11_m.get("e13_mlp", {}) == e11_n.get("e13_mlp", {})

    # Valid mapping is preserved
    norm_valid = train_mod._normalize_stage4_config(
        _set_nested(base_cfg, section_path, {"custom_key": 1})
    )
    cur_v: Any = norm_valid
    for k in section_path:
        cur_v = cur_v[k]
    assert cur_v == {"custom_key": 1}

    # Wrong types fail upfront in run_stage4_suite BEFORE cache lookups
    env = _build_full_valid_stage4_cache(tmp_path / f"ws_yaml_{'_'.join(section_path)}")
    monkeypatch.setattr(
        train_mod,
        "_try_load_cached_meta",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Cache must not be hit")),
    )
    expected_name = ".".join(section_path)
    for bad_val in (False, 0, "", [], "str"):
        bad_cfg = _set_nested(env["cfg"], section_path, bad_val)
        with pytest.raises(ValueError, match=expected_name.replace(".", r"\.")):
            run_stage4_suite(config=bad_cfg, paths=env["paths"], experiments=["E02"])


def test_group_d_cv_embargo_days_hybrid_and_deep_merge(tmp_path: Path) -> None:
    """cv.embargo_days missing->default, null/bool/float/str/-1->ValueError across 7 entrypoints."""
    env = _build_optuna_env(tmp_path / "ws_embargo", n_trials=1)
    folds_df = pd.read_csv(env["paths"].processed_data_dir / "folds.csv")
    valid_end = int(env["cfg"]["data"]["valid_end_day"])

    # 1. Missing -> default works
    cfg_missing = copy.deepcopy(env["cfg"])
    cfg_missing["cv"].pop("embargo_days", None)
    assert train_mod._resolve_cv_embargo_days(cfg_missing) == 0
    assert build_feature_pipeline({"features": {"lags": [28, 35], "min_lag": 28}}) is not None

    # 2. Invalid embargo_days across 7 entrypoints
    for bad_emb in (None, True, False, 1.5, "0", -1):
        bad_cfg = copy.deepcopy(env["cfg"])
        bad_cfg["cv"]["embargo_days"] = bad_emb

        with pytest.raises(ValueError, match=r"embargo_days"):
            run_stage4_suite(config=bad_cfg, paths=env["paths"], experiments=["E02"])

        with pytest.raises(ValueError, match=r"embargo_days"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="bad embargo",
                spec=env["spec"],
                base_lgb_params=env["base_lgb_params"],
                store=env["store"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=bad_cfg,
                paths=env["paths"],
                reference_wrmsse=0.9,
                save_models=False,
                log_to_csv=False,
            )

        with pytest.raises(ValueError, match=r"embargo_days"):
            ds_mod.prepare_dataset(
                paths=env["paths"],
                config=bad_cfg,
            )

        bad_cfg_dir = tmp_path / "bad_cv_cfg"
        bad_cfg_dir.mkdir(exist_ok=True)
        import yaml as _yaml

        (bad_cfg_dir / "cv_temporal.yaml").write_text(
            _yaml.safe_dump(
                {
                    "cv": {
                        "n_splits": 1,
                        "horizon": 5,
                        "embargo_days": bad_emb,
                        "mode": "expanding",
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"embargo_days"):
            ds_mod.generate_temporal_folds_artifact(
                configs_dir=bad_cfg_dir,
                output_path=tmp_path / "out_folds.csv",
                valid_end_day=valid_end,
            )

        with pytest.raises(ValueError, match=r"embargo_days"):
            ds_mod.build_temporal_folds(
                list(range(1, 50)),
                n_splits=1,
                horizon=5,
                embargo_days=bad_emb,  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match=r"embargo_days"):
            ds_mod.validate_locked_folds_frame(
                folds_df,
                valid_end_day=valid_end,
                embargo_days=bad_emb,  # type: ignore[arg-type]
            )

        for feat_cfg in (
            {"features": {"lags": [28, 35], "min_lag": 28}, "cv": {"embargo_days": bad_emb}},
            {
                "features": {"lags": [28, 35], "min_lag": 28},
                "cv": {"horizon": 28, "embargo_days": bad_emb},
            },
            {
                "features": {"lags": [28, 35], "min_lag": 28, "recursive": True},
                "cv": {"horizon": 28, "embargo_days": bad_emb},
            },
        ):
            with pytest.raises(ValueError, match=r"embargo_days"):
                build_feature_pipeline(feat_cfg)

    # 3. YAML override after _deep_merge preserves explicit null
    merged_emb = _deep_merge({"cv": {"embargo_days": 0}}, {"cv": {"embargo_days": None}})
    with pytest.raises(ValueError, match=r"cv\.embargo_days"):
        train_mod._resolve_cv_embargo_days(merged_emb)

    merged_opt = _deep_merge({"stage4": {"optuna": {"n_trials": 2}}}, {"stage4": {"optuna": None}})
    assert train_mod._normalize_stage4_config(merged_opt)["stage4"]["optuna"] == {}


def test_group_d_direct_runners_embargo_null_and_ensemble_null(tmp_path: Path) -> None:
    """Direct E00/E01/E10 reject cv.embargo_days=None pre-write; E10 accepts ensemble=None."""
    env = _build_optuna_env(tmp_path / "ws_direct", n_trials=1)
    paths = env["paths"]
    sales_mat = env["sales_mat"]
    price_mat = env["price_mat"]
    fold_splits = env["fold_splits"]
    ev = env["ev"]
    sales_df = env["store"].sales_val_df
    cal_df = env["store"].calendar_df
    day_cols = env["store"].day_cols
    fb = train_mod.E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols)

    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])
    cand_oofs = {
        "E05": np.full((n_folds, n_series, horizon), 2.0, dtype=np.float32),
        "E08": np.full((n_folds, n_series, horizon), 2.1, dtype=np.float32),
    }

    bad_cfg = {"cv": {"embargo_days": None, "weight_window_days": 5}}
    assert [p for p in paths.models_dir.rglob("*") if p.is_file()] == []
    assert [p for p in paths.reports_dir.rglob("*") if p.is_file()] == []

    with pytest.raises(ValueError, match=r"cv\.embargo_days"):
        train_mod.run_e00_seasonal_naive(
            sales_mat, price_mat, ev, fold_splits, bad_cfg, paths, log_to_csv=False
        )
    assert [p for p in paths.models_dir.rglob("*") if p.is_file()] == []
    assert [p for p in paths.reports_dir.rglob("*") if p.is_file()] == []

    with pytest.raises(ValueError, match=r"cv\.embargo_days"):
        train_mod.run_e01_lightgbm_baseline(
            sales_mat, price_mat, fb, ev, fold_splits, bad_cfg, paths, log_to_csv=False
        )
    assert [p for p in paths.models_dir.rglob("*") if p.is_file()] == []
    assert [p for p in paths.reports_dir.rglob("*") if p.is_file()] == []

    with pytest.raises(ValueError, match=r"cv\.embargo_days"):
        train_mod.run_e10_oof_blend_and_reconciliation(
            cand_oofs,
            sales_df,
            sales_mat,
            price_mat,
            ev,
            fold_splits,
            bad_cfg,
            paths,
            0.9,
            log_to_csv=False,
        )
    assert [p for p in paths.models_dir.rglob("*") if p.is_file()] == []
    assert [p for p in paths.reports_dir.rglob("*") if p.is_file()] == []

    # Valid run_e10_oof_blend_and_reconciliation with stage4.ensemble: null normalizes to {}
    res_e10 = train_mod.run_e10_oof_blend_and_reconciliation(
        cand_oofs,
        sales_df,
        sales_mat,
        price_mat,
        ev,
        fold_splits,
        {"cv": {"weight_window_days": 5}, "stage4": {"ensemble": None}},
        paths,
        0.9,
        log_to_csv=False,
    )
    assert np.isfinite(res_e10["val_wrmsse_mean"])
    assert Path(res_e10["meta_path"]).is_file()
