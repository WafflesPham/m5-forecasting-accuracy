"""Regression tests cho Phúc tra TV2 Phần 01 Lần 3:

- Lỗi A: `migrate_v2_metadata_integrity(..., verify_scores=False)` không được phép ghi
  fingerprint hay hợp thức hóa cache lỗi thời; `verify_scores=True` không được ghi dở dang
  khi một mô hình phụ thuộc thất bại.
- Lỗi B: `_resolve_baseline_e01_wrmsse()` không được mặc định tin tưởng `val_wrmsse_mean`
  chỉ vì `metric_version` trùng khớp khi thiếu `oof_sha256`, thiếu OOF, fingerprint sai/sai
  định dạng, OOF hỏng, hoặc điểm metadata không hợp lệ.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.dataset import (
    STAGE2_MAX_VALID_DAY,
    _extract_sorted_day_columns,
    load_stage2_raw_tables,
    validate_locked_folds_frame,
)
from m5_forecasting.train import (
    HIERARCHY_METADATA_COLS,
    RECONCILIATION_VERSION,
    STRUCTURAL_ZERO_RULE_VERSION,
    WRMSSE_METRIC_VERSION,
    M5HierarchyMatrixEvaluator,
    _build_l9_metadata,
    _extract_fold_splits,
    _resolve_baseline_e01_wrmsse,
    _try_load_cached_meta,
    build_price_matrix,
    compute_file_sha256,
    migrate_v2_metadata_integrity,
    reconcile_l9_to_l12,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers dựng workspace tổng hợp hợp lệ (1 fold, 2 SKU, 14 ngày, E00..E13)
# ---------------------------------------------------------------------------


def _build_synthetic_workspace(
    tmp_path: Path,
    *,
    include_fingerprints: bool = False,
) -> dict[str, Any]:
    """Tạo workspace tổng hợp tối giản với E00, E01, E08, E10, E12, E13 nhất quán tuyệt đối."""
    ws = tmp_path / "syn_ws"
    (ws / "data_raw").mkdir(parents=True)
    (ws / "data" / "processed").mkdir(parents=True)
    models_dir = ws / "models"
    models_dir.mkdir(parents=True)

    dates = pd.date_range("2011-01-29", periods=14, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [11101 + (i // 7) for i in range(14)],
            "weekday": dates.day_name(),
            "wday": [(i % 7) + 1 for i in range(14)],
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(14)],
            "event_name_1": [None] * 14,
            "event_type_1": [None] * 14,
            "event_name_2": [None] * 14,
            "event_type_2": [None] * 14,
            "snap_CA": [0] * 14,
            "snap_TX": [0] * 14,
            "snap_WI": [0] * 14,
        }
    )
    cal_df.to_csv(ws / "data_raw" / "calendar.csv", index=False)

    prices_rows = [
        {"store_id": "CA_1", "item_id": item, "wm_yr_wk": wk, "sell_price": 2.0}
        for item in ("I1", "I2")
        for wk in (11101, 11102)
    ]
    prices_df = pd.DataFrame(prices_rows)
    prices_df.to_csv(ws / "data_raw" / "sell_prices.csv", index=False)

    sales_rows = [
        {
            "id": "I1_CA_1_validation",
            "item_id": "I1",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            **{f"d_{i + 1}": float((i % 3) + 1) for i in range(14)},
        },
        {
            "id": "I2_CA_1_validation",
            "item_id": "I2",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            **{f"d_{i + 1}": float(((i + 1) % 3) + 1) for i in range(14)},
        },
    ]
    sales_df = pd.DataFrame(sales_rows)
    sales_df.to_csv(ws / "data_raw" / "sales_train_validation.csv", index=False)
    (ws / "data_raw" / "sales_train_evaluation.csv").write_text("id\n", encoding="utf-8")
    (ws / "data_raw" / "sample_submission.csv").write_text("id\n", encoding="utf-8")

    folds_rows = [{"fold": 0, "d_num": i + 1, "split": "train"} for i in range(10)] + [
        {"fold": 0, "d_num": i + 1, "split": "val"} for i in range(10, 14)
    ]
    folds_df = pd.DataFrame(folds_rows)
    folds_df.to_csv(ws / "data" / "processed" / "folds.csv", index=False)

    day_cols, d_nums = _extract_sorted_day_columns(sales_df, valid_end_day=14)
    day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col)
    sales_mat = sales_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_df[list(HIERARCHY_METADATA_COLS)])
    _, group_codes = _build_l9_metadata(sales_df)
    price_val_masks = [
        np.isfinite(price_mat[:, sp["val_idx"]]) & (price_mat[:, sp["val_idx"]] > 0.0)
        for sp in fold_splits
    ]

    def _score(oof_arr: np.ndarray) -> tuple[list[float], float]:
        scores = [
            float(
                evaluator.evaluate_fold(
                    train_sales_2d=sales_mat[:, sp["train_idx"]],
                    train_prices_2d=price_mat[:, sp["train_idx"]],
                    val_true_2d=sales_mat[:, sp["val_idx"]],
                    val_pred_2d=oof_arr[f_pos].astype(np.float64),
                    weight_window_days=4,
                )["wrmsse"]
            )
            for f_pos, sp in enumerate(fold_splits)
        ]
        return scores, float(np.mean(scores))

    # E01 baseline
    e01_arr = np.array([[[1.5, 2.0, 2.5, 1.5], [2.0, 2.5, 1.5, 2.0]]], dtype=np.float32)
    e01_oof = models_dir / "oof_e01_lightgbm_tweedie.npy"
    np.save(e01_oof, e01_arr)
    e01_folds, e01_mean = _score(e01_arr)

    # E05 & E08
    e05_arr = np.array([[[1.2, 2.1, 2.8, 1.1], [2.1, 2.9, 1.2, 2.2]]], dtype=np.float32)
    e05_oof = models_dir / "oof_e05_lgbm_lags.npy"
    np.save(e05_oof, e05_arr)
    e05_folds, e05_mean = _score(e05_arr)

    e08_arr = np.array([[[1.1, 2.0, 2.9, 1.2], [2.0, 2.8, 1.1, 2.1]]], dtype=np.float32)
    e08_oof = models_dir / "oof_e08_xgboost.npy"
    np.save(e08_oof, e08_arr)
    e08_folds, e08_mean = _score(e08_arr)

    # E10 = 0.4 * E05 + 0.6 * E08 (no category scale)
    e10_arr = (0.4 * e05_arr.astype(np.float64) + 0.6 * e08_arr.astype(np.float64)).astype(
        np.float32
    )
    e10_oof = models_dir / "oof_e10_ensemble.npy"
    np.save(e10_oof, e10_arr)
    e10_folds, e10_mean = _score(e10_arr)

    # E12 raw L9 + reconciled
    e12_raw_arr = np.array([[[3.2, 4.9, 4.1, 3.4]]], dtype=np.float32)
    e12_raw_oof = models_dir / "oof_e12_l9_raw.npy"
    np.save(e12_raw_oof, e12_raw_arr)
    e12_rec_arr = reconcile_l9_to_l12(
        base_oof=e08_arr,
        l9_pred=e12_raw_arr,
        group_codes=group_codes,
        lam=0.5,
        price_val_masks=price_val_masks,
        clip_bounds=(0.75, 1.25),
    ).astype(np.float32)
    e12_oof = models_dir / "oof_e12_l9_reconciled.npy"
    np.save(e12_oof, e12_rec_arr)
    e12_folds, e12_mean = _score(e12_rec_arr)

    # E13 raw L9 + reconciled
    e13_raw_arr = np.array([[[3.0, 4.7, 4.0, 3.2]]], dtype=np.float32)
    e13_raw_oof = models_dir / "oof_e13_mlp_l9_raw.npy"
    np.save(e13_raw_oof, e13_raw_arr)
    e13_rec_arr = reconcile_l9_to_l12(
        base_oof=e08_arr,
        l9_pred=e13_raw_arr,
        group_codes=group_codes,
        lam=0.6,
        price_val_masks=price_val_masks,
        clip_bounds=(0.75, 1.25),
    ).astype(np.float32)
    e13_oof = models_dir / "oof_e13_mlp_l9_reconciled.npy"
    np.save(e13_oof, e13_rec_arr)
    e13_folds, e13_mean = _score(e13_rec_arr)

    def _write_meta(name: str, payload: dict[str, Any], oof_p: Path) -> Path:
        if include_fingerprints:
            payload["oof_sha256"] = compute_file_sha256(oof_p)
            payload["fingerprint_algorithm"] = train_mod.OOF_FINGERPRINT_ALGORITHM
        mp = models_dir / name
        mp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return mp

    e01_meta = _write_meta(
        "e01_lightgbm_tweedie_meta.json",
        {
            "exp_id": "E01",
            "val_wrmsse_mean": e01_mean,
            "fold_wrmsse": e01_folds,
            "metric_version": WRMSSE_METRIC_VERSION,
            "oof_path": str(e01_oof),
        },
        e01_oof,
    )
    e05_meta = _write_meta(
        "e05_lightgbm_tweedie_meta.json",
        {
            "exp_id": "E05",
            "model_name": "lightgbm_tweedie",
            "val_wrmsse_mean": e05_mean,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": e05_folds,
            "decision": "keep",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "oof_path": str(e05_oof),
        },
        e05_oof,
    )
    e08_meta = _write_meta(
        "e08_xgboost_meta.json",
        {
            "exp_id": "E08",
            "model_name": "xgboost",
            "val_wrmsse_mean": e08_mean,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": e08_folds,
            "decision": "keep",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "oof_path": str(e08_oof),
        },
        e08_oof,
    )
    e10_payload: dict[str, Any] = {
        "exp_id": "E10",
        "model_name": "oof_ensemble",
        "val_wrmsse_mean": e10_mean,
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": e10_folds,
        "decision": "keep",
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
        "oof_path": str(e10_oof),
        "candidate_names": ["E05_lightgbm_tweedie", "E08_xgboost"],
        "lofo_weights_per_fold": [[0.4, 0.6]],
        "lofo_cat_scales_per_fold": [{}],
        "reconciliation_applied": False,
    }
    if include_fingerprints:
        e10_payload["input_oof_fingerprints"] = {
            "E05_lightgbm_tweedie": compute_file_sha256(e05_oof),
            "E08_xgboost": compute_file_sha256(e08_oof),
        }
    e10_meta = _write_meta("e10_oof_ensemble_meta.json", e10_payload, e10_oof)

    e12_payload: dict[str, Any] = {
        "exp_id": "E12",
        "model_name": "l9_lightgbm_reconciled",
        "val_wrmsse_mean": e12_mean,
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": e12_folds,
        "decision": "keep",
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
        "oof_path": str(e12_oof),
        "raw_oof_path": str(e12_raw_oof),
        "nested_lofo_lambdas_e08": [0.5],
        "clip_bounds": [0.75, 1.25],
    }
    if include_fingerprints:
        e12_payload["raw_oof_sha256"] = compute_file_sha256(e12_raw_oof)
        e12_payload["input_oof_fingerprints"] = {"base_e08": compute_file_sha256(e08_oof)}
    e12_meta = _write_meta("e12_l9_reconciled_meta.json", e12_payload, e12_oof)

    e13_payload: dict[str, Any] = {
        "exp_id": "E13",
        "model_name": "mlp_l9_entity_embeddings",
        "val_wrmsse_mean": e13_mean,
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": e13_folds,
        "decision": "keep",
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
        "oof_path": str(e13_oof),
        "raw_oof_path": str(e13_raw_oof),
        "nested_lofo_lambdas_e08": [0.6],
        "clip_bounds": [0.75, 1.25],
    }
    if include_fingerprints:
        e13_payload["raw_oof_sha256"] = compute_file_sha256(e13_raw_oof)
        e13_payload["input_oof_fingerprints"] = {"base_e08": compute_file_sha256(e08_oof)}
    e13_meta = _write_meta("e13_mlp_l9_meta.json", e13_payload, e13_oof)

    return {
        "ws": ws,
        "paths": M5Paths.from_root(ws),
        "cfg": {"data": {"valid_end_day": 14}, "cv": {"weight_window_days": 4}},
        "evaluator": evaluator,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "fold_splits": fold_splits,
        "oofs": {
            "E01": e01_oof,
            "E05": e05_oof,
            "E08": e08_oof,
            "E10": e10_oof,
            "E12": e12_oof,
            "E12_raw": e12_raw_oof,
            "E13": e13_oof,
            "E13_raw": e13_raw_oof,
        },
        "metas": {
            "E01": e01_meta,
            "E05": e05_meta,
            "E08": e08_meta,
            "E10": e10_meta,
            "E12": e12_meta,
            "E13": e13_meta,
        },
        "scores": {
            "E01": e01_mean,
            "E05": e05_mean,
            "E08": e08_mean,
            "E10": e10_mean,
            "E12": e12_mean,
            "E13": e13_mean,
        },
    }


def _snapshot_meta_sha256(models_dir: Path) -> dict[str, str]:
    return {
        p.name: compute_file_sha256(p)
        for p in sorted(models_dir.glob("*_meta.json"))
    }


def _mutate_e08_and_update_e08_meta(env: dict[str, Any], delta: float = 1.0) -> str:
    """Thay đổi 1 ô hợp lệ trong E08 OOF và cập nhật điểm/fingerprint của riêng E08."""
    e08_oof = env["oofs"]["E08"]
    e08_arr = np.load(e08_oof)
    e08_arr[0, 0, 0] += delta
    np.save(e08_oof, e08_arr)

    ev = env["evaluator"].evaluate_fold(
        train_sales_2d=env["sales_mat"][:, env["fold_splits"][0]["train_idx"]],
        train_prices_2d=env["price_mat"][:, env["fold_splits"][0]["train_idx"]],
        val_true_2d=env["sales_mat"][:, env["fold_splits"][0]["val_idx"]],
        val_pred_2d=e08_arr[0].astype(np.float64),
        weight_window_days=4,
    )
    new_sha = compute_file_sha256(e08_oof)
    e08_meta = env["metas"]["E08"]
    payload = json.loads(e08_meta.read_text(encoding="utf-8"))
    payload["fold_wrmsse"] = [float(ev["wrmsse"])]
    payload["val_wrmsse_mean"] = float(ev["wrmsse"])
    if "oof_sha256" in payload:
        payload["oof_sha256"] = new_sha
    e08_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return new_sha


# ===========================================================================
# LỖI A — MIGRATION CÓ THỂ HỢP THỨC HÓA CACHE LỖI THỜI (A01..A10 + A.5)
# ===========================================================================


def test_a01_valid_migration_verify_scores_true(tmp_path: Path) -> None:
    """A01: OOF và metadata hợp lệ + verify_scores=True -> migration thành công."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    rep = migrate_v2_metadata_integrity(
        paths=env["paths"],
        verify_scores=True,
        config=env["cfg"],
    )
    assert rep["verified"] is True
    assert rep["read_only"] is False
    assert len(rep["updated_files"]) == 6
    for eid, mp in env["metas"].items():
        data = json.loads(mp.read_text(encoding="utf-8"))
        assert data["oof_sha256"] == compute_file_sha256(env["oofs"][eid])
    e10_data = json.loads(env["metas"]["E10"].read_text(encoding="utf-8"))
    assert e10_data["input_oof_fingerprints"]["E08_xgboost"] == compute_file_sha256(
        env["oofs"]["E08"]
    )
    e12_data = json.loads(env["metas"]["E12"].read_text(encoding="utf-8"))
    assert e12_data["raw_oof_sha256"] == compute_file_sha256(env["oofs"]["E12_raw"])
    assert e12_data["input_oof_fingerprints"]["base_e08"] == compute_file_sha256(env["oofs"]["E08"])


def test_a02_e08_mutated_verify_scores_true_refuses_stale_dependents(tmp_path: Path) -> None:
    """A02: Đổi 1 ô E08 hợp lệ, giữ nguyên E10/E12/E13 -> verify_scores=True phải từ chối."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    _mutate_e08_and_update_e08_meta(env, delta=1.0)
    before = _snapshot_meta_sha256(env["paths"].models_dir)

    with pytest.raises(ValueError, match="Refusing to certify input fingerprints"):
        migrate_v2_metadata_integrity(
            paths=env["paths"],
            verify_scores=True,
            config=env["cfg"],
        )

    assert _snapshot_meta_sha256(env["paths"].models_dir) == before


def test_a03_a04_e08_mutated_verify_scores_false_does_not_write_or_modify_metadata(
    tmp_path: Path,
) -> None:
    """A03 & A04: Đổi 1 ô E08 + verify_scores=False -> không ghi fingerprint, SHA-256 giữ nguyên."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    new_e08_sha = _mutate_e08_and_update_e08_meta(env, delta=1.0)
    before_hashes = _snapshot_meta_sha256(env["paths"].models_dir)
    before_contents = {
        eid: mp.read_bytes() for eid, mp in env["metas"].items()
    }

    with pytest.warns(UserWarning, match="verify_scores=False"):
        rep = migrate_v2_metadata_integrity(
            paths=env["paths"],
            verify_scores=False,
            config=env["cfg"],
        )

    assert rep["verified"] is False
    assert rep["read_only"] is True
    assert rep["updated_files"] == []
    assert rep["warning"]
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before_hashes
    for eid, mp in env["metas"].items():
        assert mp.read_bytes() == before_contents[eid]

    # E10/E12/E13 tuyệt đối không chứa fingerprint mới của E08
    for dep_id, key in (("E10", "E08_xgboost"), ("E12", "base_e08"), ("E13", "base_e08")):
        dep_data = json.loads(env["metas"][dep_id].read_text(encoding="utf-8"))
        assert dep_data["input_oof_fingerprints"][key] != new_e08_sha


def test_a05_stale_dependent_cache_stays_invalidated_after_verify_scores_false(
    tmp_path: Path,
) -> None:
    """A05: Cache E10/E12/E13 mất hiệu lực do E08 đổi -> verify_scores=False giữ nguyên vô hiệu."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    new_e08_sha = _mutate_e08_and_update_e08_meta(env, delta=1.0)
    e05_sha = compute_file_sha256(env["oofs"]["E05"])
    e10_fps = {"E05_lightgbm_tweedie": e05_sha, "E08_xgboost": new_e08_sha}

    # Trước migration: cache phụ thuộc đều bị vô hiệu hóa
    assert (
        _try_load_cached_meta(
            env["metas"]["E10"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints=e10_fps,
            expected_candidate_names=["E05_lightgbm_tweedie", "E08_xgboost"],
        )
        is None
    )
    for dep_id in ("E12", "E13"):
        assert (
            _try_load_cached_meta(
                env["metas"][dep_id],
                price_mat=env["price_mat"],
                fold_splits=env["fold_splits"],
                require_release_zero_compliance=True,
                require_reconciliation_version=True,
                require_oof_fingerprint=True,
                expected_input_fingerprints={"base_e08": new_e08_sha},
                require_raw_oof_fingerprint=True,
            )
            is None
        )

    # Chạy migration verify_scores=False
    with pytest.warns(UserWarning, match="verify_scores=False"):
        migrate_v2_metadata_integrity(
            paths=env["paths"],
            verify_scores=False,
            config=env["cfg"],
        )

    # Sau migration verify_scores=False: cache E10, E12, E13 VẪN PHẢI mất hiệu lực!
    assert (
        _try_load_cached_meta(
            env["metas"]["E10"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints=e10_fps,
            expected_candidate_names=["E05_lightgbm_tweedie", "E08_xgboost"],
        )
        is None
    )
    for dep_id in ("E12", "E13"):
        assert (
            _try_load_cached_meta(
                env["metas"][dep_id],
                price_mat=env["price_mat"],
                fold_splits=env["fold_splits"],
                require_release_zero_compliance=True,
                require_reconciliation_version=True,
                require_oof_fingerprint=True,
                expected_input_fingerprints={"base_e08": new_e08_sha},
                require_raw_oof_fingerprint=True,
            )
            is None
        )


def test_a06_e12_raw_l9_mutated_cannot_be_legitimized(tmp_path: Path) -> None:
    """A06: Sửa Raw L9 của E12, giữ nguyên reconciled OOF -> không được hợp thức hóa."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e12_raw = env["oofs"]["E12_raw"]
    np.save(e12_raw, np.load(e12_raw) + 2.0)
    e08_sha = compute_file_sha256(env["oofs"]["E08"])
    before = _snapshot_meta_sha256(env["paths"].models_dir)

    # verify_scores=False không được ghi raw_oof_sha256 mới
    with pytest.warns(UserWarning, match="verify_scores=False"):
        migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=False, config=env["cfg"])
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before
    assert (
        _try_load_cached_meta(
            env["metas"]["E12"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": e08_sha},
            require_raw_oof_fingerprint=True,
        )
        is None
    )

    # verify_scores=True phải từ chối E12
    with pytest.raises(ValueError, match=r"\[E12\].*Refusing to certify"):
        migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=True, config=env["cfg"])
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before


def test_a07_e13_raw_l9_mutated_cannot_be_legitimized(tmp_path: Path) -> None:
    """A07: Sửa Raw L9 của E13, giữ nguyên reconciled OOF -> không được hợp thức hóa."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e13_raw = env["oofs"]["E13_raw"]
    np.save(e13_raw, np.load(e13_raw) + 2.0)
    e08_sha = compute_file_sha256(env["oofs"]["E08"])
    before = _snapshot_meta_sha256(env["paths"].models_dir)

    with pytest.warns(UserWarning, match="verify_scores=False"):
        migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=False, config=env["cfg"])
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before
    assert (
        _try_load_cached_meta(
            env["metas"]["E13"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": e08_sha},
            require_raw_oof_fingerprint=True,
        )
        is None
    )

    with pytest.raises(ValueError, match=r"\[E13\].*Refusing to certify"):
        migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=True, config=env["cfg"])
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before


def test_a08_missing_fingerprint_verify_scores_false_stays_invalid_cache(tmp_path: Path) -> None:
    """A08: Metadata thiếu fingerprint + verify_scores=False -> không biến thành cache hợp lệ."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    before = _snapshot_meta_sha256(env["paths"].models_dir)

    with pytest.warns(UserWarning, match="verify_scores=False"):
        rep = migrate_v2_metadata_integrity(
            paths=env["paths"], verify_scores=False, config=env["cfg"]
        )

    assert rep["updated_files"] == []
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before
    assert (
        _try_load_cached_meta(
            env["metas"]["E08"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_oof_fingerprint=True,
        )
        is None
    )


def test_a09_migration_is_idempotent_and_preserves_scores(tmp_path: Path) -> None:
    """A09: Chạy migration verify_scores=True hai lần -> lần 2 idempotent, không đổi điểm."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    rep1 = migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=True, config=env["cfg"])
    assert len(rep1["updated_files"]) == 6
    after_first = _snapshot_meta_sha256(env["paths"].models_dir)

    rep2 = migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=True, config=env["cfg"])
    assert rep2["updated_files"] == []
    assert len(rep2["unchanged_files"]) == 6
    assert _snapshot_meta_sha256(env["paths"].models_dir) == after_first

    for eid, expected_score in env["scores"].items():
        data = json.loads(env["metas"][eid].read_text(encoding="utf-8"))
        assert data["val_wrmsse_mean"] == pytest.approx(expected_score, abs=1e-12)


def test_a10_no_partial_metadata_updates_when_dependent_model_fails(tmp_path: Path) -> None:
    """A10: E01/E05/E08 thiếu fingerprint, E12 thất bại -> KHÔNG ghi dở dang E01..E08."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    # Làm lệch raw L9 của E12 (xử lý sau E01, E05, E08, E10 theo thứ tự alphabet)
    e12_raw = env["oofs"]["E12_raw"]
    np.save(e12_raw, np.load(e12_raw) + 3.0)
    before = _snapshot_meta_sha256(env["paths"].models_dir)

    with pytest.raises(ValueError, match=r"\[E12\].*Refusing to certify"):
        migrate_v2_metadata_integrity(paths=env["paths"], verify_scores=True, config=env["cfg"])

    # Không một tệp metadata nào (kể cả E01, E05, E08, E10) bị ghi đè một phần!
    assert _snapshot_meta_sha256(env["paths"].models_dir) == before
    for eid in ("E01", "E05", "E08", "E10", "E12", "E13"):
        assert "oof_sha256" not in json.loads(env["metas"][eid].read_text(encoding="utf-8"))


def test_a11_migration_rejects_nan_in_fold_wrmsse_and_e10_weights(tmp_path: Path) -> None:
    """A11: NaN trong fold_wrmsse hoặc lofo_weights_per_fold không được vượt qua phép so sánh."""
    # Trường hợp 1: fold_wrmsse chứa NaN nhưng val_wrmsse_mean hợp lệ
    env1 = _build_synthetic_workspace(tmp_path / "nan_fold", include_fingerprints=False)
    e08_meta = env1["metas"]["E08"]
    d8 = json.loads(e08_meta.read_text(encoding="utf-8"))
    d8["fold_wrmsse"] = [float("nan")]
    e08_meta.write_text(json.dumps(d8, allow_nan=True), encoding="utf-8")
    before1 = _snapshot_meta_sha256(env1["paths"].models_dir)

    with pytest.raises(ValueError, match="Non-finite stored fold_wrmsse"):
        migrate_v2_metadata_integrity(paths=env1["paths"], verify_scores=True, config=env1["cfg"])
    assert _snapshot_meta_sha256(env1["paths"].models_dir) == before1

    # Trường hợp 2: lofo_weights_per_fold của E10 chứa NaN
    env2 = _build_synthetic_workspace(tmp_path / "nan_e10_w", include_fingerprints=False)
    e10_meta = env2["metas"]["E10"]
    d10 = json.loads(e10_meta.read_text(encoding="utf-8"))
    d10["lofo_weights_per_fold"] = [[float("nan"), float("nan")]]
    e10_meta.write_text(json.dumps(d10, allow_nan=True), encoding="utf-8")
    before2 = _snapshot_meta_sha256(env2["paths"].models_dir)

    with pytest.raises(ValueError, match="lofo_weights_per_fold"):
        migrate_v2_metadata_integrity(paths=env2["paths"], verify_scores=True, config=env2["cfg"])
    assert _snapshot_meta_sha256(env2["paths"].models_dir) == before2


def test_a_integration_real_v2_copy_e08_fold4_mutation(tmp_path: Path) -> None:
    """Kiểm chứng tích hợp A.5 trên bản sao metadata v2 thật & bản sao E08 OOF thật."""
    real_v2_dir = REPO_ROOT / "models" / "v2_m5_guide_wrmsse"
    real_e08_oof = real_v2_dir / "oof_e08_xgboost.npy"
    real_raw_sales = REPO_ROOT / "data_raw" / "sales_train_validation.csv"
    real_folds = REPO_ROOT / "data" / "processed" / "folds.csv"
    if not (
        real_v2_dir.is_dir()
        and real_e08_oof.is_file()
        and real_raw_sales.is_file()
        and real_folds.is_file()
    ):
        pytest.skip("Real v2 artifacts or raw M5 dataset not available on this host")

    # Chỉ sao chép metadata + bản sao riêng E08 OOF vào thư mục tạm; giữ nguyên OOF thật read-only
    tmp_models = tmp_path / "models_v2_copy"
    tmp_models.mkdir(parents=True)
    for mp in sorted(real_v2_dir.glob("*_meta.json")):
        payload = json.loads(mp.read_text(encoding="utf-8"))
        # Trỏ oof_path, raw_oof_path, fallback_oof_path sang tệp thật read-only
        for path_key in ("oof_path", "raw_oof_path", "fallback_oof_path"):
            if payload.get(path_key):
                resolved = train_mod._resolve_artifact_path(payload[path_key], real_v2_dir)
                assert resolved is not None, f"Missing real artifact for {mp.name}:{path_key}"
                payload[path_key] = str(resolved)
        (tmp_models / mp.name).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Tạo bản sao riêng của E08 OOF và thay đổi 1 ô hợp lệ ở fold 4: E08[4, 0, 0] += 1.0
    e08_copy = tmp_models / "oof_e08_xgboost_copy.npy"
    e08_arr = np.load(real_e08_oof).copy()
    e08_arr[4, 0, 0] = np.float32(float(e08_arr[4, 0, 0]) + 1.0)
    np.save(e08_copy, e08_arr)
    new_e08_sha = compute_file_sha256(e08_copy)

    e08_meta_copy = tmp_models / "e08_xgboost_meta.json"
    e08_meta_data = json.loads(e08_meta_copy.read_text(encoding="utf-8"))
    e08_meta_data["oof_path"] = str(e08_copy)
    e08_meta_data["oof_sha256"] = new_e08_sha
    e08_meta_copy.write_text(json.dumps(e08_meta_data, indent=2), encoding="utf-8")

    # Tải dữ liệu thật (chỉ đến d_1913) để kiểm tra cache phụ thuộc
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=REPO_ROOT / "data_raw",
        valid_end_day=STAGE2_MAX_VALID_DAY,
    )
    folds_df = validate_locked_folds_frame(
        pd.read_csv(real_folds),
        valid_end_day=STAGE2_MAX_VALID_DAY,
        embargo_days=0,
    )
    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=STAGE2_MAX_VALID_DAY)
    day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)

    # 6. Xác nhận cache E10, E12, E13 bị mất hiệu lực khi E08 đổi
    e10_meta_copy = tmp_models / "e10_oof_ensemble_meta.json"
    e10_cands = list(json.loads(e10_meta_copy.read_text(encoding="utf-8"))["candidate_names"])
    e10_expected_fps = dict(
        json.loads(e10_meta_copy.read_text(encoding="utf-8"))["input_oof_fingerprints"]
    )
    for k in list(e10_expected_fps):
        if k.startswith("E08"):
            e10_expected_fps[k] = new_e08_sha

    assert (
        _try_load_cached_meta(
            e10_meta_copy,
            price_mat=price_mat,
            fold_splits=fold_splits,
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints=e10_expected_fps,
            expected_candidate_names=e10_cands,
        )
        is None
    )
    for dep_name in ("e12_l9_reconciled_meta.json", "e13_mlp_l9_meta.json"):
        assert (
            _try_load_cached_meta(
                tmp_models / dep_name,
                price_mat=price_mat,
                fold_splits=fold_splits,
                require_release_zero_compliance=True,
                require_reconciliation_version=True,
                require_oof_fingerprint=True,
                expected_input_fingerprints={"base_e08": new_e08_sha},
                require_raw_oof_fingerprint=True,
            )
            is None
        )

    # 7. Chạy migration với verify_scores=False -> chỉ đọc, không sửa metadata
    tmp_paths = replace(
        M5Paths.from_root(REPO_ROOT),
        models_dir=tmp_models,
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
    )
    before_hashes = _snapshot_meta_sha256(tmp_models)
    with pytest.warns(UserWarning, match="verify_scores=False"):
        rep_ro = migrate_v2_metadata_integrity(paths=tmp_paths, verify_scores=False)
    assert rep_ro["verified"] is False
    assert rep_ro["read_only"] is True
    assert rep_ro["updated_files"] == []
    assert _snapshot_meta_sha256(tmp_models) == before_hashes

    # 8. Sau verify_scores=False: cache phụ thuộc VẪN mất hiệu lực
    assert (
        _try_load_cached_meta(
            e10_meta_copy,
            price_mat=price_mat,
            fold_splits=fold_splits,
            require_release_zero_compliance=True,
            require_reconciliation_version=True,
            require_oof_fingerprint=True,
            expected_input_fingerprints=e10_expected_fps,
            expected_candidate_names=e10_cands,
        )
        is None
    )
    for dep_name in ("e12_l9_reconciled_meta.json", "e13_mlp_l9_meta.json"):
        assert (
            _try_load_cached_meta(
                tmp_models / dep_name,
                price_mat=price_mat,
                fold_splits=fold_splits,
                require_release_zero_compliance=True,
                require_reconciliation_version=True,
                require_oof_fingerprint=True,
                expected_input_fingerprints={"base_e08": new_e08_sha},
                require_raw_oof_fingerprint=True,
            )
            is None
        )

    # 9-10. Chạy migration với verify_scores=True -> từ chối kết quả lỗi thời (E08 lệch điểm)
    with pytest.raises(ValueError, match="Refusing to certify"):
        migrate_v2_metadata_integrity(paths=tmp_paths, verify_scores=True)
    assert _snapshot_meta_sha256(tmp_models) == before_hashes


# ===========================================================================
# LỖI B — E01 THIẾU FINGERPRINT VẪN ĐƯỢC DÙNG LÀM BASELINE (B01..B12)
# ===========================================================================


def test_b01_valid_e01_with_fingerprint_returns_baseline(tmp_path: Path) -> None:
    """B01: E01 có metric_version đúng, fingerprint đúng, OOF hợp lệ -> trả baseline hợp lệ."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    got = _resolve_baseline_e01_wrmsse(
        env["metas"]["E01"],
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        weight_window_days=4,
    )
    assert got == pytest.approx(env["scores"]["E01"], abs=1e-12)


def test_b02_e01_missing_fingerprint_valid_oof_rescores_instead_of_trusting_meta(
    tmp_path: Path,
) -> None:
    """B02: E01 thiếu oof_sha256 nhưng OOF hợp lệ -> chấm lại từ OOF, không tin điểm giả 0.001."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    payload["val_wrmsse_mean"] = 0.001  # Điểm giả lập trong metadata chưa xác nhận
    e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    before_bytes = e01_meta.read_bytes()

    got = _resolve_baseline_e01_wrmsse(
        e01_meta,
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        weight_window_days=4,
    )
    assert got == pytest.approx(env["scores"]["E01"], abs=1e-12)
    assert got != pytest.approx(0.001, abs=1e-3)
    # Hàm đọc không tự ý ghi sửa metadata trên đĩa
    assert e01_meta.read_bytes() == before_bytes


def test_b03_b07_e01_missing_fingerprint_and_missing_oof_raises_never_returns_bogus(
    tmp_path: Path,
) -> None:
    """B03 & B07: E01 metric_version mới, thiếu fingerprint, OOF không tồn tại, điểm giả 0.001."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    payload["oof_path"] = str(tmp_path / "does_not_exist_e01.npy")
    payload["val_wrmsse_mean"] = 0.001
    e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="missing oof_sha256"):
        _resolve_baseline_e01_wrmsse(
            e01_meta,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


def test_b04_e01_wrong_fingerprint_rejected(tmp_path: Path) -> None:
    """B04: E01 có oof_sha256 sai nhưng OOF tồn tại -> từ chối cache không hợp lệ."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    payload["oof_sha256"] = "0" * 64
    e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity check failed"):
        _resolve_baseline_e01_wrmsse(
            e01_meta,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


@pytest.mark.parametrize(
    "bad_sha",
    [
        "",
        "not-a-sha256",
        "g" * 64,
        "a" * 63,
        123456,
        ["a" * 64],
    ],
)
def test_b05_e01_malformed_fingerprint_rejected(tmp_path: Path, bad_sha: Any) -> None:
    """B05: Fingerprint sai định dạng (kể cả chuỗi rỗng) -> bị từ chối rõ ràng."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    payload["oof_sha256"] = bad_sha
    e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity check failed"):
        _resolve_baseline_e01_wrmsse(
            e01_meta,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


def test_b06_e01_legacy_metric_version_rescores_v2_without_zero_mask(tmp_path: Path) -> None:
    """B06: Metadata E01 dùng metric_version cũ -> chấm lại WRMSSE v2, không áp zero-mask."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    # Đặt giá NaN ở ô (0, val_idx[0]) để chứng minh E01 KHÔNG áp structural-zero mask
    price_mat_with_unreleased = env["price_mat"].copy()
    val_col0 = int(env["fold_splits"][0]["val_idx"][0])
    price_mat_with_unreleased[0, val_col0] = np.nan

    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    payload["metric_version"] = "v1_legacy"
    payload["val_wrmsse_mean"] = 9.99
    e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    e01_arr = np.load(env["oofs"]["E01"])
    expected = float(
        env["evaluator"].evaluate_fold(
            train_sales_2d=env["sales_mat"][:, env["fold_splits"][0]["train_idx"]],
            train_prices_2d=price_mat_with_unreleased[:, env["fold_splits"][0]["train_idx"]],
            val_true_2d=env["sales_mat"][:, env["fold_splits"][0]["val_idx"]],
            val_pred_2d=e01_arr[0].astype(np.float64),
            weight_window_days=4,
        )["wrmsse"]
    )

    got = _resolve_baseline_e01_wrmsse(
        e01_meta,
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=price_mat_with_unreleased,
        fold_splits=env["fold_splits"],
        weight_window_days=4,
    )
    assert got == pytest.approx(expected, abs=1e-12)
    assert got != pytest.approx(9.99, abs=1e-3)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("with_sha", [True, False])
def test_b08_e01_non_finite_oof_rejected(
    tmp_path: Path, bad_val: float, with_sha: bool
) -> None:
    """B08: OOF chứa NaN hoặc Inf -> bị từ chối dù có hay không có fingerprint."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=with_sha)
    e01_oof = env["oofs"]["E01"]
    arr = np.load(e01_oof)
    arr[0, 0, 0] = bad_val
    np.save(e01_oof, arr)
    if with_sha:
        e01_meta = env["metas"]["E01"]
        payload = json.loads(e01_meta.read_text(encoding="utf-8"))
        payload["oof_sha256"] = compute_file_sha256(e01_oof)
        e01_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid E01 OOF"):
        _resolve_baseline_e01_wrmsse(
            env["metas"]["E01"],
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


@pytest.mark.parametrize(
    "bad_shape",
    [
        (2, 4),          # 2D thay vì 3D
        (2, 2, 4),       # Sai số fold (2 != 1)
        (1, 3, 4),       # Sai số SKU (3 != 2)
        (1, 2, 5),       # Sai horizon (5 != 4)
    ],
)
def test_b09_e01_wrong_shape_or_corrupt_oof_rejected(
    tmp_path: Path, bad_shape: tuple[int, ...]
) -> None:
    """B09: OOF sai shape, sai số fold/SKU/horizon -> bị từ chối."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    e01_oof = env["oofs"]["E01"]
    np.save(e01_oof, np.ones(bad_shape, dtype=np.float32))

    with pytest.raises(ValueError, match="Invalid E01 OOF"):
        _resolve_baseline_e01_wrmsse(
            env["metas"]["E01"],
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


def test_b09_e01_corrupt_unreadable_oof_rejected(tmp_path: Path) -> None:
    """B09b: Tệp OOF bị hỏng không đọc được -> bị từ chối bằng ValueError."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    env["oofs"]["E01"].write_bytes(b"not a valid npy file")

    with pytest.raises(ValueError, match="Failed to load E01 OOF"):
        _resolve_baseline_e01_wrmsse(
            env["metas"]["E01"],
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


@pytest.mark.parametrize(
    "bad_score",
    [
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.5,
        "not_a_number",
        True,
    ],
)
def test_b10_e01_invalid_stored_val_wrmsse_mean_rejected(
    tmp_path: Path, bad_score: Any
) -> None:
    """B10: val_wrmsse_mean bị thiếu, NaN, Inf, âm, bool hoặc không chuyển được sang số."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e01_meta = env["metas"]["E01"]
    payload = json.loads(e01_meta.read_text(encoding="utf-8"))
    if bad_score is None:
        payload.pop("val_wrmsse_mean", None)
    else:
        payload["val_wrmsse_mean"] = bad_score
    e01_meta.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid E01 val_wrmsse_mean"):
        _resolve_baseline_e01_wrmsse(
            e01_meta,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )


def test_b11_real_e01_v2_baseline_matches_independent_rescore() -> None:
    """B11: E01 v2 thực tế hợp lệ và khớp phép tính WRMSSE độc lập (~0.804319)."""
    real_e01_meta = REPO_ROOT / "models" / "v2_m5_guide_wrmsse" / "e01_lightgbm_tweedie_meta.json"
    real_e01_oof = REPO_ROOT / "models" / "v2_m5_guide_wrmsse" / "oof_e01_lightgbm_tweedie.npy"
    real_folds = REPO_ROOT / "data" / "processed" / "folds.csv"
    if not (real_e01_meta.is_file() and real_e01_oof.is_file() and real_folds.is_file()):
        pytest.skip("Real E01 v2 artifacts not available on this host")

    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=REPO_ROOT / "data_raw",
        valid_end_day=STAGE2_MAX_VALID_DAY,
    )
    folds_df = validate_locked_folds_frame(
        pd.read_csv(real_folds),
        valid_end_day=STAGE2_MAX_VALID_DAY,
        embargo_days=0,
    )
    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=STAGE2_MAX_VALID_DAY)
    day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col)
    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df[list(HIERARCHY_METADATA_COLS)])

    got = _resolve_baseline_e01_wrmsse(
        real_e01_meta,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=28,
    )
    e01_arr = np.load(real_e01_oof)
    independent = float(
        np.mean(
            [
                float(
                    evaluator.evaluate_fold(
                        train_sales_2d=sales_mat[:, sp["train_idx"]],
                        train_prices_2d=price_mat[:, sp["train_idx"]],
                        val_true_2d=sales_mat[:, sp["val_idx"]],
                        val_pred_2d=e01_arr[f_pos].astype(np.float64),
                        weight_window_days=28,
                    )["wrmsse"]
                )
                for f_pos, sp in enumerate(fold_splits)
            ]
        )
    )
    assert got == pytest.approx(independent, abs=1e-9)
    assert got == pytest.approx(0.804319, abs=1e-5)


def test_b12_e01_handling_preserves_other_models_in_valid_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B12a: Xử lý/rescore E01 hợp lệ không làm đổi kết quả các mô hình khác trong suite."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e05_template = json.loads(
        (env["ws"] / "models" / "e05_lightgbm_tweedie_meta.json").read_text(encoding="utf-8")
    )
    e05_oof_arr = np.load(env["oofs"]["E05"])
    for pre_eid, pre_mname in (
        ("E02", "lightgbm_tweedie"),
        ("E03", "lightgbm_tweedie"),
        ("E04", "lightgbm_tweedie"),
        ("E06a", "lightgbm_tweedie_12"),
        ("E06b", "lightgbm_poisson"),
    ):
        slug = pre_eid.lower()
        oof_p = env["ws"] / "models" / f"oof_{slug}_{pre_mname}.npy"
        np.save(oof_p, e05_oof_arr)
        pre_meta = dict(e05_template)
        pre_meta.update(
            exp_id=pre_eid,
            model_name=pre_mname,
            oof_path=str(oof_p),
            oof_sha256=train_mod.compute_file_sha256(oof_p),
        )
        (env["ws"] / "models" / f"{slug}_{pre_mname}_meta.json").write_text(
            json.dumps(pre_meta, indent=2), encoding="utf-8"
        )

    for mp in sorted((env["ws"] / "models").glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        d["cv_protocol_version"] = train_mod.TEMPORAL_CV_PROTOCOL_VERSION
        d["cache_artifact_contract_version"] = train_mod.CACHE_ARTIFACT_CONTRACT_VERSION
        if d.get("exp_id") == "E01":
            d.setdefault("model_name", "lightgbm_tweedie")
            if "fold_wrmsse" not in d and "val_wrmsse_mean" in d:
                d["fold_wrmsse"] = [float(d["val_wrmsse_mean"])] * len(env["fold_splits"])
        if d.get("exp_id") == "E10":
            d.setdefault("lofo_weights_per_fold", [[0.5, 0.5]] * len(env["fold_splits"]))
            d.setdefault("lofo_cat_scales_per_fold", [{"FOODS": 1.0}] * len(env["fold_splits"]))
            d.setdefault("reconciliation_applied", False)
            d["save_models"] = False
        if d.get("exp_id") == "E12":
            d["save_models"] = False
            d["model_files"] = []
        if d.get("exp_id") in {"E10", "E12", "E13"}:
            d["ensemble_selection_version"] = train_mod.ENSEMBLE_SELECTION_VERSION
        if d.get("exp_id") in {"E12", "E13"}:
            d["l9_weight_window_version"] = train_mod.L9_WEIGHT_WINDOW_VERSION
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    # Tạo workspace đối chứng với E01 hợp lệ (đủ SHA, model_files, provenance) nhưng kích hoạt
    # metric-only rescore (`eval_context_sha256` khác) -> kết quả E05..E13 phải bất biến.
    ws_rescore = tmp_path / "syn_ws_rescore"
    shutil.copytree(env["ws"], ws_rescore)
    for mp in sorted((ws_rescore / "models").glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        for k in ("oof_path", "raw_oof_path"):
            if d.get(k):
                d[k] = str(ws_rescore / "models" / Path(d[k]).name)
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    def _forbid_train(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No model retraining should be triggered when cache is valid")

    monkeypatch.setattr(train_mod, "run_e10_oof_blend_and_reconciliation", _forbid_train)
    monkeypatch.setattr(train_mod, "run_e12_l9_reconciliation", _forbid_train)
    monkeypatch.setattr(train_mod, "run_e13_mlp_l9_reconciliation", _forbid_train)

    suite_cfg = {
        **env["cfg"],
        "stage4": {"ensemble": {"candidate_exp_ids": ["E05", "E08"]}},
    }
    from tests.test_audit_02_fixes import _stamp_v4_mock_context_fingerprints

    _stamp_v4_mock_context_fingerprints(env["paths"], suite_cfg)
    _stamp_v4_mock_context_fingerprints(M5Paths.from_root(ws_rescore), suite_cfg)

    e01_rescore_meta = ws_rescore / "models" / "e01_lightgbm_tweedie_meta.json"
    e01_d = json.loads(e01_rescore_meta.read_text(encoding="utf-8"))
    e01_d["eval_context_sha256"] = "0" * 64
    e01_d["val_wrmsse_mean"] = 9.99
    e01_d["fold_wrmsse"] = [9.99] * len(env["fold_splits"])
    e01_rescore_meta.write_text(json.dumps(e01_d, indent=2), encoding="utf-8")

    out_cached = train_mod.run_stage4_suite(
        config=suite_cfg,
        paths=env["paths"],
        experiments=["E10", "E12", "E13"],
    )
    out_rescored = train_mod.run_stage4_suite(
        config=suite_cfg,
        paths=M5Paths.from_root(ws_rescore),
        experiments=["E10", "E12", "E13"],
    )

    assert out_cached["best_lgbm_wrmsse"] == pytest.approx(
        out_rescored["best_lgbm_wrmsse"], abs=1e-12
    )
    for eid in ("E05", "E08", "E10", "E12", "E13"):
        assert out_cached["experiments"][eid]["val_wrmsse_mean"] == pytest.approx(
            out_rescored["experiments"][eid]["val_wrmsse_mean"], abs=1e-12
        )


def test_b12b_stage4_suite_rejects_e01_missing_oof_sha256(tmp_path: Path) -> None:
    """B12b: Production `run_stage4_suite` từ chối E01 thiếu `oof_sha256` bằng ValueError."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e01_meta_p = env["metas"]["E01"]
    e01_init = json.loads(e01_meta_p.read_text(encoding="utf-8"))
    e01_init.setdefault("model_name", "lightgbm_tweedie")
    e01_init.setdefault(
        "fold_wrmsse", [float(e01_init["val_wrmsse_mean"])] * len(env["fold_splits"])
    )
    e01_init["cv_protocol_version"] = train_mod.TEMPORAL_CV_PROTOCOL_VERSION
    e01_init["cache_artifact_contract_version"] = train_mod.CACHE_ARTIFACT_CONTRACT_VERSION
    e01_meta_p.write_text(json.dumps(e01_init, indent=2), encoding="utf-8")

    suite_cfg = {
        **env["cfg"],
        "stage4": {"ensemble": {"candidate_exp_ids": ["E05", "E08"]}},
    }
    from tests.test_audit_02_fixes import _stamp_v4_mock_context_fingerprints

    _stamp_v4_mock_context_fingerprints(env["paths"], suite_cfg)
    e01_d = json.loads(e01_meta_p.read_text(encoding="utf-8"))
    e01_d.pop("oof_sha256", None)
    e01_meta_p.write_text(json.dumps(e01_d, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="oof_sha256"):
        train_mod.run_stage4_suite(
            config=suite_cfg,
            paths=env["paths"],
            experiments=["E10", "E12", "E13"],
        )


def test_b12c_direct_legacy_e01_helper_compatibility(tmp_path: Path) -> None:
    """B12c: Helper trực tiếp tách biệt vẫn hỗ trợ chế độ legacy tường minh khi được yêu cầu."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=False)
    res = train_mod._resolve_baseline_e01_meta(
        env["metas"]["E01"],
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        weight_window_days=4,
        require_oof_fingerprint=False,
        require_artifact_contract=False,
        expected_save_models=None,
    )
    assert float(res["val_wrmsse_mean"]) == pytest.approx(env["scores"]["E01"], abs=1e-12)


@pytest.mark.parametrize("bad_json", ["[]", "null", '"string"', "123"])
def test_b13_e01_non_dict_metadata_json_raises_value_error(
    tmp_path: Path, bad_json: str
) -> None:
    """B13: Tệp metadata E01 có JSON gốc không phải object -> ném ValueError rõ ràng."""
    env = _build_synthetic_workspace(tmp_path, include_fingerprints=True)
    e01_meta = env["metas"]["E01"]
    e01_meta.write_text(bad_json, encoding="utf-8")

    with pytest.raises(ValueError, match="expected JSON object"):
        _resolve_baseline_e01_wrmsse(
            e01_meta,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=4,
        )
