"""Portable synthetic & oracle black-box tests for M5 TV2 Part 05 (C01..C16, PT04-L2-01)."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest
import yaml

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.evaluate import CheckStatus, check_satisficing_metrics
from m5_forecasting.temporal_integrity import (
    validate_experiment_metadata,
    validate_oof_array,
)
from m5_forecasting.train import (
    DIR_DIAGNOSTICS_VERSION,
    E11_SPEC,
    SELECTIVE_MONO_COLS,
    TEMPORAL_CV_PROTOCOL_VERSION,
    WRMSSE_METRIC_VERSION,
    E01FeatureBuilder,
    M5HierarchyMatrixEvaluator,
    PeakRamTracker,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _build_lgb_train_params,
    _compute_model_eligibility,
    _load_fold_checkpoint,
    _rebuild_rescored_notes,
    _resolve_baseline_e01_meta,
    _save_fold_checkpoint,
    _validate_model_files_binding,
    build_l9_origin_dataset,
    build_price_matrix,
    compute_e11_dir_diagnostics,
    compute_experiment_runtime_breakdown,
    compute_file_sha256,
    evaluate_cold_start_bound,
    generate_stage3_4_figures,
    get_process_rss_mb,
    get_process_tree_rss_mb,
    load_e13_raw_l9_checkpoint,
    predict_e13_raw_l9_from_checkpoint,
    run_e00_seasonal_naive,
    run_e01_lightgbm_baseline,
    run_e12_l9_reconciliation,
    run_e13_mlp_l9_reconciliation,
    run_lgbm_experiment,
    run_stage4_suite,
    run_xgboost_experiment,
)
from m5_forecasting.train import (
    main as train_main,
)
from tests.test_audit_02_fixes import _make_expanding_splits
from tests.test_audit_04_fixes import _write_custom_folds_workspace
from tests.test_audit_04_lan1_fixes import _build_full_valid_stage4_cache

# ---------------------------------------------------------------------------
# Shared Synthetic Builders
# ---------------------------------------------------------------------------


def _build_two_fold_lgbm_env(
    tmp_path: Path,
    *,
    n_days: int = 85,
    train_ends: list[int] | None = None,
    horizon: int = 5,
    max_ram_mb: float = 51200.0,
) -> dict[str, Any]:
    """Create a fast 2-fold synthetic Stage 4 workspace for runtime/RAM/cache/DIR tests."""
    ends = train_ends or [70, 75]
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path,
        n_days=n_days,
        train_ends=ends,
        horizon=horizon,
        embargo_days=0,
    )
    cfg["satisficing_thresholds"]["max_ram_mb"] = float(max_ram_mb)
    cfg["stage4"]["lgbm_ablation"] = {"n_estimators": 2, "early_stopping_rounds": 1}
    cfg["stage4"]["optuna"] = {"n_trials": 2, "search_n_estimators": 2}
    cfg["stage4"]["xgboost"] = {"n_estimators": 2, "early_stopping_rounds": 1, "device": "cpu"}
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
        "sales_df": sales_df,
        "cal_df": cal_df,
        "prices_df": prices_df,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "day_cols": day_cols,
        "fold_splits": fold_splits,
        "store": store,
        "ev": ev,
        "spec": spec,
        "base_lgb_params": base_lgb_params,
    }


def _make_price_sensitive_xgb_env(
    tmp_path: Path,
    *,
    zero_sales: bool = False,
) -> dict[str, Any]:
    """Create a synthetic workspace with unreleased NaN prices & strong negative price slope."""
    n_series, n_days, horizon = 6, 85, 5
    rng = np.random.default_rng(123)
    dates = pd.date_range("2015-01-01", periods=n_days + 7, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + (np.arange(len(dates)) // 7),
            "wday": (np.arange(len(dates)) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(len(dates))],
            "event_name_1": [None] * len(dates),
            "event_type_1": [None] * len(dates),
            "event_name_2": [None] * len(dates),
            "event_type_2": [None] * len(dates),
            "snap_CA": (np.arange(len(dates)) % 5 == 0).astype(int),
            "snap_TX": (np.arange(len(dates)) % 5 == 1).astype(int),
            "snap_WI": (np.arange(len(dates)) % 5 == 2).astype(int),
        }
    )
    cats = ["FOODS", "FOODS", "HOBBIES", "HOBBIES", "HOUSEHOLD", "HOUSEHOLD"]
    depts = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOBBIES_1", "HOUSEHOLD_1", "HOUSEHOLD_2"]
    stores = ["CA_1", "TX_1", "CA_1", "TX_1", "WI_1", "WI_1"]
    states = ["CA", "TX", "CA", "TX", "WI", "WI"]
    sales_df = pd.DataFrame(
        {
            "id": [f"I{i}_{stores[i]}" for i in range(n_series)],
            "item_id": [f"I{i}" for i in range(n_series)],
            "dept_id": depts,
            "cat_id": cats,
            "store_id": stores,
            "state_id": states,
        }
    )
    day_cols = [f"d_{i + 1}" for i in range(n_days)]
    price_mat = np.full((n_series, n_days), np.nan, dtype=np.float32)
    sales_mat = np.zeros((n_series, n_days), dtype=np.float32)

    for s_idx in range(n_series):
        rel_day = 21 if s_idx == 0 else 0  # series 0 unreleased for first 3 weeks -> NaN sell_price
        for d_idx in range(rel_day, n_days):
            wk_cycle = (d_idx // 7) % 4
            p = 2.0 + 1.5 * wk_cycle + 0.1 * rng.random()
            price_mat[s_idx, d_idx] = float(p)
            if not zero_sales:
                lam = max(0.2, 20.0 - 3.2 * p)
                sales_mat[s_idx, d_idx] = float(rng.poisson(lam))

    for idx_d, dc in enumerate(day_cols):
        sales_df[dc] = sales_mat[:, idx_d]

    paths = M5Paths.from_root(tmp_path)
    paths.raw_data_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    cal_df.to_csv(paths.raw_data_dir / "calendar.csv", index=False)
    sales_df.to_csv(paths.raw_data_dir / "sales_train_validation.csv", index=False)
    # Build sell_prices matching price_mat (NaN weeks omitted)
    wks = cal_df["wm_yr_wk"].to_numpy()[:n_days]
    price_rows: list[dict[str, Any]] = []
    for s_idx, row in sales_df.iterrows():
        seen_wk: set[int] = set()
        for d_idx, wk in enumerate(wks):
            wk_i = int(wk)
            if wk_i in seen_wk:
                continue
            seen_wk.add(wk_i)
            pv = price_mat[s_idx, d_idx]
            if np.isfinite(pv) and pv > 0:
                price_rows.append(
                    {
                        "store_id": row["store_id"],
                        "item_id": row["item_id"],
                        "wm_yr_wk": wk_i,
                        "sell_price": float(pv),
                    }
                )
    prices_df = pd.DataFrame(price_rows)
    prices_df.to_csv(paths.raw_data_dir / "sell_prices.csv", index=False)

    fold_splits = _make_expanding_splits([70, 75], horizon=horizon)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    cfg = {
        "project": {"seed": 42},
        "data": {"valid_end_day": n_days},
        "cv": {"embargo_days": 0, "weight_window_days": 5},
        "satisficing_thresholds": {
            "max_train_time_sec": 2700.0,
            "max_ram_mb": 24576.0,
            "min_pred": 0.0,
        },
        "stage4": {
            "xgboost": {
                "n_estimators": 8,
                "early_stopping_rounds": 4,
                "max_depth": 4,
                "learning_rate": 0.25,
                "device": "cpu",
            },
            "e11_e13": {"selective_monotone_cols": list(SELECTIVE_MONO_COLS)},
            "dir_diagnostics": {
                "folds": [0, 1],
                "sampling_mode": "full_eligible",
                "price_cut_factor": 0.8,
                "oof_parity_tol": 1e-4,
                "tie_tol": 0.0,
            },
        },
    }
    return {
        "paths": paths,
        "cfg": cfg,
        "sales_df": sales_df,
        "cal_df": cal_df,
        "prices_df": prices_df,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "day_cols": day_cols,
        "fold_splits": fold_splits,
        "store": store,
        "ev": ev,
    }


# ---------------------------------------------------------------------------
# Suite 1 (C01..C04, C06) — Satisficing, Metadata, OOF Gate, Cold-Start, Eligibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "metrics", "thresholds", "exp_all_passed", "exp_overall", "exp_statuses"),
    [
        (
            "A0_all_pass",
            {
                "train_time_sec": 120.0,
                "peak_ram_mb": 1024.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            True,
            CheckStatus.PASS.value,
            {
                "runtime": CheckStatus.PASS.value,
                "ram": CheckStatus.PASS.value,
                "non_negative": CheckStatus.PASS.value,
                "pred_validity": CheckStatus.PASS.value,
                "latency": CheckStatus.NOT_APPLICABLE.value,
            },
        ),
        (
            "A1_exact_boundary_pass",
            {
                "train_time_sec": 2700.0,
                "peak_ram_mb": 24576.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            True,
            CheckStatus.PASS.value,
            {"runtime": CheckStatus.PASS.value, "ram": CheckStatus.PASS.value},
        ),
        (
            "A2_runtime_just_over_fail",
            {
                "train_time_sec": 2700.0001,
                "peak_ram_mb": 24576.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.FAIL.value,
            {"runtime": CheckStatus.FAIL.value, "ram": CheckStatus.PASS.value},
        ),
        (
            "A3_empty_metrics_not_measured",
            {},
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.NOT_MEASURED.value,
            {
                "runtime": CheckStatus.NOT_MEASURED.value,
                "ram": CheckStatus.NOT_MEASURED.value,
                "non_negative": CheckStatus.NOT_MEASURED.value,
                "pred_validity": CheckStatus.NOT_MEASURED.value,
            },
        ),
        (
            "A4_empty_thresholds_not_measured",
            {
                "train_time_sec": 10.0,
                "peak_ram_mb": 100.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
            },
            {},
            False,
            CheckStatus.NOT_MEASURED.value,
            {"runtime": CheckStatus.NOT_MEASURED.value, "ram": CheckStatus.NOT_MEASURED.value},
        ),
        (
            "A5_none_and_bool_invalid",
            {
                "train_time_sec": None,
                "peak_ram_mb": True,
                "min_pred": False,
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.INVALID.value,
            {
                "runtime": CheckStatus.INVALID.value,
                "ram": CheckStatus.INVALID.value,
                "non_negative": CheckStatus.INVALID.value,
            },
        ),
        (
            "A6_nan_inf_negative_invalid",
            {
                "train_time_sec": -0.01,
                "peak_ram_mb": float("nan"),
                "min_pred": float("inf"),
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.INVALID.value,
            {
                "runtime": CheckStatus.INVALID.value,
                "ram": CheckStatus.INVALID.value,
                "non_negative": CheckStatus.INVALID.value,
                "pred_validity": CheckStatus.INVALID.value,
            },
        ),
        (
            "A7_zero_ram_and_neg_inf_invalid",
            {
                "train_time_sec": float("-inf"),
                "peak_ram_mb": 0.0,
                "min_pred": "bad_str",
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.INVALID.value,
            {
                "runtime": CheckStatus.INVALID.value,
                "ram": CheckStatus.INVALID.value,
                "non_negative": CheckStatus.INVALID.value,
            },
        ),
        (
            "A8_all_preds_finite_false_invalid",
            {
                "train_time_sec": 10.0,
                "peak_ram_mb": 500.0,
                "min_pred": 0.0,
                "all_preds_finite": False,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.INVALID.value,
            {
                "non_negative": CheckStatus.INVALID.value,
                "pred_validity": CheckStatus.INVALID.value,
            },
        ),
        (
            "A9_omitted_all_preds_finite_legacy_non_neg_ok",
            {"train_time_sec": 10.0, "peak_ram_mb": 500.0, "min_pred": 0.0},
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            True,
            CheckStatus.PASS.value,
            {
                "non_negative": CheckStatus.PASS.value,
                "pred_validity": CheckStatus.NOT_MEASURED.value,
            },
        ),
        (
            "A10_partial_resumed_hint_not_measured",
            {
                "train_time_sec": None,
                "runtime_status": "partial_resumed",
                "peak_ram_mb": None,
                "ram_status": "unavailable",
                "min_pred": 0.0,
                "all_preds_finite": True,
            },
            {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            False,
            CheckStatus.NOT_MEASURED.value,
            {"runtime": CheckStatus.NOT_MEASURED.value, "ram": CheckStatus.NOT_MEASURED.value},
        ),
        (
            "B1_optional_latency_pass",
            {
                "train_time_sec": 10.0,
                "peak_ram_mb": 500.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
                "p95_latency_ms": 25.0,
            },
            {
                "max_train_time_sec": 2700.0,
                "max_ram_mb": 24576.0,
                "min_pred": 0.0,
                "max_latency_ms": 25.0,
            },
            True,
            CheckStatus.PASS.value,
            {"latency": CheckStatus.PASS.value},
        ),
        (
            "B2_optional_latency_missing_or_exceeded",
            {
                "train_time_sec": 10.0,
                "peak_ram_mb": 500.0,
                "min_pred": 0.0,
                "all_preds_finite": True,
                "p95_latency_ms": 25.1,
            },
            {
                "max_train_time_sec": 2700.0,
                "max_ram_mb": 24576.0,
                "min_pred": 0.0,
                "max_latency_ms": 25.0,
            },
            False,
            CheckStatus.FAIL.value,
            {"latency": CheckStatus.FAIL.value},
        ),
    ],
)
def test_suite1_check_satisficing_metrics_truth_table(
    case_id: str,
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    exp_all_passed: bool,
    exp_overall: str,
    exp_statuses: dict[str, str],
) -> None:
    res = check_satisficing_metrics(metrics, thresholds)
    assert res["all_passed"] is exp_all_passed, case_id
    assert res["overall_status"] == exp_overall, case_id
    for k, v in exp_statuses.items():
        assert res["statuses"][k] == v, f"{case_id}:{k}"
    if "B1" in case_id:
        assert res["latency_ok"] is True
    elif "B2" in case_id:
        assert res["latency_ok"] is False
    elif "A0" in case_id:
        assert "latency_ok" not in res


def test_suite1_validate_experiment_metadata_resource_rules() -> None:
    base = {
        "exp_id": "E02",
        "model_name": "lightgbm_tweedie",
        "val_wrmsse_mean": 0.75,
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": [0.75, 0.75],
    }
    ok, _ = validate_experiment_metadata(base)
    assert ok is True
    ok_none, _ = validate_experiment_metadata(
        {**base, "train_time_sec": None, "peak_ram_mb": None}
    )
    assert ok_none is True

    for bad_field, bad_val in [
        ("train_time_sec", True),
        ("train_time_sec", float("nan")),
        ("train_time_sec", float("inf")),
        ("train_time_sec", -1.0),
        ("train_time_sec", "bad"),
        ("peak_ram_mb", False),
        ("peak_ram_mb", 0.0),
        ("peak_ram_mb", -5.0),
        ("peak_ram_mb", float("nan")),
        ("peak_ram_mb", float("-inf")),
    ]:
        bad_meta = {**base, bad_field: bad_val}
        is_ok, _ = validate_experiment_metadata(bad_meta)
        assert is_ok is False, f"Should reject {bad_field}={bad_val!r}"


def test_suite1_presave_oof_gate_and_satisficing_persisted_e00_e01(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_two_fold_lgbm_env(tmp_path / "ws_oof_gate")
    paths = env["paths"]

    # 1. Valid E00 & E01 persist `satisficing` in meta.json
    e00_res = run_e00_seasonal_naive(
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=paths,
        log_to_csv=False,
    )
    e00_disk = json.loads((paths.models_dir / "e00_seasonal_naive_meta.json").read_text("utf-8"))
    assert "satisficing" in e00_disk
    assert e00_disk["satisficing"]["all_passed"] is True
    assert e00_disk["satisficing"]["statuses"]["pred_validity"] == CheckStatus.PASS.value

    fb = E01FeatureBuilder(env["sales_df"], env["cal_df"], env["price_mat"], env["day_cols"])
    e01_res = run_e01_lightgbm_baseline(
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        feature_builder=fb,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=paths,
        e00_val_wrmsse_mean=float(e00_res["val_wrmsse_mean"]),
        log_to_csv=False,
    )
    e01_disk = json.loads(
        (paths.models_dir / "e01_lightgbm_tweedie_meta.json").read_text("utf-8")
    )
    assert "satisficing" in e01_disk
    assert e01_disk["satisficing"]["all_passed"] is True
    assert e01_res["all_preds_finite"] is True

    # 2. Pre-save OOF gate rejects negative on E00 (clip_min=-1.0) before writing OOF
    bad_e00_paths = M5Paths.from_root(tmp_path / "bad_e00")
    cfg_neg_e00 = copy.deepcopy(env["cfg"])
    cfg_neg_e00.setdefault("baseline", {}).setdefault("tier1_seasonal_naive", {})[
        "clip_min"
    ] = -1.0
    with monkeypatch.context() as mp:
        orig_sn = train_mod.predict_seasonal_naive_matrix

        def _neg_sn(*a: Any, **kw: Any) -> np.ndarray:
            arr = orig_sn(*a, **kw)
            arr[0, 0] = -0.25
            return arr

        mp.setattr(train_mod, "predict_seasonal_naive_matrix", _neg_sn)
        with pytest.raises(ValueError, match="Invalid primary OOF"):
            run_e00_seasonal_naive(
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_neg_e00,
                paths=bad_e00_paths,
                log_to_csv=False,
            )
    assert not (bad_e00_paths.models_dir / "oof_e00_seasonal_naive_7.npy").exists()

    # 3. Pre-save OOF gate rejects NaN on E01 before writing OOF
    bad_e01_paths = M5Paths.from_root(tmp_path / "bad_e01")
    with monkeypatch.context() as mp:
        import lightgbm as lgb

        orig_predict = lgb.Booster.predict

        def _nan_lgb_predict(self: Any, *a: Any, **kw: Any) -> np.ndarray:
            out = orig_predict(self, *a, **kw)
            out = np.asarray(out, dtype=np.float64).copy()
            out[0] = np.nan
            return out

        mp.setattr(lgb.Booster, "predict", _nan_lgb_predict)
        mp.setattr(
            env["ev"],
            "evaluate_fold",
            lambda **_kw: {"wrmsse": 0.5, "level_wrmsse": {i: 0.5 for i in range(1, 13)}},
        )
        with pytest.raises(ValueError, match="Invalid OOF"):
            run_e01_lightgbm_baseline(
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                feature_builder=fb,
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=env["cfg"],
                paths=bad_e01_paths,
                e00_val_wrmsse_mean=float(e00_res["val_wrmsse_mean"]),
                log_to_csv=False,
            )
    assert not (bad_e01_paths.models_dir / "oof_e01_lightgbm_tweedie.npy").exists()

    # 4. Pre-save OOF gate rejects NaN raw_l9 on E12 before writing oof_e12_l9_raw.npy
    bad_e12_paths = M5Paths.from_root(tmp_path / "bad_e12")
    n_f = len(env["fold_splits"])
    n_s = env["sales_mat"].shape[0]
    horizon = len(env["fold_splits"][0]["val_idx"])
    base_oof = np.ones((n_f, n_s, horizon), dtype=np.float32)
    with monkeypatch.context() as mp:
        import lightgbm as lgb

        orig_predict = lgb.Booster.predict

        def _nan_l9_predict(self: Any, *a: Any, **kw: Any) -> np.ndarray:
            out = orig_predict(self, *a, **kw)
            out = np.asarray(out, dtype=np.float64).copy()
            out[0] = np.nan
            return out

        mp.setattr(lgb.Booster, "predict", _nan_l9_predict)
        cfg_l9 = copy.deepcopy(env["cfg"])
        cfg_l9["stage4"]["e11_e13"] = {
            "l9_dataset": {"stride": 2, "min_origin": 20, "clip_bounds": [0.75, 1.25]},
            "l9_lgbm": {"n_estimators": 2, "early_stopping_rounds": 1},
        }
        with pytest.raises(ValueError, match="Invalid raw L9 OOF"):
            run_e12_l9_reconciliation(
                base_oof=base_oof,
                sales_val_df=env["sales_df"],
                calendar_df=env["cal_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                day_cols=env["day_cols"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_l9,
                paths=bad_e12_paths,
                reference_wrmsse=0.9,
                save_models=False,
                log_to_csv=False,
            )
    assert not (bad_e12_paths.models_dir / "oof_e12_l9_raw.npy").exists()

    # Direct validate_oof_array contract check for raw_l9 (E12/E13 shape)
    ok_neg, _ = validate_oof_array(
        np.array([[[-0.01]]], dtype=np.float32), require_non_negative=True
    )
    assert ok_neg is False


def test_suite1_evaluate_cold_start_bound_truth_table() -> None:
    n_series, n_days, horizon = 4, 40, 5
    fold_splits = _make_expanding_splits([30, 35], horizon=horizon)
    day_wm_yr_wk = 11501 + (np.arange(n_days) // 7)
    sales_mat = np.full((n_series, n_days), 2.0, dtype=np.float32)

    # Case 1: Fold 0 finite, Fold 1 NaN (and reverse order) -> INVALID / False
    price_cold = np.full((n_series, n_days), 3.0, dtype=np.float32)
    price_cold[0, :30] = np.nan  # unseen in fold 0
    price_cold[1, :35] = np.nan  # unseen in fold 1
    base_oof = np.full((2, n_series, horizon), 1.0, dtype=np.float32)
    mod_oof_nan_f1 = np.full((2, n_series, horizon), 1.5, dtype=np.float32)
    mod_oof_nan_f1[1, 1, 0] = np.nan
    res_nan1 = evaluate_cold_start_bound(
        mod_oof_nan_f1, base_oof, sales_mat, price_cold, day_wm_yr_wk, fold_splits
    )
    assert res_nan1["cold_start_status"] == CheckStatus.INVALID.value
    assert res_nan1["cold_start_ok"] is False
    assert res_nan1["max_cold_recent_ratio"] is None

    mod_oof_nan_f0 = np.full((2, n_series, horizon), 1.5, dtype=np.float32)
    mod_oof_nan_f0[0, 0, 0] = np.nan
    res_nan0 = evaluate_cold_start_bound(
        mod_oof_nan_f0, base_oof, sales_mat, price_cold, day_wm_yr_wk, fold_splits
    )
    assert res_nan0["cold_start_status"] == CheckStatus.INVALID.value
    assert res_nan0["cold_start_ok"] is False

    # Case 2: ZERO_REF (rmse_r == 0, rmse_m > 0 -> INVALID; rmse_r == 0, rmse_m == 0 -> 0.0 PASS)
    perfect_base = np.stack([sales_mat[:, sp["val_idx"]] for sp in fold_splits], axis=0)
    res_zref_bad = evaluate_cold_start_bound(
        np.full((2, n_series, horizon), 3.0, dtype=np.float32),
        perfect_base,
        sales_mat,
        price_cold,
        day_wm_yr_wk,
        fold_splits,
    )
    assert res_zref_bad["zero_ref_found"] is True
    assert res_zref_bad["cold_start_status"] == CheckStatus.INVALID.value
    assert res_zref_bad["cold_start_ok"] is False
    assert res_zref_bad["cold_recent_ratio_per_fold"][0] is None

    res_zref_ok = evaluate_cold_start_bound(
        perfect_base, perfect_base, sales_mat, price_cold, day_wm_yr_wk, fold_splits
    )
    assert res_zref_ok["zero_ref_found"] is False
    assert res_zref_ok["cold_start_status"] == CheckStatus.PASS.value
    assert res_zref_ok["cold_start_ok"] is True
    assert res_zref_ok["max_cold_recent_ratio"] == 0.0

    # Case 3: NO_SAMPLES (all series released at day 0 with recent_weeks=0 and long train)
    price_all_old = np.full((n_series, n_days), 3.0, dtype=np.float32)
    res_nosamp = evaluate_cold_start_bound(
        base_oof,
        base_oof,
        sales_mat,
        price_all_old,
        day_wm_yr_wk,
        fold_splits,
        recent_weeks=0,
    )
    assert res_nosamp["cold_start_status"] == CheckStatus.NO_SAMPLES.value
    assert res_nosamp["cold_start_ok"] is False
    assert res_nosamp["max_cold_recent_ratio"] is None
    assert res_nosamp["max_unseen_in_train_ratio"] is None
    assert res_nosamp["cold_recent_ratio_per_fold"][0] is None
    assert res_nosamp["cold_recent_n_series_per_fold"][0] == 0

    # Case 4: Empty fold stored as None + n_series=0 while non-empty fold passes
    # Fold 0 train_end=20 -> unseen for series 0 released at day 20 (week 11503);
    # Fold 1 train_end=35 -> tr_max_ord=4, first_wk_ord=2 (diff=2 > recent_weeks=1 -> 0).
    fold_splits_mixed = _make_expanding_splits([20, 35], horizon=horizon)
    price_one_empty = np.full((n_series, n_days), 3.0, dtype=np.float32)
    price_one_empty[0, :20] = np.nan
    res_mixed = evaluate_cold_start_bound(
        base_oof,
        base_oof,
        sales_mat,
        price_one_empty,
        day_wm_yr_wk,
        fold_splits_mixed,
        recent_weeks=1,
    )
    assert res_mixed["cold_recent_ratio_per_fold"][1] is None
    assert res_mixed["cold_recent_n_series_per_fold"][1] == 0
    assert res_mixed["cold_start_status"] == CheckStatus.PASS.value
    assert res_mixed["cold_start_ok"] is True


def test_suite1_model_eligibility_four_tiers_and_e08_oof_cold_start(
    tmp_path: Path,
) -> None:
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    base_meta: dict[str, Any] = {
        "exp_id": "E08",
        "model_name": "xgboost",
        "train_time_sec": 120.0,
        "peak_ram_mb": 1000.0,
        "min_pred": 0.0,
        "all_preds_finite": True,
        "runtime_status": "measured",
        "ram_status": "measured",
        "oof_release_zero_audit": {"compliant": True},
        "save_models": True,
        "model_files": ["m0.ubj", "m1.ubj"],
        "oof_path": "oof_e08.npy",
    }
    cs_pass = {"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True}

    # Missing all_preds_finite NEVER ELIGIBLE
    no_apf = {k: v for k, v in base_meta.items() if k != "all_preds_finite"}
    elig_no_apf = _compute_model_eligibility(
        "E08", no_apf, thresholds, cold_start_eval=cs_pass
    )
    assert elig_no_apf["statuses"]["pred_validity"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_apf["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    # Full valid -> ELIGIBLE
    elig_ok = _compute_model_eligibility(
        "E08", base_meta, thresholds, cold_start_eval=cs_pass
    )
    assert elig_ok["model_eligibility"] == "ELIGIBLE"

    # all_preds_finite=False -> INELIGIBLE
    elig_inf = _compute_model_eligibility(
        "E08", {**base_meta, "all_preds_finite": False}, thresholds, cold_start_eval=cs_pass
    )
    assert elig_inf["model_eligibility"] == "INELIGIBLE"

    # Real run_stage4_suite: E08 gets OOF cold-start in memory WITHOUT injecting
    # "cold_start_diagnostics" into E02..E09 meta.json on disk.
    env = _build_full_valid_stage4_cache(tmp_path / "ws_e08_cs")
    # Ensure at least 1 cold-start series exists so cold_start evaluates PASS (not NO_SAMPLES)
    p_mat_p = env["paths"].models_dir
    out = run_stage4_suite(
        config=env["cfg"],
        paths=env["paths"],
        experiments=["E08"],
    )
    e08_disk = json.loads((p_mat_p / "e08_xgboost_meta.json").read_text("utf-8"))
    assert "cold_start_diagnostics" not in e08_disk
    assert "cold_start_diagnostics" not in out["experiments"]["E08"]
    assert "E08" in out["eligibility_summary"]
    assert out["eligibility_summary"]["E08"]["statuses"]["cold_start"] in {
        CheckStatus.PASS.value,
        CheckStatus.FAIL.value,
    }


# ---------------------------------------------------------------------------
# Suite 2 (C05, C07) — DAG Runtime Oracle, Scope, Resume, 4-State Matrix
# ---------------------------------------------------------------------------


def test_suite2_dag_runtime_oracle_and_eligibility_scope() -> None:
    ancestors = {
        "E00": {"train_time_sec": 50.0, "runtime_status": "measured"},
        "E05": {"train_time_sec": 100.0, "runtime_status": "measured"},
        "E07": {"train_time_sec": 400.0, "runtime_status": "measured"},
        "E08": {"train_time_sec": 600.0, "runtime_status": "measured"},
        "E09": {
            "train_time_sec": 2150.0,
            "optuna_search_time_sec": 1500.0,
            "runtime_status": "measured",
        },
    }
    e10_meta = {
        "train_time_sec": 100.0,
        "runtime_status": "measured",
        "candidate_names": [
            "E05_lightgbm_tweedie",
            "E07_catboost",
            "E08_xgboost",
            "E09_lightgbm_tuned",
        ],
        # E05 active ONLY in Fold 0 (uniform 1/4), consensus_w=0.0; E07 zero everywhere
        "lofo_weights_per_fold": [
            [0.25, 0.0, 0.35, 0.40],
            [0.0, 0.0, 0.50, 0.50],
        ],
        "consensus_weights": {
            "E05_lightgbm_tweedie": 0.0,
            "E07_catboost": 0.0,
            "E08_xgboost": 0.50,
            "E09_lightgbm_tuned": 0.50,
        },
    }
    rb = compute_experiment_runtime_breakdown(
        "E10",
        e10_meta,
        ancestors,
        shared_prep_time_sec=15.0,
        shared_prep_warm=True,
        configured_candidate_exp_ids=["E00", "E05", "E07", "E08", "E09"],
    )
    assert rb["measured_step_wall_clock_sec"] == pytest.approx(100.0, abs=1e-9)
    # 100 (E10) + 15 (shared_prep once) + 100 (E05 Fold 0) + 600 (E08) + 2150 (E09) = 2965.0
    assert rb["cv_reproduction_runtime_sec"] == pytest.approx(2965.0, abs=1e-9)
    # 100 (E10) + 15 (shared_prep once) + 600 (E08) + 2150 (E09) = 2865.0
    assert rb["serving_consensus_runtime_sec"] == pytest.approx(2865.0, abs=1e-9)
    # + 400 (E07), excluding E00 (50) = 3365.0
    assert rb["full_suite_candidates_runtime_sec"] == pytest.approx(3365.0, abs=1e-9)
    assert rb["runtime_status"] == "measured"

    # E09 does NOT double-count optuna_search_time_sec
    rb_e09 = compute_experiment_runtime_breakdown(
        "E09",
        ancestors["E09"],
        ancestors,
        shared_prep_time_sec=15.0,
        shared_prep_warm=True,
    )
    assert rb_e09["measured_step_wall_clock_sec"] == pytest.approx(2150.0, abs=1e-9)
    assert rb_e09["cv_reproduction_runtime_sec"] == pytest.approx(2165.0, abs=1e-9)

    # Missing or partial_resumed ancestor -> None + NOT_MEASURED
    bad_ancestors = {
        **ancestors,
        "E08": {"train_time_sec": None, "runtime_status": "partial_resumed"},
    }
    rb_missing = compute_experiment_runtime_breakdown(
        "E10", e10_meta, bad_ancestors, shared_prep_time_sec=15.0
    )
    assert rb_missing["cv_reproduction_runtime_sec"] is None
    assert rb_missing["runtime_status"] == CheckStatus.NOT_MEASURED.value

    # _compute_model_eligibility scope: E10/E12/E13 use cv_reproduction_runtime_sec <= 2700;
    # single models use measured_step_wall_clock_sec <= 2700.
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    cs_pass = {"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True}
    e10_elig_meta = {
        "exp_id": "E10",
        "model_name": "oof_ensemble",
        "train_time_sec": 100.0,
        "peak_ram_mb": 500.0,
        "min_pred": 0.0,
        "all_preds_finite": True,
        "runtime_status": "measured",
        "ram_status": "measured",
        "oof_release_zero_audit": {"compliant": True},
        "consensus_weights": {"E08_xgboost": 0.5, "E09_lightgbm_tuned": 0.5},
        "oof_path": "oof_e10.npy",
        "runtime_breakdown": rb,
    }
    e10_fail = _compute_model_eligibility("E10", e10_elig_meta, thresholds, cold_start_eval=cs_pass)
    assert e10_fail["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert e10_fail["model_eligibility"] == "INELIGIBLE"

    e10_pass_meta = {
        **e10_elig_meta,
        "runtime_breakdown": {**rb, "cv_reproduction_runtime_sec": 2700.0},
    }
    e10_pass = _compute_model_eligibility("E10", e10_pass_meta, thresholds, cold_start_eval=cs_pass)
    assert e10_pass["statuses"]["runtime"] == CheckStatus.PASS.value
    assert e10_pass["model_eligibility"] == "ELIGIBLE"

    e08_pass = _compute_model_eligibility(
        "E08",
        {
            **e10_elig_meta,
            "exp_id": "E08",
            "save_models": True,
            "model_files": ["f0.ubj"],
            "runtime_breakdown": {
                "measured_step_wall_clock_sec": 2600.0,
                "cv_reproduction_runtime_sec": 2615.0,
                "runtime_status": "measured",
            },
        },
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert e08_pass["statuses"]["runtime"] == CheckStatus.PASS.value
    assert e08_pass["model_eligibility"] == "ELIGIBLE"


def test_suite2_resume_missing_fold_telemetry_marks_partial_resumed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_two_fold_lgbm_env(tmp_path / "ws_resume")
    paths = env["paths"]
    ckpt_dir = train_mod._fold_checkpoint_dir(paths, "E02", "lightgbm_tweedie")

    # First run with cleanup disabled so genuine Fold 0 & Fold 1 checkpoints remain on disk
    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "_cleanup_checkpoint_dir", lambda _d: None)
        run_lgbm_experiment(
            exp_id="E02",
            hypothesis="seed genuine fold checkpoints",
            model_name="lightgbm_tweedie",
            spec=env["spec"],
            lgb_params=env["base_lgb_params"],
            n_estimators=2,
            early_stopping_rounds=1,
            store=env["store"],
            evaluator=env["ev"],
            fold_splits=env["fold_splits"],
            cfg=env["cfg"],
            paths=paths,
            reference_wrmsse=0.9,
            save_models=True,
            log_to_csv=False,
        )

    # Remove Fold 1 checkpoint so Fold 1 trains fresh, and strip fold_dt & peak_ram_mb from Fold 0
    for suffix in (".json", "_pred.npy"):
        p1 = ckpt_dir / f"fold_1{suffix}"
        if p1.exists():
            p1.unlink()
    ck0_json = ckpt_dir / "fold_0.json"
    ck0 = json.loads(ck0_json.read_text("utf-8"))
    ck0.pop("fold_dt", None)
    ck0.pop("peak_ram_mb", None)
    ck0.pop("ram_status", None)
    ck0_json.write_text(json.dumps(ck0, indent=2), encoding="utf-8")

    res = run_lgbm_experiment(
        exp_id="E02",
        hypothesis="resume missing telemetry",
        model_name="lightgbm_tweedie",
        spec=env["spec"],
        lgb_params=env["base_lgb_params"],
        n_estimators=2,
        early_stopping_rounds=1,
        store=env["store"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=paths,
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
    )
    assert res["runtime_status"] == "partial_resumed"
    assert res["train_time_sec"] is None
    assert res["ram_status"] == "partial_resumed"
    assert res["peak_ram_mb"] is None
    assert res["satisficing"]["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert res["satisficing"]["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert res["satisficing"]["all_passed"] is False


def test_suite2_four_state_matrix_threshold_change_no_refit_preserves_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _build_full_valid_stage4_cache(tmp_path / "ws_matrix")
    paths = env["paths"]
    csv_path = paths.reports_dir / "experiments.csv"

    # Populate E02 (30000 MiB -> passes 51200, fails 24576), tamper min_pred=-999.0;
    # E08 missing resource fields; E09 with optuna study JSON + simulated .db sentinel
    e02_mp = paths.models_dir / "e02_lightgbm_tweedie_meta.json"
    e02_d = json.loads(e02_mp.read_text("utf-8"))
    e02_d["train_time_sec"] = 45.0
    e02_d["peak_ram_mb"] = 30000.0
    e02_d["runtime_status"] = "measured"
    e02_d["ram_status"] = "measured"
    e02_d["min_pred"] = -999.0
    e02_d["runtime_breakdown"] = {
        "measured_step_wall_clock_sec": 45.0,
        "cv_reproduction_runtime_sec": 50.0,
        "runtime_status": "measured",
    }
    e02_mp.write_text(json.dumps(e02_d, indent=2), encoding="utf-8")

    e08_mp = paths.models_dir / "e08_xgboost_meta.json"
    e08_d = json.loads(e08_mp.read_text("utf-8"))
    e08_d.pop("train_time_sec", None)
    e08_d.pop("peak_ram_mb", None)
    e08_mp.write_text(json.dumps(e08_d, indent=2), encoding="utf-8")

    e09_mp = paths.models_dir / "e09_lightgbm_tuned_meta.json"
    e09_d = json.loads(e09_mp.read_text("utf-8"))
    e09_d["train_time_sec"] = 300.0
    e09_d["peak_ram_mb"] = 1200.0
    e09_d["runtime_status"] = "measured"
    e09_d["ram_status"] = "measured"
    e09_mp.write_text(json.dumps(e09_d, indent=2), encoding="utf-8")

    study_json_p = paths.models_dir / "e09_optuna_study.json"
    study_sha_before = compute_file_sha256(study_json_p)
    sentinel_db = paths.models_dir / ".checkpoints" / "e09_optuna_fold_0.db"
    sentinel_db.parent.mkdir(parents=True, exist_ok=True)
    sentinel_db.write_bytes(b"sqlite_sentinel")
    sentinel_db_sha = compute_file_sha256(sentinel_db)

    if csv_path.exists():
        csv_path.unlink()

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Refit must NOT be triggered by threshold or missing resource fields")

    with monkeypatch.context() as mp:
        for fn_name in (
            "run_lgbm_experiment",
            "run_xgboost_experiment",
            "run_optuna_lgbm_experiment",
            "run_catboost_experiment",
        ):
            mp.setattr(train_mod, fn_name, _forbid)

        # State 1 & 2: Cache hit + CSV recovery under 51200 -> 24576 threshold change
        cfg_local = copy.deepcopy(env["cfg"])
        cfg_local["satisficing_thresholds"]["max_ram_mb"] = 24576.0
        out_hit = run_stage4_suite(
            config=cfg_local,
            paths=paths,
            experiments=["E02", "E08", "E09"],
        )
        assert compute_file_sha256(study_json_p) == study_sha_before
        assert compute_file_sha256(sentinel_db) == sentinel_db_sha
        e02_hit = out_hit["experiments"]["E02"]
        assert e02_hit["min_pred"] >= 0.0
        assert e02_hit["satisficing"]["ram_ok"] is False
        assert e02_hit["satisficing"]["statuses"]["ram"] == CheckStatus.FAIL.value
        assert e02_hit["model_eligibility"] == "INELIGIBLE"
        assert e02_hit["train_time_sec"] == pytest.approx(45.0)
        assert e02_hit["peak_ram_mb"] == pytest.approx(30000.0)
        assert e02_hit["resource_metrics_origin"] == "preserved_from_original_fit"
        assert (
            e02_hit["runtime_breakdown"]["resource_metrics_origin"]
            == "preserved_from_original_fit"
        )

        assert csv_path.is_file()
        df_csv = pd.read_csv(csv_path)
        e08_row = df_csv.loc[df_csv["exp_id"] == "E08"].iloc[0]
        assert pd.isna(e08_row["train_time_sec"])
        assert pd.isna(e08_row["peak_ram_mb"])

        # State 3: Metrics-only rescore (stale scores in E02/E09 meta vs OOF on disk, plus E01
        # weight_window_days 5 -> 6) preserves original resources & zero refits
        for stale_mp in (e02_mp, e09_mp):
            stale_d = json.loads(stale_mp.read_text("utf-8"))
            n_f = len(stale_d["fold_wrmsse"])
            stale_d["fold_wrmsse"] = [0.1] * n_f
            stale_d["val_wrmsse_mean"] = 0.1
            stale_d["val_wrmsse_std"] = 0.0
            stale_mp.write_text(json.dumps(stale_d, indent=2), encoding="utf-8")

        out_rescore = run_stage4_suite(
            config=cfg_local,
            paths=paths,
            experiments=["E02", "E09"],
        )
        assert compute_file_sha256(study_json_p) == study_sha_before
        assert compute_file_sha256(sentinel_db) == sentinel_db_sha
        assert out_rescore["experiments"]["E02"]["val_wrmsse_mean"] > 0.2
        assert out_rescore["experiments"]["E02"]["train_time_sec"] == pytest.approx(45.0)
        assert out_rescore["experiments"]["E02"]["peak_ram_mb"] == pytest.approx(30000.0)
        assert (
            out_rescore["experiments"]["E02"]["resource_metrics_origin"]
            == "preserved_from_original_fit"
        )
        assert out_rescore["experiments"]["E09"]["val_wrmsse_mean"] > 0.2
        assert out_rescore["experiments"]["E09"]["train_time_sec"] == pytest.approx(300.0)
        assert out_rescore["experiments"]["E09"]["peak_ram_mb"] == pytest.approx(1200.0)

        # Also verify E01 metric-only rescore under weight_window_days 5 -> 6 without E01 refit
        e01_mp = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
        e01_d_before = json.loads(e01_mp.read_text("utf-8"))
        e01_d_before["train_time_sec"] = 22.0
        e01_d_before["peak_ram_mb"] = 512.0
        e01_mp.write_text(json.dumps(e01_d_before, indent=2), encoding="utf-8")
        e01_rescored = _resolve_baseline_e01_meta(
            e01_mp,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=6,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
            expected_save_models=True,
            require_artifact_contract=True,
            paths=paths,
            update_artifacts_on_rescore=True,
        )
        assert e01_rescored["train_time_sec"] == pytest.approx(22.0)
        assert e01_rescored["peak_ram_mb"] == pytest.approx(512.0)
        assert e01_rescored["resource_metrics_origin"] == "preserved_from_original_fit"


# ---------------------------------------------------------------------------
# Suite 3 (C08) — PeakRamTracker & Process-Tree RSS
# ---------------------------------------------------------------------------


def test_suite3_peak_ram_tracker_and_missing_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = get_process_rss_mb()
    assert baseline is not None and baseline > 0.0

    # 1. Transient 256 MiB allocation captured by 50 ms sampler
    with PeakRamTracker(include_os_peak=False, poll_interval_sec=0.05) as tracker:
        buf = bytearray(256 * 1024 * 1024)
        for off in range(0, len(buf), 4096):
            buf[off] = 1
        time.sleep(0.15)
        del buf
    assert tracker.ram_unit == "MiB"
    assert tracker.ram_status == "measured"
    assert tracker.peak_mb is not None
    assert (tracker.peak_mb - baseline) >= 150.0

    # 2. Child subprocess allocation captured by get_process_tree_rss_mb
    child_code = (
        "import sys, time\n"
        "b = bytearray(128 * 1024 * 1024)\n"
        "for i in range(0, len(b), 4096): b[i] = 1\n"
        "print('READY', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == "READY"
        parent_rss = get_process_rss_mb()
        tree_rss = get_process_tree_rss_mb()
        assert parent_rss is not None and tree_rss is not None
        assert (tree_rss - parent_rss) >= 80.0
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.write("EXIT\n")
                proc.stdin.flush()
            except OSError:
                pass
        proc.wait(timeout=10)

    # 3. Separate peaks are NOT summed across sequential steps
    with PeakRamTracker(include_os_peak=False, poll_interval_sec=0.05) as t1:
        b1 = bytearray(160 * 1024 * 1024)
        for off in range(0, len(b1), 4096):
            b1[off] = 1
        time.sleep(0.10)
        del b1
    with PeakRamTracker(include_os_peak=False, poll_interval_sec=0.05) as t2:
        b2 = bytearray(160 * 1024 * 1024)
        for off in range(0, len(b2), 4096):
            b2[off] = 1
        time.sleep(0.10)
        del b2
    assert t1.peak_mb is not None and t2.peak_mb is not None
    assert t2.peak_mb < baseline + 280.0

    # 4. include_os_peak=False prevents cross-step OS peak contamination
    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "get_process_peak_wset_mb", lambda: 99999.0)
        tr_no_os = PeakRamTracker(include_os_peak=False, poll_interval_sec=0.05)
        tr_no_os.stop()
        assert tr_no_os.peak_mb is not None and tr_no_os.peak_mb < 99999.0

    # 5. Missing psutil -> None + unavailable (never 0.0)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "psutil", None)
        assert get_process_tree_rss_mb() is None
        tr_missing = PeakRamTracker(include_os_peak=False, auto_start=False)
        assert tr_missing.peak_mb is None
        assert tr_missing.ram_status == "unavailable"


# ---------------------------------------------------------------------------
# Suite 4 (C09) — Dynamic Stage 3-4 Figures on 2 Distinct Synthetic Datasets
# ---------------------------------------------------------------------------


def _seed_synthetic_figure_workspace(
    root: Path,
    *,
    fold_ids: list[int],
    optuna_mode: str,
    e10_candidates: list[str],
    e10_reconciliation_applied: bool,
    cold_start_mode: str,
    null_resource_exp: str | None,
    e08_gpu: bool,
) -> M5Paths:
    paths = M5Paths.from_root(root)
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)

    # folds.csv
    fold_rows: list[dict[str, Any]] = []
    for pos, fid in enumerate(fold_ids):
        tr_end = 50 + pos * 10
        for d in range(1, tr_end + 1):
            fold_rows.append({"fold": fid, "split": "train", "d_num": d})
        for d in range(tr_end + 1, tr_end + 6):
            fold_rows.append({"fold": fid, "split": "val", "d_num": d})
    pd.DataFrame(fold_rows).to_csv(paths.processed_data_dir / "folds.csv", index=False)

    # stage3_sanity_checks.json
    (paths.reports_dir / "stage3_sanity_checks.json").write_text(
        json.dumps(
            {
                "checks": {
                    "check_1_initial_loss_and_metric": {
                        "train_mean_5fold": 1.5,
                        "fold0_init_pred_mean": 1.4,
                        "e01_oof_mean": 1.3,
                        "e00_oof_mean": 1.2,
                        "init_to_train_ratio": 0.93,
                    },
                    "check_2_zero_input_baseline": {
                        "e01_fold_wrmsse": [0.85] * len(fold_ids),
                        "zero_input_fold_wrmsse": [1.45] * len(fold_ids),
                        "wrmsse_improvement_pct": 41.4,
                    },
                    "check_3_single_subset_overfit": {
                        "initial_train_rmsse_mean": 1.2,
                        "final_train_rmsse_mean": 0.4,
                        "initial_train_rmse": 2.0,
                        "final_train_rmse": 0.5,
                        "rmsse_reduction_pct": 66.7,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # e09_optuna_study.json
    if optuna_mode == "fold_studies":
        study_payload = {
            "exp_id": "E09",
            "sampler": "TPESampler(seed=42+fold_id)",
            "fold_studies": [
                {
                    "fold": fid,
                    "best_trial_number": 1,
                    "best_inner_val_wrmsse": 0.72 - 0.01 * i,
                    "trials": [
                        {"trial": 0, "status": "complete", "wrmsse": 0.78 - 0.01 * i},
                        {"trial": 1, "status": "complete", "wrmsse": 0.72 - 0.01 * i},
                    ],
                }
                for i, fid in enumerate(fold_ids)
            ],
        }
    else:
        study_payload = {
            "exp_id": "E09",
            "sampler": "TPESampler(legacy)",
            "best_trial_number": 1,
            "best_search_wrmsse": 0.71,
            "trials": [
                {"trial": 0, "status": "complete", "wrmsse": 0.79},
                {"trial": 1, "status": "complete", "wrmsse": 0.71},
                {"trial": 2, "status": "pruned", "partial_wrmsse": 0.88},
            ],
        }
    (paths.models_dir / "e09_optuna_study.json").write_text(
        json.dumps(study_payload), encoding="utf-8"
    )

    # Model metas & experiments.csv
    exps_specs = [
        ("E00", "seasonal_naive_7", "baseline", 1.10, 5.0, 200.0),
        ("E01", "lightgbm_tweedie", "baseline", 0.90, 20.0, 400.0),
        ("E02", "lightgbm_tweedie", "keep", 0.86, 25.0, 450.0),
        ("E03", "lightgbm_tweedie", "keep", 0.82, 30.0, 500.0),
        ("E05", "lightgbm_tweedie", "keep", 0.79, 40.0, 550.0),
        ("E06a", "lightgbm_tweedie_12", "discard", 0.81, 35.0, 520.0),
        ("E07", "catboost", "keep", 0.80, 60.0, 700.0),
        ("E08", "xgboost", "keep", 0.75, 80.0, 800.0),
        ("E09", "lightgbm_tuned", "keep", 0.74, 150.0, 900.0),
        ("E10", "oof_ensemble", "keep", 0.73, 12.0, 350.0),
        ("E11", "xgboost_trend", "keep", 0.72, 85.0, 820.0),
        ("E12", "l9_lightgbm_reconciled", "keep", 0.71, 45.0, 600.0),
        ("E13", "mlp_l9_entity_embeddings", "keep", 0.70, 90.0, 950.0),
    ]
    csv_rows: list[dict[str, Any]] = []
    for eid, mname, dec, score, rt, rm in exps_specs:
        f_scores = [round(score + 0.01 * i, 4) for i in range(len(fold_ids))]
        f_levels = {
            str(fid): {str(lv): round(score + 0.002 * lv, 4) for lv in range(1, 13)}
            for fid in fold_ids
        }
        eff_rt = None if eid == null_resource_exp else rt
        eff_rm = None if eid == null_resource_exp else rm
        meta: dict[str, Any] = {
            "exp_id": eid,
            "model_name": mname,
            "val_wrmsse_mean": score,
            "val_wrmsse_std": 0.01,
            "fold_wrmsse": f_scores,
            "fold_level_wrmsse": f_levels,
            "decision": dec,
            "train_time_sec": eff_rt,
            "peak_ram_mb": eff_rm,
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        }
        if eid == "E00":
            meta["fallback_fold_wrmsse"] = [1.20] * len(fold_ids)
            meta["fallback_val_wrmsse_mean"] = 1.20
        if eid == "E08" and e08_gpu:
            meta["device"] = "cuda"
            meta["xgboost_params"] = {"device": "cuda"}
        if eid == "E10":
            n_c = len(e10_candidates)
            w_row = [1.0 / n_c] * n_c
            if cold_start_mode == "partial_none":
                cs_rec = {str(fid): (None if i == 1 else 1.05) for i, fid in enumerate(fold_ids)}
                cs_uns = {str(fid): (None if i == 1 else 1.10) for i, fid in enumerate(fold_ids)}
                cs_st = CheckStatus.PASS.value
                cs_ok = True
            else:
                cs_rec = {str(fid): None for fid in fold_ids}
                cs_uns = {str(fid): None for fid in fold_ids}
                cs_st = CheckStatus.NO_SAMPLES.value
                cs_ok = False
            meta.update(
                {
                    "candidate_names": e10_candidates,
                    "lofo_weights_per_fold": [w_row] * len(fold_ids),
                    "consensus_weights": {c: 1.0 / n_c for c in e10_candidates},
                    "reconciliation_applied": e10_reconciliation_applied,
                    "bottom_up_fold_wrmsse": [score + 0.015] * len(fold_ids),
                    "runtime_breakdown": {
                        "measured_step_wall_clock_sec": 12.0,
                        "cv_reproduction_runtime_sec": 123.0,
                        "runtime_status": "measured",
                    },
                    "cold_start_diagnostics": {
                        "cold_recent_ratio_per_fold": cs_rec,
                        "unseen_in_train_ratio_per_fold": cs_uns,
                        "max_allowed_ratio": 1.25,
                        "cold_start_status": cs_st,
                        "cold_start_ok": cs_ok,
                    },
                }
            )
        if eid == "E12":
            meta["l9_fold_wrmsse_e12_raw"] = [0.68] * len(fold_ids)
        if eid == "E13":
            meta["l9_fold_wrmsse_e13_raw"] = [0.66] * len(fold_ids)

        slug = train_mod._exp_id_slug(eid)
        (paths.models_dir / f"{slug}_{mname}_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        csv_rows.append(
            {
                "exp_id": eid,
                "hypothesis": f"hyp_{eid}",
                "model_name": mname,
                "val_wrmsse_mean": score,
                "val_wrmsse_std": 0.01,
                "train_time_sec": eff_rt,
                "peak_ram_mb": eff_rm,
                "decision": dec,
                "notes": "",
                "metric_version": WRMSSE_METRIC_VERSION,
                "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            }
        )
    pd.DataFrame(csv_rows).to_csv(paths.reports_dir / "experiments.csv", index=False)
    return paths


def test_suite4_dynamic_figures_two_synthetic_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_figs: list[tuple[str, list[str], list[str], list[str], list[float], list[str]]] = []
    orig_savefig = matplotlib.figure.Figure.savefig

    def _spy_savefig(self: matplotlib.figure.Figure, fname: Any, *args: Any, **kwargs: Any) -> Any:
        titles = [ax.get_title() for ax in self.axes]
        xlabels = [ax.get_xlabel() for ax in self.axes]
        texts = [txt.get_text() for ax in self.axes for txt in ax.texts]
        legends = [
            t.get_text()
            for ax in self.axes
            if ax.get_legend() is not None
            for t in ax.get_legend().get_texts()
        ]
        bar_heights = [float(p.get_height()) for ax in self.axes for p in ax.patches]
        captured_figs.append((Path(fname).name, titles, xlabels, texts, bar_heights, legends))
        return orig_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _spy_savefig)

    # Dataset A: 3-fold, fold_studies Optuna v4, non-E08/E09 ensemble, None cold-start fold,
    # missing runtime/RAM on E03, GPU on E08
    paths_a = _seed_synthetic_figure_workspace(
        tmp_path / "fig_ds_a",
        fold_ids=[0, 1, 2],
        optuna_mode="fold_studies",
        e10_candidates=["E05_lightgbm_tweedie", "E07_catboost"],
        e10_reconciliation_applied=False,
        cold_start_mode="partial_none",
        null_resource_exp="E03",
        e08_gpu=True,
    )
    out_a = generate_stage3_4_figures(paths=paths_a, dpi=100)
    assert len(out_a) == 9
    for png_p in out_a.values():
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    by_name_a = {
        name: (titles, xlabels, texts, heights, legends)
        for name, titles, xlabels, texts, heights, legends in captured_figs
    }
    assert any("3-Fold" in t for t in by_name_a["stage3_temporal_cv_splits.png"][0])
    assert any(
        "E10 CV-repro (derived sum)=2.0m | step=0.2m" in t
        for t in by_name_a["stage4_experiment_progression.png"][0]
    )
    assert any("GPU: E08" in xl for xl in by_name_a["stage4_experiment_progression.png"][1])
    assert any(
        "Runtime N/A: E03" in txt
        for txt in by_name_a["stage4_experiment_progression.png"][2]
    )
    assert "F0:T0" in str(by_name_a["stage4_optuna_tuning.png"]) or any(
        "Best F" in t for t in by_name_a["stage4_optuna_tuning.png"][0]
    )
    assert "E05_lightgbm_tweedie" in by_name_a["stage4_ensemble_and_reconciliation.png"][4]
    assert "E07_catboost" in by_name_a["stage4_ensemble_and_reconciliation.png"][4]
    assert "E10 (No Cat-Scale Rec)" in by_name_a["stage4_ensemble_and_reconciliation.png"][4]
    assert "N/A (0)" in by_name_a["stage4_ensemble_and_reconciliation.png"][2]
    assert all("active_dependency_runtime_sec" not in str(item) for item in by_name_a.values())

    # Dataset B: 4-fold, legacy trials, NO_SAMPLES, reconciliation_applied=True, CLI --mode figures
    captured_figs.clear()
    root_b = tmp_path / "fig_ds_b"
    paths_b = _seed_synthetic_figure_workspace(
        root_b,
        fold_ids=[0, 1, 2, 3],
        optuna_mode="legacy_trials",
        e10_candidates=["E05_lightgbm_tweedie", "E08_xgboost"],
        e10_reconciliation_applied=True,
        cold_start_mode="no_samples",
        null_resource_exp=None,
        e08_gpu=False,
    )
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", root_b / "configs")
    cfg_b_path = root_b / "fig_b_config.yaml"
    cfg_b_path.write_text(
        yaml.safe_dump(
            {
                "satisficing_thresholds": {
                    "max_train_time_sec": 1800.0,
                    "max_ram_mb": 24576.0,
                    "min_pred": 0.0,
                },
                "paths": {
                    "models_dir": "models",
                    "reports_dir": "reports",
                    "figures_dir": "reports/figures",
                },
            }
        ),
        encoding="utf-8",
    )
    orig_from_root = M5Paths.from_root
    with monkeypatch.context() as mp:
        mp.setattr(
            train_mod.M5Paths,
            "from_root",
            classmethod(lambda cls, root=None: orig_from_root(root_b)),
        )
        rc = train_main(["--mode", "figures", "--config", str(cfg_b_path)])
        assert rc == 0

    by_name_b = {
        name: (titles, xlabels, texts, heights, legends)
        for name, titles, xlabels, texts, heights, legends in captured_figs
    }
    for fname in out_a:
        png_p = paths_b.figures_dir / f"{fname}.png"
        assert png_p.is_file()
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert any("4-Fold" in t for t in by_name_b["stage3_temporal_cv_splits.png"][0])
    assert any("CPU-only" in xl for xl in by_name_b["stage4_experiment_progression.png"][1])
    assert "CV Budget 30 min" in by_name_b["stage4_experiment_progression.png"][4]
    assert "E10 + Cat-Scale Rec" in by_name_b["stage4_ensemble_and_reconciliation.png"][4]
    assert any("NO_SAMPLES" in t for t in by_name_b["stage4_ensemble_and_reconciliation.png"][0])
    assert all("active_dependency_runtime_sec" not in str(item) for item in by_name_b.values())


# ---------------------------------------------------------------------------
# Suite 5 (C10..C12) — Real E11-DIR Oracle, Zero-Denom, Notes & Fingerprint Invariance
# ---------------------------------------------------------------------------


def test_suite5_e11_dir_closed_form_oracle_and_invariance(tmp_path: Path) -> None:
    import xgboost as xgb

    env = _make_price_sensitive_xgb_env(tmp_path / "ws_dir", zero_sales=False)
    paths = env["paths"]
    store = env["store"]
    spec = E11_SPEC
    fnames = store.feature_names_for_spec(spec)

    # 1. Run E08 (unconstrained)
    e08_res = run_xgboost_experiment(
        exp_id="E08",
        hypothesis="unconstrained xgb",
        spec=spec,
        objective_name="reg:tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=paths,
        reference_wrmsse=2.0,
        model_name="xgboost",
        compute_dir_diagnostics=True,
        log_to_csv=True,
    )
    # 2. Run E11 (unconstrained)
    e11_res = run_xgboost_experiment(
        exp_id="E11",
        hypothesis="trend xgb",
        spec=spec,
        objective_name="reg:tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        paths=paths,
        reference_wrmsse=e08_res["val_wrmsse_mean"],
        model_name="xgboost_trend",
        compute_dir_diagnostics=True,
        log_to_csv=True,
    )
    # 3. Run E11-DIR (monotone=-1 on SELECTIVE_MONO_COLS)
    mono_vec = tuple(-1 if name in SELECTIVE_MONO_COLS else 0 for name in fnames)
    dir_cfg = copy.deepcopy(env["cfg"])
    dir_cfg["stage4"]["xgboost"]["monotone_constraints"] = mono_vec
    fps_dir = {
        "fit_context_sha256": "a" * 64,
        "selection_context_sha256": "b" * 64,
        "eval_context_sha256": "c" * 64,
    }
    e11_dir_res = run_xgboost_experiment(
        exp_id="E11-DIR",
        hypothesis="selective monotone",
        spec=spec,
        objective_name="reg:tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=dir_cfg,
        paths=paths,
        reference_wrmsse=e11_res["val_wrmsse_mean"],
        model_name="xgboost_mono",
        log_to_csv=True,
        context_fingerprints=fps_dir,
    )

    for res in (e08_res, e11_res, e11_dir_res):
        diag = res["dir_diagnostics"]
        assert diag["dir_diagnostics_version"] == DIR_DIAGNOSTICS_VERSION
        assert (
            diag["diagnostic_semantics"]
            == "feature_level_price_cut_input_reaction_fixed_denominators"
        )
        assert diag["row_filter"] == "on_sale_finite_sell_price_gt_0"
        assert diag["prediction_contract"]["oof_parity_max_abs_diff"] <= 1e-4
        assert diag["prediction_contract"]["oof_parity_passed"] is True
        json.dumps(diag, allow_nan=False)

    # Selective monotone constraints guarantee dir_sel3 pass_rate == 1.0
    assert e11_dir_res["dir_diagnostics"]["dir_sel3"]["pass_rate"] == 1.0
    assert "DIR_pass=" in e11_dir_res["notes"]
    assert "DIR_pass=" in _rebuild_rescored_notes("E11-DIR", e11_dir_res)

    # Closed-form price perturbation oracle vs compute_e11_dir_diagnostics on E11-DIR
    oof_dir = np.load(e11_dir_res["oof_path"], allow_pickle=False)
    col_idx = {n: i for i, n in enumerate(fnames)}
    sel_cols = tuple(SELECTIVE_MONO_COLS)
    oracle_orig_list: list[np.ndarray] = []
    oracle_pert_list: list[np.ndarray] = []
    n_series = store.n_series
    for f_pos, sp in enumerate(env["fold_splits"]):
        mats = store.build_fold_matrices(sp["train_idx"], sp["val_idx"], spec)
        X_va = mats["X_va"]
        sell_flat = X_va[:, col_idx["sell_price"]].astype(np.float64)
        on_sale = np.isfinite(sell_flat) & (sell_flat > 0.0)
        bst = xgb.Booster()
        bst.load_model(str(e11_dir_res["model_files"][f_pos]))
        bst.set_param({"device": "cpu"})
        iter_lim = int(e11_dir_res["fold_best_iterations"][f_pos])
        orig_flat = oof_dir[f_pos].T.reshape(-1)[on_sale].astype(np.float64)
        X_pert = X_va[on_sale].copy()
        for cname in sel_cols:
            ci = col_idx[cname]
            X_pert[:, ci] = (0.8 * (1.0 + X_pert[:, ci].astype(np.float64)) - 1.0).astype(
                np.float32
            )
        pert_raw = bst.predict(xgb.DMatrix(X_pert), iteration_range=(0, iter_lim))
        pert_sub = np.clip(pert_raw.astype(np.float64), 0.0, None).astype(np.float32).astype(
            np.float64
        )
        oracle_orig_list.append(orig_flat)
        oracle_pert_list.append(pert_sub)

    oracle_orig = np.concatenate(oracle_orig_list)
    oracle_pert = np.concatenate(oracle_pert_list)
    # Check unreleased rows (series 0 has NaN sell_price on days 0..20, though val is days 70..79;
    # also test explicit NaN sell_price exclusion in fold val directly)
    assert oracle_orig.shape[0] == n_series * len(env["fold_splits"][0]["val_idx"]) * len(
        env["fold_splits"]
    )
    diag_sel3 = e11_dir_res["dir_diagnostics"]["dir_sel3"]
    assert diag_sel3["pass_rate"] == pytest.approx(
        float(np.mean(oracle_pert >= oracle_orig)), abs=1e-7
    )
    assert diag_sel3["total_ratio"] == pytest.approx(
        float(np.sum(oracle_pert) / np.sum(oracle_orig)), abs=1e-6
    )

    # Verify fingerprint invariance: fit/selection/eval/oof hashes unchanged with/without DIR
    e11_dir_without_diag = run_xgboost_experiment(
        exp_id="E11-DIR",
        hypothesis="selective monotone",
        spec=spec,
        objective_name="reg:tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=dir_cfg,
        paths=M5Paths.from_root(tmp_path / "ws_dir_nodiag"),
        reference_wrmsse=e11_res["val_wrmsse_mean"],
        model_name="xgboost_mono",
        compute_dir_diagnostics=False,
        log_to_csv=False,
        context_fingerprints=fps_dir,
    )
    assert "dir_diagnostics" not in e11_dir_without_diag
    for fp_key in (
        "fit_context_sha256",
        "selection_context_sha256",
        "eval_context_sha256",
        "oof_sha256",
    ):
        assert e11_dir_res[fp_key] == e11_dir_without_diag[fp_key]

    # Zero-denominator oracle: sum(pred_orig)==0 -> total_ratio=None, median_ratio=None, strict JSON
    env_zero = _make_price_sensitive_xgb_env(tmp_path / "ws_dir_zero", zero_sales=True)
    pm_z = env_zero["price_mat"].copy()
    pm_z[0, env_zero["fold_splits"][0]["val_idx"][0]] = np.nan
    store_z = Stage4FeatureStore(
        env_zero["sales_df"],
        env_zero["cal_df"],
        env_zero["sales_mat"],
        pm_z,
        env_zero["day_cols"],
        lags=(28, 35),
    )
    res_zero = run_xgboost_experiment(
        exp_id="E11-DIR",
        hypothesis="zero denom test",
        spec=spec,
        objective_name="reg:squarederror",
        tweedie_power=None,
        store=store_z,
        evaluator=env_zero["ev"],
        fold_splits=env_zero["fold_splits"],
        cfg=env_zero["cfg"],
        paths=env_zero["paths"],
        reference_wrmsse=1.0,
        model_name="xgboost_mono",
        compute_dir_diagnostics=False,
        log_to_csv=False,
    )
    zero_oof = np.zeros_like(np.load(res_zero["oof_path"], allow_pickle=False))
    with pytest.MonkeyPatch.context() as mp_z:
        mp_z.setattr(
            xgb.Booster,
            "predict",
            lambda _self, dm, **_kw: np.zeros(dm.num_row(), dtype=np.float32),
        )
        z_diag = compute_e11_dir_diagnostics(
            exp_id="E11-DIR",
            meta=res_zero,
            store=store_z,
            spec=spec,
            fold_splits=env_zero["fold_splits"],
            oof_arr=zero_oof,
            price_mat=pm_z,
            folds=[0, 1],
            models_dir=env_zero["paths"].models_dir,
        )
    assert z_diag["dir_all5"]["n_eligible_rows"] == 2 * 6 * 5 - 1
    assert z_diag["dir_all5"]["status"] == "zero_denominator"
    assert z_diag["dir_all5"]["total_ratio"] is None
    assert z_diag["dir_all5"]["median_ratio"] is None
    json.dumps(z_diag, allow_nan=False)


# ---------------------------------------------------------------------------
# Suite 6 (C16, C14, C15) — PT04-L2-01 Narrow Binding & E13 Raw-L9 Parity
# ---------------------------------------------------------------------------


def test_suite6_pt04_l2_01_model_files_binding_and_e10_e12_preserved(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    f0 = models_dir / "e02_lgbm_fold_0.txt"
    f1 = models_dir / "e02_lgbm_fold_1.txt"
    f10 = models_dir / "e02_lgbm_fold_10.txt"
    f_wrong_exp = models_dir / "e05_lgbm_fold_0.txt"
    for p in (f0, f1, f10, f_wrong_exp):
        p.write_text("model_bytes", encoding="utf-8")

    splits_01 = [{"fold": 0}, {"fold": 1}]
    splits_10 = [{"fold": 1}, {"fold": 0}]

    # Reject duplicate [f0, f0]
    ok_dup, _ = _validate_model_files_binding(
        [str(f0), str(f0)], [f0, f0], exp_id="E02", fold_splits=splits_01
    )
    assert ok_dup is False

    # Reject swapped [f1, f0] on [0, 1]
    ok_swap, _ = _validate_model_files_binding(
        [str(f1), str(f0)], [f1, f0], exp_id="E02", fold_splits=splits_01
    )
    assert ok_swap is False

    # Reject fold_10 when expecting fold_1 (token-bounded)
    ok_f10, _ = _validate_model_files_binding(
        [str(f0), str(f10)], [f0, f10], exp_id="E02", fold_splits=splits_01
    )
    assert ok_f10 is False

    # Reject wrong exp_id prefix
    ok_exp, _ = _validate_model_files_binding(
        [str(f_wrong_exp), str(f1)], [f_wrong_exp, f1], exp_id="E02", fold_splits=splits_01
    )
    assert ok_exp is False

    # ACCEPT out-of-order fold_splits=[fold 1, fold 0] with [f1, f0]
    ok_ooo, _ = _validate_model_files_binding(
        [str(f1), str(f0)], [f1, f0], exp_id="E02", fold_splits=splits_10
    )
    assert ok_ooo is True

    # Preserve E10 (no model files) and E12 (save_models=False, model_files=[])
    env = _build_full_valid_stage4_cache(tmp_path / "ws_bind")
    with pytest.MonkeyPatch.context() as mp:
        for fn in (
            "run_e10_oof_blend_and_reconciliation",
            "run_e12_l9_reconciliation",
            "run_lgbm_experiment",
            "run_xgboost_experiment",
        ):
            mp.setattr(
                train_mod,
                fn,
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must hit cache")),
            )
        out_bind = run_stage4_suite(
            config=env["cfg"],
            paths=env["paths"],
            experiments=["E10", "E12"],
        )
    e10_meta = out_bind["experiments"]["E10"]
    assert e10_meta.get("model_files") in (None, [])
    e12_meta = out_bind["experiments"]["E12"]
    assert e12_meta["save_models"] is False
    assert e12_meta["model_files"] == []

    # _load_fold_checkpoint rejects wrong exp_id prefix in model_file
    ckpt_dir = env["paths"].models_dir / ".checkpoints" / "e02_bind"
    pred_arr = np.zeros(
        (env["sales_mat"].shape[0], len(env["fold_splits"][0]["val_idx"])),
        dtype=np.float32,
    )
    _save_fold_checkpoint(
        ckpt_dir,
        0,
        {"wrmsse": 0.5, "fold_dt": 0.1, "model_file": str(f_wrong_exp)},
        pred_arr,
        exp_id="E02",
    )
    assert (
        _load_fold_checkpoint(
            ckpt_dir, 0, pred_arr.shape, require_model_file=True, expected_exp_id="E02"
        )
        is None
    )

    # _resolve_baseline_e01_meta rejects swapped E01 model_files
    e01_mp = env["paths"].models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_d = json.loads(e01_mp.read_text("utf-8"))
    e01_d["model_files"] = list(reversed(e01_d["model_files"]))
    e01_d["model_files_sha256"] = list(reversed(e01_d["model_files_sha256"]))
    e01_mp.write_text(json.dumps(e01_d), encoding="utf-8")
    with pytest.raises(ValueError, match="binding check failed"):
        _resolve_baseline_e01_meta(
            e01_mp,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            expected_save_models=True,
        )


def test_suite6_e13_raw_l9_checkpoint_reload_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    env = _build_two_fold_lgbm_env(tmp_path / "ws_e13")
    paths = env["paths"]
    n_f = len(env["fold_splits"])
    n_s = env["sales_mat"].shape[0]
    horizon = len(env["fold_splits"][0]["val_idx"])
    base_oof = np.ones((n_f, n_s, horizon), dtype=np.float32)

    cfg_e13 = copy.deepcopy(env["cfg"])
    cfg_e13["stage4"]["e11_e13"] = {
        "l9_dataset": {"stride": 2, "min_origin": 20, "clip_bounds": [0.75, 1.25]},
        "e13_mlp": {
            "hidden_dim": 16,
            "dropout": 0.0,
            "max_epochs": 2,
            "batch_size": 32,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "patience": 2,
            "prefer_gpu": False,
        },
    }
    res = run_e13_mlp_l9_reconciliation(
        base_oof=base_oof,
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg_e13,
        paths=paths,
        reference_wrmsse=1.0,
        save_models=True,
        log_to_csv=False,
    )
    saved_raw_l9 = np.load(res["raw_oof_path"], allow_pickle=False)

    # Reconstruct inputs independently from checkpoint + dataset (decoupled from L12)
    ds = build_l9_origin_dataset(
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
        fold_splits=env["fold_splits"],
        stride=2,
        min_origin=20,
        weight_window_days=int(cfg_e13["cv"]["weight_window_days"]),
    )
    reloaded_folds = []
    for f_pos, fd in enumerate(ds["folds"]):
        ckpt_p = Path(res["model_files"][f_pos])
        loaded = load_e13_raw_l9_checkpoint(ckpt_p, map_location="cpu")
        assert loaded["l9_meta_records"] is not None
        assert loaded["ev1_map"] is not None
        va_cat, va_num, _, _ = fd["val"]
        pred_f = predict_e13_raw_l9_from_checkpoint(ckpt_p, va_cat, va_num, map_location="cpu")
        reloaded_folds.append(pred_f)

    reloaded_raw_l9 = np.stack(reloaded_folds, axis=0)
    assert float(np.max(np.abs(reloaded_raw_l9 - saved_raw_l9))) == 0.0

    # Legacy checkpoint inference (omitted emb_specs, hidden_dim, n_num_features)
    legacy_p = tmp_path / "legacy_e13.pt"
    orig_ckpt = torch.load(res["model_files"][0], map_location="cpu", weights_only=False)
    for k in ("emb_specs", "hidden_dim", "n_num_features"):
        orig_ckpt.pop(k, None)
    torch.save(orig_ckpt, legacy_p)
    va_cat0, va_num0, _, _ = ds["folds"][0]["val"]
    pred_leg = predict_e13_raw_l9_from_checkpoint(legacy_p, va_cat0, va_num0, map_location="cpu")
    assert float(np.max(np.abs(pred_leg - saved_raw_l9[0]))) == 0.0

    # Negative controls
    with pytest.raises(FileNotFoundError):
        load_e13_raw_l9_checkpoint(tmp_path / "nonexistent.pt")
    no_scaler_p = tmp_path / "no_scaler.pt"
    bad_ckpt = dict(orig_ckpt)
    bad_ckpt.pop("scaler", None)
    bad_ckpt.pop("scaler_medians", None)
    torch.save(bad_ckpt, no_scaler_p)
    with pytest.raises(ValueError, match="missing scaler"):
        load_e13_raw_l9_checkpoint(no_scaler_p)
    with pytest.raises(ValueError, match="column count"):
        predict_e13_raw_l9_from_checkpoint(res["model_files"][0], va_cat0[:, :-1], va_num0)
