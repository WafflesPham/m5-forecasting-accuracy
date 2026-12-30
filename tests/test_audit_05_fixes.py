"""Portable synthetic & oracle black-box tests for M5 TV2 Part 05 (C01..C16, PT04-L2-01)."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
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
    STAGE3_4_FIGURE_NAMES,
    TEMPORAL_CV_PROTOCOL_VERSION,
    WRMSSE_METRIC_VERSION,
    E01FeatureBuilder,
    M5HierarchyMatrixEvaluator,
    PeakRamTracker,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _assess_experiment_eligibility,
    _build_lgb_train_params,
    _compute_cold_start_diagnostics_sha256,
    _compute_model_eligibility,
    _load_fold_checkpoint,
    _rebuild_rescored_notes,
    _resolve_baseline_e01_meta,
    _resolve_verified_e00_reference,
    _save_fold_checkpoint,
    _validate_model_files_binding,
    build_l9_origin_dataset,
    build_price_matrix,
    compute_e11_dir_diagnostics,
    compute_experiment_ram_breakdown,
    compute_experiment_runtime_breakdown,
    compute_file_sha256,
    evaluate_cold_start_bound,
    fit_l9_fold_scaler,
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
    run_training,
    run_xgboost_experiment,
)
from m5_forecasting.train import (
    main as train_main,
)
from tests.test_audit_02_fixes import (
    _make_expanding_splits,
    _stamp_v4_mock_context_fingerprints,
)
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
        "runtime_breakdown": {
            "measured_step_wall_clock_sec": 120.0,
            "shared_prep_time_sec": 15.0,
            "cv_reproduction_runtime_sec": 135.0,
            "observed_cv_runtime_sec": 135.0,
            "runtime_status": "measured",
            "participating_cv_ancestors": [],
        },
        "ram_breakdown": {
            "step_peak_ram_mb": 1000.0,
            "shared_prep_peak_ram_mb": 300.0,
            "cv_reproduction_peak_ram_mb": 1000.0,
            "observed_cv_peak_ram_mb": 1000.0,
            "ram_status": "measured",
            "participating_cv_ancestors": [],
        },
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

    # Negative controls: omitting runtime_breakdown, ram_breakdown, shared_prep, or ancestor
    no_rt_rb = {k: v for k, v in base_meta.items() if k != "runtime_breakdown"}
    elig_no_rt_rb = _compute_model_eligibility(
        "E08", no_rt_rb, thresholds, cold_start_eval=cs_pass
    )
    assert elig_no_rt_rb["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_rt_rb["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    no_ram_rb = {k: v for k, v in base_meta.items() if k != "ram_breakdown"}
    elig_no_ram_rb = _compute_model_eligibility(
        "E08", no_ram_rb, thresholds, cold_start_eval=cs_pass
    )
    assert elig_no_ram_rb["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_ram_rb["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    elig_no_prep = _compute_model_eligibility(
        "E08",
        base_meta,
        thresholds,
        cold_start_eval=cs_pass,
        ancestor_metas={"E08": base_meta},
        shared_prep_time_sec=None,
        shared_prep_peak_ram_mb=None,
        shared_prep_ram_status="unavailable",
    )
    assert elig_no_prep["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_prep["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_prep["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    e12_meta = {
        **base_meta,
        "exp_id": "E12",
        "model_name": "l9_reconciled",
        "save_models": False,
        "model_files": [],
        "required_oof_io_runtime_sec": 0.0,
        "required_oof_io_peak_ram_mb": 128.0,
        "required_oof_io_ram_status": "measured",
    }
    elig_no_anc = _compute_model_eligibility(
        "E12",
        e12_meta,
        thresholds,
        cold_start_eval=cs_pass,
        ancestor_metas={},
        shared_prep_time_sec=15.0,
        shared_prep_peak_ram_mb=300.0,
        shared_prep_ram_status="measured",
    )
    assert elig_no_anc["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_anc["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert elig_no_anc["model_eligibility"] == "PROVISIONAL_UNMEASURED"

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
        "required_oof_io_runtime_sec": 0.0,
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

    # _compute_model_eligibility scope (R01/A1/A4): all selectable candidates (E01..E13)
    # enforce cv_reproduction_runtime_sec <= 2700 and cv_reproduction_peak_ram_mb <= max_ram_mb.
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    cs_pass = {"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True}
    e10_ram_rb = {
        "step_peak_ram_mb": 500.0,
        "shared_prep_peak_ram_mb": 300.0,
        "required_oof_io_peak_ram_mb": 128.0,
        "required_oof_io_ram_status": "measured",
        "cv_reproduction_peak_ram_mb": 500.0,
        "observed_cv_peak_ram_mb": 500.0,
        "ram_status": "measured",
        "participating_cv_ancestors": ["E05", "E08", "E09"],
    }
    e10_elig_meta = {
        "exp_id": "E10",
        "model_name": "oof_ensemble",
        "train_time_sec": 100.0,
        "peak_ram_mb": 500.0,
        "min_pred": 0.0,
        "all_preds_finite": True,
        "runtime_status": "measured",
        "ram_status": "measured",
        "required_oof_io_runtime_sec": 0.0,
        "required_oof_io_peak_ram_mb": 128.0,
        "required_oof_io_ram_status": "measured",
        "oof_release_zero_audit": {"compliant": True},
        "consensus_weights": {"E08_xgboost": 0.5, "E09_lightgbm_tuned": 0.5},
        "oof_path": "oof_e10.npy",
        "runtime_breakdown": rb,
        "ram_breakdown": e10_ram_rb,
    }
    e10_fail = _compute_model_eligibility("E10", e10_elig_meta, thresholds, cold_start_eval=cs_pass)
    assert e10_fail["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert e10_fail["model_eligibility"] == "INELIGIBLE"

    # Negative test: contradictory cv_reproduction_runtime_sec=2700.0 MUST NOT mask
    # observed_cv_runtime_sec=2965.0 > 2700.0 excess.
    e10_contradict = _compute_model_eligibility(
        "E10",
        {**e10_elig_meta, "runtime_breakdown": {**rb, "cv_reproduction_runtime_sec": 2700.0}},
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert e10_contradict["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert e10_contradict["model_eligibility"] == "INELIGIBLE"

    # Consistent 2700.0s boundary fixture (100 + 15 + 85 + 1500 + 1000 = 2700.0) -> PASS / ELIGIBLE
    ancestors_2700 = {
        "E05": {"train_time_sec": 85.0, "runtime_status": "measured"},
        "E07": {"train_time_sec": 400.0, "runtime_status": "measured"},
        "E08": {"train_time_sec": 1500.0, "runtime_status": "measured"},
        "E09": {"train_time_sec": 1000.0, "runtime_status": "measured"},
    }
    rb_2700 = compute_experiment_runtime_breakdown(
        "E10",
        e10_meta,
        ancestors_2700,
        shared_prep_time_sec=15.0,
        shared_prep_warm=True,
    )
    assert rb_2700["cv_reproduction_runtime_sec"] == pytest.approx(2700.0, abs=1e-9)
    assert rb_2700["observed_cv_runtime_sec"] == pytest.approx(2700.0, abs=1e-9)
    e10_pass = _compute_model_eligibility(
        "E10",
        {**e10_elig_meta, "runtime_breakdown": rb_2700},
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert e10_pass["statuses"]["runtime"] == CheckStatus.PASS.value
    assert e10_pass["model_eligibility"] == "ELIGIBLE"

    e08_pass = _compute_model_eligibility(
        "E08",
        {
            **e10_elig_meta,
            "exp_id": "E08",
            "train_time_sec": 2600.0,
            "save_models": True,
            "model_files": ["f0.ubj"],
            "runtime_breakdown": {
                "measured_step_wall_clock_sec": 2600.0,
                "shared_prep_time_sec": 15.0,
                "cv_reproduction_runtime_sec": 2615.0,
                "observed_cv_runtime_sec": 2615.0,
                "runtime_status": "measured",
                "participating_cv_ancestors": [],
            },
            "ram_breakdown": {
                "step_peak_ram_mb": 500.0,
                "shared_prep_peak_ram_mb": 300.0,
                "cv_reproduction_peak_ram_mb": 500.0,
                "observed_cv_peak_ram_mb": 500.0,
                "ram_status": "measured",
                "participating_cv_ancestors": [],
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


# ---------------------------------------------------------------------------
# Part 05 Post-Audit Remediation Round 1 Regressions (A1-A4, PT05-L1-01..06, 14)
# ---------------------------------------------------------------------------

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _pt05_valid_rt_rb(
    step_rt: float = 10.0,
    prep_rt: float = 5.0,
    anc: list[str] | None = None,
    anc_sum: float = 0.0,
    *,
    exp_id: str | None = None,
    required_oof_io_sec: float | None = None,
    origin: str = "measured_in_run",
) -> dict[str, Any]:
    anc_list = list(anc or [])
    needs_io = exp_id in {"E10", "E12", "E13"}
    io_sec = 0.0 if (needs_io and required_oof_io_sec is None) else required_oof_io_sec
    cv = float(step_rt) + float(prep_rt) + float(anc_sum) + float(io_sec or 0.0)
    out: dict[str, Any] = {
        "measured_step_wall_clock_sec": float(step_rt),
        "cv_reproduction_runtime_sec": cv,
        "observed_cv_runtime_sec": cv,
        "serving_consensus_runtime_sec": cv,
        "full_suite_candidates_runtime_sec": cv,
        "shared_prep_warm": True,
        "shared_prep_time_sec": float(prep_rt),
        "runtime_status": "measured",
        "participating_cv_ancestors": anc_list,
        "serving_consensus_ancestors": anc_list,
        "resource_metrics_origin": origin,
    }
    if needs_io or io_sec is not None:
        out["required_oof_io_runtime_sec"] = float(io_sec) if io_sec is not None else None
        out["required_oof_io_runtime_status"] = "measured" if io_sec is not None else "unavailable"
    return out


def _pt05_valid_ram_rb(
    step_ram: float | None = 500.0,
    prep_ram: float | None = 300.0,
    anc: list[str] | None = None,
    *,
    exp_id: str | None = None,
    required_oof_io_mb: float | None = None,
    required_oof_io_st: str | None = None,
    origin: str = "measured_in_run",
) -> dict[str, Any]:
    anc_list = list(anc or [])
    needs_io = exp_id in {"E10", "E12", "E13"}
    if needs_io and required_oof_io_mb is None and required_oof_io_st is None:
        io_mb: float | None = 128.0
    else:
        io_mb = required_oof_io_mb
    if needs_io and io_mb is not None and required_oof_io_st is None:
        io_st: str | None = "measured"
    else:
        io_st = required_oof_io_st
    nums = [float(x) for x in (step_ram, prep_ram, io_mb) if x is not None]
    obs = max(nums) if nums else None
    io_ok = not needs_io or (io_mb is not None and io_st == "measured")
    all_ok = step_ram is not None and prep_ram is not None and io_ok
    cv = obs if all_ok else None
    out: dict[str, Any] = {
        "step_peak_ram_mb": float(step_ram) if step_ram is not None else None,
        "shared_prep_peak_ram_mb": float(prep_ram) if prep_ram is not None else None,
        "cv_reproduction_peak_ram_mb": cv,
        "observed_cv_peak_ram_mb": obs,
        "serving_consensus_peak_ram_mb": cv,
        "full_suite_candidates_peak_ram_mb": cv,
        "shared_prep_ram_status": "measured" if prep_ram is not None else "unavailable",
        "ram_status": "measured" if all_ok else "NOT_MEASURED",
        "participating_cv_ancestors": anc_list,
        "ram_unit": "MiB",
        "ram_measurement_scope": "shared_process_tree_rss",
        "resource_metrics_origin": origin,
    }
    if needs_io or io_mb is not None or io_st is not None:
        out["required_oof_io_peak_ram_mb"] = float(io_mb) if io_mb is not None else None
        out["required_oof_io_ram_status"] = io_st or (
            "measured" if io_mb is not None else "unavailable"
        )
    return out


def _pt05_enable_cold_start_series0(env: dict[str, Any]) -> None:
    """Make series 0 a genuine cold-start series and keep cached OOFs & hashes consistent."""
    paths = env["paths"]
    fold_splits = env["fold_splits"]
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(env["sales_mat"].shape[1])]
    rel_idx = int(fold_splits[0]["val_idx"][0])
    rel_wk = int(cal_df.set_index("d").loc[day_cols[rel_idx], "wm_yr_wk"])
    s0_item = str(sales_df.iloc[0]["item_id"])
    s0_store = str(sales_df.iloc[0]["store_id"])
    drop_mask = (
        (prices_df["item_id"] == s0_item)
        & (prices_df["store_id"] == s0_store)
        & (prices_df["wm_yr_wk"] < rel_wk)
    )
    prices_df = prices_df.loc[~drop_mask].reset_index(drop=True)
    prices_df.to_csv(paths.raw_data_dir / "sell_prices.csv", index=False)
    sales_df.loc[sales_df.index[0], day_cols[:rel_idx]] = 0
    sales_df.to_csv(paths.raw_data_dir / "sales_train_validation.csv", index=False)
    sales_mat = sales_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    env["sales_mat"] = sales_mat
    env["price_mat"] = price_mat
    env["e00_res"] = run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=env["evaluator"],
        fold_splits=fold_splits,
        cfg=env["cfg"],
        paths=paths,
        log_to_csv=True,
    )
    e00_oof = np.load(env["e00_res"]["oof_path"], allow_pickle=False)
    shas_by_exp: dict[str, str] = {}
    for mp in sorted(paths.models_dir.glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        eid = str(d.get("exp_id", ""))
        if not eid or eid == "E00" or not d.get("oof_path"):
            continue
        oof_p = paths.models_dir / str(d["oof_path"])
        arr = np.load(oof_p, allow_pickle=False)
        arr[:, 0, :] = e00_oof[:, 0, :]
        np.save(oof_p, arr)
        sha = compute_file_sha256(oof_p)
        d["oof_sha256"] = sha
        shas_by_exp[eid] = sha
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    for mp in sorted(paths.models_dir.glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        eid = str(d.get("exp_id", ""))
        if eid == "E10":
            d["input_oof_fingerprints"] = {
                "E05_lightgbm_tweedie": shas_by_exp["E05"],
                "E08_xgboost": shas_by_exp["E08"],
            }
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        elif eid in {"E12", "E13"}:
            d["input_oof_fingerprints"] = {"base_e08": shas_by_exp["E08"]}
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    _stamp_v4_mock_context_fingerprints(paths, env["cfg"], sync_e01_scores=True)


def _pt05_base_meta(eid: str, rt: float | None = 10.0, ram: float | None = 500.0) -> dict[str, Any]:
    anc = ["E08"] if eid in {"E10", "E12", "E13"} else []
    m: dict[str, Any] = {
        "exp_id": eid,
        "model_name": f"m_{eid.lower()}",
        "train_time_sec": rt,
        "runtime_status": "measured" if rt is not None else "unavailable",
        "peak_ram_mb": ram,
        "ram_status": "measured" if ram is not None else "unavailable",
        "min_pred": 0.1,
        "all_preds_finite": True,
        "oof_path": f"oof_{eid.lower()}.npy",
        "oof_release_zero_audit": {"compliant": True, "n_unreleased_nonzero": 0},
        "cold_start_diagnostics": {
            "cold_start_status": "PASS",
            "cold_start_ok": True,
            "max_cold_recent_ratio": 1.0,
            "max_unseen_in_train_ratio": 1.0,
        },
        "ram_breakdown": _pt05_valid_ram_rb(ram, 300.0, anc, exp_id=eid),
    }
    if eid in {"E10", "E12", "E13"}:
        m["required_oof_io_runtime_sec"] = 0.0
        m["required_oof_io_runtime_status"] = "measured"
        m["required_oof_io_peak_ram_mb"] = 128.0
        m["required_oof_io_ram_status"] = "measured"
    if eid == "E10":
        m["model_files"] = []
        m["consensus_weights"] = {"E08_xgboost": 1.0}
        m["candidate_names"] = ["E08_xgboost"]
        m["lofo_weights_per_fold"] = [[1.0], [1.0]]
    elif eid == "E12":
        m["model_files"] = []
        m["save_models"] = False
    else:
        m["model_files"] = [f"{eid.lower()}_f0.txt", f"{eid.lower()}_f1.txt"]
    return m


def _pt05_sync_cached_resources(
    env: dict[str, Any],
    *,
    prep_rt: float = 10.0,
    prep_ram: float = 300.0,
    step_rt_by_exp: dict[str, float | None] | None = None,
    step_ram_by_exp: dict[str, float | None] | None = None,
    e10_cands: list[str] | None = None,
) -> dict[str, str]:
    """Stamp valid original-fit runtime/ram breakdowns on cached metas; return fit hashes."""
    paths = env["paths"]
    rt_map = step_rt_by_exp or {}
    ram_map = step_ram_by_exp or {}
    fit_hashes: dict[str, str] = {}
    cand_list = list(e10_cands or ["E05", "E08"])
    for mp in sorted(paths.models_dir.glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        eid = str(d.get("exp_id", ""))
        if not eid or eid == "E00":
            continue
        if "fit_context_sha256" in d:
            fit_hashes[eid] = str(d["fit_context_sha256"])
        rt_v = rt_map.get(eid, 10.0)
        ram_v = ram_map.get(eid, 500.0)
        d["train_time_sec"] = rt_v
        d["runtime_status"] = "measured" if rt_v is not None else "unavailable"
        d["peak_ram_mb"] = ram_v
        d["ram_status"] = "measured" if ram_v is not None else "unavailable"
        d["resource_metrics_origin"] = "preserved_from_original_fit"
        anc = cand_list if eid == "E10" else (["E08"] if eid in {"E12", "E13"} else [])
        anc_rt_sum = sum(float(rt_map.get(a, 10.0) or 0.0) for a in anc)
        if eid == "E10" and e10_cands is not None:
            d["candidate_names"] = [
                f"{a}_lightgbm_tweedie" if a == "E05" else f"{a}_cand"
                for a in cand_list
            ]
            w = [1.0 / len(cand_list)] * len(cand_list)
            d["lofo_weights_per_fold"] = [w] * len(env["fold_splits"])
            d["consensus_weights"] = {
                cn: 1.0 / len(cand_list) for cn in d["candidate_names"]
            }
        if rt_v is not None:
            d["runtime_breakdown"] = _pt05_valid_rt_rb(
                rt_v, prep_rt, anc, anc_rt_sum, exp_id=eid, origin="preserved_from_original_fit"
            )
        else:
            d.pop("runtime_breakdown", None)
        if eid in {"E10", "E12", "E13"}:
            d["required_oof_io_runtime_sec"] = 0.0
            d["required_oof_io_runtime_status"] = "measured"
            d["required_oof_io_peak_ram_mb"] = 128.0
            d["required_oof_io_ram_status"] = "measured"
        d["ram_breakdown"] = _pt05_valid_ram_rb(
            ram_v, prep_ram, anc, exp_id=eid, origin="preserved_from_original_fit"
        )
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return fit_hashes


def _pt05_make_e08_better_than_e05(env: dict[str, Any]) -> tuple[float, float]:
    """Constructed eligibility fixture (A5.3): WRMSSE(E08) < WRMSSE(E05), cold-start PASS."""
    paths = env["paths"]
    sales_mat = env["sales_mat"]
    fold_splits = env["fold_splits"]
    e00_oof = np.load(paths.models_dir / "oof_e00_seasonal_naive_7.npy", allow_pickle=False)
    for eid, alpha in (("E05", 0.85), ("E08", 0.96)):
        slug = train_mod._exp_id_slug(eid)
        mp = next(paths.models_dir.glob(f"{slug}_*_meta.json"))
        d = json.loads(mp.read_text(encoding="utf-8"))
        oof_p = paths.models_dir / str(d["oof_path"])
        arr = np.load(oof_p, allow_pickle=False)
        for fi, sp in enumerate(fold_splits):
            va = sp["val_idx"]
            arr[fi] = np.clip(alpha * sales_mat[:, va] + (1.0 - alpha) * e00_oof[fi], 0.0, None)
        np.save(oof_p, arr)
        d["oof_sha256"] = compute_file_sha256(oof_p)
        d["eval_context_sha256"] = f"constructed_comp_{eid}"
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    out = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E05", "E08"])
    w05 = float(out["experiments"]["E05"]["val_wrmsse_mean"])
    w08 = float(out["experiments"]["E08"]["val_wrmsse_mean"])
    assert w08 < w05
    return w05, w08


def test_pt05_l1_01_all_15_models_cv_repro_runtime_and_boundaries() -> None:
    """All 15 models enforce CV-repro <= 2700s; boundaries, 0.0 explicit, partial+excess."""
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    all_15 = (
        "E01", "E02", "E03", "E04", "E05", "E06a", "E06b", "E07",
        "E08", "E09", "E10", "E11", "E11-DIR", "E12", "E13",
    )
    metas = {eid: _pt05_base_meta(eid, 2600.0) for eid in all_15}
    metas["E10"] = _pt05_base_meta("E10", 50.0)
    metas["E12"] = _pt05_base_meta("E12", 100.0)
    metas["E13"] = _pt05_base_meta("E13", 100.0)
    for eid in all_15:
        m = copy.deepcopy(metas[eid])
        m["runtime_breakdown"] = compute_experiment_runtime_breakdown(
            eid, m, metas, shared_prep_time_sec=150.0, required_oof_io_runtime_sec=0.0
        )
        el = _compute_model_eligibility(eid, m, thresholds, n_folds=2)
        assert el["statuses"]["runtime"] == CheckStatus.FAIL.value, eid
        assert el["model_eligibility"] == "INELIGIBLE", eid

    # Exact 2699.999 / 2700.0 / 2700.001 boundaries on single-stage E08 and DAG E12
    for eid, prep, anc_rt in (("E08", 50.0, 0.0), ("E12", 100.0, 200.0)):
        for cv_tot, exp_rt, exp_el in (
            (2699.999, CheckStatus.PASS.value, "ELIGIBLE"),
            (2700.0, CheckStatus.PASS.value, "ELIGIBLE"),
            (2700.001, CheckStatus.FAIL.value, "INELIGIBLE"),
        ):
            step_rt = cv_tot - prep - anc_rt
            m_map = {
                "E08": _pt05_base_meta("E08", anc_rt if eid == "E12" else step_rt),
                eid: _pt05_base_meta(eid, step_rt),
            }
            m = copy.deepcopy(m_map[eid])
            m["runtime_breakdown"] = compute_experiment_runtime_breakdown(
                eid, m, m_map, shared_prep_time_sec=prep, required_oof_io_runtime_sec=0.0
            )
            el = _compute_model_eligibility(eid, m, thresholds, n_folds=2)
            assert el["statuses"]["runtime"] == exp_rt
            assert el["model_eligibility"] == exp_el

    # Explicit 0.0 runtime preserved as PASS; partial missing dep + observed excess -> FAIL
    m_zero = _pt05_base_meta("E08", 0.0)
    m_zero["runtime_breakdown"] = compute_experiment_runtime_breakdown(
        "E08", m_zero, {"E08": m_zero}, shared_prep_time_sec=0.0
    )
    el_zero = _compute_model_eligibility("E08", m_zero, thresholds, n_folds=2)
    assert el_zero["statuses"]["runtime"] == CheckStatus.PASS.value
    assert el_zero["model_eligibility"] == "ELIGIBLE"

    m_part_ex = _pt05_base_meta("E12", 10.0)
    m_part_ex["runtime_breakdown"] = compute_experiment_runtime_breakdown(
        "E12",
        m_part_ex,
        {"E08": _pt05_base_meta("E08", 2800.0)},
        shared_prep_time_sec=None,
        required_oof_io_runtime_sec=0.0,
    )
    assert m_part_ex["runtime_breakdown"]["runtime_status"] == CheckStatus.NOT_MEASURED.value
    el_part_ex = _compute_model_eligibility("E12", m_part_ex, thresholds, n_folds=2)
    assert el_part_ex["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert el_part_ex["model_eligibility"] == "INELIGIBLE"


def test_pt05_l1_01_02_a1_cache_hit_prep_preservation_and_threshold_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1: missing orig prep -> NOT_MEASURED; cache hits keep orig prep; stale rb; sweep."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_a1")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    fit_hashes = _pt05_sync_cached_resources(
        env, prep_rt=42.0, step_rt_by_exp={"E05": 100.0, "E08": 200.0, "E12": 2600.0}
    )

    with monkeypatch.context() as mp:
        for fn in (
            "run_lgbm_experiment",
            "run_xgboost_experiment",
            "run_e12_l9_reconciliation",
        ):
            mp.setattr(
                train_mod,
                fn,
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("0 refits required")),
            )

        # 1. Strip original runtime_breakdown from E08 -> NOT_MEASURED (no cache-hit fallback)
        e08_p = paths.models_dir / "e08_xgboost_meta.json"
        m08 = json.loads(e08_p.read_text(encoding="utf-8"))
        m08.pop("runtime_breakdown", None)
        e08_p.write_text(json.dumps(m08, indent=2), encoding="utf-8")
        out_np = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E05", "E08"])
        assert out_np["experiments"]["E08"]["fit_context_sha256"] == fit_hashes["E08"]
        assert (
            out_np["eligibility_summary"]["E08"]["statuses"]["runtime"]
            == CheckStatus.NOT_MEASURED.value
        )
        assert out_np["eligibility_summary"]["E08"]["model_eligibility"] == "PROVISIONAL_UNMEASURED"

        # Restore E08 prep=42.0; faster (0s) and slower (120s) cache hits preserve orig prep=42.0
        _pt05_sync_cached_resources(
            env, prep_rt=42.0, step_rt_by_exp={"E05": 100.0, "E08": 200.0, "E12": 2600.0}
        )
        orig_perf = train_mod.time.perf_counter
        orig_s2 = train_mod.load_stage2_raw_tables
        clk = {"dt": 0.0}
        mp.setattr(train_mod.time, "perf_counter", lambda: orig_perf() + clk["dt"])
        for extra_dt in (0.0, 120.0):
            mp.setattr(
                train_mod,
                "load_stage2_raw_tables",
                lambda *a, _d=extra_dt, **kw: (
                    clk.__setitem__("dt", clk["dt"] + _d),
                    orig_s2(*a, **kw),
                )[1],
            )
            out_hit = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E05"])
            rb05 = out_hit["experiments"]["E05"]["runtime_breakdown"]
            assert rb05["shared_prep_time_sec"] == pytest.approx(42.0)
            assert rb05["cv_reproduction_runtime_sec"] == pytest.approx(142.0)

        # 2. Stale runtime_breakdown (claims 20s when underlying = 2600+200+42 = 2842s) -> FAIL
        e12_p = paths.models_dir / "e12_l9_reconciled_meta.json"
        m12 = json.loads(e12_p.read_text(encoding="utf-8"))
        m12["runtime_breakdown"].update(
            measured_step_wall_clock_sec=10.0,
            cv_reproduction_runtime_sec=20.0,
            observed_cv_runtime_sec=20.0,
        )
        e12_p.write_text(json.dumps(m12, indent=2), encoding="utf-8")
        out_stale = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E12"])
        assert (
            out_stale["eligibility_summary"]["E12"]["statuses"]["runtime"]
            == CheckStatus.FAIL.value
        )
        assert out_stale["eligibility_summary"]["E12"]["model_eligibility"] == "INELIGIBLE"
        cv12 = out_stale["experiments"]["E12"]["runtime_breakdown"]["cv_reproduction_runtime_sec"]
        assert float(cv12) > 2700.0

        # 3. Threshold sweep 2700 -> 10 -> 2700 -> 0 refits, fit_context untouched, disk synced
        e05_p = paths.models_dir / "e05_lightgbm_tweedie_meta.json"
        cfg_10 = copy.deepcopy(env["cfg"])
        cfg_10["satisficing_thresholds"]["max_train_time_sec"] = 10.0
        out_10 = run_stage4_suite(config=cfg_10, paths=paths, experiments=["E05", "E08"])
        disk_10 = json.loads(e05_p.read_text(encoding="utf-8"))
        assert out_10["experiments"]["E08"]["fit_context_sha256"] == fit_hashes["E08"]
        assert out_10["eligibility_summary"]["E05"]["statuses"]["runtime"] == CheckStatus.FAIL.value
        assert disk_10["model_eligibility"] == "INELIGIBLE"
        out_2700 = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E05", "E08"])
        disk_2700 = json.loads(e05_p.read_text(encoding="utf-8"))
        assert (
            out_2700["eligibility_summary"]["E05"]["statuses"]["runtime"]
            == CheckStatus.PASS.value
        )
        assert disk_2700["model_eligibility"] == "ELIGIBLE"


def test_pt05_l1_02_codex_phase1_followups(tmp_path: Path) -> None:
    """Codex Phase 1 follow-ups: truncated/zero-mass lofo_weights_per_fold & missing-step rb."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_p1_fu")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(env, prep_rt=10.0, e10_cands=["E05", "E08"])
    e10_p = next(paths.models_dir.glob("e10_*_meta.json"))
    orig_bytes = e10_p.read_bytes()

    for bad_lofo in ([[1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]):
        m10 = json.loads(orig_bytes.decode("utf-8"))
        m10["lofo_weights_per_fold"] = bad_lofo
        e10_p.write_text(json.dumps(m10, indent=2), encoding="utf-8")
        out_fu = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08", "E10"]
        )
        el10 = out_fu["eligibility_summary"]["E10"]
        lofo_now = out_fu["experiments"]["E10"].get("lofo_weights_per_fold") or []
        inv_lofo = el10["model_eligibility"] == "INELIGIBLE" and any(
            el10["statuses"].get(k) == CheckStatus.INVALID.value
            for k in ("runtime", "ram", "artifact_contract")
        )
        repaired_lofo = len(lofo_now) == len(env["fold_splits"]) and all(
            sum(abs(float(x)) for x in r) > 1e-12 for r in lofo_now
        )
        assert inv_lofo or repaired_lofo

    # Direct _compute_model_eligibility: missing step with stale measured rb -> NOT_MEASURED;
    # missing step with observed excess -> FAIL; explicit 0.0 -> PASS
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    m_stale_step = _pt05_base_meta("E10", None)
    m_stale_step["runtime_breakdown"] = _pt05_valid_rt_rb(
        10.0, 5.0, ["E08"], 10.0, exp_id="E10"
    )
    m_stale_step["runtime_breakdown"]["measured_step_wall_clock_sec"] = None
    el_stale = _compute_model_eligibility("E10", m_stale_step, thresholds, n_folds=2)
    assert el_stale["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert el_stale["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    m_miss_ex = _pt05_base_meta("E10", None)
    m_miss_ex["runtime_breakdown"] = {
        **_pt05_valid_rt_rb(0.0, 2800.0, ["E08"], 0.0, exp_id="E10"),
        "measured_step_wall_clock_sec": None,
        "runtime_status": "not_measured",
    }
    el_ex = _compute_model_eligibility("E10", m_miss_ex, thresholds, n_folds=2)
    assert el_ex["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert el_ex["model_eligibility"] == "INELIGIBLE"


def test_pt05_l1_14_a2_oof_io_boundaries_and_stage3_prep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2: required OOF I/O runtime & RAM flip E10/E12 (E13 unit); Stage 3 prep; E01 baseline."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_a2")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(
        env,
        prep_rt=5.0,
        step_rt_by_exp={"E05": 1.0, "E08": 2692.0, "E10": 1.0, "E12": 1.0},
    )

    # Simulate 10s required OOF load on oof_e08 -> outside step timer, flips E10 & E12 to FAIL
    orig_load = np.load
    orig_perf = train_mod.time.perf_counter
    clk = {"off": 0.0}
    out_clean = run_stage4_suite(
        config=env["cfg"], paths=paths, experiments=["E05", "E08", "E10", "E12"]
    )
    assert out_clean["eligibility_summary"]["E10"]["statuses"]["runtime"] == CheckStatus.PASS.value
    assert out_clean["eligibility_summary"]["E12"]["statuses"]["runtime"] == CheckStatus.PASS.value

    with monkeypatch.context() as mp:
        mp.setattr(train_mod.time, "perf_counter", lambda: orig_perf() + clk["off"])
        mp.setattr(
            np,
            "load",
            lambda f, *a, **kw: (
                clk.__setitem__("off", clk["off"] + (10.0 if "oof_e08" in str(f) else 0.0)),
                orig_load(f, *a, **kw),
            )[1],
        )
        next(paths.models_dir.glob("e10_*_meta.json")).unlink()
        next(paths.models_dir.glob("e12_*_meta.json")).unlink()
        out_io = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08", "E10", "E12"]
        )
    for eid in ("E10", "E12"):
        assert out_io["experiments"][eid]["train_time_sec"] < 5.0
        io_rt = out_io["experiments"][eid]["runtime_breakdown"]["required_oof_io_runtime_sec"]
        assert float(io_rt) >= 9.0
        assert out_io["eligibility_summary"][eid]["statuses"]["runtime"] == CheckStatus.FAIL.value
        io_ram = out_io["experiments"][eid]["ram_breakdown"]["required_oof_io_peak_ram_mb"]
        assert io_ram is not None

    # Unit check: missing required OOF I/O runtime or RAM -> NOT_MEASURED on E10/E12/E13
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    for eid in ("E10", "E12", "E13"):
        m_no_io = _pt05_base_meta(eid, 10.0, 500.0)
        m_no_io["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0, ["E08"], 10.0, exp_id=eid)
        m_no_io.pop("required_oof_io_peak_ram_mb", None)
        m_no_io.pop("required_oof_io_ram_status", None)
        m_no_io["ram_breakdown"].pop("required_oof_io_peak_ram_mb", None)
        m_no_io["ram_breakdown"].pop("required_oof_io_ram_status", None)
        el_r = _compute_model_eligibility(eid, m_no_io, thresholds, n_folds=2)
        assert el_r["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
        assert el_r["model_eligibility"] == "PROVISIONAL_UNMEASURED"
        # Boundary flip on E13 required OOF I/O runtime
        m_e13_io = _pt05_base_meta(eid, 10.0, 500.0)
        m_e13_io["required_oof_io_runtime_sec"] = 2680.0
        m_e13_io["runtime_breakdown"] = compute_experiment_runtime_breakdown(
            eid,
            m_e13_io,
            {"E08": _pt05_base_meta("E08", 15.0)},
            shared_prep_time_sec=5.0,
            required_oof_io_runtime_sec=2680.0,
        )
        el_io = _compute_model_eligibility(eid, m_e13_io, thresholds, n_folds=2)
        assert el_io["statuses"]["runtime"] == CheckStatus.FAIL.value

    # Stage 3 run_training measures shared_prep_time_sec & shared_prep_peak_ram_mb; E01 baseline
    env_s3 = _build_two_fold_lgbm_env(tmp_path / "ws_s3_prep")
    with monkeypatch.context() as mp:
        orig_load_s2 = train_mod.load_stage2_raw_tables
        mp.setattr(
            train_mod,
            "load_stage2_raw_tables",
            lambda *a, **kw: (time.sleep(0.15), orig_load_s2(*a, **kw))[1],
        )
        run_training(config=env_s3["cfg"], paths=env_s3["paths"])
    e01_disk = json.loads(
        (env_s3["paths"].models_dir / "e01_lightgbm_tweedie_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert float(e01_disk["runtime_breakdown"]["shared_prep_time_sec"]) >= 0.12
    assert e01_disk["ram_breakdown"]["shared_prep_peak_ram_mb"] is not None
    s4_def = run_stage4_suite(config=env_s3["cfg"], paths=env_s3["paths"], experiments=["E02"])
    assert "E01" not in s4_def["experiments"]
    assert "E01" not in s4_def["eligibility_summary"]


def test_pt05_l1_03_pid_dedup_sequential_max_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4: PID deduplication, sequential max RAM, missing/invalid/observed excess, Scenario E."""
    import psutil

    class _FakeMem:
        def __init__(self, b: int) -> None:
            self.rss = b

    class _FakeProc:
        def __init__(self, pid: int, mib: float, children: list[Any] | None = None) -> None:
            self.pid = pid
            self._b = int(mib * (1024**2))
            self._ch = children or []

        def memory_info(self) -> _FakeMem:
            return _FakeMem(self._b)

        def children(self, recursive: bool = True) -> list[Any]:
            return list(self._ch)

    root_pid = os.getpid()
    ch = [_FakeProc(root_pid, 100.0), _FakeProc(888001, 50.0), _FakeProc(888001, 50.0)]
    with monkeypatch.context() as mp:
        mp.setattr(psutil, "Process", lambda pid=None: _FakeProc(root_pid, 100.0, ch))
        rss = get_process_tree_rss_mb()
    assert rss is not None and rss == pytest.approx(150.0, abs=0.05)

    # Sequential max (not sum) + observed excess + missing node -> FAIL
    anc = {"E08": _pt05_base_meta("E08", 10.0, 16000.0)}
    m12 = _pt05_base_meta("E12", 10.0, 14000.0)
    rb_seq = compute_experiment_ram_breakdown(
        "E12",
        m12,
        anc,
        shared_prep_peak_ram_mb=15000.0,
        shared_prep_ram_status="measured",
        required_oof_io_peak_ram_mb=128.0,
        required_oof_io_ram_status="measured",
    )
    assert rb_seq["cv_reproduction_peak_ram_mb"] == pytest.approx(16000.0)

    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    m12_obs_ex = _pt05_base_meta("E12", 10.0, None)
    m12_obs_ex["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0, ["E08"], 10.0, exp_id="E12")
    m12_obs_ex["ram_breakdown"] = {
        "step_peak_ram_mb": None,
        "shared_prep_peak_ram_mb": 26000.0,
        "cv_reproduction_peak_ram_mb": None,
        "observed_cv_peak_ram_mb": 26000.0,
        "shared_prep_ram_status": "measured",
        "ram_status": "NOT_MEASURED",
        "participating_cv_ancestors": ["E08"],
    }
    el_obs_ex = _compute_model_eligibility("E12", m12_obs_ex, thresholds, n_folds=2)
    assert el_obs_ex["statuses"]["ram"] == CheckStatus.FAIL.value
    assert el_obs_ex["model_eligibility"] == "INELIGIBLE"

    # Invalid numeric + "unavailable" / "partial_resumed" hint -> INVALID (never NOT_MEASURED)
    sat_inv = check_satisficing_metrics(
        {
            "train_time_sec": 10.0,
            "peak_ram_mb": -5.0,
            "ram_status": "unavailable",
            "min_pred": 0.0,
            "all_preds_finite": True,
        },
        thresholds,
    )
    assert sat_inv["statuses"]["ram"] == CheckStatus.INVALID.value
    assert sat_inv["overall_status"] == CheckStatus.INVALID.value
    # Preserved omitted all_preds_finite compat in evaluate.py
    sat_compat = check_satisficing_metrics(
        {"train_time_sec": 10.0, "peak_ram_mb": 500.0, "min_pred": 0.0},
        thresholds,
    )
    assert sat_compat["all_passed"] is True

    m_inv = _pt05_base_meta("E08", True, -5.0)
    m_inv["runtime_status"] = "partial_resumed"
    m_inv["ram_status"] = "unavailable"
    el_inv = _compute_model_eligibility("E08", m_inv, thresholds, n_folds=2)
    assert el_inv["statuses"]["runtime"] == CheckStatus.INVALID.value
    assert el_inv["statuses"]["ram"] == CheckStatus.INVALID.value
    assert el_inv["model_eligibility"] == "INELIGIBLE"

    # 4 Scenario E precedence combinations
    for cs_st, exp_elig in (
        (CheckStatus.PASS.value, "PROVISIONAL_UNMEASURED"),
        (CheckStatus.NO_SAMPLES.value, "INELIGIBLE"),
        (CheckStatus.FAIL.value, "INELIGIBLE"),
        (CheckStatus.INVALID.value, "INELIGIBLE"),
    ):
        mc = _pt05_base_meta("E08", 10.0, None)
        mc["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0)
        mc["ram_breakdown"] = _pt05_valid_ram_rb(None, 300.0)
        mc["cold_start_diagnostics"] = {
            "cold_start_status": cs_st,
            "cold_start_ok": cs_st == CheckStatus.PASS.value,
        }
        el_cs = _compute_model_eligibility("E08", mc, thresholds, n_folds=2)
        assert el_cs["model_eligibility"] == exp_elig


def test_pt05_l1_03_deterministic_runtime_and_ram_competitions(tmp_path: Path) -> None:
    """Deterministic E2E competitions: E05 beats faster-WRMSSE E08 failing runtime/RAM."""
    # 1. Runtime competition: E08 better WRMSSE fails ONLY runtime (2600+150=2750 > 2700)
    env_rt = _build_full_valid_stage4_cache(tmp_path / "ws_comp_rt")
    _pt05_enable_cold_start_series0(env_rt)
    w05, w08 = _pt05_make_e08_better_than_e05(env_rt)
    _pt05_sync_cached_resources(
        env_rt, prep_rt=150.0, step_rt_by_exp={"E05": 100.0, "E08": 2600.0}
    )
    out_rt = run_stage4_suite(
        config=env_rt["cfg"], paths=env_rt["paths"], experiments=["E05", "E08"]
    )
    assert w08 < w05
    assert out_rt["eligibility_summary"]["E05"]["model_eligibility"] == "ELIGIBLE"
    assert out_rt["eligibility_summary"]["E08"]["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert out_rt["eligibility_summary"]["E08"]["model_eligibility"] == "INELIGIBLE"
    assert out_rt["best_eligible_exp_id"] == "E05"

    # 2. RAM competitions: (a) E08/E07=26000 -> E05/E10(E05) unaffected; (b) prep=26000 -> None
    env_ram = _build_full_valid_stage4_cache(tmp_path / "ws_comp_ram")
    env_ram["cfg"]["stage4"]["ensemble"]["candidate_exp_ids"] = ["E05"]
    _pt05_enable_cold_start_series0(env_ram)
    _pt05_make_e08_better_than_e05(env_ram)
    next(env_ram["paths"].models_dir.glob("e10_*_meta.json")).unlink()
    next(env_ram["paths"].models_dir.glob("e12_*_meta.json")).unlink()
    run_stage4_suite(
        config=env_ram["cfg"], paths=env_ram["paths"], experiments=["E05", "E08", "E10", "E12"]
    )
    _pt05_sync_cached_resources(
        env_ram,
        prep_ram=300.0,
        step_ram_by_exp={"E05": 500.0, "E07": 26000.0, "E08": 26000.0, "E10": 500.0},
        e10_cands=["E05"],
    )
    out_ram = run_stage4_suite(
        config=env_ram["cfg"], paths=env_ram["paths"], experiments=["E05", "E07", "E08", "E10"]
    )
    assert out_ram["eligibility_summary"]["E05"]["model_eligibility"] == "ELIGIBLE"
    assert out_ram["eligibility_summary"]["E10"]["model_eligibility"] == "ELIGIBLE"
    assert out_ram["eligibility_summary"]["E07"]["statuses"]["ram"] == CheckStatus.FAIL.value
    assert out_ram["eligibility_summary"]["E08"]["statuses"]["ram"] == CheckStatus.FAIL.value
    assert out_ram["best_eligible_exp_id"] in {"E05", "E10"}

    _pt05_sync_cached_resources(
        env_ram, prep_ram=26000.0, step_ram_by_exp={"E05": 500.0, "E08": 500.0, "E12": 500.0}
    )
    out_all_fail = run_stage4_suite(
        config=env_ram["cfg"], paths=env_ram["paths"], experiments=["E05", "E08", "E12"]
    )
    assert out_all_fail["eligible_exp_ids"] == []
    assert out_all_fail["best_eligible_exp_id"] is None


def test_pt05_l1_04_e00_integrity_scenarios_and_forged_digest(tmp_path: Path) -> None:
    """A3: E00 integrity S1..S15 + bare .npy + mutually consistent forged digest rejected."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_a3_s")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(env)
    e00_npy = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
    e00_meta_p = paths.models_dir / "e00_seasonal_naive_meta.json"
    orig_npy_b = e00_npy.read_bytes()
    orig_meta_t = e00_meta_p.read_text(encoding="utf-8")

    # S2: bare .npy without meta -> NOT_MEASURED
    e00_meta_p.unlink()
    out_s2 = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08"])
    assert (
        out_s2["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.NOT_MEASURED.value
    )

    # S3/S5/S6/S7/S15: tampered .npy, wrong shape, ctx mismatch, wrong folds, no fallback -> INVALID
    e00_meta_p.write_text(orig_meta_t, encoding="utf-8")
    np.save(e00_npy, np.full_like(np.load(e00_npy, allow_pickle=False), 1000.0))
    out_s3 = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08"])
    assert (
        out_s3["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.INVALID.value
    )

    np.save(e00_npy, np.zeros((2, 5), dtype=np.float32))
    out_s5 = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08"])
    assert (
        out_s5["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.INVALID.value
    )

    e00_npy.write_bytes(orig_npy_b)
    for bad_mut in (
        lambda d: d.__setitem__("fit_context_sha256", "0" * 64),
        lambda d: d.__setitem__("fold_wrmsse", [1.0]),
        lambda d: d.pop("fallback_oof_sha256", None),
    ):
        dm = json.loads(orig_meta_t)
        bad_mut(dm)
        e00_meta_p.write_text(json.dumps(dm, indent=2), encoding="utf-8")
        ref_chk = _resolve_verified_e00_reference(
            paths.models_dir,
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            weight_window_days=5,
        )
        assert ref_chk is None

    # Restore valid E00, seed genuine E11 context once, inject failing cold-start OOF, forge PASS
    e00_meta_p.write_text(orig_meta_t, encoding="utf-8")
    run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    e11_oof_p = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11_meta_p = paths.models_dir / "e11_xgboost_trend_meta.json"
    s_mat = env["sales_mat"]
    e00_arr = np.load(e00_npy, allow_pickle=False)
    arr11 = np.stack([s_mat[:, sp["val_idx"]] for sp in env["fold_splits"]], axis=0).astype(
        np.float32
    )
    arr11[:, 0, :] = e00_arr[:, 0, :] + 10.0
    np.save(e11_oof_p, arr11)
    m11 = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    m11["oof_sha256"] = compute_file_sha256(e11_oof_p)
    m11["eval_context_sha256"] = "a3_forged_e11_eval"
    e11_meta_p.write_text(json.dumps(m11, indent=2), encoding="utf-8")
    _pt05_sync_cached_resources(env)

    # Rescore E11 cleanly via suite to populate valid FAIL cold_start_diagnostics + provenance
    out_fail = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    assert (
        out_fail["eligibility_summary"]["E11"]["statuses"]["cold_start"]
        == CheckStatus.FAIL.value
    )
    fail_cs = copy.deepcopy(out_fail["experiments"]["E11"]["cold_start_diagnostics"])
    fit11_before = out_fail["experiments"]["E11"].get("fit_context_sha256")

    # Forge PASS 0.05 AND recompute matching diagnostics_sha256
    forged_cs = copy.deepcopy(fail_cs)
    forged_cs["cold_start_status"] = "PASS"
    forged_cs["cold_start_ok"] = True
    forged_cs["max_cold_recent_ratio"] = 0.05
    forged_cs["max_unseen_in_train_ratio"] = 0.05
    forged_digest = _compute_cold_start_diagnostics_sha256(forged_cs)
    forged_cs["diagnostics_sha256"] = forged_digest
    assert forged_cs["diagnostics_sha256"] == _compute_cold_start_diagnostics_sha256(forged_cs)

    m11_forged = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    m11_forged["cold_start_diagnostics"] = forged_cs
    e11_meta_p.write_text(json.dumps(m11_forged, indent=2), encoding="utf-8")

    out_repaired = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    disk_repaired = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    assert out_repaired["experiments"]["E11"].get("fit_context_sha256") == fit11_before
    assert (
        out_repaired["eligibility_summary"]["E11"]["statuses"]["cold_start"]
        == CheckStatus.FAIL.value
    )
    assert disk_repaired["cold_start_diagnostics"]["cold_start_status"] == CheckStatus.FAIL.value
    assert disk_repaired["cold_start_diagnostics"]["diagnostics_sha256"] != forged_digest
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    e11_note = str(csv_df[csv_df["exp_id"] == "E11"].iloc[-1]["notes"])
    assert "cold_start_max_ratio=" in e11_note and "0.0500" not in e11_note


def test_pt05_l1_04_causal_isolation_and_extended_oracle(tmp_path: Path) -> None:
    """Extended oracle O1..O6 & 6 controlled E00 causal isolation cases (A..F)."""
    # Extended oracle (week rollover 11552->11601, exact boundaries)
    sales_o = np.full((4, 30), 10.0, dtype=np.float64)
    price_o = np.full((4, 30), 4.0, dtype=np.float64)
    price_o[0, :20] = np.nan
    price_o[1, :25] = np.nan
    day_wks = np.array(
        [
            11548 + (i // 3)
            if (11548 + (i // 3)) <= 11552
            else 11600 + ((11548 + (i // 3)) - 11552)
            for i in range(30)
        ],
        dtype=np.int64,
    )
    folds_o = [
        {"fold": 0, "train_idx": np.arange(0, 21), "val_idx": np.arange(21, 24)},
        {"fold": 1, "train_idx": np.arange(0, 24), "val_idx": np.arange(24, 27)},
        {"fold": 2, "train_idx": np.arange(0, 27), "val_idx": np.arange(27, 30)},
    ]
    base_g = np.full((3, 4, 3), 8.0, dtype=np.float64)
    for ratio_v, exp_st in ((1.249999, "PASS"), (1.25, "PASS"), (1.250001, "FAIL")):
        mod_v = np.where(np.arange(3)[:, None, None] == 1, 10.0 - 2.0 * ratio_v, base_g)
        res = evaluate_cold_start_bound(
            mod_v, base_g, sales_o, price_o, day_wks, folds_o, recent_weeks=3, max_ratio=1.25
        )
        assert res["cold_start_status"] == exp_st

    # 6 Causal Isolation Cases A..F on E08 (PASS) vs E11 (FAIL)
    env = _build_full_valid_stage4_cache(tmp_path / "ws_ci")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    _pt05_sync_cached_resources(env)
    e00_npy = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
    e00_arr = np.load(e00_npy, allow_pickle=False)
    e08_oof_p = paths.models_dir / "oof_e08_xgboost.npy"
    e08_meta_p = paths.models_dir / "e08_xgboost_meta.json"
    e11_oof_p = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11_meta_p = paths.models_dir / "e11_xgboost_trend_meta.json"

    s_mat = env["sales_mat"]
    arr08 = np.stack(
        [s_mat[:, sp["val_idx"]] * 0.5 + 2.0 for sp in env["fold_splits"]], axis=0
    ).astype(np.float32)
    arr08[:, 0, :] = e00_arr[:, 0, :]
    arr11 = np.stack([s_mat[:, sp["val_idx"]] for sp in env["fold_splits"]], axis=0).astype(
        np.float32
    )
    arr11[:, 0, :] = e00_arr[:, 0, :] + 10.0
    np.save(e08_oof_p, arr08)
    np.save(e11_oof_p, arr11)

    m08 = json.loads(e08_meta_p.read_text(encoding="utf-8"))
    m08["oof_sha256"] = compute_file_sha256(e08_oof_p)
    m08["eval_context_sha256"] = "ci_e08"
    e08_meta_p.write_text(json.dumps(m08, indent=2), encoding="utf-8")

    m11 = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    m11["oof_sha256"] = compute_file_sha256(e11_oof_p)
    m11["eval_context_sha256"] = "ci_e11"
    e11_meta_p.write_text(json.dumps(m11, indent=2), encoding="utf-8")

    # Case A: Clean E00 -> E08 wins
    s_a = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E11"])
    w08_a = s_a["experiments"]["E08"]["val_wrmsse_mean"]
    w11_a = s_a["experiments"]["E11"]["val_wrmsse_mean"]
    assert s_a["best_eligible_exp_id"] == "E08"
    orig_e00_b = e00_npy.read_bytes()

    # Case B: Corrupt E00, unchanged labels -> WRMSSE untouched, both INVALID, winner None
    np.save(e00_npy, np.full_like(e00_arr, 1000.0))
    s_b = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E11"])
    assert s_b["experiments"]["E08"]["val_wrmsse_mean"] == w08_a
    assert s_b["experiments"]["E11"]["val_wrmsse_mean"] == w11_a
    assert s_b["eligibility_summary"]["E08"]["statuses"]["cold_start"] == CheckStatus.INVALID.value
    assert s_b["best_eligible_exp_id"] is None

    # Case C & F: Restore E00 + stale/forged E11 PASS -> E11 rejected to FAIL, E08 wins
    e00_npy.write_bytes(orig_e00_b)
    for forged in (
        {"cold_start_status": "PASS", "cold_start_ok": True, "max_cold_recent_ratio": 0.002},
        {"cold_start_status": "PASS", "cold_start_ok": True, "max_cold_recent_ratio": 0.05},
    ):
        m11_f = json.loads(e11_meta_p.read_text(encoding="utf-8"))
        m11_f["cold_start_diagnostics"] = forged
        e11_meta_p.write_text(json.dumps(m11_f, indent=2), encoding="utf-8")
        s_cf = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E11"])
        assert s_cf["experiments"]["E08"]["val_wrmsse_mean"] == w08_a
        assert (
            s_cf["eligibility_summary"]["E11"]["statuses"]["cold_start"]
            == CheckStatus.FAIL.value
        )
        assert s_cf["best_eligible_exp_id"] == "E08"

    # Case D & E: Eval-only label change (tail val day) rescored with 0 refits; bad E00 rejects
    raw_p = paths.raw_data_dir / "sales_train_validation.csv"
    df_s = pd.read_csv(raw_p)
    last_d = f"d_{int(env['sales_mat'].shape[1])}"
    df_s.loc[df_s.index[-1], last_d] = float(df_s.loc[df_s.index[-1], last_d]) + 2.0
    df_s.to_csv(raw_p, index=False)
    s_d = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E11"])
    assert s_d["experiments"]["E08"]["val_wrmsse_mean"] != w08_a
    assert s_d["best_eligible_exp_id"] == "E08"

    np.save(e00_npy, np.full_like(e00_arr, 1000.0))
    s_e = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08", "E11"])
    assert s_e["eligibility_summary"]["E08"]["statuses"]["cold_start"] == CheckStatus.INVALID.value
    assert s_e["best_eligible_exp_id"] is None


def test_pt05_l1_04_codex_phase2_followups(tmp_path: Path) -> None:
    """Codex Phase 2 follow-ups: unavail ctx, load fail, same-shape OOF sub, fb mismatch."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_p2_fu")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(env)
    thresholds = dict(env["cfg"]["satisficing_thresholds"])
    e08_meta_p = paths.models_dir / "e08_xgboost_meta.json"
    e08_oof_p = paths.models_dir / "oof_e08_xgboost.npy"
    e00_arr = np.load(paths.models_dir / "oof_e00_seasonal_naive_7.npy", allow_pickle=False)
    arr08 = e00_arr.copy()
    np.save(e08_oof_p, arr08)
    m08 = json.loads(e08_meta_p.read_text(encoding="utf-8"))
    m08["oof_sha256"] = compute_file_sha256(e08_oof_p)
    m08["eval_context_sha256"] = "p2_fu"
    e08_meta_p.write_text(json.dumps(m08, indent=2), encoding="utf-8")
    out_pass = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E08"])
    assert (
        out_pass["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.PASS.value
    )
    m08_pass = json.loads(e08_meta_p.read_text(encoding="utf-8"))

    # 1. Persisted PASS with unavailable context -> NOT_MEASURED
    el_unavail = _assess_experiment_eligibility(
        "E08", copy.deepcopy(m08_pass), thresholds, models_dir=paths.models_dir
    )
    assert el_unavail["statuses"]["cold_start"] == CheckStatus.NOT_MEASURED.value
    assert el_unavail["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    # 2. Candidate OOF load failure -> INVALID
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    day_cols = [f"d_{i + 1}" for i in range(env["sales_mat"].shape[1])]
    dw = cal_df.set_index("d").loc[day_cols, "wm_yr_wk"].to_numpy(dtype=np.int64)
    m08_miss = copy.deepcopy(m08_pass)
    m08_miss["oof_path"] = "oof_missing_probe.npy"
    el_miss = _assess_experiment_eligibility(
        "E08",
        m08_miss,
        thresholds,
        baseline_oof=e00_arr,
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_wm_yr_wk=dw,
        fold_splits=env["fold_splits"],
        models_dir=paths.models_dir,
    )
    assert el_miss["statuses"]["cold_start"] == CheckStatus.INVALID.value
    assert el_miss["model_eligibility"] == "INELIGIBLE"

    # 3. Same-shape OOF substitution on disk -> INVALID
    np.save(e08_oof_p, arr08 + np.float32(0.01))
    el_sub = _assess_experiment_eligibility(
        "E08",
        copy.deepcopy(m08_pass),
        thresholds,
        baseline_oof=e00_arr,
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_wm_yr_wk=dw,
        fold_splits=env["fold_splits"],
        models_dir=paths.models_dir,
    )
    assert el_sub["statuses"]["cold_start"] == CheckStatus.INVALID.value
    assert el_sub["model_eligibility"] == "INELIGIBLE"
    np.save(e08_oof_p, arr08)

    # 4. fallback_seasonality 28 -> 14 mismatch -> INVALID, matching 14 -> ELIGIBLE
    cfg_fb14 = copy.deepcopy(env["cfg"])
    fb_sec = cfg_fb14.setdefault("baseline", {}).setdefault("tier1_seasonal_naive", {})
    fb_sec["fallback_seasonality"] = 14
    out_fb_bad = run_stage4_suite(config=cfg_fb14, paths=paths, experiments=["E08"])
    assert (
        out_fb_bad["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.INVALID.value
    )

    cfg_fb14_full = train_mod._normalize_stage4_config(
        train_mod._resolve_stage4_config(cfg_fb14, paths)
    )
    run_e00_seasonal_naive(
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        evaluator=env["evaluator"],
        fold_splits=env["fold_splits"],
        cfg=cfg_fb14_full,
        paths=paths,
        log_to_csv=False,
    )
    out_fb_ok = run_stage4_suite(config=cfg_fb14, paths=paths, experiments=["E08"])
    assert (
        out_fb_ok["eligibility_summary"]["E08"]["statuses"]["cold_start"]
        == CheckStatus.PASS.value
    )
    assert out_fb_ok["eligibility_summary"]["E08"]["model_eligibility"] == "ELIGIBLE"


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch ('torch') is required for PT05-L1-05")
def test_pt05_l1_05_e13_anchor_imputation_and_checkpoint_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """9E: fold-median imputation before log-anchor; invalid medians; cyclic neg; all-NaN col."""
    import torch

    env = _build_two_fold_lgbm_env(tmp_path / "ws_e13_anchor")
    paths = env["paths"]
    n_f, n_s = len(env["fold_splits"]), env["sales_mat"].shape[0]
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
            "patience": 2,
            "prefer_gpu": False,
        },
    }
    ds_base = build_l9_origin_dataset(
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
    anc_idx = ds_base["num_cols"].index("origin_roll_mean_28")

    # 1. Training-time NaN/+Inf/-Inf parity vs median-imputed baseline
    def _variant_ds(mode_val: str | float) -> dict[str, Any]:
        ds = copy.deepcopy(ds_base)
        for fd in ds["folds"]:
            for key in ("train", "inner_val", "full_train", "val"):
                c_a, n_a, y_a, w_a = fd[key]
                nm = n_a.copy()
                if key in ("train", "full_train") and len(nm) > 3:
                    mv = float(np.nanmedian(nm[1:, anc_idx]))
                    nm[1, anc_idx] = mv
                    nm[2, anc_idx] = mv
                    nm[0, anc_idx] = mv if mode_val == "median" else float(mode_val)
                else:
                    src_k = "train" if key == "inner_val" else "full_train"
                    tr_mv = float(np.nanmedian(fd[src_k][1][1:, anc_idx]))
                    nm[0, anc_idx] = tr_mv if mode_val == "median" else float(mode_val)
                fd[key] = (c_a, nm, y_a, w_a)
        return ds

    def _run_ds(ds_obj: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        with monkeypatch.context() as mp:
            mp.setattr(
                train_mod, "build_l9_origin_dataset", lambda *_a, **_kw: copy.deepcopy(ds_obj)
            )
            r = run_e13_mlp_l9_reconciliation(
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
        return np.load(r["raw_oof_path"], allow_pickle=False), r

    oof_med, res_med = _run_ds(_variant_ds("median"))
    for bad_v in (np.nan, np.inf, -np.inf):
        oof_v, _ = _run_ds(_variant_ds(bad_v))
        assert np.isfinite(oof_v).all()
        assert float(np.max(np.abs(oof_v - oof_med))) == 0.0

    # 2. Inference-time NaN/+Inf/-Inf parity vs median-imputed input + finite 0.0 reload parity
    cp0 = Path(res_med["model_files"][0])
    ckpt0 = torch.load(cp0, map_location="cpu", weights_only=False)
    vc0, vn0, _, _ = ds_base["folds"][0]["val"]
    p_fin = predict_e13_raw_l9_from_checkpoint(cp0, vc0, vn0, map_location="cpu")
    vn_med = vn0.copy()
    vn_med[0, anc_idx] = float(ckpt0["scaler_medians"][anc_idx])
    p_med = predict_e13_raw_l9_from_checkpoint(cp0, vc0, vn_med, map_location="cpu")
    assert float(np.max(np.abs(p_med - oof_med[0]))) == 0.0
    for bad_v in (np.nan, np.inf, -np.inf):
        vn_b = vn0.copy()
        vn_b[0, anc_idx] = bad_v
        p_b = predict_e13_raw_l9_from_checkpoint(cp0, vc0, vn_b, map_location="cpu")
        assert np.isfinite(p_b).all()
        assert float(np.max(np.abs(p_b - p_med))) == 0.0

    # 3. Invalid checkpoint anchor medians rejected (-1.0, NaN, +Inf, -Inf)
    for bad_m in (-1.0, np.nan, np.inf, -np.inf):
        cm = dict(ckpt0)
        ma = np.array(cm["scaler_medians"], copy=True)
        ma[anc_idx] = bad_m
        cm["scaler_medians"] = ma
        if isinstance(cm.get("scaler"), dict):
            cm["scaler"] = dict(cm["scaler"], medians=ma)
        bad_p = tmp_path / f"bad_med_{bad_m}.pt"
        torch.save(cm, bad_p)
        with pytest.raises(ValueError, match="Invalid"):
            load_e13_raw_l9_checkpoint(bad_p)

    # 4. Cyclic negative median (wday_sin) preserved on legacy 8-key .pt
    wsin_i = ds_base["num_cols"].index("wday_sin")
    leg_keys = (
        "state_dict",
        "ev1_vocab_size",
        "et1_vocab_size",
        "n_num_features",
        "scaler_medians",
        "scaler_mean",
        "scaler_std",
        "best_epoch",
    )
    leg8 = {k: ckpt0[k] for k in leg_keys}
    m_cyc = np.array(leg8["scaler_medians"], copy=True)
    m_cyc[wsin_i] = -0.433
    leg8["scaler_medians"] = m_cyc
    leg_p = tmp_path / "leg8_cyc.pt"
    torch.save(leg8, leg_p)
    p_cyc = predict_e13_raw_l9_from_checkpoint(leg_p, vc0, vn0, map_location="cpu")
    assert float(np.max(np.abs(p_cyc - p_fin))) == 0.0

    # 5. Documented scaler behavior for an entirely non-finite training anchor column:
    # fit_l9_fold_scaler replaces NaN np.nanmedian with 0.0 and sets std=1.0 (anchor_median==0.0)
    # and run_e13_mlp_l9_reconciliation completes with finite predictions.
    all_nf_num = ds_base["folds"][0]["train"][1].copy()
    all_nf_num[:, anc_idx] = np.nan
    med_nf, _, std_nf = fit_l9_fold_scaler(all_nf_num)
    assert float(med_nf[anc_idx]) == 0.0
    assert float(std_nf[anc_idx]) == 1.0
    ds_all_nf = copy.deepcopy(ds_base)
    for fd in ds_all_nf["folds"]:
        for key in ("train", "full_train"):
            c_a, n_a, y_a, w_a = fd[key]
            nm = n_a.copy()
            nm[:, anc_idx] = np.nan
            fd[key] = (c_a, nm, y_a, w_a)
    oof_all_nf, _ = _run_ds(ds_all_nf)
    assert np.isfinite(oof_all_nf).all()


def test_pt05_l1_06_all_9_figures_bbox_no_clipping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """9F: rendered get_window_extent check across 9 figures on 2 datasets (0 overflows)."""
    import matplotlib.pyplot as plt

    datasets = [
        {
            "tag": "dsA_3f_cpu",
            "fold_ids": [0, 1, 2],
            "optuna_mode": "fold_studies",
            "e10_candidates": [
                "E03_lgbm_causal_lags_rolling_v2",
                "E07_catboost_symmetric_trees_v2",
            ],
            "e10_reconciliation_applied": False,
            "cold_start_mode": "partial_none",
            "null_resource_exp": "E03",
            "e08_gpu": False,
        },
        {
            "tag": "dsB_5f_gpu",
            "fold_ids": [0, 1, 2, 3, 4],
            "optuna_mode": "legacy_trials",
            "e10_candidates": ["E08_xgboost_hist_main_candidate", "E09_lightgbm_optuna_tuned_cv"],
            "e10_reconciliation_applied": True,
            "cold_start_mode": "no_samples",
            "null_resource_exp": None,
            "e08_gpu": True,
        },
    ]

    orig_savefig = plt.Figure.savefig
    for ds_kw in datasets:
        tag = str(ds_kw.pop("tag"))
        paths = _seed_synthetic_figure_workspace(tmp_path / tag, **ds_kw)
        overflows: dict[str, list[str]] = {}

        def _spy_bbox_savefig(
            fig_self: Any,
            fname: Any,
            *a: Any,
            _ov: dict[str, list[str]] = overflows,
            **kw: Any,
        ) -> Any:
            res = orig_savefig(fig_self, fname, *a, **kw)
            fig_self.canvas.draw()
            rend = fig_self.canvas.get_renderer()
            fb = fig_self.bbox
            ov_list: list[str] = []

            def _chk(art: Any, lbl: str) -> None:
                if art is None:
                    return
                bb = art.get_window_extent(rend)
                if bb.width <= 0 or bb.height <= 0:
                    return
                out_x = bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5
                out_y = bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5
                if out_x or out_y:
                    ov_list.append(
                        f"{lbl}: ({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) "
                        f"vs ({fb.x0:.1f},{fb.y0:.1f},{fb.x1:.1f},{fb.y1:.1f})"
                    )

            _chk(getattr(fig_self, "_suptitle", None), "suptitle")
            seen: set[int] = set()
            for idx_ft, ft in enumerate(getattr(fig_self, "texts", []) or []):
                if (
                    ft is not None
                    and id(ft) not in seen
                    and ft.get_visible()
                    and str(ft.get_text() or "").strip()
                ):
                    seen.add(id(ft))
                    _chk(ft, f"fig.text[{idx_ft}]")
            for idx_ax, ax in enumerate(fig_self.axes):
                if ax.get_title():
                    _chk(ax.title, f"ax{idx_ax}.title")
                if ax.get_xlabel():
                    _chk(ax.xaxis.label, f"ax{idx_ax}.xlabel")
                if ax.get_ylabel():
                    _chk(ax.yaxis.label, f"ax{idx_ax}.ylabel")
                if ax.get_legend() is not None:
                    _chk(ax.get_legend(), f"ax{idx_ax}.legend")
                for idx_at, at in enumerate(getattr(ax, "texts", []) or []):
                    if (
                        at is not None
                        and id(at) not in seen
                        and at.get_visible()
                        and str(at.get_text() or "").strip()
                    ):
                        seen.add(id(at))
                        _chk(at, f"ax{idx_ax}.text[{idx_at}]")
                for idx_ch, ch in enumerate(ax.get_children()):
                    if (
                        ch.__class__.__name__ == "Annotation"
                        and id(ch) not in seen
                        and ch.get_visible()
                        and str(ch.get_text() or "").strip()
                    ):
                        seen.add(id(ch))
                        _chk(ch, f"ax{idx_ax}.annotation[{idx_ch}]")
            _ov[Path(str(fname)).name] = ov_list
            return res

        with monkeypatch.context() as mp, warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            mp.setattr(plt.Figure, "savefig", _spy_bbox_savefig)
            outs = generate_stage3_4_figures(paths=paths, dpi=120)

        layout_warns = [
            str(w.message)
            for w in wrec
            if any(k in str(w.message).lower() for k in ("tight", "layout"))
        ]
        assert layout_warns == [], f"{tag} layout warnings: {layout_warns}"
        assert set(STAGE3_4_FIGURE_NAMES).issubset(set(overflows.keys()))
        assert {k: v for k, v in overflows.items() if v} == {}, (
            f"{tag} bbox overflows: {overflows}"
        )
        assert len(outs) == 9


def test_pt05_l1_04_try_load_cached_meta_non_rescore_f_g2_01(tmp_path: Path) -> None:
    """[F-G2-01]: _try_load_cached_meta non-rescore cache-hit cold-start handling on E11."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_f_g2_01")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(env)
    run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])

    e00_oof = np.load(paths.models_dir / "oof_e00_seasonal_naive_7.npy", allow_pickle=False)
    e11_oof_p = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11_meta_p = paths.models_dir / "e11_xgboost_trend_meta.json"
    arr11 = np.stack(
        [env["sales_mat"][:, sp["val_idx"]] for sp in env["fold_splits"]], axis=0
    ).astype(np.float32)
    arr11[:, 0, :] = e00_oof[:, 0, :] + 10.0
    np.save(e11_oof_p, arr11)

    m11_seed = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    m11_seed["oof_sha256"] = compute_file_sha256(e11_oof_p)
    m11_seed["eval_context_sha256"] = "f_g2_01_seed"
    e11_meta_p.write_text(json.dumps(m11_seed, indent=2), encoding="utf-8")
    _pt05_sync_cached_resources(env)

    # Seed matching WRMSSE scores & genuine FAIL cold_start_diagnostics for arr11
    out_fail = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    assert (
        out_fail["eligibility_summary"]["E11"]["statuses"]["cold_start"]
        == CheckStatus.FAIL.value
    )
    weight_window_days = int(env["cfg"]["cv"]["weight_window_days"])

    # 1. rescore_context=None with no cold_start_diagnostics and no cold_start_max_ratio= note
    m11_no_cs = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    fail_cs = copy.deepcopy(m11_no_cs.pop("cold_start_diagnostics"))
    m11_no_cs["notes"] = _rebuild_rescored_notes("E11", m11_no_cs)
    assert "cold_start_diagnostics" not in m11_no_cs
    assert "cold_start_max_ratio=" not in str(m11_no_cs.get("notes", ""))
    e11_meta_p.write_text(json.dumps(m11_no_cs, indent=2), encoding="utf-8")

    loaded_no_rc = train_mod._try_load_cached_meta(
        e11_meta_p,
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        expected_exp_id="E11",
        expected_model_name=str(m11_no_cs["model_name"]),
        expected_eval_context_sha256=str(m11_no_cs["eval_context_sha256"]),
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        weight_window_days=weight_window_days,
        rescore_context=None,
    )
    assert loaded_no_rc is not None
    assert loaded_no_rc["exp_id"] == "E11"
    assert "cold_start_diagnostics" not in loaded_no_rc
    assert loaded_no_rc["_eval_rescored"] is False

    # 2. Valid rescore_context + forged cold_start_diagnostics (matching WRMSSE scores) -> heals
    forged_cs = copy.deepcopy(fail_cs)
    forged_cs["cold_start_status"] = CheckStatus.PASS.value
    forged_cs["cold_start_ok"] = True
    forged_cs["max_cold_recent_ratio"] = 0.05
    forged_cs["max_unseen_in_train_ratio"] = 0.05
    forged_digest = _compute_cold_start_diagnostics_sha256(forged_cs)
    forged_cs["diagnostics_sha256"] = forged_digest

    m11_forged = json.loads(e11_meta_p.read_text(encoding="utf-8"))
    m11_forged["cold_start_diagnostics"] = forged_cs
    m11_forged["notes"] = _rebuild_rescored_notes("E11", m11_forged)
    assert "0.0500" in str(m11_forged["notes"])
    e11_meta_p.write_text(json.dumps(m11_forged, indent=2), encoding="utf-8")

    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    day_cols = [f"d_{i + 1}" for i in range(env["sales_mat"].shape[1])]
    day_wk = cal_df.set_index("d").loc[day_cols, "wm_yr_wk"].to_numpy(dtype=np.int64)
    verified_e00 = train_mod._resolve_verified_e00_artifact(
        paths.models_dir,
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        weight_window_days=weight_window_days,
    )
    assert verified_e00["status"] == "ok"

    rc: dict[str, Any] = {
        "verified_e00": verified_e00,
        "day_wm_yr_wk": day_wk,
        "models_dir": paths.models_dir,
        "cfg": env["cfg"],
    }
    loaded_healed = train_mod._try_load_cached_meta(
        e11_meta_p,
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        expected_exp_id="E11",
        expected_model_name=str(m11_forged["model_name"]),
        expected_eval_context_sha256=str(m11_forged["eval_context_sha256"]),
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        weight_window_days=weight_window_days,
        rescore_context=rc,
    )
    assert loaded_healed is not None
    assert loaded_healed["_eval_rescored"] is True
    healed_cs = loaded_healed["cold_start_diagnostics"]
    assert healed_cs["cold_start_status"] == CheckStatus.FAIL.value
    assert healed_cs["cold_start_ok"] is False
    assert healed_cs["diagnostics_sha256"] != forged_digest
    assert healed_cs["diagnostics_sha256"] == _compute_cold_start_diagnostics_sha256(healed_cs)
    assert "cold_start_max_ratio=" in str(loaded_healed.get("notes", ""))
    assert "0.0500" not in str(loaded_healed.get("notes", ""))
    assert rc.get("_verified_cs_diag") == healed_cs


def test_pt05_l1_03_direct_eligibility_dependency_consistency_and_prep_ram_status() -> None:
    """Codex checkpoint: direct _compute_model_eligibility dependency & prep RAM status."""
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}

    def _mk_meta(
        eid: str,
        rt_anc: list[str],
        ram_anc: list[str],
        *,
        rt_excess: float | None = None,
        ram_excess: float | None = None,
        cands: list[str] | None = None,
    ) -> dict[str, Any]:
        m = _pt05_base_meta(eid, 10.0, 500.0)
        m["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0, rt_anc, 10.0, exp_id=eid)
        m["ram_breakdown"] = _pt05_valid_ram_rb(500.0, 300.0, ram_anc, exp_id=eid)
        if eid == "E10":
            if cands is None:
                m.pop("candidate_names", None)
                m.pop("lofo_weights_per_fold", None)
                m["consensus_weights"] = {"E05_lightgbm_tweedie": 0.5, "E08_xgboost": 0.5}
            else:
                m["candidate_names"] = cands
                w = [1.0 / len(cands)] * len(cands)
                m["lofo_weights_per_fold"] = [w, w]
                m["consensus_weights"] = {c: 1.0 / len(cands) for c in cands}
        if rt_excess is not None:
            m["runtime_breakdown"]["observed_cv_runtime_sec"] = rt_excess
            m["runtime_breakdown"]["cv_reproduction_runtime_sec"] = rt_excess
        if ram_excess is not None:
            m["ram_breakdown"]["observed_cv_peak_ram_mb"] = ram_excess
            m["ram_breakdown"]["cv_reproduction_peak_ram_mb"] = ram_excess
        return m

    # 1. E12 / E13 with wrong nonempty participating_cv_ancestors=["E05"] instead of ["E08"]
    for eid in ("E12", "E13"):
        el_bad = _compute_model_eligibility(
            eid, _mk_meta(eid, ["E05"], ["E05"]), thresholds, n_folds=2
        )
        assert el_bad["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
        assert el_bad["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
        assert el_bad["model_eligibility"] == "PROVISIONAL_UNMEASURED"

        el_ex = _compute_model_eligibility(
            eid,
            _mk_meta(eid, ["E05"], ["E05"], rt_excess=2800.0, ram_excess=26000.0),
            thresholds,
            n_folds=2,
        )
        assert el_ex["statuses"]["runtime"] == CheckStatus.FAIL.value
        assert el_ex["statuses"]["ram"] == CheckStatus.FAIL.value
        assert el_ex["model_eligibility"] == "INELIGIBLE"

    # 2. E10 with mismatched runtime ["E08"] vs RAM ["E05"] (with and without candidate_names)
    for cands in (["E08_xgboost"], None):
        el_mm = _compute_model_eligibility(
            "E10", _mk_meta("E10", ["E08"], ["E05"], cands=cands), thresholds, n_folds=2
        )
        assert el_mm["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
        assert el_mm["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
        assert el_mm["model_eligibility"] == "PROVISIONAL_UNMEASURED"

        el_mm_ex = _compute_model_eligibility(
            "E10",
            _mk_meta(
                "E10", ["E08"], ["E05"], rt_excess=2800.0, ram_excess=26000.0, cands=cands
            ),
            thresholds,
            n_folds=2,
        )
        assert el_mm_ex["statuses"]["runtime"] == CheckStatus.FAIL.value
        assert el_mm_ex["statuses"]["ram"] == CheckStatus.FAIL.value
        assert el_mm_ex["model_eligibility"] == "INELIGIBLE"

    # 3. shared_prep_ram_status="unavailable" with stale numeric shared_prep_peak_ram_mb
    m_prep_unavail = _mk_meta("E08", [], [])
    m_prep_unavail["ram_breakdown"].update(
        shared_prep_ram_status="unavailable",
        shared_prep_peak_ram_mb=300.0,
        cv_reproduction_peak_ram_mb=500.0,
        observed_cv_peak_ram_mb=500.0,
        ram_status="measured",
    )
    el_prep_unavail = _compute_model_eligibility("E08", m_prep_unavail, thresholds, n_folds=2)
    assert el_prep_unavail["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert el_prep_unavail["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    m_prep_ex = _mk_meta("E08", [], [])
    m_prep_ex["ram_breakdown"].update(
        shared_prep_ram_status="unavailable",
        shared_prep_peak_ram_mb=300.0,
        cv_reproduction_peak_ram_mb=26000.0,
        observed_cv_peak_ram_mb=26000.0,
        ram_status="measured",
    )
    el_prep_ex = _compute_model_eligibility("E08", m_prep_ex, thresholds, n_folds=2)
    assert el_prep_ex["statuses"]["ram"] == CheckStatus.FAIL.value
    assert el_prep_ex["model_eligibility"] == "INELIGIBLE"

    # 4. Complete valid controls -> PASS / ELIGIBLE
    for eid, anc, cands in (
        ("E12", ["E08"], None),
        ("E10", ["E05", "E08"], ["E05_lightgbm_tweedie", "E08_xgboost"]),
        ("E08", [], None),
    ):
        el_ok = _compute_model_eligibility(
            eid, _mk_meta(eid, anc, anc, cands=cands), thresholds, n_folds=2
        )
        assert el_ok["statuses"]["runtime"] == CheckStatus.PASS.value
        assert el_ok["statuses"]["ram"] == CheckStatus.PASS.value
        assert el_ok["model_eligibility"] == "ELIGIBLE"


# ---------------------------------------------------------------------------
# Part 05 Post-Audit Remediation Round 2 Regressions (PT05-L2-01..06)
# ---------------------------------------------------------------------------


def _pt05_l2_build_invalid_oof(
    kind: str, template_shape: tuple[int, int, int]
) -> np.ndarray:
    if kind == "nan":
        arr = np.ones(template_shape, dtype=np.float32)
        arr[0, 0, 0] = np.nan
        return arr
    if kind == "neg_inf":
        arr = np.ones(template_shape, dtype=np.float32)
        arr[1, 0, 0] = -np.inf
        return arr
    if kind == "neg_val":
        arr = np.ones(template_shape, dtype=np.float32)
        arr[0, 0, 0] = -0.1
        return arr
    if kind == "wrong_shape":
        return np.ones(
            (template_shape[0], template_shape[1], template_shape[2] + 1),
            dtype=np.float32,
        )
    if kind == "bool_dtype":
        return np.ones(template_shape, dtype=bool)
    raise ValueError(f"Unknown invalid OOF kind: {kind}")


def test_pt05_l2_01_cache_hit_prep_valid_false_never_heals_and_ram_symmetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PT05-L2-01: prep_valid=False never self-heals on cache hit; RAM exceedance symmetry."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_l2_01")
    _pt05_enable_cold_start_series0(env)
    w05, w08 = _pt05_make_e08_better_than_e05(env)
    assert w08 < w05
    paths = env["paths"]
    fit_hashes = _pt05_sync_cached_resources(
        env, prep_rt=42.0, step_rt_by_exp={"E05": 100.0, "E08": 200.0}
    )
    e08_p = paths.models_dir / "e08_xgboost_meta.json"
    tampered_base = json.loads(e08_p.read_text(encoding="utf-8"))
    tampered_base["runtime_breakdown"]["prep_valid"] = False
    tampered_base["runtime_breakdown"]["shared_prep_time_sec"] = 15.0
    tampered_base["runtime_breakdown"]["runtime_status"] = "not_measured"
    tampered_base["runtime_breakdown"]["cv_reproduction_runtime_sec"] = None
    tampered_text = json.dumps(tampered_base, indent=2)

    orig_perf = train_mod.time.perf_counter
    orig_s2 = train_mod.load_stage2_raw_tables
    clk = {"dt": 0.0}
    sales_csv_p = paths.raw_data_dir / "sales_train_validation.csv"
    fold1_val_cols = [f"d_{int(i) + 1}" for i in env["fold_splits"][-1]["val_idx"]]

    with monkeypatch.context() as mp:
        for fn in (
            "run_lgbm_experiment",
            "run_xgboost_experiment",
            "run_e12_l9_reconciliation",
        ):
            mp.setattr(
                train_mod,
                fn,
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("0 refits required")),
            )
        mp.setattr(train_mod.time, "perf_counter", lambda: orig_perf() + clk["dt"])

        # 1. Lifecycle across faster_prep, slower_prep, threshold_only_51200,
        #    metrics_only_rescore, subsequent_cache_hit -> never heals
        prev_w05: float | None = None
        steps = [
            ("faster_prep", env["cfg"], 0.0, True, False),
            ("slower_prep", env["cfg"], 120.0, True, False),
            (
                "threshold_only_51200",
                {
                    **copy.deepcopy(env["cfg"]),
                    "satisficing_thresholds": {
                        **env["cfg"]["satisficing_thresholds"],
                        "max_ram_mb": 51200.0,
                    },
                },
                0.0,
                True,
                False,
            ),
            ("metrics_only_rescore", env["cfg"], 0.0, True, True),
            ("subsequent_cache_hit", env["cfg"], 0.0, False, False),
        ]
        for step_name, step_cfg, extra_dt, reset_tampered, mutate_labels in steps:
            if reset_tampered:
                e08_p.write_text(tampered_text, encoding="utf-8")
            if mutate_labels:
                sdf = pd.read_csv(sales_csv_p)
                sdf.loc[sdf.index[1:], fold1_val_cols] = (
                    sdf.loc[sdf.index[1:], fold1_val_cols].astype(float) + 2.0
                )
                sdf.to_csv(sales_csv_p, index=False)
            mp.setattr(
                train_mod,
                "load_stage2_raw_tables",
                lambda *a, _d=extra_dt, **kw: (
                    clk.__setitem__("dt", clk["dt"] + _d),
                    orig_s2(*a, **kw),
                )[1],
            )
            out_s = run_stage4_suite(
                config=step_cfg, paths=paths, experiments=["E05", "E08"]
            )
            el08 = out_s["eligibility_summary"]["E08"]
            disk08 = json.loads(e08_p.read_text(encoding="utf-8"))
            assert out_s["experiments"]["E08"]["fit_context_sha256"] == fit_hashes["E08"], step_name
            assert el08["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value, step_name
            assert el08["model_eligibility"] == "PROVISIONAL_UNMEASURED", step_name
            assert out_s["best_eligible_exp_id"] == "E05", step_name
            assert disk08["runtime_breakdown"]["prep_valid"] is False, step_name
            assert disk08["runtime_breakdown"]["shared_prep_time_sec"] is None, step_name
            assert disk08["model_eligibility"] == "PROVISIONAL_UNMEASURED", step_name
            if mutate_labels and prev_w05 is not None:
                assert float(out_s["experiments"]["E05"]["val_wrmsse_mean"]) != prev_w05
            prev_w05 = float(out_s["experiments"]["E05"]["val_wrmsse_mean"])

        # 2. (prep_valid=False, shared_prep_time_sec=2800.0 > 2700.0) -> FAIL / INELIGIBLE
        m_ex = json.loads(tampered_text)
        m_ex["runtime_breakdown"]["shared_prep_time_sec"] = 2800.0
        e08_p.write_text(json.dumps(m_ex, indent=2), encoding="utf-8")
        out_ex = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert out_ex["eligibility_summary"]["E08"]["statuses"]["runtime"] == CheckStatus.FAIL.value
        assert out_ex["eligibility_summary"]["E08"]["model_eligibility"] == "INELIGIBLE"
        assert out_ex["best_eligible_exp_id"] == "E05"

        # 3. (prep_valid=False, shared_prep_time_sec=-5.0) -> INVALID / INELIGIBLE
        m_inv = json.loads(tampered_text)
        m_inv["runtime_breakdown"]["shared_prep_time_sec"] = -5.0
        e08_p.write_text(json.dumps(m_inv, indent=2), encoding="utf-8")
        out_inv = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert (
            out_inv["eligibility_summary"]["E08"]["statuses"]["runtime"]
            == CheckStatus.INVALID.value
        )
        assert out_inv["eligibility_summary"]["E08"]["model_eligibility"] == "INELIGIBLE"
        assert out_inv["best_eligible_exp_id"] == "E05"

        # 4. Positive controls: (prep_valid=True, 0.0) and omitted prep_valid -> PASS / ELIGIBLE
        m_zero = json.loads(tampered_text)
        m_zero["runtime_breakdown"] = _pt05_valid_rt_rb(
            200.0, 0.0, origin="preserved_from_original_fit"
        )
        m_zero["runtime_breakdown"]["prep_valid"] = True
        e08_p.write_text(json.dumps(m_zero, indent=2), encoding="utf-8")
        mp.setattr(
            train_mod,
            "load_stage2_raw_tables",
            lambda *a, **kw: (clk.__setitem__("dt", clk["dt"] + 90.0), orig_s2(*a, **kw))[1],
        )
        out_zero = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert (
            out_zero["eligibility_summary"]["E08"]["statuses"]["runtime"]
            == CheckStatus.PASS.value
        )
        assert out_zero["eligibility_summary"]["E08"]["model_eligibility"] == "ELIGIBLE"
        assert out_zero["experiments"]["E08"]["runtime_breakdown"]["shared_prep_time_sec"] == 0.0
        assert out_zero["best_eligible_exp_id"] == "E08"

        m_omit = json.loads(tampered_text)
        m_omit["runtime_breakdown"] = _pt05_valid_rt_rb(
            200.0, 42.0, origin="preserved_from_original_fit"
        )
        m_omit["runtime_breakdown"].pop("prep_valid", None)
        e08_p.write_text(json.dumps(m_omit, indent=2), encoding="utf-8")
        out_omit = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert (
            out_omit["eligibility_summary"]["E08"]["statuses"]["runtime"]
            == CheckStatus.PASS.value
        )
        assert out_omit["eligibility_summary"]["E08"]["model_eligibility"] == "ELIGIBLE"
        assert out_omit["experiments"]["E08"]["runtime_breakdown"]["shared_prep_time_sec"] == 42.0

        # 5. RAM symmetry check on run_stage4_suite (train.py:17001-17028):
        #    shared_prep_ram_status="unavailable" + 300.0 -> NOT_MEASURED;
        #    shared_prep_ram_status="unavailable" + 26000.0 (> 24576.0) -> FAIL / INELIGIBLE
        m_ram_u = json.loads(e08_p.read_text(encoding="utf-8"))
        m_ram_u["ram_breakdown"].update(
            shared_prep_ram_status="unavailable",
            shared_prep_peak_ram_mb=300.0,
            ram_status="not_measured",
            cv_reproduction_peak_ram_mb=None,
            observed_cv_peak_ram_mb=500.0,
        )
        e08_p.write_text(json.dumps(m_ram_u, indent=2), encoding="utf-8")
        out_ram_u = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert (
            out_ram_u["eligibility_summary"]["E08"]["statuses"]["ram"]
            == CheckStatus.NOT_MEASURED.value
        )
        assert (
            out_ram_u["eligibility_summary"]["E08"]["model_eligibility"]
            == "PROVISIONAL_UNMEASURED"
        )

        m_ram_ex = json.loads(e08_p.read_text(encoding="utf-8"))
        m_ram_ex["ram_breakdown"].update(
            shared_prep_ram_status="unavailable",
            shared_prep_peak_ram_mb=26000.0,
            ram_status="not_measured",
            cv_reproduction_peak_ram_mb=None,
            observed_cv_peak_ram_mb=500.0,
        )
        e08_p.write_text(json.dumps(m_ram_ex, indent=2), encoding="utf-8")
        out_ram_ex = run_stage4_suite(
            config=env["cfg"], paths=paths, experiments=["E05", "E08"]
        )
        assert (
            out_ram_ex["eligibility_summary"]["E08"]["statuses"]["ram"]
            == CheckStatus.FAIL.value
        )
        assert out_ram_ex["eligibility_summary"]["E08"]["model_eligibility"] == "INELIGIBLE"


def test_pt05_l2_02_stale_breakdown_unmeasured_status_and_eff_io(tmp_path: Path) -> None:
    """PT05-L2-02 (M1): stale breakdown unmeasured status & eff_io_rt / eff_ram_io usage."""
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}

    # (a) Valid stale breakdown (all original components measured) -> PASS / ELIGIBLE
    m_a = _pt05_base_meta("E05", 100.0, 512.0)
    m_a["runtime_breakdown"] = _pt05_valid_rt_rb(100.0, 20.0)
    m_a["runtime_breakdown"]["cv_reproduction_runtime_sec"] = 50.0  # stale (< 100+20)
    m_a["ram_breakdown"] = _pt05_valid_ram_rb(512.0, 256.0)
    m_a["ram_breakdown"]["cv_reproduction_peak_ram_mb"] = 100.0  # stale (< 512)
    el_a = _compute_model_eligibility("E05", m_a, thresholds, n_folds=2)
    assert el_a["statuses"]["runtime"] == CheckStatus.PASS.value
    assert el_a["statuses"]["ram"] == CheckStatus.PASS.value
    assert el_a["model_eligibility"] == "ELIGIBLE"

    # (b1) Stale rb["runtime_status"] == "not_measured" & ram_b["ram_status"] == "not_measured"
    m_b1_rt = copy.deepcopy(m_a)
    m_b1_rt["runtime_breakdown"]["runtime_status"] = "not_measured"
    el_b1_rt = _compute_model_eligibility("E05", m_b1_rt, thresholds, n_folds=2)
    assert el_b1_rt["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert el_b1_rt["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    m_b1_ram = copy.deepcopy(m_a)
    m_b1_ram["ram_breakdown"]["ram_status"] = "not_measured"
    el_b1_ram = _compute_model_eligibility("E05", m_b1_ram, thresholds, n_folds=2)
    assert el_b1_ram["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert el_b1_ram["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    # (c) Top-level not_measured overrides rb="measured" / ram_b="measured"
    m_c_rt = _pt05_base_meta("E05", 100.0, 512.0)
    m_c_rt["runtime_status"] = "not_measured"
    m_c_rt["runtime_breakdown"] = _pt05_valid_rt_rb(100.0, 20.0)
    el_c_rt = _compute_model_eligibility("E05", m_c_rt, thresholds, n_folds=2)
    assert el_c_rt["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert el_c_rt["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    m_c_ram = _pt05_base_meta("E05", 100.0, 512.0)
    m_c_ram["ram_status"] = "not_measured"
    m_c_ram["ram_breakdown"] = _pt05_valid_ram_rb(512.0, 256.0)
    el_c_ram = _compute_model_eligibility("E05", m_c_ram, thresholds, n_folds=2)
    assert el_c_ram["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert el_c_ram["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    # (d) obs_max > threshold -> FAIL / INELIGIBLE even when not_measured
    m_d_rt = copy.deepcopy(m_b1_rt)
    m_d_rt["runtime_breakdown"]["observed_cv_runtime_sec"] = 2800.0
    el_d_rt = _compute_model_eligibility("E05", m_d_rt, thresholds, n_folds=2)
    assert el_d_rt["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert el_d_rt["model_eligibility"] == "INELIGIBLE"

    m_d_ram = copy.deepcopy(m_b1_ram)
    m_d_ram["ram_breakdown"]["observed_cv_peak_ram_mb"] = 26000.0
    el_d_ram = _compute_model_eligibility("E05", m_d_ram, thresholds, n_folds=2)
    assert el_d_ram["statuses"]["ram"] == CheckStatus.FAIL.value
    assert el_d_ram["model_eligibility"] == "INELIGIBLE"

    # (e) Stale non-DAG with top-level required_oof_io_* uses eff_io_rt / eff_ram_io
    m_e = _pt05_base_meta("E05", 1000.0, 512.0)
    m_e["required_oof_io_runtime_sec"] = 800.0
    m_e["required_oof_io_peak_ram_mb"] = 25000.0
    m_e["required_oof_io_ram_status"] = "measured"
    m_e["runtime_breakdown"] = _pt05_valid_rt_rb(1000.0, 1000.0)
    m_e["runtime_breakdown"]["cv_reproduction_runtime_sec"] = 500.0
    m_e["ram_breakdown"] = _pt05_valid_ram_rb(512.0, 300.0)
    m_e["ram_breakdown"]["cv_reproduction_peak_ram_mb"] = 100.0
    el_e = _compute_model_eligibility("E05", m_e, thresholds, n_folds=2)
    assert el_e["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert el_e["statuses"]["ram"] == CheckStatus.FAIL.value
    assert el_e["model_eligibility"] == "INELIGIBLE"

    # run_stage4_suite path: stale rb with top-level valid measurements stays consistent
    env = _build_full_valid_stage4_cache(tmp_path / "ws_l2_02")
    _pt05_enable_cold_start_series0(env)
    _pt05_sync_cached_resources(
        env, prep_rt=20.0, step_rt_by_exp={"E05": 100.0}, step_ram_by_exp={"E05": 512.0}
    )
    e05_p = env["paths"].models_dir / "e05_lightgbm_tweedie_meta.json"
    d05 = json.loads(e05_p.read_text(encoding="utf-8"))
    d05["runtime_breakdown"]["cv_reproduction_runtime_sec"] = 1.0
    d05["runtime_breakdown"]["runtime_status"] = "not_measured"
    d05["ram_breakdown"]["cv_reproduction_peak_ram_mb"] = 10.0
    d05["ram_breakdown"]["ram_status"] = "not_measured"
    e05_p.write_text(json.dumps(d05, indent=2), encoding="utf-8")
    out_s4 = run_stage4_suite(config=env["cfg"], paths=env["paths"], experiments=["E05"])
    assert out_s4["eligibility_summary"]["E05"]["statuses"]["runtime"] == CheckStatus.PASS.value
    assert out_s4["eligibility_summary"]["E05"]["statuses"]["ram"] == CheckStatus.PASS.value


@pytest.mark.parametrize(
    "bad_kind", ["nan", "neg_inf", "neg_val", "wrong_shape", "bool_dtype"]
)
def test_pt05_l2_03_direct_invalid_baseline_oof_e10_e12(
    tmp_path: Path,
    bad_kind: str,
) -> None:
    """PT05-L2-03: direct invalid baseline_oof emits INVALID cold_start_diagnostics (E10, E12)."""
    env = _build_two_fold_lgbm_env(tmp_path / f"ws_l2_03_{bad_kind}")
    n_f = len(env["fold_splits"])
    n_s = env["sales_mat"].shape[0]
    horizon = len(env["fold_splits"][0]["val_idx"])
    oof_shape = (n_f, n_s, horizon)
    cand_a = np.ones(oof_shape, dtype=np.float32) * 1.5
    cand_b = np.ones(oof_shape, dtype=np.float32) * 2.5
    valid_base = np.ones(oof_shape, dtype=np.float32)
    bad_base = _pt05_l2_build_invalid_oof(bad_kind, oof_shape)

    cfg_fast = copy.deepcopy(env["cfg"])
    cfg_fast["stage4"]["ensemble"] = {
        "n_random_starts": 2,
        "max_opt_iter": 10,
        "check_reconciliation": True,
        "calibration_bounds": [0.9, 1.1],
    }
    cfg_fast["stage4"]["e11_e13"] = {
        "l9_dataset": {"stride": 2, "min_origin": 20, "clip_bounds": [0.75, 1.25]},
        "l9_lgbm": {"n_estimators": 2, "early_stopping_rounds": 1},
    }
    thresholds = dict(cfg_fast["satisficing_thresholds"])
    dw = env["store"].day_wm_yr_wk

    # Baseline (baseline_oof=None without E00 on disk) + positive control + invalid baseline_oof
    for eid in ("E10", "E12"):
        p_none = M5Paths.from_root(tmp_path / f"{eid}_{bad_kind}_none")
        p_pos = M5Paths.from_root(tmp_path / f"{eid}_{bad_kind}_pos")
        p_bad = M5Paths.from_root(tmp_path / f"{eid}_{bad_kind}_bad")
        if eid == "E10":
            res_none = train_mod.run_e10_oof_blend_and_reconciliation(
                candidate_oofs={"E05_lgbm": cand_a, "E08_xgb": cand_b},
                sales_val_df=env["sales_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_none,
                best_single_wrmsse=1.0,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=None,
            )
            res_pos = train_mod.run_e10_oof_blend_and_reconciliation(
                candidate_oofs={"E05_lgbm": cand_a, "E08_xgb": cand_b},
                sales_val_df=env["sales_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_pos,
                best_single_wrmsse=1.0,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=valid_base,
            )
            res_bad = train_mod.run_e10_oof_blend_and_reconciliation(
                candidate_oofs={"E05_lgbm": cand_a, "E08_xgb": cand_b},
                sales_val_df=env["sales_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_bad,
                best_single_wrmsse=1.0,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=bad_base,
            )
        else:
            res_none = run_e12_l9_reconciliation(
                base_oof=cand_a,
                sales_val_df=env["sales_df"],
                calendar_df=env["cal_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                day_cols=env["day_cols"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_none,
                reference_wrmsse=1.0,
                save_models=False,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=None,
            )
            res_pos = run_e12_l9_reconciliation(
                base_oof=cand_a,
                sales_val_df=env["sales_df"],
                calendar_df=env["cal_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                day_cols=env["day_cols"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_pos,
                reference_wrmsse=1.0,
                save_models=False,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=valid_base,
            )
            res_bad = run_e12_l9_reconciliation(
                base_oof=cand_a,
                sales_val_df=env["sales_df"],
                calendar_df=env["cal_df"],
                sales_mat=env["sales_mat"],
                price_mat=env["price_mat"],
                day_cols=env["day_cols"],
                evaluator=env["ev"],
                fold_splits=env["fold_splits"],
                cfg=cfg_fast,
                paths=p_bad,
                reference_wrmsse=1.0,
                save_models=False,
                log_to_csv=False,
                day_wm_yr_wk=dw,
                baseline_oof=bad_base,
            )

        assert res_none.get("cold_start_diagnostics") is None
        assert res_pos.get("cold_start_diagnostics") is not None
        cs_bad = res_bad.get("cold_start_diagnostics")
        assert isinstance(cs_bad, dict)
        assert cs_bad["cold_start_status"] == CheckStatus.INVALID.value
        assert cs_bad["cold_start_ok"] is False
        assert cs_bad["reason"] == "invalid_baseline_oof"
        assert cs_bad["max_cold_recent_ratio"] is None
        assert cs_bad["max_unseen_in_train_ratio"] is None
        assert "cold_start_max_ratio=N/A/N/A (INVALID)" in str(res_bad["notes"])

        oof_none = np.load(res_none["oof_path"], allow_pickle=False)
        oof_bad = np.load(res_bad["oof_path"], allow_pickle=False)
        assert float(np.max(np.abs(oof_bad - oof_none))) == 0.0
        assert float(res_bad["val_wrmsse_mean"]) == pytest.approx(
            float(res_none["val_wrmsse_mean"]), abs=1e-12
        )

        el_bad = _assess_experiment_eligibility(
            eid,
            copy.deepcopy(res_bad),
            thresholds,
            baseline_oof=bad_base,
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            day_wm_yr_wk=dw,
            fold_splits=env["fold_splits"],
        )
        assert el_bad["statuses"]["cold_start"] == CheckStatus.INVALID.value
        assert el_bad["model_eligibility"] == "INELIGIBLE"


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch ('torch') is required for E13")
@pytest.mark.parametrize(
    "bad_kind", ["nan", "neg_inf", "neg_val", "wrong_shape", "bool_dtype"]
)
def test_pt05_l2_03_direct_invalid_baseline_oof_e13(
    tmp_path: Path,
    bad_kind: str,
) -> None:
    """PT05-L2-03: direct invalid baseline_oof emits INVALID cold_start_diagnostics on E13."""
    _ = pytest.importorskip("torch")
    env = _build_two_fold_lgbm_env(tmp_path / f"ws_l2_03_e13_{bad_kind}")
    n_f = len(env["fold_splits"])
    n_s = env["sales_mat"].shape[0]
    horizon = len(env["fold_splits"][0]["val_idx"])
    oof_shape = (n_f, n_s, horizon)
    base_oof_in = np.ones(oof_shape, dtype=np.float32)
    valid_base = np.ones(oof_shape, dtype=np.float32)
    bad_base = _pt05_l2_build_invalid_oof(bad_kind, oof_shape)

    cfg_e13 = copy.deepcopy(env["cfg"])
    cfg_e13["stage4"]["e11_e13"] = {
        "l9_dataset": {"stride": 2, "min_origin": 20, "clip_bounds": [0.75, 1.25]},
        "e13_mlp": {
            "hidden_dim": 16,
            "dropout": 0.0,
            "max_epochs": 2,
            "batch_size": 32,
            "lr": 1e-3,
            "patience": 2,
            "prefer_gpu": False,
        },
    }
    thresholds = dict(cfg_e13["satisficing_thresholds"])
    dw = env["store"].day_wm_yr_wk

    res_none = run_e13_mlp_l9_reconciliation(
        base_oof=base_oof_in,
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg_e13,
        paths=M5Paths.from_root(tmp_path / f"e13_{bad_kind}_none"),
        reference_wrmsse=1.0,
        save_models=True,
        log_to_csv=False,
        day_wm_yr_wk=dw,
        baseline_oof=None,
    )
    res_pos = run_e13_mlp_l9_reconciliation(
        base_oof=base_oof_in,
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg_e13,
        paths=M5Paths.from_root(tmp_path / f"e13_{bad_kind}_pos"),
        reference_wrmsse=1.0,
        save_models=True,
        log_to_csv=False,
        day_wm_yr_wk=dw,
        baseline_oof=valid_base,
    )
    res_bad = run_e13_mlp_l9_reconciliation(
        base_oof=base_oof_in,
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg_e13,
        paths=M5Paths.from_root(tmp_path / f"e13_{bad_kind}_bad"),
        reference_wrmsse=1.0,
        save_models=True,
        log_to_csv=False,
        day_wm_yr_wk=dw,
        baseline_oof=bad_base,
    )

    assert res_none.get("cold_start_diagnostics") is None
    assert res_pos.get("cold_start_diagnostics") is not None
    cs_bad = res_bad.get("cold_start_diagnostics")
    assert isinstance(cs_bad, dict)
    assert cs_bad["cold_start_status"] == CheckStatus.INVALID.value
    assert cs_bad["cold_start_ok"] is False
    assert cs_bad["reason"] == "invalid_baseline_oof"
    assert "cold_start_max_ratio=N/A/N/A (INVALID)" in str(res_bad["notes"])
    assert float(
        np.max(
            np.abs(
                np.load(res_bad["oof_path"], allow_pickle=False)
                - np.load(res_none["oof_path"], allow_pickle=False)
            )
        )
    ) == 0.0
    assert float(res_bad["val_wrmsse_mean"]) == pytest.approx(
        float(res_none["val_wrmsse_mean"]), abs=1e-12
    )
    el_bad = _assess_experiment_eligibility(
        "E13",
        copy.deepcopy(res_bad),
        thresholds,
        baseline_oof=bad_base,
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_wm_yr_wk=dw,
        fold_splits=env["fold_splits"],
    )
    assert el_bad["statuses"]["cold_start"] == CheckStatus.INVALID.value
    assert el_bad["model_eligibility"] == "INELIGIBLE"


def test_pt05_l2_04_within_session_cs_reuse_and_strict_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PT05-L2-04: within-session cold-start reuse, 0 dup E11 calls, strict binding."""
    env = _build_full_valid_stage4_cache(tmp_path / "ws_l2_04")
    _pt05_enable_cold_start_series0(env)
    paths = env["paths"]
    _pt05_sync_cached_resources(env)
    out_seed = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
    e11_meta = copy.deepcopy(out_seed["experiments"]["E11"])
    e11_oof_p = paths.models_dir / str(e11_meta["oof_path"])
    e11_oof = np.load(e11_oof_p, allow_pickle=False)

    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    day_cols = [f"d_{i + 1}" for i in range(env["sales_mat"].shape[1])]
    day_wk = cal_df.set_index("d").loc[day_cols, "wm_yr_wk"].to_numpy(dtype=np.int64)
    thresholds = dict(env["cfg"]["satisficing_thresholds"])
    rw_cfg, mr_cfg, _ = train_mod._resolve_cold_start_config(thresholds)
    verified_e00 = train_mod._resolve_verified_e00_artifact(
        paths.models_dir,
        evaluator=env["evaluator"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        fold_splits=env["fold_splits"],
        cfg=env["cfg"],
        weight_window_days=int(env["cfg"]["cv"]["weight_window_days"]),
    )
    assert verified_e00["status"] == "ok"
    cs_ctx_sha = train_mod._compute_cold_start_eval_context_sha256(
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_wm_yr_wk=day_wk,
        fold_splits=env["fold_splits"],
        sku_order_sha256=env["evaluator"].sku_order_sha256,
        hierarchy_sha256=env["evaluator"].hierarchy_sha256,
        e00_eval_context_sha256=verified_e00.get("eval_context_sha256"),
        seasonality=verified_e00.get("seasonality"),
        recent_weeks=rw_cfg,
        max_ratio=mr_cfg,
    )
    verified_cs = copy.deepcopy(e11_meta["cold_start_diagnostics"])
    verified_cs["cold_start_eval_context_sha256"] = cs_ctx_sha
    verified_cs["diagnostics_sha256"] = _compute_cold_start_diagnostics_sha256(verified_cs)

    orig_eval_cs = train_mod.evaluate_cold_start_bound
    calls = {"n": 0}

    def _spy_eval_cs(*a: Any, **kw: Any) -> dict[str, Any]:
        oof_arg = a[0] if a else kw.get("oof_preds")
        if oof_arg is not None and np.array_equal(oof_arg, e11_oof):
            calls["n"] += 1
        return orig_eval_cs(*a, **kw)

    # Baseline direct evaluation without verified_cold_start_eval
    el_ref = _assess_experiment_eligibility(
        "E11",
        copy.deepcopy(e11_meta),
        thresholds,
        baseline_oof=verified_e00["oof_arr"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_wm_yr_wk=day_wk,
        fold_splits=env["fold_splits"],
        models_dir=paths.models_dir,
        verified_e00=verified_e00,
        verified_oof_arr=e11_oof,
        verified_cold_start_eval=None,
        cold_start_eval_ctx_sha256=cs_ctx_sha,
        evaluator=env["evaluator"],
        cfg=env["cfg"],
    )

    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "evaluate_cold_start_bound", _spy_eval_cs)

        # 1. Direct reuse -> 0 calls and identical output
        calls["n"] = 0
        el_reused = _assess_experiment_eligibility(
            "E11",
            copy.deepcopy(e11_meta),
            thresholds,
            baseline_oof=verified_e00["oof_arr"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            day_wm_yr_wk=day_wk,
            fold_splits=env["fold_splits"],
            models_dir=paths.models_dir,
            verified_e00=verified_e00,
            verified_oof_arr=e11_oof,
            verified_cold_start_eval=copy.deepcopy(verified_cs),
            cold_start_eval_ctx_sha256=cs_ctx_sha,
            evaluator=env["evaluator"],
            cfg=env["cfg"],
        )
        assert calls["n"] == 0
        assert el_reused["model_eligibility"] == el_ref["model_eligibility"] == "ELIGIBLE"
        assert el_reused["statuses"] == el_ref["statuses"]

        # 2. Cached run_stage4_suite(experiments=["E11"]) -> 1 call (_try_load_cached_meta), 0 dup
        calls["n"] = 0
        out_cached = run_stage4_suite(config=env["cfg"], paths=paths, experiments=["E11"])
        assert calls["n"] == 1
        assert out_cached["eligibility_summary"]["E11"]["model_eligibility"] == "ELIGIBLE"
        assert out_cached["best_eligible_exp_id"] == "E11"
        assert float(out_cached["experiments"]["E11"]["val_wrmsse_mean"]) == pytest.approx(
            float(out_seed["experiments"]["E11"]["val_wrmsse_mean"]), abs=1e-12
        )

        # 3. Negative controls: every mismatch MUST miss & recompute (calls["n"] >= 1)
        def _resign(cs_d: dict[str, Any]) -> dict[str, Any]:
            out = copy.deepcopy(cs_d)
            out["diagnostics_sha256"] = _compute_cold_start_diagnostics_sha256(out)
            return out

        def _expect_miss(
            *,
            meta_mod: dict[str, Any] | None = None,
            cs_mod: dict[str, Any] | None = None,
            e00_mod: dict[str, Any] | None = None,
            s_mat: np.ndarray | None = None,
            p_mat: np.ndarray | None = None,
            dw_arg: np.ndarray | None = None,
            fs_arg: list[dict[str, Any]] | None = None,
            ctx_sha_arg: str | None = cs_ctx_sha,
            base_oof_arg: np.ndarray | None = verified_e00["oof_arr"],
        ) -> None:
            calls["n"] = 0
            _assess_experiment_eligibility(
                "E11",
                copy.deepcopy(meta_mod if meta_mod is not None else e11_meta),
                thresholds,
                baseline_oof=base_oof_arg,
                sales_mat=s_mat if s_mat is not None else env["sales_mat"],
                price_mat=p_mat if p_mat is not None else env["price_mat"],
                day_wm_yr_wk=dw_arg if dw_arg is not None else day_wk,
                fold_splits=fs_arg if fs_arg is not None else env["fold_splits"],
                models_dir=paths.models_dir,
                verified_e00=e00_mod if e00_mod is not None else verified_e00,
                verified_oof_arr=e11_oof,
                verified_cold_start_eval=copy.deepcopy(
                    cs_mod if cs_mod is not None else verified_cs
                ),
                cold_start_eval_ctx_sha256=ctx_sha_arg,
                evaluator=env["evaluator"],
                cfg=env["cfg"],
            )
            assert calls["n"] >= 1

        # Mutated verified_cs metadata fields
        for k, val in (
            ("recent_weeks_threshold", rw_cfg + 1),
            ("max_allowed_ratio", mr_cfg + 0.5),
            ("candidate_exp_id", "E08"),
            ("candidate_oof_sha256", "1" * 64),
            ("e00_oof_sha256", "2" * 64),
            ("e00_meta_sha256", "3" * 64),
            ("e00_fit_context_sha256", "4" * 64),
            ("seasonality", 14),
            ("cold_start_protocol_version", "legacy_v0"),
            ("eval_context_sha256", "5" * 64),
        ):
            mut = copy.deepcopy(verified_cs)
            mut[k] = val
            _expect_miss(cs_mod=_resign(mut))

        # Mutated diagnostics_sha256 (invalid digest)
        mut_dsha = copy.deepcopy(verified_cs)
        mut_dsha["diagnostics_sha256"] = "f" * 64
        _expect_miss(cs_mod=mut_dsha)

        # Missing data["oof_sha256"]
        meta_no_sha = copy.deepcopy(e11_meta)
        meta_no_sha.pop("oof_sha256", None)
        _expect_miss(meta_mod=meta_no_sha)

        # Mutated e00_art_ref fields
        for ek, ev in (
            ("oof_sha256", "a" * 64),
            ("meta_sha256", "b" * 64),
            ("fit_context_sha256", "c" * 64),
            ("seasonality", 28),
        ):
            e00_m = dict(verified_e00)
            e00_m[ek] = ev
            _expect_miss(e00_mod=e00_m)

        # Live inputs changed while cold_start_eval_ctx_sha256=None -> MUST detect via live ctx hash
        s_mut = env["sales_mat"].copy()
        s_mut[0, env["fold_splits"][0]["val_idx"][0]] += 3.0
        _expect_miss(s_mat=s_mut, ctx_sha_arg=None)

        p_mut = env["price_mat"].copy()
        p_mut[1, 0] = np.nan
        _expect_miss(p_mat=p_mut, ctx_sha_arg=None)

        dw_mut = day_wk.copy()
        dw_mut[-1] += 1
        _expect_miss(dw_arg=dw_mut, ctx_sha_arg=None)

        fs_mut = copy.deepcopy(env["fold_splits"])
        fs_mut[0]["val_idx"] = fs_mut[0]["val_idx"][:-1]
        _expect_miss(fs_arg=fs_mut, ctx_sha_arg=None)

        # Custom baseline_oof differing from verified_e00["oof_arr"] -> MUST miss & recompute
        custom_base = verified_e00["oof_arr"] + np.float32(5.0)
        _expect_miss(base_oof_arg=custom_base)

        # Forged disk cold_start_diagnostics with self-consistent sha256 (verified_cs=None)
        forged_cs = copy.deepcopy(verified_cs)
        forged_cs["cold_start_status"] = CheckStatus.FAIL.value
        forged_cs["cold_start_ok"] = False
        forged_cs["max_cold_recent_ratio"] = 99.0
        forged_cs["diagnostics_sha256"] = _compute_cold_start_diagnostics_sha256(forged_cs)
        m_forged = copy.deepcopy(e11_meta)
        m_forged["cold_start_diagnostics"] = forged_cs
        calls["n"] = 0
        el_forged = _assess_experiment_eligibility(
            "E11",
            m_forged,
            thresholds,
            baseline_oof=verified_e00["oof_arr"],
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            day_wm_yr_wk=day_wk,
            fold_splits=env["fold_splits"],
            models_dir=paths.models_dir,
            verified_e00=verified_e00,
            verified_oof_arr=e11_oof,
            verified_cold_start_eval=None,
            cold_start_eval_ctx_sha256=cs_ctx_sha,
            evaluator=env["evaluator"],
            cfg=env["cfg"],
        )
        assert calls["n"] >= 1
        assert el_forged["statuses"]["cold_start"] == CheckStatus.PASS.value

        # Cross-session invalid E00 isolation
        calls["n"] = 0
        el_bad_e00 = _assess_experiment_eligibility(
            "E11",
            copy.deepcopy(e11_meta),
            thresholds,
            sales_mat=env["sales_mat"],
            price_mat=env["price_mat"],
            day_wm_yr_wk=day_wk,
            fold_splits=env["fold_splits"],
            models_dir=paths.models_dir,
            verified_e00={"status": "invalid", "reason": "tampered_e00"},
            verified_oof_arr=e11_oof,
            verified_cold_start_eval=copy.deepcopy(verified_cs),
            cold_start_eval_ctx_sha256=cs_ctx_sha,
            evaluator=env["evaluator"],
            cfg=env["cfg"],
        )
        assert calls["n"] == 0
        assert el_bad_e00["statuses"]["cold_start"] == CheckStatus.INVALID.value
        assert el_bad_e00["model_eligibility"] == "INELIGIBLE"


@pytest.mark.parametrize(
    ("cs_status", "cs_ok", "r_rec", "r_uns", "expected_label"),
    [
        ("PASS", True, 0.90, 0.85, "0.9000/0.8500 (PASS<=1.25x)"),
        ("FAIL", False, 1.50, 1.60, "1.5000/1.6000 (FAIL>1.25x)"),
        ("INVALID", False, None, None, "N/A/N/A (INVALID)"),
        ("NOT_MEASURED", False, None, None, "N/A/N/A (NOT_MEASURED)"),
        ("NO_SAMPLES", False, None, None, "N/A/N/A (NO_SAMPLES)"),
    ],
)
@pytest.mark.parametrize("suffix", ["", ", ", " [E00]"])
@pytest.mark.parametrize("prefix", ["", "; "])
def test_pt05_l2_05_format_cold_start_note_tag_matrix(
    cs_status: str,
    cs_ok: bool,
    r_rec: float | None,
    r_uns: float | None,
    expected_label: str,
    suffix: str,
    prefix: str,
) -> None:
    """PT05-L2-05: _format_cold_start_note_tag emits FAIL>{max:.2f}x for all prefix/suffix."""
    diag = {
        "max_cold_recent_ratio": r_rec,
        "max_unseen_in_train_ratio": r_uns,
        "cold_start_ok": cs_ok,
        "cold_start_status": cs_status,
        "max_allowed_ratio": 1.25,
    }
    got = train_mod._format_cold_start_note_tag(diag, prefix=prefix, suffix=suffix)
    assert got == f"{prefix}cold_start_max_ratio={expected_label}{suffix}"
    assert "FAIL<=" not in got
    assert train_mod._format_cold_start_note_tag(None, prefix=prefix, suffix=suffix) == ""
    assert (
        train_mod._format_cold_start_note_tag(
            {"cold_start_ok": False}, prefix=prefix, suffix=suffix
        )
        == ""
    )


def test_pt05_l2_05_live_e10_e12_notes_and_csv_fail_gt(tmp_path: Path) -> None:
    """PT05-L2-05 live check: E10/E12 notes & experiments.csv contain FAIL>0.01x, never FAIL<=."""
    env = _build_two_fold_lgbm_env(tmp_path / "ws_l2_05_live")
    n_f = len(env["fold_splits"])
    n_s = env["sales_mat"].shape[0]
    horizon = len(env["fold_splits"][0]["val_idx"])
    # Make series 0 unseen in Fold 0 train (released at Fold 0 val) with zero unreleased sales
    pm = env["price_mat"].copy()
    sm = env["sales_mat"].copy()
    sdf = env["sales_df"].copy()
    unrel_end = int(env["fold_splits"][0]["train_idx"][-1]) + 1
    pm[0, :unrel_end] = np.nan
    sm[0, :unrel_end] = 0.0
    for dc in env["day_cols"][:unrel_end]:
        sdf.loc[sdf.index[0], dc] = 0.0
    base_oof = np.stack(
        [sm[:, sp["val_idx"]] for sp in env["fold_splits"]], axis=0
    ).astype(np.float32)
    base_oof[:, 0, :] = np.maximum(0.0, base_oof[:, 0, :] - 0.5)
    cand_a = np.ones((n_f, n_s, horizon), dtype=np.float32) * 3.0
    cand_b = np.ones((n_f, n_s, horizon), dtype=np.float32) * 4.0

    cfg = copy.deepcopy(env["cfg"])
    cfg["satisficing_thresholds"]["cold_start_max_ratio"] = 0.01
    cfg["stage4"]["ensemble"] = {
        "n_random_starts": 2,
        "max_opt_iter": 10,
        "check_reconciliation": True,
        "calibration_bounds": [0.9, 1.1],
    }
    cfg["stage4"]["e11_e13"] = {
        "l9_dataset": {"stride": 2, "min_origin": 20, "clip_bounds": [0.75, 1.25]},
        "l9_lgbm": {"n_estimators": 2, "early_stopping_rounds": 1},
    }
    dw = env["store"].day_wm_yr_wk

    res10 = train_mod.run_e10_oof_blend_and_reconciliation(
        candidate_oofs={"E05_lgbm": cand_a, "E08_xgb": cand_b},
        sales_val_df=sdf,
        sales_mat=sm,
        price_mat=pm,
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg,
        paths=env["paths"],
        best_single_wrmsse=1.0,
        log_to_csv=True,
        day_wm_yr_wk=dw,
        baseline_oof=base_oof,
    )
    res12 = run_e12_l9_reconciliation(
        base_oof=cand_a,
        sales_val_df=sdf,
        calendar_df=env["cal_df"],
        sales_mat=sm,
        price_mat=pm,
        day_cols=env["day_cols"],
        evaluator=env["ev"],
        fold_splits=env["fold_splits"],
        cfg=cfg,
        paths=env["paths"],
        reference_wrmsse=1.0,
        save_models=False,
        log_to_csv=True,
        day_wm_yr_wk=dw,
        baseline_oof=base_oof,
    )
    csv_df = pd.read_csv(env["paths"].reports_dir / "experiments.csv")
    for eid, res_obj in (("E10", res10), ("E12", res12)):
        assert res_obj["cold_start_diagnostics"]["cold_start_status"] == CheckStatus.FAIL.value
        assert "(FAIL>0.01x)" in str(res_obj["notes"])
        assert "FAIL<=" not in str(res_obj["notes"])
        row_notes = str(csv_df[csv_df["exp_id"] == eid].iloc[-1]["notes"])
        assert "(FAIL>0.01x)" in row_notes
        assert "FAIL<=" not in row_notes


def test_pt05_l2_06_e10_empty_candidate_tokens_rejected() -> None:
    """PT05-L2-06 (CH_08): empty/whitespace/non-str E10 tokens rejected; valid 0.0 LOFO kept."""
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}

    for bad_cands in (
        ["E02_lgbm", ""],
        ["E02_lgbm", "   "],
        ["E02_lgbm", "_suffix"],
        ["E02_lgbm", None],
    ):
        for lofo_w in (None, [[1.0, 0.0], [1.0, 0.0]]):
            m_bad = _pt05_base_meta("E10", 10.0, 500.0)
            m_bad["candidate_names"] = list(bad_cands)
            m_bad["lofo_weights_per_fold"] = lofo_w
            m_bad["consensus_weights"] = {"E02_lgbm": 1.0}
            m_bad["runtime_breakdown"] = _pt05_valid_rt_rb(
                10.0, 5.0, ["E02"], 10.0, exp_id="E10"
            )
            m_bad["ram_breakdown"] = _pt05_valid_ram_rb(
                500.0, 300.0, ["E02"], exp_id="E10"
            )
            dep = train_mod._resolve_participating_dependencies(
                "E10", m_bad, expected_n_folds=2
            )
            assert dep["dep_status"] == CheckStatus.INVALID.value
            assert "" not in dep["participating_cv_ancestors"]
            assert "" not in dep["serving_consensus_ancestors"]
            assert "" not in dep["full_suite_candidates"]

            el_bad = _compute_model_eligibility("E10", m_bad, thresholds, n_folds=2)
            assert el_bad["statuses"]["runtime"] == CheckStatus.INVALID.value
            assert el_bad["statuses"]["ram"] == CheckStatus.INVALID.value
            assert el_bad["model_eligibility"] == "INELIGIBLE"

    # Empty/whitespace key in consensus_weights -> INVALID
    m_cw = _pt05_base_meta("E10", 10.0, 500.0)
    m_cw["candidate_names"] = ["E02_lgbm"]
    m_cw["lofo_weights_per_fold"] = [[1.0], [1.0]]
    m_cw["consensus_weights"] = {"E02_lgbm": 1.0, "": 0.0}
    m_cw["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0, ["E02"], 10.0, exp_id="E10")
    m_cw["ram_breakdown"] = _pt05_valid_ram_rb(500.0, 300.0, ["E02"], exp_id="E10")
    dep_cw = train_mod._resolve_participating_dependencies("E10", m_cw, expected_n_folds=2)
    assert dep_cw["dep_status"] == CheckStatus.INVALID.value
    el_cw = _compute_model_eligibility("E10", m_cw, thresholds, n_folds=2)
    assert el_cw["statuses"]["runtime"] == CheckStatus.INVALID.value
    assert el_cw["statuses"]["ram"] == CheckStatus.INVALID.value
    assert el_cw["model_eligibility"] == "INELIGIBLE"

    # Positive controls
    # 1. candidate_names=None -> NOT_MEASURED / PROVISIONAL_UNMEASURED
    m_none = _pt05_base_meta("E10", 10.0, 500.0)
    m_none.pop("candidate_names", None)
    m_none.pop("lofo_weights_per_fold", None)
    m_none["runtime_breakdown"] = _pt05_valid_rt_rb(10.0, 5.0, [], 0.0, exp_id="E10")
    m_none["ram_breakdown"] = _pt05_valid_ram_rb(500.0, 300.0, [], exp_id="E10")
    dep_none = train_mod._resolve_participating_dependencies("E10", m_none, expected_n_folds=2)
    assert dep_none["dep_status"] == CheckStatus.NOT_MEASURED.value
    el_none = _compute_model_eligibility("E10", m_none, thresholds, n_folds=2)
    assert el_none["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    # 2. Valid 0.0 LOFO weight ["E05_lgbm", "E08_xgb"] with [[1.0, 0.0], [1.0, 0.0]] -> ELIGIBLE
    m_zero_lofo = _pt05_base_meta("E10", 10.0, 500.0)
    m_zero_lofo["candidate_names"] = ["E05_lgbm", "E08_xgb"]
    m_zero_lofo["lofo_weights_per_fold"] = [[1.0, 0.0], [1.0, 0.0]]
    m_zero_lofo["consensus_weights"] = {"E05_lgbm": 1.0, "E08_xgb": 0.0}
    m_zero_lofo["runtime_breakdown"] = _pt05_valid_rt_rb(
        10.0, 5.0, ["E05"], 10.0, exp_id="E10"
    )
    m_zero_lofo["ram_breakdown"] = _pt05_valid_ram_rb(
        500.0, 300.0, ["E05"], exp_id="E10"
    )
    dep_zl = train_mod._resolve_participating_dependencies(
        "E10", m_zero_lofo, expected_n_folds=2
    )
    assert dep_zl["dep_status"] == "ok"
    assert dep_zl["participating_cv_ancestors"] == ["E05"]
    el_zl = _compute_model_eligibility("E10", m_zero_lofo, thresholds, n_folds=2)
    assert el_zl["model_eligibility"] == "ELIGIBLE"

    # 3. Fold-0 uniform [[0.5, 0.5], [1.0, 0.0]] -> ELIGIBLE (both E05, E08 participated)
    m_uni = copy.deepcopy(m_zero_lofo)
    m_uni["lofo_weights_per_fold"] = [[0.5, 0.5], [1.0, 0.0]]
    m_uni["runtime_breakdown"] = _pt05_valid_rt_rb(
        10.0, 5.0, ["E05", "E08"], 20.0, exp_id="E10"
    )
    m_uni["ram_breakdown"] = _pt05_valid_ram_rb(
        500.0, 300.0, ["E05", "E08"], exp_id="E10"
    )
    dep_uni = train_mod._resolve_participating_dependencies("E10", m_uni, expected_n_folds=2)
    assert dep_uni["dep_status"] == "ok"
    assert dep_uni["participating_cv_ancestors"] == ["E05", "E08"]
    el_uni = _compute_model_eligibility("E10", m_uni, thresholds, n_folds=2)
    assert el_uni["model_eligibility"] == "ELIGIBLE"
