"""Black-box regression tests for M5 TV2 Part 04 (audit_04 fixes).

Covers all 7 items in SPEC.md:
1. TV2-P04-18: Duplicate `sell_prices` keys rejected across raw loading, EDA, adversarial
   validation, and price matrix construction while preserving `dup_price_key_count` audit.
2. TV2-P04-15: Direct-forecast `min_lag >= horizon + embargo_days` enforced upfront in
   `run_stage4_suite`, optional `required_min_lag` in `compute_causal_trend_stockout_2d`,
   `build_feature_pipeline` validation when `cv` is supplied, `README.md` origin vs target
   wording, and future-label perturbation oracle across `(H=28, E=0)` and `(H=7, E=3)`.
3. TV2-P04-16: L9 target alignment, rolling+embargo fallback (`train.py:6738-6741`), and
   `weight_window_days` (`7, 14, 28, 35, 150`) verified against an independent oracle.
4. TV2-P04-12: Cache/artifact/dependency integrity (`model_files` & SHA-256, fold checkpoint
   `model_file`, `optuna_study.json` & SHA-256, corrupt Optuna `.db` quarantine, atomic
   writes on `os.replace` failure, explicit `allow_pickle=False`, `E08 -> E10/E12` cascade,
   corrupt `.npy`, and legacy metadata rejection).
5. PT03-L2-01: LightGBM `bagging_freq`/`subsample_freq` signed int32 (`<= 2_147_483_647`).
6. PT03-L2-02: Strict `Mapping` validation for `l9_lgbm` unconditionally in `run_stage4_suite`,
   `run_e12_l9_reconciliation`, and `_canonicalize_lgb_bagging_cfg`.
7. PT03-L2-03: `E09` Optuna bagging space & `base_lgb_params` validation upfront and in runner,
   preserving default `subsample_freq=[0, 1]`.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.dataset import (
    analyze_hierarchy_and_calendar_patterns,
    compute_structural_zero_mask,
    load_stage2_raw_tables,
    run_adversarial_validation,
)
from m5_forecasting.features import build_feature_pipeline
from m5_forecasting.train import (
    E11_SPEC,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _build_lgb_train_params,
    _canonicalize_lgb_bagging_cfg,
    _load_fold_checkpoint,
    _resolve_lgb_bagging_params,
    _save_experiment_artifacts,
    _save_fold_checkpoint,
    _try_load_cached_meta,
    _validate_lgb_bagging_freq,
    build_l9_origin_dataset,
    build_price_matrix,
    compute_causal_lag_rolling_2d,
    compute_causal_trend_stockout_2d,
    compute_file_sha256,
    run_e10_oof_blend_and_reconciliation,
    run_e12_l9_reconciliation,
    run_lgbm_experiment,
    run_optuna_lgbm_experiment,
    run_stage4_suite,
)
from tests.test_audit_02_fixes import (
    _make_expanding_splits,
    _make_synthetic_panel,
    _setup_minimal_stage4_workspace,
    _stamp_v4_mock_context_fingerprints,
    _write_fake_e01,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Shared synthetic data & workspace helpers
# ---------------------------------------------------------------------------


def _make_dataset_tables(
    n_days: int = 35,
    n_series: int = 4,
    seed: int = 17,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Build valid `(calendar_df, prices_df, sales_val_df, day_cols)` for dataset tests."""
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=n_series, n_days=n_days, seed=seed
    )
    cal_df = cal_df.iloc[:n_days].copy().reset_index(drop=True)
    cal_df["weekday"] = pd.to_datetime(cal_df["date"]).dt.day_name()
    sales_val_df = sales_df.copy()
    for i, d_col in enumerate(day_cols):
        sales_val_df[d_col] = sales_mat[:, i].astype(np.int32)

    uniq_wks = sorted(cal_df["wm_yr_wk"].unique().tolist())
    price_rows: list[dict[str, Any]] = []
    for r_idx, row in sales_df.iterrows():
        for wk in uniq_wks:
            price_rows.append(
                {
                    "store_id": str(row["store_id"]),
                    "item_id": str(row["item_id"]),
                    "wm_yr_wk": int(wk),
                    "sell_price": round(float(price_mat[r_idx, 0]), 2),
                }
            )
    prices_df = pd.DataFrame(price_rows)
    return cal_df, prices_df, sales_val_df, day_cols


def _write_raw_layout(
    raw_dir: Path,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    sales_val_df: pd.DataFrame,
) -> Path:
    """Write Stage 2 raw layout (with empty placeholder for sealed evaluation CSV)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    calendar_df.to_csv(raw_dir / "calendar.csv", index=False)
    prices_df.to_csv(raw_dir / "sell_prices.csv", index=False)
    sales_val_df.to_csv(raw_dir / "sales_train_validation.csv", index=False)
    (raw_dir / "sales_train_evaluation.csv").write_text("", encoding="utf-8")
    (raw_dir / "sample_submission.csv").write_text("id\n", encoding="utf-8")
    return raw_dir


def _write_custom_folds_workspace(
    root: Path,
    *,
    n_days: int,
    train_ends: list[int],
    horizon: int,
    embargo_days: int = 0,
    n_series: int = 4,
    with_e01: bool = False,
) -> tuple[M5Paths, dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    """Create a minimal Stage 4 workspace with configurable `(horizon, embargo_days)`."""
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=n_series, n_days=n_days, seed=99
    )
    paths = M5Paths.from_root(root)
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    sales_full = sales_df.copy()
    for i, d_col in enumerate(day_cols):
        sales_full[d_col] = sales_mat[:, i].astype(np.int32)
    uniq_wks = sorted(cal_df.loc[cal_df["d"].isin(day_cols), "wm_yr_wk"].unique().tolist())
    prices_rows = [
        {
            "store_id": str(row["store_id"]),
            "item_id": str(row["item_id"]),
            "wm_yr_wk": int(wk),
            "sell_price": float(price_mat[r_i, 0]),
        }
        for r_i, row in sales_df.iterrows()
        for wk in uniq_wks
    ]
    _write_raw_layout(paths.raw_data_dir, cal_df, pd.DataFrame(prices_rows), sales_full)

    fold_splits: list[dict[str, Any]] = []
    folds_rows: list[dict[str, Any]] = []
    for f_id, tr_end in enumerate(train_ends):
        va_start = tr_end + embargo_days
        tr_idx = np.arange(0, tr_end, dtype=np.int64)
        va_idx = np.arange(va_start, va_start + horizon, dtype=np.int64)
        tr_days = tr_idx + 1
        va_days = va_idx + 1
        fold_splits.append(
            {
                "fold": f_id,
                "train_idx": tr_idx,
                "val_idx": va_idx,
                "train_days": tr_days,
                "val_days": va_days,
            }
        )
        for d in tr_days:
            folds_rows.append({"fold": f_id, "split": "train", "d_num": int(d), "d": f"d_{int(d)}"})
        for d in va_days:
            folds_rows.append({"fold": f_id, "split": "val", "d_num": int(d), "d": f"d_{int(d)}"})
    pd.DataFrame(folds_rows).to_csv(paths.processed_data_dir / "folds.csv", index=False)

    cfg: dict[str, Any] = {
        "project": {"seed": 42},
        "data": {"valid_end_day": n_days},
        "cv": {
            "horizon": horizon,
            "weight_window_days": horizon,
            "folds_filename": "folds.csv",
            "embargo_days": embargo_days,
        },
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "baseline": {
            "tier2_lightgbm_tweedie": {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
                "n_estimators": 3,
                "early_stopping_rounds": 2,
                "learning_rate": 0.15,
                "num_leaves": 7,
                "min_child_samples": 2,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            }
        },
        "stage4": {
            "features": {"lags": [28, 35], "min_lag": 28, "rolling_windows": [7]},
            "lgbm_ablation": {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
                "n_estimators": 3,
                "early_stopping_rounds": 2,
                "learning_rate": 0.15,
                "num_leaves": 7,
                "min_child_samples": 2,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            },
            "e06_variants": [
                {
                    "exp_id": "E06a",
                    "objective": "tweedie",
                    "tweedie_variance_power": 1.2,
                    "label": "Tweedie p=1.2",
                }
            ],
            "optuna": {
                "n_trials": 1,
                "search_n_estimators": 2,
                "search_early_stopping_rounds": 1,
                "final_n_estimators": 2,
                "final_early_stopping_rounds": 1,
                "space": {
                    "learning_rate": [0.05, 0.15],
                    "num_leaves": [4, 7],
                    "min_child_samples": [2, 4],
                    "colsample_bytree": [0.8, 1.0],
                    "subsample": [0.8, 1.0],
                    "subsample_freq": [0, 1],
                    "reg_alpha": [1e-3, 1.0],
                    "reg_lambda": [1e-3, 1.0],
                },
            },
            "ensemble": {
                "candidate_exp_ids": ["E05", "E08"],
                "n_random_starts": 2,
                "max_opt_iter": 20,
                "check_reconciliation": False,
            },
        },
    }
    if with_e01:
        _write_fake_e01(
            paths,
            sales_mat,
            fold_splits,
            val_wrmsse_mean=0.90,
            cv_protocol_version=train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
        )
        _stamp_v4_mock_context_fingerprints(paths, cfg)
    return paths, cfg, sales_mat, fold_splits


def _assert_dup_price_error(exc_info: pytest.ExceptionInfo[ValueError], sample_key: str) -> None:
    msg = str(exc_info.value)
    assert re.search(r"duplicat", msg, flags=re.IGNORECASE), msg
    assert "1" in msg, msg
    assert sample_key in msg, msg


# ---------------------------------------------------------------------------
# 1. TV2-P04-18 — Duplicate sell_prices keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dup_prices_pair",
    [
        (2.0, 9.0),
        (9.0, 2.0),
        (2.0, 2.0),
    ],
    ids=["conflicting_2_9", "reversed_9_2", "identical_2_2"],
)
def test_p04_18_duplicate_sell_prices_rejected_across_entrypoints(
    tmp_path: Path, dup_prices_pair: tuple[float, float]
) -> None:
    """Duplicate `(store_id, item_id, wm_yr_wk)` keys fail explicitly across all 4 entrypoints."""
    cal_df, base_prices, sales_val_df, day_cols = _make_dataset_tables(n_days=28, n_series=4)
    target_row = base_prices.iloc[0].to_dict()
    p0, p1 = dup_prices_pair
    base_prices.loc[0, "sell_price"] = p0
    extra = pd.DataFrame([{**target_row, "sell_price": p1}])
    dup_prices = pd.concat([base_prices, extra], ignore_index=True)

    sample_item = str(target_row["item_id"])
    raw_dir = _write_raw_layout(tmp_path / "raw", cal_df, dup_prices, sales_val_df)

    with pytest.raises(ValueError) as exc_raw:
        load_stage2_raw_tables(raw_dir=raw_dir, valid_end_day=28)
    _assert_dup_price_error(exc_raw, sample_item)

    with pytest.raises(ValueError) as exc_hier:
        analyze_hierarchy_and_calendar_patterns(
            sales_val_df, cal_df, dup_prices, valid_end_day=28
        )
    _assert_dup_price_error(exc_hier, sample_item)

    with pytest.raises(ValueError) as exc_adv:
        run_adversarial_validation(
            sales_val_df,
            cal_df,
            dup_prices,
            prior_window=(1, 14),
            recent_window=(15, 28),
            seed=42,
        )
    _assert_dup_price_error(exc_adv, sample_item)

    with pytest.raises(ValueError) as exc_pm:
        build_price_matrix(sales_val_df, cal_df, dup_prices, day_cols)
    _assert_dup_price_error(exc_pm, sample_item)


def test_p04_18_missing_or_null_price_key_columns_rejected() -> None:
    """Missing or null key columns in `sell_prices` fail fast with ValueError."""
    cal_df, base_prices, sales_val_df, day_cols = _make_dataset_tables(n_days=28, n_series=4)

    missing_col_df = base_prices.drop(columns=["wm_yr_wk"])
    for fn in (
        lambda df: build_price_matrix(sales_val_df, cal_df, df, day_cols),
        lambda df: analyze_hierarchy_and_calendar_patterns(sales_val_df, cal_df, df, 28),
        lambda df: run_adversarial_validation(
            sales_val_df, cal_df, df, prior_window=(1, 14), recent_window=(15, 28)
        ),
    ):
        with pytest.raises(ValueError):
            fn(missing_col_df)

    for null_col in ("store_id", "item_id", "wm_yr_wk"):
        null_df = base_prices.copy()
        if null_col == "wm_yr_wk":
            null_df[null_col] = null_df[null_col].astype("float64")
        null_df.loc[0, null_col] = np.nan
        with pytest.raises(ValueError):
            build_price_matrix(sales_val_df, cal_df, null_df, day_cols)


def test_p04_18_valid_prices_and_structural_zero_audit_preserved(tmp_path: Path) -> None:
    """Valid non-duplicate prices (with unreleased NaN days) and dup audit count stay intact."""
    cal_df, base_prices, sales_val_df, day_cols = _make_dataset_tables(n_days=28, n_series=4)
    first_wk = int(cal_df["wm_yr_wk"].min())
    first_store = str(sales_val_df.iloc[0]["store_id"])
    first_item = str(sales_val_df.iloc[0]["item_id"])
    # Drop the earliest week for series 0 to simulate unreleased NaN days.
    unreleased_prices = base_prices.loc[
        ~(
            (base_prices["store_id"] == first_store)
            & (base_prices["item_id"] == first_item)
            & (base_prices["wm_yr_wk"] == first_wk)
        )
    ].reset_index(drop=True)

    raw_dir = _write_raw_layout(tmp_path / "valid_raw", cal_df, unreleased_prices, sales_val_df)
    loaded_cal, loaded_prices, loaded_sales = load_stage2_raw_tables(raw_dir, valid_end_day=28)
    assert len(loaded_prices) == len(unreleased_prices)

    pm = build_price_matrix(loaded_sales, loaded_cal, loaded_prices, day_cols)
    assert pm.shape == (4, 28)
    assert np.isnan(pm[0, 0])
    assert np.isfinite(pm[0, 7:]).all()

    hier_res = analyze_hierarchy_and_calendar_patterns(
        loaded_sales, loaded_cal, loaded_prices, valid_end_day=28
    )
    assert "price_summary_df" in hier_res

    adv_res = run_adversarial_validation(
        loaded_sales, loaded_cal, loaded_prices, prior_window=(1, 14), recent_window=(15, 28)
    )
    assert 0.0 <= adv_res["roc_auc"] <= 1.0

    # Structural zero audit must continue reporting dup_price_key_count without raising.
    dup_prices = pd.concat([unreleased_prices, unreleased_prices.iloc[[0]]], ignore_index=True)
    audit_res = compute_structural_zero_mask(loaded_sales, loaded_cal, dup_prices, valid_end_day=28)
    assert audit_res["dup_price_key_count"] == 1


def test_p04_18_build_price_matrix_int64_wm_yr_wk_no_int32_wraparound() -> None:
    """Large `wm_yr_wk` (`11101 + 2^32`) must not wrap around in int32 and collide with `11101`."""
    cal_df = pd.DataFrame(
        {
            "d": ["d_1", "d_2"],
            "wm_yr_wk": pd.Series([11101, 11101], dtype=np.int64),
        }
    )
    sales_df = pd.DataFrame(
        {
            "id": ["I0_CA_1"],
            "item_id": ["I0"],
            "dept_id": ["FOODS_1"],
            "cat_id": ["FOODS"],
            "store_id": ["CA_1"],
            "state_id": ["CA"],
        }
    )
    prices_both = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1"],
            "item_id": ["I0", "I0"],
            "wm_yr_wk": pd.Series([11101, 11101 + (1 << 32)], dtype=np.int64),
            "sell_price": [2.0, 99.0],
        }
    )
    pm = build_price_matrix(sales_df, cal_df, prices_both, ["d_1", "d_2"])
    np.testing.assert_allclose(pm, [[2.0, 2.0]], rtol=0.0, atol=1e-6)

    prices_wrapped_only = pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["I0"],
            "wm_yr_wk": pd.Series([11101 + (1 << 32)], dtype=np.int64),
            "sell_price": [99.0],
        }
    )
    pm_nan = build_price_matrix(sales_df, cal_df, prices_wrapped_only, ["d_1", "d_2"])
    assert pm_nan.shape == (1, 2)
    assert np.isnan(pm_nan).all()


# ---------------------------------------------------------------------------
# 2. TV2-P04-15 — min_lag vs horizon & embargo + README.md:27 + future oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("horizon", "embargo_days", "min_lag", "lags"),
    [
        (28, 0, 7, [7, 28]),
        (28, 1, 28, [28, 35]),
        (29, 0, 28, [28, 35]),
    ],
    ids=["H28_E0_lag7", "H28_E1_lag28", "H29_E0_lag28"],
)
def test_p04_15_run_stage4_suite_rejects_unsafe_min_lag_before_features_or_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    horizon: int,
    embargo_days: int,
    min_lag: int,
    lags: list[int],
) -> None:
    """`run_stage4_suite` rejects unsafe `min_lag < horizon + embargo` before features/cache."""
    n_days = 70 + horizon + embargo_days
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path / "ws",
        n_days=n_days,
        train_ends=[65],
        horizon=horizon,
        embargo_days=embargo_days,
        with_e01=True,
    )

    cfg["stage4"]["features"] = {"lags": lags, "min_lag": min_lag, "rolling_windows": [7]}

    called = {"build_fold": 0, "cache_lookup": 0}
    orig_build = Stage4FeatureStore.build_fold_matrices
    orig_cache = train_mod._try_load_cached_meta

    def _spy_build(self: Any, *args: Any, **kwargs: Any) -> Any:
        called["build_fold"] += 1
        return orig_build(self, *args, **kwargs)

    def _spy_cache(*args: Any, **kwargs: Any) -> Any:
        called["cache_lookup"] += 1
        return orig_cache(*args, **kwargs)

    monkeypatch.setattr(Stage4FeatureStore, "build_fold_matrices", _spy_build)
    monkeypatch.setattr(train_mod, "_try_load_cached_meta", _spy_cache)

    with pytest.raises(ValueError, match="min_lag|lag"):
        run_stage4_suite(config=cfg, paths=paths, experiments=["E02"])

    assert called["build_fold"] == 0
    assert called["cache_lookup"] == 0


def test_p04_15_trend_stockout_required_min_lag_and_pipeline_validation() -> None:
    """`compute_causal_trend_stockout_2d` honors `required_min_lag`; pipeline checks `cv`."""
    sales_mat = np.ones((3, 60), dtype=np.float32)
    lag_14 = compute_causal_lag_rolling_2d(sales_mat, lags=(14, 28), min_lag=14)

    # Valid for H=14, embargo=0 when required_min_lag=14 is explicitly passed.
    ts_14 = compute_causal_trend_stockout_2d(sales_mat, lag_14, min_lag=14, required_min_lag=14)
    assert len(ts_14) == 4

    # Preserve default M5=28 rejection when required_min_lag is None.
    with pytest.raises(ValueError, match="min_lag"):
        compute_causal_trend_stockout_2d(sales_mat, lag_14, min_lag=27)

    # Reject when min_lag < explicit required_min_lag (e.g., H=29, E=0).
    lag_28 = compute_causal_lag_rolling_2d(sales_mat, lags=(28, 35), min_lag=28)
    with pytest.raises(ValueError, match="min_lag"):
        compute_causal_trend_stockout_2d(sales_mat, lag_28, min_lag=28, required_min_lag=29)

    # build_feature_pipeline validates min_lag >= horizon + embargo_days when cv is present.
    with pytest.raises(ValueError, match="min_lag|horizon"):
        build_feature_pipeline(
            {"features": {"lags": [7, 28], "min_lag": 7}, "cv": {"horizon": 28, "embargo_days": 0}}
        )
    with pytest.raises(ValueError, match="min_lag|horizon"):
        build_feature_pipeline(
            {
                "features": {"lags": [28, 35], "min_lag": 28},
                "cv": {"horizon": 28, "embargo_days": 1},
            }
        )

    # Recursive opt-out or absent `cv` remains permitted.
    pipe_rec = build_feature_pipeline(
        {
            "features": {"lags": [7, 28], "min_lag": 7},
            "cv": {"horizon": 28, "embargo_days": 0, "forecast_mode": "recursive"},
        }
    )
    assert pipe_rec is not None
    pipe_no_cv = build_feature_pipeline({"features": {"lags": [7, 28], "min_lag": 7}})
    assert pipe_no_cv is not None

    # Bool min_lag=True must be rejected even when cv is omitted or recursive.
    with pytest.raises(ValueError, match="min_lag"):
        build_feature_pipeline({"features": {"lags": [7, 28], "min_lag": True}})
    with pytest.raises(ValueError, match="min_lag"):
        build_feature_pipeline(
            {
                "features": {"lags": [7, 28], "min_lag": True},
                "cv": {"horizon": 28, "forecast_mode": "recursive"},
            }
        )


def test_p04_15_future_label_perturbation_oracle_and_readme_wording() -> None:
    """Oracle future-label perturbation diff == 0.0 for `(H=28,E=0)`, `(H=7,E=3)`; README."""
    for horizon, embargo, min_lag, lags in [
        (28, 0, 28, (28, 35)),
        (7, 3, 10, (10, 14, 28)),
    ]:
        n_days = 100
        tr_end = 60
        va_start = tr_end + embargo
        cal_df, _, sales_val_df, day_cols = _make_dataset_tables(n_days=n_days, n_series=4, seed=23)
        sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
        price_mat = np.full((4, n_days), 2.5, dtype=np.float32)
        tr_idx = np.arange(0, tr_end, dtype=np.int64)
        va_idx = np.arange(va_start, va_start + horizon, dtype=np.int64)

        store_a = Stage4FeatureStore(
            sales_val_df=sales_val_df,
            calendar_df=cal_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            lags=lags,
            min_lag=min_lag,
            rolling_windows=(7, 28),
        )
        mats_a = store_a.build_fold_matrices(tr_idx, va_idx, E11_SPEC)

        # Perturb EVERY day strictly after max(train_idx), including embargo & val days.
        sales_mut = sales_mat.copy()
        sales_mut[:, tr_end:] = 9876.0
        store_b = Stage4FeatureStore(
            sales_val_df=sales_val_df,
            calendar_df=cal_df,
            sales_mat=sales_mut,
            price_mat=price_mat,
            day_cols=day_cols,
            lags=lags,
            min_lag=min_lag,
            rolling_windows=(7, 28),
        )
        mats_b = store_b.build_fold_matrices(tr_idx, va_idx, E11_SPEC)

        np.testing.assert_array_equal(mats_a["X_tr"], mats_b["X_tr"])
        np.testing.assert_array_equal(mats_a["X_va"], mats_b["X_va"])
        tr_diff = np.nan_to_num(mats_a["X_tr"], nan=0.0) - np.nan_to_num(mats_b["X_tr"], nan=0.0)
        va_diff = np.nan_to_num(mats_a["X_va"], nan=0.0) - np.nan_to_num(mats_b["X_va"], nan=0.0)
        assert float(np.max(np.abs(tr_diff))) == 0.0
        assert float(np.max(np.abs(va_diff))) == 0.0
        np.testing.assert_array_equal(mats_a["y_tr"], mats_b["y_tr"])

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sec_match = re.search(r"### 1\.2.*?(?=### 1\.3)", readme_text, flags=re.DOTALL)
    assert sec_match is not None
    sec_1_2 = sec_match.group(0)
    # Old buggy wording forbade [t-27, t+28] around origin t; must clarify origin T vs target t=T+h.
    assert "trong khoảng $[t-27, t+28]$" not in sec_1_2
    assert "T" in sec_1_2 and ("T + h" in sec_1_2 or "T+h" in sec_1_2 or "T+28" in sec_1_2)


# ---------------------------------------------------------------------------
# 3. TV2-P04-16 — L9 target alignment, rolling+embargo fallback, W oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_window_days", [7, 14, 28, 35, 150])
def test_p04_16_l9_rolling_embargo_fallback_and_weight_window_oracle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weight_window_days: int
) -> None:
    """Rolling window + embargo>0 fallback (`6738-6741`) & `weight_window_days` match oracle."""
    horizon = 28
    embargo = 3
    t_start = 50
    t_end = 135  # len = 86, eff_h = 31, in_tr_max_origin = 73 < t_start + min_origin(365)
    n_days = 175
    sales_df, cal_df, _, _, day_cols = _make_synthetic_panel(n_series=4, n_days=n_days, seed=31)
    sales_df["dept_id"] = ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOBBIES_1"]
    sales_df["cat_id"] = ["FOODS", "FOODS", "HOBBIES", "HOBBIES"]
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"

    rng = np.random.default_rng(123)
    sales_mat = rng.integers(1, 10, size=(4, n_days)).astype(np.float32)
    price_mat = rng.uniform(1.5, 4.5, size=(4, n_days)).astype(np.float32)
    fold_splits = [
        {
            "fold": 0,
            "train_idx": np.arange(t_start, t_end + 1, dtype=np.int64),
            "val_idx": np.arange(
                t_end + 1 + embargo, t_end + 1 + embargo + horizon, dtype=np.int64
            ),
            "train_days": np.arange(t_start + 1, t_end + 2, dtype=np.int64),
            "val_days": np.arange(
                t_end + 2 + embargo, t_end + 2 + embargo + horizon, dtype=np.int64
            ),
        }
    ]

    ds = build_l9_origin_dataset(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        fold_splits=fold_splits,
        stride=4,
        min_origin=365,
        weight_window_days=weight_window_days,
    )
    fd = ds["folds"][0]
    sales_l9 = ds["sales_l9"]
    n_g = len(ds["l9_meta"])
    eff_h = horizon + embargo
    in_val_origin = t_end - eff_h
    in_tr_max_origin = t_end - 2 * eff_h
    exp_eff_min_origin = max(t_start, min(t_start + horizon, in_tr_max_origin))
    exp_in_tr_origins = np.arange(exp_eff_min_origin, in_tr_max_origin + 1, 4, dtype=np.int32)
    exp_full_tr_origins = np.arange(exp_eff_min_origin, in_val_origin + 1, 4, dtype=np.int32)
    exp_horizons = np.arange(1, horizon + 1, dtype=np.int32) + embargo

    # Day-by-day target oracle for train, inner_val, full_train, val
    for origins, y_arr in (
        (exp_in_tr_origins, fd["train"][2]),
        (np.array([in_val_origin], dtype=np.int32), fd["inner_val"][2]),
        (exp_full_tr_origins, fd["full_train"][2]),
        (np.array([t_end], dtype=np.int32), fd["val"][2]),
    ):
        oracle_targets = [
            float(sales_l9[g, int(orig) + int(h)])
            for orig in origins
            for h in exp_horizons
            for g in range(n_g)
        ]
        np.testing.assert_allclose(y_arr, np.asarray(oracle_targets, dtype=np.float32), atol=1e-5)

    # Weight window oracle (clamped within rolling window [t_start..])
    exp_full_w = np.arange(max(t_start, t_end + 1 - weight_window_days), t_end + 1, dtype=np.int64)
    exp_in_w = np.arange(
        max(t_start, in_val_origin + 1 - weight_window_days), in_val_origin + 1, dtype=np.int64
    )
    np.testing.assert_array_equal(fd["full_weight_days"], exp_full_w)
    np.testing.assert_array_equal(fd["inner_weight_days"], exp_in_w)
    for w_days, got_w in (
        (exp_in_w, fd["inner_group_weights"]),
        (exp_full_w, fd["group_weights"]),
    ):
        r0 = float(np.sum(sales_mat[:2, w_days] * price_mat[:2, w_days]))
        r1 = float(np.sum(sales_mat[2:, w_days] * price_mat[2:, w_days]))
        np.testing.assert_allclose(got_w, [r0 / (r0 + r1), r1 / (r0 + r1)], rtol=1e-6)

    # Verify E12 propagates weight_window_days when W != H on rolling+embargo
    if weight_window_days in (7, 35):
        captured_weights: list[np.ndarray] = []
        orig_train = lgb.train

        def _spy_train(*args: Any, **kwargs: Any) -> Any:
            ds_arg = kwargs.get("train_set", args[1] if len(args) > 1 else None)
            if ds_arg is not None and ds_arg.get_weight() is not None:
                captured_weights.append(np.asarray(ds_arg.get_weight(), dtype=np.float64).copy())
            return orig_train(*args, **kwargs)

        monkeypatch.setattr(lgb, "train", _spy_train)
        ev = M5HierarchyMatrixEvaluator(sales_df)
        cfg = {
            "project": {"seed": 42},
            "cv": {"weight_window_days": weight_window_days},
            "satisficing_thresholds": {
                "max_train_time_sec": 2700,
                "max_ram_mb": 24576,
                "min_pred": 0,
            },
            "stage4": {
                "e11_e13": {
                    "l9_dataset": {"stride": 4, "min_origin": 365, "clip_bounds": [0.75, 1.25]},
                    "l9_lgbm": {
                        "n_estimators": 4,
                        "early_stopping_rounds": 2,
                        "num_leaves": 7,
                        "min_child_samples": 2,
                        "n_jobs": 1,
                    },
                }
            },
        }
        res = run_e12_l9_reconciliation(
            base_oof=np.ones((1, 4, horizon), dtype=np.float32),
            sales_val_df=sales_df,
            calendar_df=cal_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            evaluator=ev,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=M5Paths.from_root(tmp_path / f"e12_w{weight_window_days}"),
            reference_wrmsse=1.0,
            log_to_csv=False,
        )
        assert res["weight_window_days"] == weight_window_days
        assert len(captured_weights) >= 2


# ---------------------------------------------------------------------------
# 4. TV2-P04-12 — Cache / artifact / dependency integrity
# ---------------------------------------------------------------------------


def test_p04_12_model_files_and_fold_checkpoint_integrity(tmp_path: Path) -> None:
    """Missing/corrupt `model_files` or fold `model_file` invalidate cache/checkpoints."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(tmp_path / "ws")
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols)
    ev = M5HierarchyMatrixEvaluator(sales_df)

    spec = Stage4FeatureSpec(filter_structural_zeros=True)
    lgb_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.15,
        "num_leaves": 7,
        "min_child_samples": 2,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }
    res_saved = run_lgbm_experiment(
        exp_id="E02",
        hypothesis="test save_models=True",
        model_name="lightgbm_tweedie",
        spec=spec,
        lgb_params=lgb_params,
        n_estimators=4,
        early_stopping_rounds=2,
        store=store,
        evaluator=ev,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
    )
    meta_path = Path(res_saved["meta_path"])
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is not None

    # 1. Corrupt model_files[0] -> must return None
    mf0 = Path(res_saved["model_files"][0])
    orig_bytes = mf0.read_bytes()
    mf0.write_bytes(b"corrupt_model_payload")
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is None

    # 2. Delete model_files[0] -> must return None
    mf0.unlink()
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is None
    mf0.write_bytes(orig_bytes)
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is not None

    # 3. save_models=True with empty model_files=[] -> must return None
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_empty_mf_meta = tmp_path / "bad_empty_mf.json"
    bad_empty_mf_meta.write_text(
        json.dumps({**meta_obj, "save_models": True, "model_files": []}),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(bad_empty_mf_meta, fold_splits=fold_splits) is None

    # 4. Fold checkpoint with missing or corrupt model_file -> must return None
    ckpt_dir = tmp_path / "ckpt"
    ckpt_model = ckpt_dir / "fold_0_model.txt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_model.write_bytes(orig_bytes)
    pred_2d = np.ones((4, 5), dtype=np.float32)
    _save_fold_checkpoint(
        ckpt_dir,
        0,
        {"wrmsse": 0.5, "model_file": str(ckpt_model)},
        pred_2d,
    )
    assert _load_fold_checkpoint(ckpt_dir, 0, (4, 5)) is not None

    ckpt_model.write_bytes(b"tampered_ckpt_model")
    assert _load_fold_checkpoint(ckpt_dir, 0, (4, 5)) is None
    ckpt_model.unlink()
    assert _load_fold_checkpoint(ckpt_dir, 0, (4, 5)) is None

    # 5. save_models=False (e.g. E12) with model_files=[] must remain accepted
    e12_res = run_e12_l9_reconciliation(
        base_oof=np.ones((len(fold_splits), 4, 5), dtype=np.float32),
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        evaluator=ev,
        fold_splits=fold_splits,
        cfg={
            **cfg,
            "stage4": {
                "e11_e13": {
                    "l9_dataset": {"stride": 2, "min_origin": 10, "clip_bounds": [0.75, 1.25]},
                    "l9_lgbm": {
                        "n_estimators": 4,
                        "early_stopping_rounds": 2,
                        "num_leaves": 7,
                        "min_child_samples": 2,
                        "n_jobs": 1,
                    },
                }
            },
        },
        paths=paths,
        reference_wrmsse=1.0,
        save_models=False,
        log_to_csv=False,
    )
    e12_meta_obj = json.loads(Path(e12_res["meta_path"]).read_text(encoding="utf-8"))
    assert e12_meta_obj["save_models"] is False
    assert e12_meta_obj["model_files"] == []
    assert _try_load_cached_meta(Path(e12_res["meta_path"]), fold_splits=fold_splits) is not None


def test_p04_12_optuna_study_json_and_corrupt_sqlite_db_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt/missing `optuna_study.json` invalidates E09 cache; corrupt `.db` is quarantined."""
    import optuna

    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path / "ws_opt",
        n_days=75,
        train_ends=[65],
        horizon=5,
        embargo_days=0,
    )
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)

    seen_storages: list[str] = []
    orig_create_study = optuna.create_study

    def _spy_create_study(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_storages.append(st_url)
        return orig_create_study(*args, **kwargs)

    monkeypatch.setattr(optuna, "create_study", _spy_create_study)

    base_lgb_params, _, _ = _build_lgb_train_params(cfg["stage4"]["lgbm_ablation"])
    res = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="optuna integrity test",
        spec=spec,
        base_lgb_params=base_lgb_params,
        store=store,
        evaluator=ev,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
    )
    meta_path = Path(res["meta_path"])
    study_path = Path(res["optuna_study_path"])
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert isinstance(meta_data.get("optuna_study_sha256"), str)
    assert len(meta_data["optuna_study_sha256"]) == 64
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is not None

    # 1. Corrupt JSON in optuna_study.json -> None
    orig_study = study_path.read_text(encoding="utf-8")
    study_path.write_text("{corrupt_json", encoding="utf-8")
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is None

    # 2. Tampered valid JSON (SHA mismatch) -> None
    study_path.write_text('{"tampered": true}', encoding="utf-8")
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is None

    # 3. Missing optuna_study.json -> None
    study_path.unlink()
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is None
    study_path.write_text(orig_study, encoding="utf-8")
    assert _try_load_cached_meta(meta_path, fold_splits=fold_splits) is not None

    # 3b. Invalid non-string optuna_study_path types (`[]`, `False`) -> None
    for idx, bad_study_path in enumerate(([], False)):
        bad_sp_meta = tmp_path / f"bad_study_path_{idx}.json"
        bad_sp_meta.write_text(
            json.dumps({**meta_data, "optuna_study_path": bad_study_path}),
            encoding="utf-8",
        )
        assert _try_load_cached_meta(bad_sp_meta, fold_splits=fold_splits) is None

        bad_sp_no_sha = {k: v for k, v in meta_data.items() if k != "optuna_study_sha256"}
        bad_sp_no_sha["optuna_study_path"] = bad_study_path
        bad_sp_meta.write_text(json.dumps(bad_sp_no_sha), encoding="utf-8")
        assert _try_load_cached_meta(bad_sp_meta, fold_splits=fold_splits) is None

    # 4. Corrupt Optuna SQLite .db fails fast & preserves DB (R2); 0-byte no-sidecar inits (R2.7)
    assert seen_storages
    db_file = Path(seen_storages[0].replace("sqlite:///", ""))
    ckpt_root = paths.models_dir / ".checkpoints"
    ckpt_dir = ckpt_root / "e09_lightgbm_tuned"

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    seen_storages.clear()
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"not a valid sqlite database!")
    corrupt_sha_before = compute_file_sha256(db_file)
    with pytest.raises(RuntimeError, match=r"force_fresh_study=True"):
        run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="optuna db fail-fast",
            spec=spec,
            base_lgb_params=base_lgb_params,
            store=store,
            evaluator=ev,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=paths,
            reference_wrmsse=0.9,
            save_models=True,
            log_to_csv=False,
            force_fresh_study=False,
        )
    assert db_file.is_file()
    assert compute_file_sha256(db_file) == corrupt_sha_before
    # Immediate os.replace round-trip without gc.collect() proves handles are explicitly released
    moved_db = db_file.with_suffix(".db.moved")
    os.replace(db_file, moved_db)
    os.replace(moved_db, db_file)

    # Explicit force_fresh_study=True recovers cleanly
    res_rec_force = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="optuna db explicit force recovery",
        spec=spec,
        base_lgb_params=base_lgb_params,
        store=store,
        evaluator=ev,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=True,
    )
    assert np.isfinite(res_rec_force["val_wrmsse_mean"])
    assert len(seen_storages) >= 1

    # R2.7: 0-byte DB without sidecars recovers cleanly via direct init
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    seen_storages.clear()
    db_file.write_bytes(b"")
    res_rec = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="optuna zero-byte db recovery",
        spec=spec,
        base_lgb_params=base_lgb_params,
        store=store,
        evaluator=ev,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=0.9,
        save_models=True,
        log_to_csv=False,
        force_fresh_study=False,
    )
    assert np.isfinite(res_rec["val_wrmsse_mean"])
    assert len(seen_storages) >= 1
    rec_meta_p = Path(res_rec["meta_path"])
    rec_meta = json.loads(rec_meta_p.read_text(encoding="utf-8"))
    assert isinstance(rec_meta.get("optuna_study_sha256"), str)
    assert _try_load_cached_meta(rec_meta_p, fold_splits=fold_splits) is not None


def test_p04_12_atomic_writes_pickle_and_cascade_baseline_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Atomic save keeps old `.npy`/`meta.json`, rejects pickle/corrupt `.npy`, cascades."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(tmp_path / "ws_atomic")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    ev = M5HierarchyMatrixEvaluator(sales_df)

    # 1. Atomic write interruption simulation: os.replace fails mid-save -> old files intact
    oof_p = paths.models_dir / "oof_e02_lightgbm_tweedie.npy"
    meta_p = paths.models_dir / "e02_lightgbm_tweedie_meta.json"
    old_oof = np.full((2, 4, 5), 1.25, dtype=np.float32)
    np.save(oof_p, old_oof)
    old_oof_bytes = oof_p.read_bytes()
    old_meta_bytes = json.dumps({"marker": "old_intact"}).encode("utf-8")
    meta_p.write_bytes(old_meta_bytes)

    def _fail_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated mid-save crash")

    monkeypatch.setattr(os, "replace", _fail_replace)
    new_oof = np.full((2, 4, 5), 9.99, dtype=np.float32)
    with pytest.raises(OSError, match="simulated mid-save crash"):
        _save_experiment_artifacts(
            exp_id="E02",
            model_name="lightgbm_tweedie",
            hypothesis="atomic test",
            oof_preds=new_oof,
            fold_wrmsse=[0.5, 0.5],
            fold_level_wrmsse={
                0: dict.fromkeys(range(1, 13), 0.5),
                1: dict.fromkeys(range(1, 13), 0.5),
            },
            train_time_sec=1.0,
            peak_ram_mb=10.0,
            decision="keep",
            notes="atomic",
            extra_meta={},
            paths=paths,
            thresholds=cfg["satisficing_thresholds"],
            log_to_csv=False,
        )
    monkeypatch.undo()
    assert oof_p.read_bytes() == old_oof_bytes
    assert meta_p.read_bytes() == old_meta_bytes

    # 2. All np.load calls in train.py must explicitly pass allow_pickle=False
    train_src = (REPO_ROOT / "m5_forecasting" / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(train_src)
    missing_allow_pickle: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "np"
            and node.func.attr == "load"
        ):
            kw = {k.arg: k.value for k in node.keywords}
            has_false = (
                "allow_pickle" in kw
                and isinstance(kw["allow_pickle"], ast.Constant)
                and kw["allow_pickle"].value is False
            )
            if not has_false:
                missing_allow_pickle.append(node.lineno)
    assert missing_allow_pickle == []

    # 3. Corrupt .npy & pickled object .npy rejected; legacy meta rejected
    bad_dir = tmp_path / "bad_npy"
    bad_dir.mkdir(parents=True, exist_ok=True)
    corrupt_npy = bad_dir / "oof_e02_lightgbm_tweedie.npy"
    corrupt_npy.write_bytes(b"invalid file")
    corrupt_meta = bad_dir / "e02_lightgbm_tweedie_meta.json"
    corrupt_meta.write_text(
        json.dumps(
            {
                "exp_id": "E02",
                "model_name": "lightgbm_tweedie",
                "val_wrmsse_mean": 0.5,
                "val_wrmsse_std": 0.0,
                "fold_wrmsse": [0.5, 0.5],
                "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": corrupt_npy.name,
                "oof_sha256": compute_file_sha256(corrupt_npy),
            }
        ),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(corrupt_meta, fold_splits=fold_splits) is None

    pickle_npy = bad_dir / "oof_e03_pickle.npy"
    np.save(pickle_npy, np.array([{"pwned": 1}], dtype=object), allow_pickle=True)
    pickle_meta = bad_dir / "e03_pickle_meta.json"
    pickle_meta.write_text(
        json.dumps(
            {
                "exp_id": "E03",
                "model_name": "lightgbm_tweedie",
                "val_wrmsse_mean": 0.5,
                "val_wrmsse_std": 0.0,
                "fold_wrmsse": [0.5, 0.5],
                "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": pickle_npy.name,
                "oof_sha256": compute_file_sha256(pickle_npy),
            }
        ),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(pickle_meta, fold_splits=fold_splits) is None

    legacy_meta = bad_dir / "e02_legacy_meta.json"
    np.save(corrupt_npy, np.ones((2, 4, 5), dtype=np.float32))
    legacy_meta.write_text(
        json.dumps(
            {
                "exp_id": "E02",
                "model_name": "lightgbm_tweedie",
                "val_wrmsse_mean": 0.5,
                "val_wrmsse_std": 0.0,
                "fold_wrmsse": [0.5, 0.5],
                "metric_version": "v1_legacy",
                "oof_path": corrupt_npy.name,
                "oof_sha256": compute_file_sha256(corrupt_npy),
            }
        ),
        encoding="utf-8",
    )
    assert (
        _try_load_cached_meta(
            legacy_meta,
            fold_splits=fold_splits,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
        )
        is None
    )

    # Corrupt .npy at fallback_oof_path rejected even when fallback_oof_sha256 matches
    fb_npy = bad_dir / "oof_e02_fallback.npy"
    np.save(fb_npy, np.ones((2, 4, 5), dtype=np.float32))
    fb_meta = bad_dir / "e02_fallback_meta.json"
    fb_base_payload = {
        "exp_id": "E02",
        "model_name": "lightgbm_tweedie",
        "val_wrmsse_mean": 0.5,
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": [0.5, 0.5],
        "metric_version": train_mod.WRMSSE_METRIC_VERSION,
        "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
        "oof_path": corrupt_npy.name,
        "oof_sha256": compute_file_sha256(corrupt_npy),
        "fallback_oof_path": fb_npy.name,
    }
    fb_meta.write_text(
        json.dumps({**fb_base_payload, "fallback_oof_sha256": compute_file_sha256(fb_npy)}),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(fb_meta, fold_splits=fold_splits) is not None

    fb_npy.write_bytes(b"corrupt fallback npy")
    fb_meta.write_text(
        json.dumps({**fb_base_payload, "fallback_oof_sha256": compute_file_sha256(fb_npy)}),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(fb_meta, fold_splits=fold_splits) is None

    # 4. E08 -> E10 cascade invalidation when E08 OOF SHA changes
    e05_arr = np.full((2, 4, 5), 2.5, dtype=np.float32)
    e05_p = paths.models_dir / "oof_e05_lightgbm_tweedie.npy"
    np.save(e05_p, e05_arr)
    sha_e05 = compute_file_sha256(e05_p)

    e08_a = np.full((2, 4, 5), 2.0, dtype=np.float32)
    e08_b = np.full((2, 4, 5), 3.0, dtype=np.float32)
    e08_p = paths.models_dir / "oof_e08_xgboost.npy"
    np.save(e08_p, e08_a)
    sha_a = compute_file_sha256(e08_p)
    e10_res = run_e10_oof_blend_and_reconciliation(
        candidate_oofs={"E05": e05_arr, "E08": e08_a},
        sales_val_df=sales_df,
        sales_mat=sales_mat,
        price_mat=np.full((4, sales_mat.shape[1]), 2.0, dtype=np.float32),
        evaluator=ev,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        best_single_wrmsse=0.9,
        log_to_csv=False,
        candidate_oof_fingerprints={"E05": sha_e05, "E08": sha_a},
    )
    e10_meta = Path(e10_res["meta_path"])
    assert (
        _try_load_cached_meta(
            e10_meta,
            fold_splits=fold_splits,
            expected_input_fingerprints={"E05": sha_e05, "E08": sha_a},
            expected_candidate_names=["E05", "E08"],
        )
        is not None
    )
    np.save(e08_p, e08_b)
    sha_b = compute_file_sha256(e08_p)
    assert (
        _try_load_cached_meta(
            e10_meta,
            fold_splits=fold_splits,
            expected_input_fingerprints={"E05": sha_e05, "E08": sha_b},
            expected_candidate_names=["E05", "E08"],
        )
        is None
    )


# ---------------------------------------------------------------------------
# 5. PT03-L2-01 — LightGBM bagging_freq signed int32 upper bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_freq",
    [
        2**31,
        2**32 + 1,
        float(2**53),
        10**30,
        np.int64(2**31),
        True,
        False,
        np.bool_(True),
        1.5,
        float("nan"),
        float("inf"),
        -1,
        "1",
    ],
)
def test_pt03_l2_01_bagging_freq_rejects_int32_overflow_and_invalid_types(bad_freq: Any) -> None:
    """`bagging_freq` / `subsample_freq` rejects `> 2_147_483_647` and invalid values."""
    with pytest.raises(ValueError):
        _validate_lgb_bagging_freq(bad_freq, "bagging_freq")
    with pytest.raises(ValueError):
        _resolve_lgb_bagging_params({"subsample": 0.8, "subsample_freq": bad_freq})
    with pytest.raises(ValueError):
        _canonicalize_lgb_bagging_cfg({"bagging_freq": bad_freq})


@pytest.mark.parametrize(
    ("valid_freq", "expected"),
    [
        (0, 0),
        (1, 1),
        (2_147_483_647, 2_147_483_647),
        (np.int32(7), 7),
        (np.int64(2_147_483_647), 2_147_483_647),
    ],
)
def test_pt03_l2_01_bagging_freq_accepts_valid_int32_bounds(valid_freq: Any, expected: int) -> None:
    """`bagging_freq` accepts `[0, 2_147_483_647]` including `np.integer`."""
    assert _validate_lgb_bagging_freq(valid_freq, "bagging_freq") == expected
    _, sf = _resolve_lgb_bagging_params({"subsample": 0.8, "subsample_freq": valid_freq})
    assert sf == expected


# ---------------------------------------------------------------------------
# 6. PT03-L2-02 — Mapping type validation for l9_lgbm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_l9_lgbm",
    [
        False,
        0,
        "",
        [],
        [("bagging_fraction", 0.7)],
        42,
        "abc",
        [1, 2],
    ],
    ids=["false", "zero", "empty_str", "empty_list", "pairs_list", "int", "str", "list"],
)
def test_pt03_l2_02_l9_lgbm_rejects_non_mapping_across_all_paths(
    tmp_path: Path, bad_l9_lgbm: Any
) -> None:
    """`l9_lgbm` rejects non-Mapping values in canonicalizer, E12, and run_stage4_suite."""
    with pytest.raises((ValueError, TypeError)):
        _canonicalize_lgb_bagging_cfg(bad_l9_lgbm)

    # Reject in run_e12_l9_reconciliation
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=70, seed=11
    )
    ev = M5HierarchyMatrixEvaluator(sales_df)
    fold_splits = _make_expanding_splits([65], horizon=5)
    bad_cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 5},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "e11_e13": {
                "l9_dataset": {"stride": 2, "min_origin": 10},
                "l9_lgbm": bad_l9_lgbm,
            }
        },
    }
    with pytest.raises((ValueError, TypeError)):
        run_e12_l9_reconciliation(
            base_oof=np.ones((1, 4, 5), dtype=np.float32),
            sales_val_df=sales_df,
            calendar_df=cal_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            evaluator=ev,
            fold_splits=fold_splits,
            cfg=bad_cfg,
            paths=M5Paths.from_root(tmp_path / "e12"),
            reference_wrmsse=1.0,
            log_to_csv=False,
        )

    # Reject in run_stage4_suite EVEN when E12 is NOT selected
    paths, suite_cfg, _, _ = _setup_minimal_stage4_workspace(tmp_path / "suite")
    suite_cfg["stage4"]["e11_e13"] = {"l9_lgbm": bad_l9_lgbm}
    with pytest.raises((ValueError, TypeError)):
        run_stage4_suite(config=suite_cfg, paths=paths, experiments=["E02"])


def test_pt03_l2_02_l9_lgbm_accepts_none_and_mappings() -> None:
    """`l9_lgbm` accepts `None`, `{}`, and valid mappings."""
    assert _canonicalize_lgb_bagging_cfg(None) == {"subsample": 0.8, "subsample_freq": 1}
    assert _canonicalize_lgb_bagging_cfg({}) == {"subsample": 0.8, "subsample_freq": 1}
    assert _canonicalize_lgb_bagging_cfg({"bagging_fraction": 0.7, "bagging_freq": 2}) == {
        "subsample": 0.7,
        "subsample_freq": 2,
    }


# ---------------------------------------------------------------------------
# 7. PT03-L2-03 — E09 Optuna bagging space & pre-cache validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sf_space",
    [[1.9], [-1], [True], [2**31], [], "01", 1],
    ids=["float_1_9", "neg_1", "bool_true", "int32_overflow", "empty_list", "str_01", "scalar_1"],
)
def test_pt03_l2_03_optuna_runner_rejects_invalid_subsample_freq(
    tmp_path: Path, bad_sf_space: Any
) -> None:
    """`run_optuna_lgbm_experiment` rejects invalid `space.subsample_freq`."""
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path / "ws_e09",
        n_days=75,
        train_ends=[65],
        horizon=5,
    )
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)

    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["stage4"]["optuna"]["space"]["subsample_freq"] = bad_sf_space
    base_lgb_params, _, _ = _build_lgb_train_params(bad_cfg["stage4"]["lgbm_ablation"])

    with pytest.raises((ValueError, TypeError)):
        run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="invalid sf space",
            spec=spec,
            base_lgb_params=base_lgb_params,
            store=store,
            evaluator=ev,
            fold_splits=fold_splits,
            cfg=bad_cfg,
            paths=paths,
            reference_wrmsse=0.9,
            log_to_csv=False,
        )


def test_pt03_l2_03_optuna_rejects_invalid_subsample_and_base_params(tmp_path: Path) -> None:
    """`run_optuna_lgbm_experiment` validates `space.subsample` bounds and `base_lgb_params`."""
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path / "ws_e09_sub",
        n_days=75,
        train_ends=[65],
        horizon=5,
    )
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)

    base_lgb_params, _, _ = _build_lgb_train_params(cfg["stage4"]["lgbm_ablation"])
    for bad_sub in ([0.0, 0.8], [0.8, 1.2], [0.9, 0.7], [0.8], "bad"):
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["stage4"]["optuna"]["space"]["subsample"] = bad_sub
        with pytest.raises((ValueError, TypeError)):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="invalid subsample space",
                spec=spec,
                base_lgb_params=base_lgb_params,
                store=store,
                evaluator=ev,
                fold_splits=fold_splits,
                cfg=bad_cfg,
                paths=paths,
                reference_wrmsse=0.9,
                log_to_csv=False,
            )

    for bad_base in (
        {**base_lgb_params, "subsample": 0.8, "subsample_freq": 2**31},
        {**base_lgb_params, "subsample": 0.8, "bagging_fraction": 0.7},
    ):
        with pytest.raises(ValueError):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="invalid base params",
                spec=spec,
                base_lgb_params=bad_base,
                store=store,
                evaluator=ev,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=paths,
                reference_wrmsse=0.9,
                log_to_csv=False,
            )


def test_pt03_l2_03_stage4_suite_e09_rejects_invalid_space_even_with_stale_cache(
    tmp_path: Path,
) -> None:
    """`run_stage4_suite(..., experiments=['E09'])` rejects invalid space even if cache exists."""
    base_ws = tmp_path / "base_ws"
    paths, cfg, _, _ = _write_custom_folds_workspace(
        base_ws,
        n_days=75,
        train_ends=[65],
        horizon=5,
        with_e01=True,
    )
    # Valid default subsample_freq=[0, 1] run populates E01..E06a + E09 caches.
    suite_res = run_stage4_suite(
        config=cfg,
        paths=paths,
        experiments=["E02", "E03", "E04", "E05", "E06a", "E09"],
    )
    assert "E09" in suite_res["experiments"]

    for bad_sf in ([1.9], [-1], [True], [2**31], [], "01"):
        sub_ws = tmp_path / f"stale_{abs(hash(str(bad_sf)))}"
        shutil.copytree(base_ws, sub_ws)
        sub_paths = M5Paths.from_root(sub_ws)
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["stage4"]["optuna"]["space"]["subsample_freq"] = bad_sf
        with pytest.raises((ValueError, TypeError)):
            run_stage4_suite(config=bad_cfg, paths=sub_paths, experiments=["E09"])
