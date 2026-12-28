"""Kiểm thử hồi quy cho Phần 03/05 — Đặc trưng và huấn luyện mô hình (TV2).

Bao phủ đầy đủ 4 phát hiện ban đầu trong `03_Dac_trung_va_huan_luyen.md` và tính toàn vẹn cache:
- TV2-P03-06 (Cao): `suspected_stockout_28` chỉ đếm chuỗi 3 ngày 0 trọn trong cửa sổ 28 ngày.
- TV2-P03-08 (TB): Leave-One-Out TE loại nhãn `y[i]` khỏi cả thống kê nhóm lẫn prior toàn cục.
- TV2-P03-09 (TB): LightGBM bật thực sự row subsampling (`subsample_freq=1`) nhất quán YAML/Booster.
- TV2-P03-19 (TB): `CausalLagRollingTransformer` nối đuôi lịch sử từ `fit` khi `transform` riêng.
- Toàn vẹn cache/fingerprint khi ngữ nghĩa đặc trưng hoặc cấu hình huấn luyện thay đổi.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths, load_config
from m5_forecasting.features import (
    CausalLagRollingTransformer,
    InFoldTargetEncoder,
)
from m5_forecasting.train import (
    E11_SPEC,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _build_lgb_train_params,
    _try_load_cached_meta,
    compute_causal_lag_rolling_2d,
    compute_causal_trend_stockout_2d,
    compute_in_fold_loo_te,
    run_e01_lightgbm_baseline,
    run_lgbm_experiment,
    run_xgboost_experiment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Hàm tham chiếu độc lập (không dùng helper sản phẩm để tạo expected value)
# ---------------------------------------------------------------------------


def _ref_suspected_stockout_28(
    sales_mat: np.ndarray,
    min_lag: int = 28,
) -> np.ndarray:
    """Phép tính tham chiếu độc lập bằng vòng lặp đơn giản cho `suspected_stockout_28`."""
    x = np.asarray(sales_mat, dtype=np.float64)
    n_series, n_days = x.shape
    out = np.zeros((n_series, n_days), dtype=np.float32)

    for s in range(n_series):
        shifted = np.full(n_days, np.nan, dtype=np.float64)
        if min_lag < n_days:
            shifted[min_lag:] = x[s, : n_days - min_lag]

        for t in range(n_days):
            # Cửa sổ 56 ngày [max(0, t-55)..t]
            w56 = shifted[max(0, t - 55) : t + 1]
            fin56 = w56[np.isfinite(w56)]
            if len(fin56) == 0:
                continue
            rm56 = float(np.mean(fin56))
            zr56 = float(np.mean(fin56 == 0.0))

            # Cửa sổ 28 ngày [max(0, t-27)..t]: kiểm tra chuỗi 3 ngày 0 nằm TRỌN trong cửa sổ
            w28 = shifted[max(0, t - 27) : t + 1]
            has_triple = False
            for k in range(len(w28) - 2):
                if (
                    np.isfinite(w28[k])
                    and np.isfinite(w28[k + 1])
                    and np.isfinite(w28[k + 2])
                    and w28[k] == 0.0
                    and w28[k + 1] == 0.0
                    and w28[k + 2] == 0.0
                ):
                    has_triple = True
                    break

            if has_triple and ((rm56 >= 3.0) or ((rm56 >= 1.0) and (zr56 <= 0.3))):
                out[s, t] = 1.0
    return out


def _ref_strict_loo_te(
    train_groups: np.ndarray,
    train_y: np.ndarray,
    val_groups: np.ndarray,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Phép tính tham chiếu độc lập thực sự loại bỏ dòng `i` trước khi tính mọi thống kê."""
    g_tr = np.asarray(train_groups, dtype=np.int64)
    y_tr = np.asarray(train_y, dtype=np.float64)
    g_va = np.asarray(val_groups, dtype=np.int64)
    n = len(y_tr)

    te_tr = np.empty(n, dtype=np.float64)
    for i in range(n):
        if n == 1:
            te_tr[i] = 0.0
            continue
        other_mask = np.ones(n, dtype=bool)
        other_mask[i] = False
        other_y = y_tr[other_mask]
        other_g = g_tr[other_mask]
        mu_minus_i = float(np.mean(other_y))

        same_mask = other_g == g_tr[i]
        cnt_minus_i = int(np.sum(same_mask))
        sum_minus_i = float(np.sum(other_y[same_mask])) if cnt_minus_i > 0 else 0.0
        denom = cnt_minus_i + smoothing
        if cnt_minus_i == 0 or denom <= 0.0:
            te_tr[i] = mu_minus_i
        else:
            te_tr[i] = (sum_minus_i + smoothing * mu_minus_i) / denom

    global_mean = float(np.mean(y_tr))
    te_va = np.empty(len(g_va), dtype=np.float64)
    for j in range(len(g_va)):
        gj = g_va[j]
        if gj < 0:
            te_va[j] = global_mean
            continue
        same_mask = g_tr == gj
        cnt = int(np.sum(same_mask))
        denom = cnt + smoothing
        if cnt == 0 or denom <= 0.0:
            te_va[j] = global_mean
        else:
            te_va[j] = (float(np.sum(y_tr[same_mask])) + smoothing * global_mean) / denom
    return te_tr, te_va


def _make_synthetic_m5_panel(
    *,
    n_days: int = 160,
    n_series: int = 6,
    seed: int = 123,
) -> dict[str, Any]:
    """Tạo bộ dữ liệu M5 tổng hợp đủ dài cho lag 56 + rolling 56 + 2 folds."""
    rng = np.random.default_rng(seed)
    day_cols = [f"d_{d}" for d in range(1, n_days + 1)]
    d_nums = np.arange(1, n_days + 1, dtype=np.int64)

    items = [f"FOODS_1_{i:03d}" for i in range(n_series // 2)] + [
        f"HOBBIES_1_{i:03d}" for i in range(n_series - n_series // 2)
    ]
    stores = ["CA_1", "TX_1"]
    rows = []
    for idx in range(n_series):
        item_id = items[idx]
        cat_id = item_id.split("_")[0]
        dept_id = f"{cat_id}_1"
        store_id = stores[idx % len(stores)]
        state_id = store_id.split("_")[0]
        rows.append(
            {
                "id": f"{item_id}_{store_id}_validation",
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat_id,
                "store_id": store_id,
                "state_id": state_id,
            }
        )
    sales_mat = rng.poisson(lam=4.0, size=(n_series, n_days)).astype(np.float32)
    # Cấy chuỗi 0 vượt biên cho SKU 0 để kích hoạt kiểm chứng stockout
    sales_mat[0, 30:33] = 0.0  # 3 ngày 0 liên tiếp
    sales_mat[1, 40:42] = 0.0  # 2 ngày 0 liên tiếp
    sales_val_df = pd.concat(
        [
            pd.DataFrame(rows),
            pd.DataFrame(sales_mat, columns=day_cols),
        ],
        axis=1,
    )

    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    calendar_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + (np.arange(n_days) // 7),
            "weekday": dates.day_name(),
            "wday": ((np.arange(n_days) % 7) + 1).astype(np.int64),
            "month": dates.month.astype(np.int64),
            "year": dates.year.astype(np.int64),
            "d": day_cols,
            "event_name_1": ["NONE"] * n_days,
            "event_type_1": ["NONE"] * n_days,
            "event_name_2": ["NONE"] * n_days,
            "event_type_2": ["NONE"] * n_days,
            "snap_CA": (np.arange(n_days) % 5 == 0).astype(np.int64),
            "snap_TX": (np.arange(n_days) % 6 == 0).astype(np.int64),
            "snap_WI": (np.arange(n_days) % 7 == 0).astype(np.int64),
        }
    )
    calendar_df.loc[20, "event_name_1"] = "SuperBowl"
    calendar_df.loc[20, "event_type_1"] = "Sporting"
    calendar_df.loc[n_days - 5, "event_name_1"] = "UnseenValEvent"
    calendar_df.loc[n_days - 5, "event_type_1"] = "Cultural"

    price_mat = np.full((n_series, n_days), 2.5, dtype=np.float32)
    # SKU cuối chưa mở bán 14 ngày đầu để kiểm tra structural-zero filtering
    price_mat[-1, :14] = np.nan

    # 2 folds với horizon=14 (hoặc 28 khi n_days >= 160)
    horizon = 28
    fold_splits = [
        {
            "fold": 0,
            "train_days": d_nums[: n_days - 2 * horizon],
            "val_days": d_nums[n_days - 2 * horizon : n_days - horizon],
            "train_idx": np.arange(0, n_days - 2 * horizon, dtype=np.int64),
            "val_idx": np.arange(n_days - 2 * horizon, n_days - horizon, dtype=np.int64),
        },
        {
            "fold": 1,
            "train_days": d_nums[: n_days - horizon],
            "val_days": d_nums[n_days - horizon : n_days],
            "train_idx": np.arange(0, n_days - horizon, dtype=np.int64),
            "val_idx": np.arange(n_days - horizon, n_days, dtype=np.int64),
        },
    ]

    return {
        "sales_val_df": sales_val_df,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "calendar_df": calendar_df,
        "day_cols": day_cols,
        "d_nums": d_nums,
        "fold_splits": fold_splits,
    }


# ===========================================================================
# 1. PHÁT HIỆN 06 (HIGH) — TV2-P03-06: suspected_stockout_28
# ===========================================================================


class TestTV2P0306StockoutLeftBoundary:
    """Kiểm chứng sửa lỗi đếm chuỗi 0 vượt biên trái trong `compute_causal_trend_stockout_2d`."""

    def test_counterexample_two_zeros_before_boundary_one_inside_must_be_zero(self) -> None:
        """Phản ví dụ gốc: 2 ngày 0 trước biên trái + 1 ngày 0 đầu cửa sổ -> KHÔNG được bật cờ."""
        # Để cửa sổ 28 ngày tại t=85 nhìn vào base_shifted[58..85] (= sales[30..57]):
        # Đặt sales[28]=0, sales[29]=0 (trước biên trái), sales[30]=0 (ngày đầu cửa sổ),
        # và mọi ngày còn lại = 5.0 -> rm56 >= 3.0, nhưng trong cửa sổ chỉ có ĐÚNG 1 ngày 0!
        sales = np.full((1, 90), 5.0, dtype=np.float32)
        sales[0, 28] = 0.0
        sales[0, 29] = 0.0
        sales[0, 30] = 0.0

        res = compute_causal_trend_stockout_2d(sales, lag_cache={}, min_lag=28)
        ref = _ref_suspected_stockout_28(sales, min_lag=28)

        # Tại t=85: cửa sổ [58..85] = sales[30..57] chỉ có đúng 1 ngày 0 là sales[30].
        assert res["suspected_stockout_28"][0, 85] == 0.0
        np.testing.assert_array_equal(res["suspected_stockout_28"], ref)

    def test_one_zero_before_boundary_two_inside_must_be_zero(self) -> None:
        """1 ngày 0 trước biên trái + 2 ngày 0 đầu cửa sổ -> chỉ có 2 ngày 0 trong cửa sổ -> 0.0."""
        sales = np.full((1, 90), 5.0, dtype=np.float32)
        sales[0, 29] = 0.0
        sales[0, 30] = 0.0
        sales[0, 31] = 0.0

        res = compute_causal_trend_stockout_2d(sales, lag_cache={}, min_lag=28)
        ref = _ref_suspected_stockout_28(sales, min_lag=28)

        # Tại t=85: cửa sổ [58..85] = sales[30..57] -> chỉ có 2 ngày 0 (30, 31).
        assert res["suspected_stockout_28"][0, 85] == 0.0
        # Tại t=84: cửa sổ [57..84] = sales[29..56] -> có đủ 3 ngày 0 (29, 30, 31) -> 1.0!
        assert res["suspected_stockout_28"][0, 84] == 1.0
        np.testing.assert_array_equal(res["suspected_stockout_28"], ref)

    def test_all_window_positions_and_edge_cases_match_reference(self) -> None:
        """Kiểm tra đủ các ca: đầu/giữa/cuối cửa sổ, 2 ngày 0, 3 ngày 0 rời rạc, >28 ngày 0,
        ngắt bởi NaN, thiếu lịch sử, bán dương, toàn 0, rm56 thấp, sát ngưỡng zero_rate_56.
        """
        n_days = 120
        cases = []

        # 0: 3 ngày 0 đầu cửa sổ tại t=85 (sales[30,31,32]=0)
        s0 = np.full(n_days, 5.0, dtype=np.float32)
        s0[30:33] = 0.0
        cases.append(s0)

        # 1: 3 ngày 0 cuối cửa sổ tại t=85 (sales[55,56,57]=0)
        s1 = np.full(n_days, 5.0, dtype=np.float32)
        s1[55:58] = 0.0
        cases.append(s1)

        # 2: 3 ngày 0 giữa cửa sổ tại t=85 (sales[42,43,44]=0)
        s2 = np.full(n_days, 5.0, dtype=np.float32)
        s2[42:45] = 0.0
        cases.append(s2)

        # 3: chỉ có 2 ngày 0 liên tiếp
        s3 = np.full(n_days, 5.0, dtype=np.float32)
        s3[42:44] = 0.0
        cases.append(s3)

        # 4: 3 ngày 0 không liên tiếp
        s4 = np.full(n_days, 5.0, dtype=np.float32)
        s4[[40, 42, 44]] = 0.0
        cases.append(s4)

        # 5: chuỗi 0 dài 35 ngày sau nền doanh số cao (để rm56 vẫn >= 3 ở phần đầu chuỗi)
        s5 = np.full(n_days, 10.0, dtype=np.float32)
        s5[40:75] = 0.0
        cases.append(s5)

        # 6: chuỗi 0 bị ngắt bởi NaN: [0, NaN, 0, 0] -> KHÔNG phải 3 ngày 0 liên tiếp
        s6 = np.full(n_days, 5.0, dtype=np.float32)
        s6[40] = 0.0
        s6[41] = np.nan
        s6[42] = 0.0
        s6[43] = 0.0
        cases.append(s6)

        # 7: bán dương hoàn toàn
        s7 = np.full(n_days, 4.0, dtype=np.float32)
        cases.append(s7)

        # 8: toàn 0
        s8 = np.zeros(n_days, dtype=np.float32)
        cases.append(s8)

        # 9: có 3 ngày 0 nhưng rm56 < 1.0
        s9 = np.full(n_days, 0.5, dtype=np.float32)
        s9[40:43] = 0.0
        cases.append(s9)

        # 10: sát ngưỡng zero_rate_56 <= 0.3 với 1.0 <= rm56 < 3.0
        s10 = np.full(n_days, 2.0, dtype=np.float32)
        # 16/56 = 0.2857 <= 0.3 (bật cờ); thêm 2 ngày 0 -> 18/56 = 0.3214 > 0.3 (tắt cờ)
        s10[30:33] = 0.0
        s10[10:23] = 0.0
        cases.append(s10)

        sales_mat = np.vstack(cases)
        res = compute_causal_trend_stockout_2d(sales_mat, lag_cache={}, min_lag=28)
        ref = _ref_suspected_stockout_28(sales_mat, min_lag=28)

        np.testing.assert_array_equal(res["suspected_stockout_28"], ref)
        assert res["suspected_stockout_28"].dtype == np.float32
        assert res["suspected_stockout_28"][0, 85] == 1.0
        assert res["suspected_stockout_28"][1, 85] == 1.0
        assert res["suspected_stockout_28"][2, 85] == 1.0
        assert res["suspected_stockout_28"][3, 85] == 0.0
        assert res["suspected_stockout_28"][4, 85] == 0.0
        assert res["suspected_stockout_28"][6, 85] == 0.0
        assert np.all(res["suspected_stockout_28"][7] == 0.0)
        assert np.all(res["suspected_stockout_28"][8] == 0.0)
        assert np.all(res["suspected_stockout_28"][9] == 0.0)

    def test_min_lag_gt_28_future_invariance_permutation_and_random_seeds(self) -> None:
        """Kiểm tra min_lag > 28, bất biến tương lai, hoán vị SKU và nhiều seed ngẫu nhiên."""
        for seed in (7, 42, 2025):
            rng = np.random.default_rng(seed)
            sales = rng.choice([0.0, 0.0, 2.0, 5.0, 8.0], size=(8, 110)).astype(np.float32)
            # Cấy vài NaN
            sales[2, 15] = np.nan
            sales[5, 60] = np.nan

            for ml in (28, 35):
                res = compute_causal_trend_stockout_2d(sales, lag_cache={}, min_lag=ml)
                ref = _ref_suspected_stockout_28(sales, min_lag=ml)
                np.testing.assert_array_equal(res["suspected_stockout_28"], ref)

                # Bất biến tương lai: đổi sales sau ngày t - ml không đổi cờ tại <= t
                t_check = 80
                sales_mut = sales.copy()
                sales_mut[:, t_check - ml + 1 :] = 999.0
                res_mut = compute_causal_trend_stockout_2d(sales_mut, lag_cache={}, min_lag=ml)
                np.testing.assert_array_equal(
                    res["suspected_stockout_28"][:, : t_check + 1],
                    res_mut["suspected_stockout_28"][:, : t_check + 1],
                )

                # Bất biến hoán vị thứ tự SKU
                perm = rng.permutation(sales.shape[0])
                inv_perm = np.argsort(perm)
                res_perm = compute_causal_trend_stockout_2d(sales[perm], lag_cache={}, min_lag=ml)
                np.testing.assert_array_equal(
                    res["suspected_stockout_28"],
                    res_perm["suspected_stockout_28"][inv_perm],
                )

    def test_e11_and_e11_dir_integration_with_fixed_stockout_feature(
        self, tmp_path: Path
    ) -> None:
        """Huấn luyện tích hợp E11 và E11-DIR trên dữ liệu tổng hợp, đối chiếu cột stockout."""
        panel = _make_synthetic_m5_panel(n_days=160, n_series=6, seed=99)
        store = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
            lags=(28, 35, 42, 56),
            rolling_windows=(7, 14, 28, 56),
            min_lag=28,
        )
        # Xác minh tên đặc trưng & giá trị suspected_stockout_28 khớp phép tính tham chiếu
        fnames = store.feature_names_for_spec(E11_SPEC)
        assert "suspected_stockout_28" in fnames
        so_idx = fnames.index("suspected_stockout_28")
        ref_so = _ref_suspected_stockout_28(panel["sales_mat"], min_lag=28)

        f0 = panel["fold_splits"][0]
        mats = store.build_fold_matrices(f0["train_idx"], f0["val_idx"], E11_SPEC)
        expected_va_so = ref_so[:, f0["val_idx"]].T.reshape(-1)
        np.testing.assert_array_equal(mats["X_va"][:, so_idx], expected_va_so)

        evaluator = M5HierarchyMatrixEvaluator(panel["sales_val_df"])
        cfg_e11 = {
            "project": {"seed": 42},
            "cv": {"weight_window_days": 28, "embargo_days": 0},
            "satisficing_thresholds": {
                "max_train_time_sec": 300.0,
                "max_ram_mb": 16384.0,
                "min_pred": 0.0,
            },
            "stage4": {
                "xgboost": {
                    "n_estimators": 8,
                    "early_stopping_rounds": 4,
                    "learning_rate": 0.1,
                    "max_depth": 4,
                    "min_child_weight": 1.0,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "prefer_gpu": False,
                }
            },
        }
        paths = M5Paths.from_root(tmp_path)
        res_e11 = run_xgboost_experiment(
            exp_id="E11",
            hypothesis="Test E11 stockout fix",
            spec=E11_SPEC,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=store,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg_e11,
            paths=paths,
            reference_wrmsse=2.0,
            save_models=False,
            log_to_csv=False,
            model_name="xgboost_trend",
        )
        assert res_e11["all_preds_finite"] is True

        mono_cols = ["price_rel_to_hist", "price_momentum_7d", "price_rel_to_max"]
        mono_constraints = tuple(-1 if name in mono_cols else 0 for name in fnames)
        cfg_e11_dir = {
            **cfg_e11,
            "stage4": {
                "xgboost": {
                    **cfg_e11["stage4"]["xgboost"],
                    "monotone_constraints": list(mono_constraints),
                }
            },
        }
        res_e11_dir = run_xgboost_experiment(
            exp_id="E11-DIR",
            hypothesis="Test E11-DIR stockout fix with monotone constraints",
            spec=E11_SPEC,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=store,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg_e11_dir,
            paths=paths,
            reference_wrmsse=2.0,
            save_models=False,
            log_to_csv=False,
            model_name="xgboost_mono",
        )
        assert res_e11_dir["all_preds_finite"] is True


# ===========================================================================
# 2. PHÁT HIỆN 08 (MEDIUM) — TV2-P03-08: Strict Leave-One-Out Target Encoding
# ===========================================================================


class TestTV2P0308StrictLeaveOneOutTE:
    """Kiểm chứng loại bỏ hoàn toàn nhãn `y[i]` khỏi cả nhóm và prior toàn cục."""

    def test_counterexample_self_label_invariance_both_implementations(self) -> None:
        """Phản ví dụ gốc: groups=[0,0,1], y=[1,2,3], alpha=10; đổi y[0]=1->101 không đổi TE[0]."""
        groups = np.array([0, 0, 1], dtype=np.int64)
        y_a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        y_b = np.array([101.0, 2.0, 3.0], dtype=np.float64)
        val_g = np.array([0, 1, 2, -1], dtype=np.int64)

        # 1. NumPy compute_in_fold_loo_te
        te_tr_a, te_va_a = compute_in_fold_loo_te(groups, y_a, val_g, n_groups=2, smoothing=10.0)
        te_tr_b, _ = compute_in_fold_loo_te(groups, y_b, val_g, n_groups=2, smoothing=10.0)
        assert float(te_tr_a[0]) == pytest.approx(float(te_tr_b[0]), abs=1e-6)
        assert float(te_tr_a[0]) == pytest.approx(27.0 / 11.0, abs=1e-6)

        # 2. scikit-learn InFoldTargetEncoder
        df_a = pd.DataFrame({"g": groups, "sales": y_a})
        df_b = pd.DataFrame({"g": groups, "sales": y_b})
        enc_a = InFoldTargetEncoder(group_cols=("g",), target_col="sales", smoothing=10.0)
        enc_b = InFoldTargetEncoder(group_cols=("g",), target_col="sales", smoothing=10.0)
        out_a = enc_a.fit_transform(df_a)["te_sales"].to_numpy()
        out_b = enc_b.fit_transform(df_b)["te_sales"].to_numpy()
        assert float(out_a[0]) == pytest.approx(float(out_b[0]), abs=1e-12)
        assert float(out_a[0]) == pytest.approx(27.0 / 11.0, abs=1e-12)

        # So khớp đối chứng độc lập
        ref_tr, ref_va = _ref_strict_loo_te(groups, y_a, val_g, smoothing=10.0)
        np.testing.assert_allclose(te_tr_a, ref_tr, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(te_va_a, ref_va, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_a, ref_tr, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("smoothing", [0.0, 1e-9, 2.0, 10.0, 1e5])
    def test_perturbing_each_yi_never_changes_te_i(self, smoothing: float) -> None:
        """Đổi riêng từng y[i] với nhiều giá trị và alpha không bao giờ làm đổi TE_train[i]."""
        rng = np.random.default_rng(2026)
        groups = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3], dtype=np.int64)
        y_base = rng.uniform(0.0, 50.0, size=len(groups))
        val_g = np.array([0, 1, 2, 3, 4, -1], dtype=np.int64)

        te_np_base, te_va_np = compute_in_fold_loo_te(
            groups, y_base, val_g, n_groups=4, smoothing=smoothing
        )
        ref_tr, ref_va = _ref_strict_loo_te(groups, y_base, val_g, smoothing=smoothing)
        np.testing.assert_allclose(te_np_base, ref_tr, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(te_va_np, ref_va, rtol=1e-5, atol=1e-5)

        enc_base = InFoldTargetEncoder(group_cols=("g",), target_col="sales", smoothing=smoothing)
        te_sk_base = enc_base.fit_transform(pd.DataFrame({"g": groups, "sales": y_base}))[
            "te_sales"
        ].to_numpy()
        np.testing.assert_allclose(te_sk_base, ref_tr, rtol=1e-11, atol=1e-11)

        for i in range(len(groups)):
            y_pert = y_base.copy()
            y_pert[i] = y_base[i] + 5000.0
            te_np_pert, _ = compute_in_fold_loo_te(
                groups, y_pert, val_g, n_groups=4, smoothing=smoothing
            )
            te_sk_pert = InFoldTargetEncoder(
                group_cols=("g",), target_col="sales", smoothing=smoothing
            ).fit_transform(pd.DataFrame({"g": groups, "sales": y_pert}))["te_sales"].to_numpy()
            assert float(te_np_pert[i]) == pytest.approx(float(te_np_base[i]), rel=1e-5, abs=1e-5)
            assert float(te_sk_pert[i]) == pytest.approx(float(te_sk_base[i]), rel=1e-10, abs=1e-10)

    def test_edge_cases_n1_all_same_all_unique_zeros_large_and_permutation(self) -> None:
        """Kiểm tra N=1, cùng 1 nhóm, mỗi dòng 1 nhóm, nhãn 0, nhãn lớn, đảo thứ tự dòng."""
        # N = 1: fallback độc lập với y[0] (bằng 0.0)
        te_n1_a, _ = compute_in_fold_loo_te(
            np.array([0]), np.array([1.0]), np.array([0, 1]), n_groups=1, smoothing=10.0
        )
        te_n1_b, _ = compute_in_fold_loo_te(
            np.array([0]), np.array([9999.0]), np.array([0, 1]), n_groups=1, smoothing=10.0
        )
        assert float(te_n1_a[0]) == 0.0
        assert float(te_n1_b[0]) == 0.0

        sk_n1_a = InFoldTargetEncoder(group_cols=("g",), smoothing=10.0).fit_transform(
            pd.DataFrame({"g": [0], "sales": [1.0]})
        )["te_sales"].iloc[0]
        sk_n1_b = InFoldTargetEncoder(group_cols=("g",), smoothing=10.0).fit_transform(
            pd.DataFrame({"g": [0], "sales": [9999.0]})
        )["te_sales"].iloc[0]
        assert float(sk_n1_a) == 0.0
        assert float(sk_n1_b) == 0.0

        # Tất cả cùng 1 nhóm / tất cả nhóm khác nhau / toàn 0 / nhãn lớn hữu hạn
        for groups, y in [
            (np.zeros(5, dtype=np.int64), np.array([1.0, 2.0, 3.0, 4.0, 5.0])),
            (np.arange(5, dtype=np.int64), np.array([1.0, 2.0, 3.0, 4.0, 5.0])),
            (np.array([0, 0, 1, 1]), np.zeros(4)),
            (np.array([0, 0, 1, 2]), np.array([1e6, 2e6, 3e6, 4e6])),
        ]:
            val_g = np.array([0, 1, 99, -1], dtype=np.int64)
            te_tr, te_va = compute_in_fold_loo_te(groups, y, val_g, n_groups=5, smoothing=5.0)
            ref_tr, ref_va = _ref_strict_loo_te(groups, y, val_g, smoothing=5.0)
            assert np.isfinite(te_tr).all() and np.isfinite(te_va).all()
            np.testing.assert_allclose(te_tr, ref_tr, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(te_va, ref_va, rtol=1e-5, atol=1e-5)

        # Đảo thứ tự dòng train & val
        g_orig = np.array([0, 0, 1, 2, 2, 2], dtype=np.int64)
        y_orig = np.array([5.0, 10.0, 20.0, 1.0, 3.0, 8.0])
        va_orig = np.array([0, 1, 2, 9, -1], dtype=np.int64)
        perm_tr = np.array([4, 0, 5, 2, 1, 3])
        perm_va = np.array([3, 1, 4, 0, 2])
        tr_1, va_1 = compute_in_fold_loo_te(g_orig, y_orig, va_orig, n_groups=3, smoothing=10.0)
        tr_2, va_2 = compute_in_fold_loo_te(
            g_orig[perm_tr], y_orig[perm_tr], va_orig[perm_va], n_groups=3, smoothing=10.0
        )
        np.testing.assert_allclose(tr_2, tr_1[perm_tr], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(va_2, va_1[perm_va], rtol=1e-6, atol=1e-6)

    def test_stage4_feature_store_loo_te_inner_val_independence_and_unseen_event(self) -> None:
        """Xác minh 4 cột TE qua Stage4FeatureStore độc lập nhãn inner_val và xử lý event lạ."""
        panel = _make_synthetic_m5_panel(n_days=160, n_series=6, seed=77)
        e04_spec = Stage4FeatureSpec(
            filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
        )
        f1 = panel["fold_splits"][1]
        in_tr_idx, in_va_idx = train_mod._split_outer_train_inner_val(f1["train_idx"], horizon=28)

        store_a = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
        )
        mats_a = store_a.build_fold_matrices(in_tr_idx, in_va_idx, e04_spec)

        # Đổi mạnh toàn bộ nhãn inner_val và outer_val -> X_tr và X_va của inner split KHÔNG đổi
        sales_pert = panel["sales_mat"].copy()
        sales_pert[:, in_va_idx] = 8888.0
        sales_pert[:, f1["val_idx"]] = 9999.0
        store_b = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=sales_pert,
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
        )
        mats_b = store_b.build_fold_matrices(in_tr_idx, in_va_idx, e04_spec)
        np.testing.assert_array_equal(mats_a["X_tr"], mats_b["X_tr"])
        np.testing.assert_array_equal(mats_a["X_va"], mats_b["X_va"])

        # Kiểm tra sự kiện chưa thấy ở outer val (d_156 = UnseenValEvent) nhận global_mean của train
        outer_mats = store_a.build_fold_matrices(f1["train_idx"], f1["val_idx"], e04_spec)
        fnames = store_a.feature_names_for_spec(e04_spec)
        te_ev_col = fnames.index("te_item_event")
        expected_global_mean = float(np.mean(outer_mats["y_tr"].astype(np.float64)))
        # Ngày n_days - 5 nằm ở vị trí val_day_pos = (n_days - 5) - (n_days - 28) = 23
        unseen_day_pos = 23
        n_s = store_a.n_series
        va_unseen_slice = outer_mats["X_va"][
            unseen_day_pos * n_s : (unseen_day_pos + 1) * n_s, te_ev_col
        ]
        np.testing.assert_allclose(va_unseen_slice, expected_global_mean, rtol=1e-5, atol=1e-5)


# ===========================================================================
# 3. PHÁT HIỆN 09 (MEDIUM) — TV2-P03-09: LightGBM subsample_freq
# ===========================================================================


class TestTV2P0309LightGBMSubsampleFreq:
    """Kiểm chứng đồng bộ cấu hình YAML, _build_lgb_train_params và Booster thực tế."""

    def test_yaml_and_merged_configs_enable_subsample_freq(self) -> None:
        """YAML baseline, stage4 và cấu hình sau merge đều khai báo subsample_freq=1."""
        cfg_bl = load_config(REPO_ROOT / "configs" / "baseline.yaml")
        t2 = cfg_bl["baseline"]["tier2_lightgbm_tweedie"]
        assert float(t2["subsample"]) == pytest.approx(0.8)
        assert int(t2["subsample_freq"]) == 1

        cfg_s4 = load_config(REPO_ROOT / "configs" / "stage4.yaml")
        ab = cfg_s4["stage4"]["lgbm_ablation"]
        assert float(ab["subsample"]) == pytest.approx(0.8)
        assert int(ab["subsample_freq"]) == 1

        # E09 Optuna vẫn giữ không gian tìm kiếm [0, 1], không bị ép cứng
        assert cfg_s4["stage4"]["optuna"]["space"]["subsample_freq"] == [0, 1]
        # E12 L9 LGBM giữ nguyên subsample_freq=1
        assert int(cfg_s4["stage4"]["e11_e13"]["l9_lgbm"]["subsample_freq"]) == 1

    def test_build_lgb_train_params_handles_defaults_explicit_zero_and_aliases(self) -> None:
        """Kiểm tra _build_lgb_train_params: subsample<1, subsample=1, tắt tường minh và alias."""
        p_default, _, _ = _build_lgb_train_params({"subsample": 0.8})
        assert p_default["subsample"] == pytest.approx(0.8)
        assert p_default["subsample_freq"] == 1

        p_full, _, _ = _build_lgb_train_params({"subsample": 1.0})
        assert p_full["subsample"] == pytest.approx(1.0)
        assert p_full["subsample_freq"] == 0

        p_off, _, _ = _build_lgb_train_params({"subsample": 0.8, "subsample_freq": 0})
        assert p_off["subsample"] == pytest.approx(0.8)
        assert p_off["subsample_freq"] == 0

        p_alias, _, _ = _build_lgb_train_params({"bagging_fraction": 0.75, "bagging_freq": 2})
        assert p_alias["subsample"] == pytest.approx(0.75)
        assert p_alias["subsample_freq"] == 2

        with pytest.raises(ValueError, match="Conflicting LightGBM"):
            _build_lgb_train_params({"subsample": 0.8, "bagging_fraction": 0.9})

        with pytest.raises(ValueError, match="Conflicting LightGBM"):
            _build_lgb_train_params({"subsample_freq": 1, "bagging_freq": 0})

    def test_saved_booster_model_has_active_bagging_freq_and_reproducibility(
        self, tmp_path: Path
    ) -> None:
        """Huấn luyện Booster thật qua E01 & E02, đọc lại file mô hình xác nhận bagging_freq: 1."""
        panel = _make_synthetic_m5_panel(n_days=160, n_series=6, seed=314)
        evaluator = M5HierarchyMatrixEvaluator(panel["sales_val_df"])
        cfg = {
            "project": {"seed": 42},
            "cv": {"weight_window_days": 28, "embargo_days": 0},
            "runtime": {"profile": "local"},
            "satisficing_thresholds": {
                "max_train_time_sec": 300.0,
                "max_ram_mb": 16384.0,
                "min_pred": 0.0,
            },
            "baseline": {
                "tier2_lightgbm_tweedie": {
                    "model_name": "lightgbm_tweedie",
                    "objective": "tweedie",
                    "tweedie_variance_power": 1.1,
                    "metric": "rmse",
                    "learning_rate": 0.1,
                    "num_leaves": 15,
                    "min_child_samples": 5,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.8,
                    "n_estimators": 10,
                    "early_stopping_rounds": 5,
                    "random_state": 42,
                    "data_random_seed": 42,
                    "feature_fraction_seed": 42,
                    "bagging_seed": 42,
                    "deterministic": True,
                    "force_col_wise": True,
                    "n_jobs": 1,
                }
            },
        }
        paths_1 = M5Paths.from_root(tmp_path / "run1")
        fb = train_mod.E01FeatureBuilder(
            sales_val_df=panel["sales_val_df"],
            calendar_df=panel["calendar_df"],
            price_mat=panel["price_mat"],
            day_cols=panel["day_cols"],
        )
        e01_1 = run_e01_lightgbm_baseline(
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            feature_builder=fb,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg,
            paths=paths_1,
            log_to_csv=False,
        )
        assert e01_1["lgb_params"]["subsample_freq"] == 1
        model_txt = (paths_1.models_dir / "e01_lgbm_fold_0.txt").read_text(encoding="utf-8")
        assert "[bagging_fraction: 0.8]" in model_txt
        assert "[bagging_freq: 1]" in model_txt

        # Kiểm tra tái lập tuyệt đối cùng seed trên CPU
        paths_2 = M5Paths.from_root(tmp_path / "run2")
        e01_2 = run_e01_lightgbm_baseline(
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            feature_builder=fb,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg,
            paths=paths_2,
            log_to_csv=False,
        )
        oof_1 = np.load(e01_1["oof_path"])
        oof_2 = np.load(e01_2["oof_path"])
        np.testing.assert_allclose(oof_1, oof_2, rtol=0.0, atol=1e-6)

        # Kiểm tra thêm đường chạy run_lgbm_experiment (E02)
        store = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
        )
        params, n_est, es = _build_lgb_train_params(cfg["baseline"]["tier2_lightgbm_tweedie"])
        res_e02 = run_lgbm_experiment(
            exp_id="E02",
            hypothesis="Test E02 bagging_freq",
            model_name="lightgbm_tweedie",
            spec=Stage4FeatureSpec(filter_structural_zeros=True),
            lgb_params=params,
            n_estimators=n_est,
            early_stopping_rounds=es,
            store=store,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg,
            paths=paths_1,
            reference_wrmsse=2.0,
            save_models=True,
            log_to_csv=False,
        )
        assert res_e02["lgb_params"]["subsample_freq"] == 1
        e02_txt = (paths_1.models_dir / "e02_lgbm_fold_0.txt").read_text(encoding="utf-8")
        assert "[bagging_fraction: 0.8]" in e02_txt
        assert "[bagging_freq: 1]" in e02_txt
        # Đảm bảo nạp lại Booster từ đĩa hợp lệ
        reloaded = lgb.Booster(model_file=str(paths_1.models_dir / "e02_lgbm_fold_0.txt"))
        assert reloaded.num_trees() >= 1


# ===========================================================================
# 4. PHÁT HIỆN 19 (MEDIUM) — TV2-P03-19: CausalLagRollingTransformer history
# ===========================================================================


class TestTV2P0319CausalLagRollingHistory:
    """Kiểm chứng `CausalLagRollingTransformer` lưu đuôi lịch sử khi transform tách riêng."""

    def test_counterexample_fit_1_56_transform_57_84_exact_lags_and_rolling(self) -> None:
        """Phản ví dụ gốc: fit ngày 1–56, transform ngày 57–84 -> lag_28 = [29..56]."""
        full = pd.DataFrame(
            {
                "id": ["S1"] * 84,
                "d_num": np.arange(1, 85, dtype=np.int64),
                "sales": np.arange(1, 85, dtype=np.float64),
            }
        )
        train = full.iloc[:56].copy()
        val = full.iloc[56:].copy()

        trf = CausalLagRollingTransformer(
            lags=(28, 35, 42, 56),
            rolling_windows=(7, 14, 28, 56),
            min_lag=28,
        )
        trf.fit(train)
        val_out = trf.transform(val)

        # Kiểm chứng exact lag_28 = [29..56]
        np.testing.assert_allclose(val_out["lag_28"].to_numpy(), np.arange(29, 57, dtype=float))
        np.testing.assert_allclose(val_out["lag_35"].to_numpy(), np.arange(22, 50, dtype=float))
        np.testing.assert_allclose(val_out["lag_42"].to_numpy(), np.arange(15, 43, dtype=float))
        np.testing.assert_allclose(val_out["lag_56"].to_numpy(), np.arange(1, 29, dtype=float))

        # Đối chiếu toàn bộ lag & rolling với chạy trên full DataFrame (1..84)
        ref_full = CausalLagRollingTransformer(
            lags=(28, 35, 42, 56),
            rolling_windows=(7, 14, 28, 56),
            min_lag=28,
        ).fit_transform(full)
        ref_val = ref_full.iloc[56:].copy()

        feat_cols = [
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_56",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_14",
            "roll_std_14",
            "roll_mean_28",
            "roll_std_28",
            "roll_mean_56",
            "roll_std_56",
        ]
        pd.testing.assert_frame_equal(val_out[feat_cols], ref_val[feat_cols])

        # Đối chiếu với đường NumPy 2D `compute_causal_lag_rolling_2d`
        np_2d = compute_causal_lag_rolling_2d(
            full["sales"].to_numpy(dtype=np.float32)[None, :],
            lags=(28, 35, 42, 56),
            rolling_windows=(7, 14, 28, 56),
            min_lag=28,
        )
        for col in feat_cols:
            if col not in np_2d:
                continue
            np.testing.assert_allclose(
                val_out[col].to_numpy(dtype=np.float64),
                np_2d[col][0, 56:].astype(np.float64),
                rtol=1e-5,
                atol=1e-5,
            )

    def test_no_duplication_idempotence_refit_and_future_label_immunity(self) -> None:
        """fit_transform == transform(train), không nhân đôi lịch sử, bất biến nhãn tương lai."""
        full = pd.DataFrame(
            {
                "id": ["A"] * 84 + ["B"] * 84,
                "d_num": list(range(1, 85)) * 2,
                "sales": list(np.arange(1, 85, dtype=float))
                + list(np.arange(101, 185, dtype=float)),
            }
        )
        train = full[full["d_num"] <= 56].copy()
        val = full[full["d_num"] > 56].copy()

        trf = CausalLagRollingTransformer(lags=(28, 35), rolling_windows=(7, 28), min_lag=28)
        tr_out_1 = trf.fit_transform(train)
        tr_out_2 = trf.transform(train)
        pd.testing.assert_frame_equal(tr_out_1, tr_out_2)
        assert len(tr_out_1) == len(train)

        # Gọi transform nhiều lần trên val cho kết quả hoàn toàn giống nhau (không mutate state)
        va_out_1 = trf.transform(val)
        va_out_2 = trf.transform(val)
        pd.testing.assert_frame_equal(va_out_1, va_out_2)
        assert len(va_out_1) == len(val)

        # Dữ liệu tương lai sales=NaN, sales bị sửa mạnh, hoặc không có cột sales -> cùng đặc trưng
        val_nan = val.copy()
        val_nan["sales"] = np.nan
        val_pert = val.copy()
        val_pert["sales"] = 999999.0
        val_no_sales = val.drop(columns=["sales"])

        feat_cols = ["lag_28", "lag_35", "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_std_28"]
        pd.testing.assert_frame_equal(va_out_1[feat_cols], trf.transform(val_nan)[feat_cols])
        pd.testing.assert_frame_equal(va_out_1[feat_cols], trf.transform(val_pert)[feat_cols])
        pd.testing.assert_frame_equal(va_out_1[feat_cols], trf.transform(val_no_sales)[feat_cols])
        assert "sales" not in trf.transform(val_no_sales).columns

        # Input đã ghép sẵn một phần lịch sử + tương lai (days 20..84) -> không nhân đôi ở biên
        overlap = full[full["d_num"] >= 20].copy()
        ov_out = trf.transform(overlap)
        assert len(ov_out) == len(overlap)
        ov_val = ov_out[ov_out["d_num"] > 56][feat_cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(ov_val, va_out_1[feat_cols].reset_index(drop=True))

        # Fit lại trên tập khác phải xóa sạch lịch sử cũ
        train_new = train.copy()
        train_new["sales"] = train_new["sales"] * 10.0
        trf.fit(train_new)
        va_new = trf.transform(val)
        np.testing.assert_allclose(
            va_new[va_new["id"] == "A"]["lag_28"].to_numpy(),
            np.arange(29, 57, dtype=float) * 10.0,
        )

    def test_unseen_partial_shuffled_multi_group_gaps_duplicates_pipeline_clone_pickle(
        self,
    ) -> None:
        """Kiểm tra SKU mới, lịch sử ngắn, đảo dòng, index lạ/trùng, đa group_cols, khoảng trống,
        khóa trùng, Pipeline, clone và pickle.
        """
        train = pd.DataFrame(
            {
                "item_id": ["I1"] * 56 + ["I2"] * 10,
                "store_id": ["S1"] * 56 + ["S1"] * 10,
                "d_num": list(range(1, 57)) + list(range(47, 57)),
                "sales": list(np.arange(1, 57, dtype=float))
                + list(np.arange(100, 110, dtype=float)),
            }
        )
        # Val gồm I1 (đủ lịch sử), I2 (lịch sử ngắn 10 ngày), I3 (chưa thấy), đảo dòng & index lạ
        val = pd.DataFrame(
            {
                "item_id": ["I1"] * 28 + ["I2"] * 5 + ["I3"] * 5,
                "store_id": ["S1"] * 38,
                "d_num": list(range(57, 85)) + list(range(57, 62)) + list(range(57, 62)),
                "sales": [np.nan] * 38,
            },
            index=np.arange(1000, 1000 + 38 * 3, 3),
        ).sample(frac=1.0, random_state=17)

        trf = CausalLagRollingTransformer(
            lags=(28,),
            rolling_windows=(7,),
            min_lag=28,
            group_cols=("item_id", "store_id"),
        )
        trf.fit(train)
        out = trf.transform(val)
        assert out.index.equals(val.index)
        i1_sorted = out[out["item_id"] == "I1"].sort_values("d_num")
        np.testing.assert_allclose(i1_sorted["lag_28"].to_numpy(), np.arange(29, 57, dtype=float))
        # I2 chỉ có 10 ngày lịch sử (47..56) nên lag_28 tại 57..61 đều là NaN
        assert out[out["item_id"] == "I2"]["lag_28"].isna().all()
        # I3 chưa thấy -> toàn bộ lag_28 là NaN (không rò rỉ từ I1/I2)
        assert out[out["item_id"] == "I3"]["lag_28"].isna().all()

        # Index trùng vẫn giữ nguyên index
        val_dup_idx = val.iloc[:10].copy()
        val_dup_idx.index = [7] * 10
        out_dup_idx = trf.transform(val_dup_idx)
        assert list(out_dup_idx.index) == [7] * 10

        # Khoảng trống ngày (gap): fit 1..56, transform 60..64 -> lag_28 tại ngày 60 phải là 32!
        val_gap = pd.DataFrame(
            {
                "item_id": ["I1"] * 5,
                "store_id": ["S1"] * 5,
                "d_num": [60, 61, 62, 63, 64],
                "sales": [np.nan] * 5,
            }
        )
        out_gap = trf.transform(val_gap)
        np.testing.assert_allclose(out_gap["lag_28"].to_numpy(), [32.0, 33.0, 34.0, 35.0, 36.0])

        # Khóa (group_cols, time_col) trùng phải báo lỗi rõ ràng
        dup_key_df = pd.concat([train.iloc[:5], train.iloc[:1]], ignore_index=True)
        with pytest.raises(ValueError, match="Duplicate"):
            trf.fit(dup_key_df)

        # Pipeline, clone và pickle
        pipe = Pipeline([("lag", clone(trf))])
        pipe.fit(train)
        pipe_out = pipe.transform(val)
        pd.testing.assert_frame_equal(pipe_out, out)

        restored = pickle.loads(pickle.dumps(pipe))
        pd.testing.assert_frame_equal(restored.transform(val), out)

    def test_datetime_gap_overlap_without_target_and_huge_gap_safety(self) -> None:
        """Kiểm chứng khoảng trống ngày kiểu datetime64, chồng lấn thiếu target_col và gap lớn."""
        # 1) datetime64 có khoảng trống (thiếu 2020-01-03) -> không dịch nhầm theo hàng kề
        tr_dt = pd.DataFrame(
            {
                "item_id": ["A"] * 4,
                "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05"]),
                "sales": [10.0, 20.0, 40.0, 50.0],
            }
        )
        va_dt = pd.DataFrame(
            {
                "item_id": ["A"] * 2,
                "date": pd.to_datetime(["2020-01-06", "2020-01-07"]),
            }
        )
        trf_dt = CausalLagRollingTransformer(
            lags=(3,), rolling_windows=(2,), min_lag=3, group_cols=("item_id",), time_col="date"
        )
        trf_dt.fit(tr_dt)
        out_dt = trf_dt.transform(va_dt)
        assert np.isnan(out_dt["lag_3"].iloc[0])
        assert out_dt["lag_3"].iloc[1] == pytest.approx(40.0)

        # 2) Input chồng lấn biên train nhưng không có cột target_col -> giữ giá trị lịch sử đã biết
        tr_ov = pd.DataFrame(
            {
                "item_id": ["A"] * 56,
                "day": np.arange(1, 57, dtype=np.int64),
                "sales": np.arange(1, 57, dtype=np.float64),
            }
        )
        va_ov = pd.DataFrame({"item_id": ["A"] * 5, "day": [55, 56, 57, 58, 59]})
        trf_ov = CausalLagRollingTransformer(
            lags=(2,), rolling_windows=(2,), min_lag=2, group_cols=("item_id",), time_col="day"
        )
        trf_ov.fit(tr_ov)
        out_ov = trf_ov.transform(va_ov)
        assert out_ov.loc[out_ov["day"] == 57, "lag_2"].iloc[0] == pytest.approx(55.0)
        assert out_ov.loc[out_ov["day"] == 58, "lag_2"].iloc[0] == pytest.approx(56.0)

        # 3) Gap cực lớn giữa lịch sử và input (day 10_000_000) -> không OOM, trả NaN
        va_far = pd.DataFrame({"item_id": ["A"], "day": [10_000_000]})
        out_far = trf_ov.transform(va_far)
        assert len(out_far) == 1
        assert np.isnan(out_far["lag_2"].iloc[0])

    def test_direct_run_lgbm_experiment_resolves_bagging_and_rejects_conflicts(
        self, tmp_path: Path
    ) -> None:
        """Gọi trực tiếp `run_lgbm_experiment` với `subsample=0.8` thiếu `subsample_freq` phải tự
        bật `subsample_freq=1`, và từ chối alias mâu thuẫn (`subsample` vs `bagging_fraction`).
        """
        panel = _make_synthetic_m5_panel(n_days=160, n_series=6, seed=71)
        evaluator = M5HierarchyMatrixEvaluator(panel["sales_val_df"])
        store = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
        )
        cfg = {
            "project": {"seed": 42},
            "cv": {"weight_window_days": 28, "embargo_days": 0},
            "satisficing_thresholds": {
                "max_train_time_sec": 300.0,
                "max_ram_mb": 16384.0,
                "min_pred": 0.0,
            },
        }
        paths = M5Paths.from_root(tmp_path)
        res = run_lgbm_experiment(
            exp_id="E02",
            hypothesis="Direct caller bagging normalization",
            model_name="lightgbm_tweedie",
            spec=Stage4FeatureSpec(filter_structural_zeros=True),
            lgb_params={
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "min_child_samples": 5,
                "subsample": 0.8,
                "n_jobs": 1,
            },
            n_estimators=6,
            early_stopping_rounds=3,
            store=store,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg,
            paths=paths,
            reference_wrmsse=2.0,
            save_models=True,
            log_to_csv=False,
        )
        assert res["lgb_params"]["subsample"] == pytest.approx(0.8)
        assert res["lgb_params"]["subsample_freq"] == 1
        txt = (paths.models_dir / "e02_lgbm_fold_0.txt").read_text(encoding="utf-8")
        assert "[bagging_freq: 1]" in txt

        with pytest.raises(ValueError, match="Conflicting"):
            run_lgbm_experiment(
                exp_id="E02",
                hypothesis="Direct caller conflicting aliases",
                model_name="lightgbm_tweedie",
                spec=Stage4FeatureSpec(filter_structural_zeros=True),
                lgb_params={
                    "objective": "tweedie",
                    "subsample": 0.8,
                    "bagging_fraction": 0.7,
                },
                n_estimators=6,
                early_stopping_rounds=3,
                store=store,
                evaluator=evaluator,
                fold_splits=panel["fold_splits"],
                cfg=cfg,
                paths=M5Paths.from_root(tmp_path / "conflict"),
                reference_wrmsse=2.0,
                save_models=False,
                log_to_csv=False,
            )


# ===========================================================================
# 5. TOÀN VẸN CACHE VÀ FINGERPRINT KHI THAY ĐỔI NGỮ NGHĨA PHẦN 03
# ===========================================================================


class TestTV2P03CacheAndArtifactIntegrity:
    """Xác minh fingerprint phân biệt logic cũ/mới đúng phạm vi ảnh hưởng và từ chối artifact cũ."""

    def test_feature_impl_versions_target_only_affected_specs(self) -> None:
        """LOO version chỉ gắn vào spec bật LOO; stockout version chỉ gắn spec bật stockout."""
        assert hasattr(train_mod, "TREND_STOCKOUT_IMPL_VERSION")
        assert hasattr(train_mod, "LOO_TE_IMPL_VERSION")
        assert hasattr(train_mod, "_feature_impl_versions_for_spec")

        e02 = Stage4FeatureSpec(filter_structural_zeros=True)
        e04 = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True)

        assert train_mod._feature_impl_versions_for_spec(e02) == {}
        v_e04 = train_mod._feature_impl_versions_for_spec(e04)
        assert "loo_te_impl_version" in v_e04
        assert "trend_stockout_impl_version" not in v_e04

        v_e11 = train_mod._feature_impl_versions_for_spec(E11_SPEC)
        assert "trend_stockout_impl_version" in v_e11
        assert "loo_te_impl_version" not in v_e11

    def test_stale_fit_context_rejected_while_valid_cache_reused(self, tmp_path: Path) -> None:
        """Artifact sinh bởi logic/config cũ bị từ chối; artifact mới tải lại hợp lệ."""
        panel = _make_synthetic_m5_panel(n_days=160, n_series=6, seed=55)
        evaluator = M5HierarchyMatrixEvaluator(panel["sales_val_df"])
        store = Stage4FeatureStore(
            sales_val_df=panel["sales_val_df"],
            sales_mat=panel["sales_mat"],
            price_mat=panel["price_mat"],
            calendar_df=panel["calendar_df"],
            day_cols=panel["day_cols"],
        )
        cfg = {
            "project": {"seed": 42},
            "cv": {"weight_window_days": 28, "embargo_days": 0},
            "satisficing_thresholds": {
                "max_train_time_sec": 300.0,
                "max_ram_mb": 16384.0,
                "min_pred": 0.0,
            },
        }
        paths = M5Paths.from_root(tmp_path)
        params, n_est, es = _build_lgb_train_params(
            {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "min_child_samples": 5,
                "subsample": 0.8,
                "subsample_freq": 1,
                "n_estimators": 8,
                "early_stopping_rounds": 4,
                "n_jobs": 1,
            }
        )
        ctx_new = {
            "fit_context_sha256": "a" * 64,
            "eval_context_sha256": "b" * 64,
        }
        res = run_lgbm_experiment(
            exp_id="E04",
            hypothesis="Cache integrity check",
            model_name="lightgbm_tweedie",
            spec=Stage4FeatureSpec(
                filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
            ),
            lgb_params=params,
            n_estimators=n_est,
            early_stopping_rounds=es,
            store=store,
            evaluator=evaluator,
            fold_splits=panel["fold_splits"],
            cfg=cfg,
            paths=paths,
            reference_wrmsse=2.0,
            save_models=False,
            log_to_csv=False,
            context_fingerprints=ctx_new,
        )
        meta_path = Path(res["meta_path"])

        # Khớp ngữ cảnh mới -> cache hit
        loaded_ok = _try_load_cached_meta(
            meta_path,
            price_mat=panel["price_mat"],
            fold_splits=panel["fold_splits"],
            require_release_zero_compliance=True,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
            expected_exp_id="E04",
            expected_model_name="lightgbm_tweedie",
            expected_fit_context_sha256="a" * 64,
            expected_eval_context_sha256="b" * 64,
        )
        assert loaded_ok is not None

        # Khác fit_context_sha256 (mô phỏng artifact cũ trước sửa Phần 03) -> bị từ chối!
        loaded_stale = _try_load_cached_meta(
            meta_path,
            price_mat=panel["price_mat"],
            fold_splits=panel["fold_splits"],
            require_release_zero_compliance=True,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
            expected_exp_id="E04",
            expected_model_name="lightgbm_tweedie",
            expected_fit_context_sha256="c" * 64,
            expected_eval_context_sha256="b" * 64,
        )
        assert loaded_stale is None
