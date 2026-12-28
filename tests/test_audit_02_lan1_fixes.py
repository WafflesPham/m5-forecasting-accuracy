"""Bộ kiểm thử hồi quy và phản ví dụ cho 16 phát hiện Phúc tra Phần 02 lần 1 (TV2 — v4).

Kiểm chứng trực tiếp bằng dữ liệu tổng hợp & thư viện ML thật (LightGBM, XGBoost, CatBoost, Optuna):
- PT02-L1-01: Chọn đặc trưng & loss độc lập outer CV (tích hợp có đảo thứ hạng).
- PT02-L1-02: E10 không tự chèn best_lgbm_exp_id; kiểm tra đủ biên cấu hình candidate_exp_ids.
- PT02-L1-03: Cưỡng chế t - lag <= max(train_idx) cho mọi H và embargo (inner & outer).
- PT02-L1-04: Chặn lịch sử L9 quá ngắn (T=8,28,40,56) và tách rời nhãn ở biên T=57.
- PT02-L1-05: Cửa sổ trọng số L9 tách riêng theo W != H + spy trực tiếp Dataset LightGBM.
- PT02-L1-06: Cô lập checkpoint & Optuna study theo ngữ cảnh thời gian/dữ liệu/cấu hình.
- PT02-L1-07: Cache OOF phân biệt lịch fold, thứ tự SKU, dữ liệu, ngân sách, W và chấm lại eval.
- PT02-L1-08: L9 hỗ trợ rolling window (t_start > 0) và embargo > 0 đúng căn chỉnh ngày.
- PT02-L1-09: L9 từ chối doanh số dương đi kèm giá thiếu/<=0, giữ structural zero cho sales=0.
- PT02-L1-10: E01 luôn kiểm SHA-256 trước khi phân nhánh metric_version.
- PT02-L1-11: Từ chối metadata/điểm/OOF vô lý (âm, NaN, Inf, bool, sai ID, lệch mean).
- PT02-L1-12: Cache hit luôn tính lại baseline/delta/decision và cập nhật metadata + CSV.
- PT02-L1-13: Optuna resume sau 1 và 2 trial khớp bit-for-bit với chạy liên tục.
- PT02-L1-14: Seed và kết quả E10/E12/reconciliation bất biến theo hoán vị thứ tự fold.
- PT02-L1-15: Mặt nạ causal release-zero tách khỏi lọc hàng train, nhất quán tạo & nạp cache.
- PT02-L1-16: README.md khớp đường dẫn mặc định v4 và phân biệt rõ lịch sử v1/v2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import m5_forecasting.train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.temporal_integrity import (
    DEFAULT_E10_CANDIDATE_EXP_IDS,
    derive_stable_fold_seed,
)
from m5_forecasting.train import (
    E01FeatureBuilder,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _apply_config_paths,
    _compute_l9_group_weights,
    _resolve_baseline_e01_wrmsse,
    _resolve_stage4_config,
    _try_load_cached_meta,
    build_l9_origin_dataset,
    build_price_matrix,
    compute_file_sha256,
    run_e01_lightgbm_baseline,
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
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# PT02-L1-01 — Tích hợp có đảo thứ hạng qua run_stage4_suite
# ---------------------------------------------------------------------------


def test_pt02_l1_01_stage4_suite_rank_flip_no_backward_leakage(tmp_path: Path) -> None:
    """Đổi nhãn fold cuối làm đảo thứ hạng thật, nhưng mọi dự báo fold 0 phải bất biến."""

    def _run_scenario(root_dir: Path, zero_late_fold: bool) -> dict[str, Any]:
        paths, cfg, _, fold_splits = _setup_minimal_stage4_workspace(
            root_dir, with_e01=False
        )
        if zero_late_fold:
            sales_p = paths.raw_data_dir / "sales_train_validation.csv"
            df = pd.read_csv(sales_p)
            for d in range(61, 66):
                df[f"d_{d}"] = 0
            df.to_csv(sales_p, index=False)

        # Dùng cấu hình gọn nhẹ chạy thật LightGBM, XGBoost CPU, Optuna, E10, E11, E11-DIR, E12.
        cfg["stage4"]["lgbm_ablation"] = {
            "n_estimators": 10,
            "early_stopping_rounds": 3,
            "learning_rate": 0.18,
            "num_leaves": 9,
            "min_child_samples": 5,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "deterministic": True,
            "force_col_wise": True,
            "n_jobs": 1,
        }
        cfg["stage4"]["xgboost"] = {
            "n_estimators": 5,
            "early_stopping_rounds": 2,
            "learning_rate": 0.15,
            "max_depth": 3,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "prefer_gpu": False,
        }
        cfg["stage4"]["optuna"] = {
            "n_trials": 2,
            "search_n_estimators": 4,
            "search_early_stopping_rounds": 2,
            "final_n_estimators": 5,
            "final_early_stopping_rounds": 2,
            "space": {
                "learning_rate": [0.05, 0.2],
                "num_leaves": [4, 9],
                "min_child_samples": [2, 6],
                "colsample_bytree": [0.8, 1.0],
                "subsample": [0.8, 1.0],
                "subsample_freq": [0, 1],
                "reg_alpha": [1e-3, 1.0],
                "reg_lambda": [1e-3, 1.0],
            },
        }
        cfg["stage4"]["ensemble"] = {
            "candidate_exp_ids": ["E05", "E08"],
            "n_random_starts": 5,
            "max_opt_iter": 30,
            "check_reconciliation": True,
        }
        cfg["stage4"]["e11_e13"] = {
            "selective_monotone_cols": ["price_rel_to_hist"],
            "l9_dataset": {"stride": 2, "min_origin": 10, "clip_bounds": [0.75, 1.25]},
            "l9_lgbm": {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 2,
                "n_estimators": 8,
                "early_stopping_rounds": 3,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            },
        }
        cfg["baseline"] = {
            "tier2_lightgbm_tweedie": {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
                "n_estimators": 10,
                "early_stopping_rounds": 3,
                "learning_rate": 0.18,
                "num_leaves": 9,
                "min_child_samples": 5,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            }
        }
        # Chạy E01 thật trên đúng dữ liệu.
        cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
        prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
        sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
        day_cols = [f"d_{i}" for i in range(1, 66)]
        sales_mat = sales_df[day_cols].to_numpy(dtype=np.float32)
        price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
        evaluator = M5HierarchyMatrixEvaluator(sales_df)
        e01_builder = E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols)
        run_e01_lightgbm_baseline(
            sales_mat=sales_mat,
            price_mat=price_mat,
            feature_builder=e01_builder,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=paths,
            log_to_csv=True,
        )
        out = run_stage4_suite(
            config=cfg,
            paths=paths,
            experiments=[
                "E02", "E03", "E04", "E05", "E06a", "E08", "E09", "E10", "E11", "E11-DIR", "E12"
            ],
        )
        return out

    out_base = _run_scenario(tmp_path / "base", zero_late_fold=False)
    out_mut = _run_scenario(tmp_path / "mut", zero_late_fold=True)

    # Xác nhận điểm đánh giá thực sự thay đổi ở fold 1 VÀ thứ hạng thực sự bị đảo ngược.
    assert abs(
        out_base["experiments"]["E02"]["fold_wrmsse"][1]
        - out_mut["experiments"]["E02"]["fold_wrmsse"][1]
    ) > 1e-3
    assert out_base["best_single_exp_id"] != out_mut["best_single_exp_id"], (
        "Scenario must trigger an actual best_single rank flip."
    )
    # Sau khi sửa LOO TE (TV2-P03-08) và bật subsample_freq=1 (TV2-P03-09), E04 có thể
    # thắng E03 trên cả 2 kịch bản; vẫn xác minh nghiêm ngặt tồn tại cặp thí nghiệm đảo thứ hạng.
    rank_ids = ("E02", "E03", "E04", "E05", "E06a", "E08")
    has_pairwise_flip = any(
        (
            out_base["experiments"][a]["val_wrmsse_mean"]
            < out_base["experiments"][b]["val_wrmsse_mean"]
        )
        and (
            out_mut["experiments"][b]["val_wrmsse_mean"]
            < out_mut["experiments"][a]["val_wrmsse_mean"]
        )
        for a in rank_ids
        for b in rank_ids
        if a != b
    )
    assert has_pairwise_flip, "Scenario must trigger at least one pairwise rank flip."

    # Kiểm tra bất biến tuyệt đối (<= 1e-6) cho mọi thí nghiệm trên fold 0:
    # spec, objective, tweedie power, best_iter, và dự báo OOF fold 0.
    for eid in ("E02", "E03", "E04", "E05", "E06a", "E08", "E09", "E10", "E11", "E11-DIR", "E12"):
        r_a = out_base["experiments"][eid]
        r_b = out_mut["experiments"][eid]
        if "feature_spec" in r_a:
            assert r_a["feature_spec"] == r_b["feature_spec"], f"{eid} feature_spec drifted!"
        if "fold_best_iterations" in r_a:
            assert r_a["fold_best_iterations"][0] == r_b["fold_best_iterations"][0], (
                f"{eid} fold 0 best_iter drifted!"
            )
        oof_a = np.load(r_a["oof_path"])
        oof_b = np.load(r_b["oof_path"])
        max_diff_f0 = float(np.max(np.abs(oof_a[0] - oof_b[0])))
        assert max_diff_f0 <= 1e-6, f"{eid} fold 0 OOF leaked late labels: max_diff={max_diff_f0}"


# ---------------------------------------------------------------------------
# PT02-L1-02 — E10 candidate_exp_ids edge cases & no CV-winner insertion
# ---------------------------------------------------------------------------


def test_pt02_l1_02_e10_candidate_selection_edge_cases(tmp_path: Path) -> None:
    """E10 không chèn best_lgbm_exp_id; từ chối null/empty/unknown; hỗ trợ thiếu khóa cố định."""
    paths, cfg, _, _ = _setup_minimal_stage4_workspace(
        tmp_path / "ws_e10", with_e01=True, e01_score=0.90
    )

    # 1. candidate_exp_ids = null -> ValueError tường minh.
    cfg_null = json.loads(json.dumps(cfg))
    cfg_null["stage4"]["ensemble"]["candidate_exp_ids"] = None
    with pytest.raises(ValueError, match="null"):
        run_stage4_suite(config=cfg_null, paths=paths, experiments=["E10"])

    # 2. candidate_exp_ids = [] -> ValueError tường minh.
    cfg_empty = json.loads(json.dumps(cfg))
    cfg_empty["stage4"]["ensemble"]["candidate_exp_ids"] = []
    with pytest.raises(ValueError, match="non-empty"):
        run_stage4_suite(config=cfg_empty, paths=paths, experiments=["E10"])

    # 3. Candidate sai ID -> ValueError tường minh.
    cfg_bad = json.loads(json.dumps(cfg))
    cfg_bad["stage4"]["ensemble"]["candidate_exp_ids"] = ["E05", "E99"]
    with pytest.raises(ValueError, match="E99"):
        run_stage4_suite(config=cfg_bad, paths=paths, experiments=["E10"])

    # 4. Thiếu khóa candidate_exp_ids -> dùng đúng danh sách cố định DEFAULT_E10_CANDIDATE_EXP_IDS,
    # KHÔNG chèn E02 kể cả khi E02 có điểm tốt hơn.
    cfg_omit = json.loads(json.dumps(cfg))
    cfg_omit["stage4"]["e06_variants"].append(
        {
            "exp_id": "E06b",
            "objective": "poisson",
            "tweedie_variance_power": None,
            "label": "Poisson",
        }
    )
    cfg_omit["stage4"]["ensemble"].pop("candidate_exp_ids", None)
    with pytest.raises(FileNotFoundError) as exc_info:
        run_stage4_suite(config=cfg_omit, paths=paths, experiments=["E10"])
    msg = str(exc_info.value)
    for cid in DEFAULT_E10_CANDIDATE_EXP_IDS:
        assert cid in msg
    assert "E02" not in msg


# ---------------------------------------------------------------------------
# PT02-L1-03 — Lag ngắn hơn khoảng dự báo (inner & outer, H & embargo)
# ---------------------------------------------------------------------------


def test_pt02_l1_03_causal_lag_horizon_and_embargo_enforcement() -> None:
    """Chặn min_lag < max(val_idx) - max(train_idx) ở cả H-1, H, H+embargo."""
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=110, seed=11
    )
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)

    tr_idx = np.arange(0, 90, dtype=np.int64)
    va_idx_h7 = np.arange(90, 97, dtype=np.int64)  # max_va - max_tr = 96 - 89 = 7
    va_idx_emb3 = np.arange(93, 100, dtype=np.int64)  # max_va - max_tr = 99 - 89 = 10

    # min_lag=1 < H=7 -> phải bị chặn.
    store_bad1 = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(1, 28, 35),
        min_lag=1,
        rolling_windows=(7,),
    )
    with pytest.raises(ValueError, match="PT02-L1-03"):
        store_bad1.build_fold_matrices(tr_idx, va_idx_h7, spec)

    # Biên lags rỗng với use_trend_stockout_features=True không được lỗi TypeError.
    store_empty_lags = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(),
        min_lag=6,
        rolling_windows=(7,),
    )
    with pytest.raises(ValueError, match="PT02-L1-03"):
        store_empty_lags.build_fold_matrices(
            tr_idx,
            va_idx_h7,
            Stage4FeatureSpec(use_trend_stockout_features=True),
        )

    # Biên H-1 = 6 -> phải bị chặn.
    store_bad6 = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(6, 14, 28),
        min_lag=6,
        rolling_windows=(7,),
    )
    with pytest.raises(ValueError, match="PT02-L1-03"):
        store_bad6.build_fold_matrices(tr_idx, va_idx_h7, spec)

    # Biên H = 7 (embargo=0) -> hợp lệ & X_va bất biến khi đổi nhãn validation.
    store_ok7 = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(7, 14, 28),
        min_lag=7,
        rolling_windows=(7,),
    )
    mats_a = store_ok7.build_fold_matrices(tr_idx, va_idx_h7, spec)

    sales_mut = sales_mat.copy()
    sales_mut[:, va_idx_h7] = 999.0
    store_ok7_mut = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mut,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(7, 14, 28),
        min_lag=7,
        rolling_windows=(7,),
    )
    mats_b = store_ok7_mut.build_fold_matrices(tr_idx, va_idx_h7, spec)
    np.testing.assert_array_equal(mats_a["X_va"], mats_b["X_va"])

    # Với embargo=3 (cần min_lag >= 10), min_lag=7 phải bị chặn; min_lag=10 hợp lệ & bất biến.
    with pytest.raises(ValueError, match="PT02-L1-03"):
        store_ok7.build_fold_matrices(tr_idx, va_idx_emb3, spec)

    store_ok10 = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(10, 14, 28),
        min_lag=10,
        rolling_windows=(7,),
    )
    m_e1 = store_ok10.build_fold_matrices(tr_idx, va_idx_emb3, spec)
    sales_mut2 = sales_mat.copy()
    sales_mut2[:, 90:100] = 777.0
    store_ok10_mut = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mut2,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(10, 14, 28),
        min_lag=10,
        rolling_windows=(7,),
    )
    m_e2 = store_ok10_mut.build_fold_matrices(tr_idx, va_idx_emb3, spec)
    np.testing.assert_array_equal(m_e1["X_va"], m_e2["X_va"])


# ---------------------------------------------------------------------------
# PT02-L1-04 — Lịch sử L9 quá ngắn gây chồng nhãn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("train_len", [8, 28, 40, 56])
def test_pt02_l1_04_l9_short_history_rejected(train_len: int) -> None:
    """Với H=28, lịch sử T <= 56 không đủ tách rời inner_train/inner_val -> phải báo ValueError."""
    horizon = 28
    n_days = train_len + horizon
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=n_days, seed=7
    )
    fold_splits = _make_expanding_splits([train_len], horizon=horizon)
    with pytest.raises(ValueError, match="Insufficient L9 training history"):
        build_l9_origin_dataset(
            sales_df,
            cal_df,
            sales_mat,
            price_mat,
            day_cols,
            fold_splits,
            stride=1,
            min_origin=14,
            weight_window_days=28,
        )


def test_pt02_l1_04_l9_boundary_t57_disjoint_and_outer_invariant() -> None:
    """Tại đúng biên T=57 (H=28), mọi nhãn inner_train/inner_val/full_train/outer_val tách rời."""
    horizon = 28
    train_len = 57
    n_days = train_len + horizon
    sales_df, cal_df, _, _, day_cols = _make_synthetic_panel(n_series=4, n_days=n_days, seed=7)
    sales_mat = np.ones((4, n_days), dtype=np.float32)
    price_mat = np.full((4, n_days), 2.0, dtype=np.float32)
    fold_splits = _make_expanding_splits([train_len], horizon=horizon)

    ds_a = build_l9_origin_dataset(
        sales_df, cal_df, sales_mat, price_mat, day_cols, fold_splits, stride=1, min_origin=14
    )
    sales_mut = sales_mat.copy()
    sales_mut[:, train_len:] = 100.0  # chỉ đổi outer_val
    ds_b = build_l9_origin_dataset(
        sales_df, cal_df, sales_mut, price_mat, day_cols, fold_splits, stride=1, min_origin=14
    )
    for block in ("train", "inner_val", "full_train"):
        for idx in range(4):
            np.testing.assert_array_equal(
                ds_a["folds"][0][block][idx], ds_b["folds"][0][block][idx]
            )


# ---------------------------------------------------------------------------
# PT02-L1-05 — Cửa sổ trọng số W độc lập H + spy LightGBM Dataset
# ---------------------------------------------------------------------------


def test_pt02_l1_05_l9_weight_window_decoupled_from_h_and_spy_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Truyền đúng W != H qua builder, group_weights, LightGBM Dataset (inner & full refit)."""
    n_days = 140
    horizon = 28
    t_end = 112
    sales_df, cal_df, _, _, day_cols = _make_synthetic_panel(n_series=4, n_days=n_days, seed=5)
    sales_df["dept_id"] = ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOBBIES_1"]
    sales_df["cat_id"] = ["FOODS", "FOODS", "HOBBIES", "HOBBIES"]
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"

    sales_mat = np.ones((4, n_days), dtype=np.float32)
    price_mat = np.full((4, n_days), 2.0, dtype=np.float32)
    # T_inner = 84 (index 83), inner W=7 là d78..d84 (indices 77..83): nhóm 0 bán 4.
    sales_mat[:2, 77:84] = 4.0
    # T = 112 (index 111), full W=7 là d106..d112 (indices 105..111): nhóm 0 bán 7.
    sales_mat[:2, 105:112] = 7.0
    fold_splits = _make_expanding_splits([t_end], horizon=horizon)

    # Kiểm tra oracle tính tay cho W=7, 28, 35, 1.
    for w_days in (7, 28, 35, 1):
        ds = build_l9_origin_dataset(
            sales_df,
            cal_df,
            sales_mat,
            price_mat,
            day_cols,
            fold_splits,
            stride=4,
            min_origin=10,
            weight_window_days=w_days,
        )
        fd = ds["folds"][0]
        assert fd["weight_window_days"] == w_days
        assert len(fd["inner_weight_days"]) == w_days
        assert len(fd["full_weight_days"]) == w_days
        # Oracle độc lập (vòng lặp thuần NumPy):
        for w_idx, got_w in (
            (fd["inner_weight_days"], fd["inner_group_weights"]),
            (fd["full_weight_days"], fd["group_weights"]),
        ):
            r0 = float(np.sum(sales_mat[:2, w_idx] * price_mat[:2, w_idx]))
            r1 = float(np.sum(sales_mat[2:, w_idx] * price_mat[2:, w_idx]))
            exp_w = np.array([r0 / (r0 + r1), r1 / (r0 + r1)], dtype=np.float64)
            np.testing.assert_allclose(got_w, exp_w, rtol=1e-6)

    # Kiểm tra W=7 khớp đúng con số phản ví dụ: inner [1.6, 0.4], full [1.75, 0.25].
    ds7 = build_l9_origin_dataset(
        sales_df, cal_df, sales_mat, price_mat, day_cols, fold_splits,
        stride=4, min_origin=10, weight_window_days=7,
    )
    np.testing.assert_allclose(ds7["folds"][0]["inner_group_weights"] * 2.0, [1.6, 0.4], rtol=1e-6)
    np.testing.assert_allclose(ds7["folds"][0]["group_weights"] * 2.0, [1.75, 0.25], rtol=1e-6)

    # Kiểm tra W không hợp lệ bị từ chối.
    for bad_w in (0, -5, True):
        with pytest.raises(ValueError, match="weight_window_days"):
            build_l9_origin_dataset(
                sales_df, cal_df, sales_mat, price_mat, day_cols, fold_splits,
                weight_window_days=bad_w,  # type: ignore[arg-type]
            )

    # Spy trực tiếp lgb.train trong run_e12_l9_reconciliation với W=7.
    captured_weights: list[np.ndarray] = []
    orig_lgb_train = lgb.train

    def _spy_lgb_train(*args: Any, **kwargs: Any) -> Any:
        train_set = kwargs.get("train_set", args[1] if len(args) > 1 else None)
        if train_set is not None and train_set.get_weight() is not None:
            captured_weights.append(np.asarray(train_set.get_weight(), dtype=np.float64).copy())
        return orig_lgb_train(*args, **kwargs)

    monkeypatch.setattr(lgb, "train", _spy_lgb_train)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    base_oof = np.ones((1, 4, horizon), dtype=np.float32)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 7},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "e11_e13": {
                "l9_dataset": {"stride": 4, "min_origin": 10, "clip_bounds": [0.75, 1.25]},
                "l9_lgbm": {
                    "n_estimators": 5,
                    "early_stopping_rounds": 2,
                    "num_leaves": 7,
                    "min_child_samples": 2,
                    "n_jobs": 1,
                },
            }
        },
    }
    res = run_e12_l9_reconciliation(
        base_oof=base_oof,
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "e12_w7"),
        reference_wrmsse=1.0,
        log_to_csv=False,
    )
    assert res["weight_window_days"] == 7
    assert len(captured_weights) == 2  # inner ES fit + full refit
    assert set(np.round(captured_weights[0], 4).tolist()) == {0.4, 1.6}
    assert set(np.round(captured_weights[1], 4).tolist()) == {0.25, 1.75}


# ---------------------------------------------------------------------------
# PT02-L1-06 & PT02-L1-13 — Cô lập checkpoint/study & Optuna resume bit-exact
# ---------------------------------------------------------------------------


def test_pt02_l1_06_checkpoint_and_optuna_study_context_isolation(tmp_path: Path) -> None:
    """Cùng fold_id=0 nhưng khác mốc (T=98 vs T=91) không dùng nhầm checkpoint/study."""
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=105, seed=19
    )
    sales_mat[:, 91:98] = 6.0
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    store = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(7, 14, 28),
        min_lag=7,
        rolling_windows=(7,),
    )
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 7, "embargo_days": 0},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "optuna": {
                "n_trials": 2,
                "search_n_estimators": 5,
                "search_early_stopping_rounds": 2,
                "final_n_estimators": 6,
                "final_early_stopping_rounds": 2,
                "space": {
                    "learning_rate": [0.05, 0.2],
                    "num_leaves": [4, 9],
                    "min_child_samples": [2, 6],
                    "colsample_bytree": [0.8, 1.0],
                    "subsample": [0.8, 1.0],
                    "subsample_freq": [0, 1],
                    "reg_alpha": [1e-3, 1.0],
                    "reg_lambda": [1e-3, 1.0],
                },
            }
        },
    }
    base_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 3,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }
    split_98 = _make_expanding_splits([98], horizon=7)
    split_91 = _make_expanding_splits([91], horizon=7)

    # Chạy sạch T=91 ở thư mục riêng.
    res_clean = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="clean",
        spec=spec,
        base_lgb_params=base_params,
        store=store,
        evaluator=evaluator,
        fold_splits=split_91,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "clean_91"),
        reference_wrmsse=5.0,
        save_models=False,
        log_to_csv=False,
    )
    # Chạy T=98 rồi T=91 trong CÙNG thư mục chia sẻ (cùng fold_id=0).
    shared_paths = M5Paths.from_root(tmp_path / "shared")
    run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="late98",
        spec=spec,
        base_lgb_params=base_params,
        store=store,
        evaluator=evaluator,
        fold_splits=split_98,
        cfg=cfg,
        paths=shared_paths,
        reference_wrmsse=5.0,
        save_models=False,
        log_to_csv=False,
    )
    res_shared = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="early91",
        spec=spec,
        base_lgb_params=base_params,
        store=store,
        evaluator=evaluator,
        fold_splits=split_91,
        cfg=cfg,
        paths=shared_paths,
        reference_wrmsse=5.0,
        save_models=False,
        log_to_csv=False,
    )
    oof_clean = np.load(res_clean["oof_path"])
    oof_shared = np.load(res_shared["oof_path"])
    np.testing.assert_allclose(oof_shared, oof_clean, atol=1e-6)
    assert res_shared["fold_best_params"] == res_clean["fold_best_params"]


def test_pt02_l1_13_optuna_resume_exact_reproducibility(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ngắt sau trial 1 và sau trial 2 rồi resume phải khớp bit-for-bit với chạy liên tục."""
    import optuna

    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=105, seed=23
    )
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    store = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(7, 14, 28),
        min_lag=7,
        rolling_windows=(7,),
    )
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    fold_splits = _make_expanding_splits([98], horizon=7)
    cfg = {
        "project": {"seed": 43},
        "cv": {"weight_window_days": 7, "embargo_days": 0},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "optuna": {
                "n_trials": 3,
                "search_n_estimators": 5,
                "search_early_stopping_rounds": 2,
                "final_n_estimators": 6,
                "final_early_stopping_rounds": 2,
                "space": {
                    "learning_rate": [0.04, 0.15],
                    "num_leaves": [4, 11],
                    "min_child_samples": [2, 8],
                    "colsample_bytree": [0.7, 1.0],
                    "subsample": [0.7, 1.0],
                    "subsample_freq": [0, 1],
                    "reg_alpha": [1e-3, 1.0],
                    "reg_lambda": [1e-3, 1.0],
                },
            }
        },
    }
    base_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 3,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }

    # Chạy liên tục 3 trials.
    res_cont = run_optuna_lgbm_experiment(
        exp_id="E09",
        hypothesis="cont",
        spec=spec,
        base_lgb_params=base_params,
        store=store,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "cont"),
        reference_wrmsse=5.0,
        save_models=False,
        log_to_csv=False,
    )
    study_cont = json.loads(Path(res_cont["optuna_study_path"]).read_text(encoding="utf-8"))
    oof_cont = np.load(res_cont["oof_path"])

    # Thử ngắt sau 1 trial và sau 2 trials.
    orig_optimize = optuna.study.Study.optimize
    for cut_after in (1, 2):
        res_paths = M5Paths.from_root(tmp_path / f"interrupt_{cut_after}")

        def _interrupt_once(self: Any, func: Any, n_trials: int = 1, **kwargs: Any) -> Any:
            orig_optimize(self, func, n_trials=min(cut_after, n_trials), **kwargs)
            raise RuntimeError(f"Simulated crash after {cut_after} trial(s)")

        monkeypatch.setattr(optuna.study.Study, "optimize", _interrupt_once)
        with pytest.raises(RuntimeError, match="Simulated crash"):
            run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis="interrupted",
                spec=spec,
                base_lgb_params=base_params,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=res_paths,
                reference_wrmsse=5.0,
                save_models=False,
                log_to_csv=False,
            )

        monkeypatch.setattr(optuna.study.Study, "optimize", orig_optimize)
        res_resumed = run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis="resumed",
            spec=spec,
            base_lgb_params=base_params,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=res_paths,
            reference_wrmsse=5.0,
            save_models=False,
            log_to_csv=False,
        )
        study_res = json.loads(Path(res_resumed["optuna_study_path"]).read_text(encoding="utf-8"))
        t_cont = study_cont["fold_studies"][0]["trials"]
        t_res = study_res["fold_studies"][0]["trials"]
        assert len(t_res) == len(t_cont) == 3
        for tc, tr in zip(t_cont, t_res):
            assert tr["trial"] == tc["trial"]
            assert tr["params"] == tc["params"]
            assert tr["wrmsse"] == pytest.approx(tc["wrmsse"], rel=1e-9, abs=1e-9)
        assert res_resumed["fold_best_params"] == res_cont["fold_best_params"]
        assert res_resumed["fold_best_iterations"] == res_cont["fold_best_iterations"]
        np.testing.assert_allclose(np.load(res_resumed["oof_path"]), oof_cont, atol=1e-9)


# ---------------------------------------------------------------------------
# PT02-L1-07 — Cache OOF context invalidation (budget, fold IDs, SKU order, eval rescore)
# ---------------------------------------------------------------------------


def test_pt02_l1_07_oof_cache_context_invalidation(tmp_path: Path) -> None:
    """Đổi n_estimators hoặc đảo thứ tự SKU phải vô hiệu cache; đổi riêng nhãn cuối thì chấm lại."""
    paths, cfg, _, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path / "ws_cache", with_e01=True, e01_score=2.0
    )
    cfg["stage4"]["lgbm_ablation"] = {
        "n_estimators": 8,
        "early_stopping_rounds": 3,
        "learning_rate": 0.15,
        "num_leaves": 7,
        "min_child_samples": 3,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }
    out_8 = run_stage4_suite(config=cfg, paths=paths, experiments=["E02"])
    sha_8 = out_8["experiments"]["E02"]["oof_sha256"]

    # Đổi ngân sách n_estimators 8 -> 1 (force=False): phải miss cache và khớp chạy sạch.
    cfg_1 = json.loads(json.dumps(cfg))
    cfg_1["stage4"]["lgbm_ablation"]["n_estimators"] = 1
    out_1_cached_path = run_stage4_suite(config=cfg_1, paths=paths, experiments=["E02"])
    out_1_force = run_stage4_suite(config=cfg_1, paths=paths, experiments=["E02"], force=True)
    assert out_1_cached_path["experiments"]["E02"]["oof_sha256"] == (
        out_1_force["experiments"]["E02"]["oof_sha256"]
    )
    assert out_1_cached_path["experiments"]["E02"]["oof_sha256"] != sha_8
    assert out_1_cached_path["experiments"]["E02"]["fold_best_iterations"] == [1, 1]

    # Chỉ đổi nhãn fold cuối (d_61..d_65): fit_context không đổi -> giữ OOF SHA nhưng chấm lại!
    score_before = out_1_force["experiments"]["E02"]["val_wrmsse_mean"]
    oof_sha_before = out_1_force["experiments"]["E02"]["oof_sha256"]
    sales_p = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_p)
    for d in range(61, 66):
        df[f"d_{d}"] = 50
    df.to_csv(sales_p, index=False)

    out_rescored = run_stage4_suite(config=cfg_1, paths=paths, experiments=["E02"])
    assert out_rescored["experiments"]["E02"]["oof_sha256"] == oof_sha_before
    assert abs(out_rescored["experiments"]["E02"]["val_wrmsse_mean"] - score_before) > 1e-3


# ---------------------------------------------------------------------------
# PT02-L1-08 — L9 rolling window & embargo alignment
# ---------------------------------------------------------------------------


def test_pt02_l1_08_l9_rolling_window_and_embargo_alignment() -> None:
    """L9 dùng đúng train_idx/val_idx cho rolling window (t_start>0) và embargo=3."""
    n_days = 150
    horizon = 28
    embargo = 3
    sales_df, cal_df, _, _, day_cols = _make_synthetic_panel(n_series=4, n_days=n_days, seed=31)
    sales_df["dept_id"] = ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOBBIES_1"]
    sales_df["cat_id"] = ["FOODS", "FOODS", "HOBBIES", "HOBBIES"]
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"

    # Doanh số bằng đúng d_num (1..n_days) để kiểm tra mapping ngày.
    d_vals = np.arange(1, n_days + 1, dtype=np.float32)
    sales_mat = np.tile(d_vals[None, :], (4, 1))
    price_mat = np.full((4, n_days), 2.0, dtype=np.float32)

    # 1. Embargo = 3: train d_1..d_112 (idx 0..111), val d_116..d_143 (idx 115..142).
    # Lưu ý 2*(H+embargo)+1 = 2*31+1 = 63 <= 112.
    tr_idx = np.arange(0, 112, dtype=np.int64)
    va_idx = np.arange(112 + embargo, 112 + embargo + horizon, dtype=np.int64)
    split_emb = [{"fold": 0, "train_idx": tr_idx, "val_idx": va_idx}]
    ds_emb = build_l9_origin_dataset(
        sales_df, cal_df, sales_mat, price_mat, day_cols, split_emb,
        stride=2, min_origin=10, weight_window_days=28,
    )
    va_y = ds_emb["folds"][0]["val"][2].reshape(horizon, 2)
    # Mỗi nhóm L9 gồm 2 SKU nên tổng doanh số ngày d_k bằng 2 * d_k.
    expected_val_days = np.arange(116, 116 + horizon, dtype=np.float32)
    np.testing.assert_allclose(va_y[:, 0] / 2.0, expected_val_days, atol=1e-5)

    # 2. Rolling window: train bắt đầu từ idx 30 (d_31..d_112, len=82 >= 57), val d_113..d_140.
    tr_roll = np.arange(30, 112, dtype=np.int64)
    va_roll = np.arange(112, 112 + horizon, dtype=np.int64)
    split_roll = [{"fold": 0, "train_idx": tr_roll, "val_idx": va_roll}]
    ds_r1 = build_l9_origin_dataset(
        sales_df, cal_df, sales_mat, price_mat, day_cols, split_roll,
        stride=2, min_origin=10, weight_window_days=28,
    )
    sales_mut = sales_mat.copy()
    sales_mut[:, :30] = 9999.0  # thay dữ liệu TRƯỚC cửa sổ rolling
    ds_r2 = build_l9_origin_dataset(
        sales_df, cal_df, sales_mut, price_mat, day_cols, split_roll,
        stride=2, min_origin=10, weight_window_days=28,
    )
    for block in ("train", "inner_val", "full_train", "val"):
        for idx in range(4):
            np.testing.assert_array_equal(
                ds_r1["folds"][0][block][idx], ds_r2["folds"][0][block][idx]
            )


# ---------------------------------------------------------------------------
# PT02-L1-09 — Doanh số dương thiếu giá bị từ chối ở L9 group weights
# ---------------------------------------------------------------------------


def test_pt02_l1_09_l9_positive_sales_missing_price_rejected() -> None:
    """Doanh số dương đi kèm giá NaN/<=0/+inf bị từ chối; sales=0 giá NaN hợp lệ."""
    group_codes = np.array([0, 0, 1, 1], dtype=np.int64)
    w_days = np.arange(5, dtype=np.int64)
    base_sales = np.array(
        [[2, 0, 1, 0, 3], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]],
        dtype=np.float32,
    )
    base_price = np.full((4, 5), 2.0, dtype=np.float32)

    # Structural zero: sales=0 và giá NaN -> hợp lệ.
    p_sz = base_price.copy()
    p_sz[1, :] = np.nan
    gw, gwn = _compute_l9_group_weights(base_sales, p_sz, group_codes, 2, w_days)
    assert np.isclose(gw.sum(), 1.0)
    assert np.isclose(gwn.sum(), 2.0)

    # Doanh số dương nhưng giá NaN / 0 / âm / +inf -> đều báo ValueError.
    for bad_val in (np.nan, 0.0, -1.5, np.inf):
        p_bad = base_price.copy()
        p_bad[0, 2] = bad_val
        with pytest.raises(ValueError):
            _compute_l9_group_weights(
                base_sales,
                p_bad,
                group_codes,
                2,
                w_days,
                fold_id=0,
                sku_ids=["I0", "I1", "I2", "I3"],
            )

    # Doanh số âm hoặc NaN -> báo ValueError.
    for bad_s in (-1.0, np.nan):
        s_bad = base_sales.copy()
        s_bad[0, 0] = bad_s
        with pytest.raises(ValueError):
            _compute_l9_group_weights(s_bad, base_price, group_codes, 2, w_days)


# ---------------------------------------------------------------------------
# PT02-L1-10 & PT02-L1-11 — E01 SHA kiểm trước metric_version & từ chối metadata vô lý
# ---------------------------------------------------------------------------


def test_pt02_l1_10_e01_sha_verified_across_metric_versions(tmp_path: Path) -> None:
    """Khi E01 metadata có SHA, sai SHA luôn bị chặn kể cả khi metric_version khác."""
    sales_df, _, sales_mat, price_mat, _ = _make_synthetic_panel(n_series=4, n_days=40, seed=17)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    fold_splits = _make_expanding_splits([30, 35], horizon=5)

    oof_p = tmp_path / "oof_e01.npy"
    np.save(oof_p, np.ones((2, 4, 5), dtype=np.float32))
    good_sha = compute_file_sha256(oof_p)

    # 1. Legacy metric_version + SHA đúng -> chấm lại hợp lệ.
    meta_ok = tmp_path / "e01_ok.json"
    meta_ok.write_text(
        json.dumps(
            {
                "exp_id": "E01",
                "metric_version": "legacy_v1",
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": oof_p.name,
                "oof_sha256": good_sha,
            }
        ),
        encoding="utf-8",
    )
    score_ok = _resolve_baseline_e01_wrmsse(
        meta_ok, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=5,
        require_cv_protocol_version=True,
    )
    assert np.isfinite(score_ok) and score_ok >= 0.0

    # 2. Legacy metric_version + SHA toàn f (sai) -> PHẢI chặn bằng ValueError!
    meta_bad_sha = tmp_path / "e01_bad_sha.json"
    meta_bad_sha.write_text(
        json.dumps(
            {
                "exp_id": "E01",
                "metric_version": "legacy_v1",
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": oof_p.name,
                "oof_sha256": "f" * 64,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="integrity check failed"):
        _resolve_baseline_e01_wrmsse(
            meta_bad_sha, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=5,
            require_cv_protocol_version=True,
        )

    # 3. Sửa OOF thành 80 nhưng giữ SHA cũ dưới legacy metric_version -> PHẢI chặn!
    np.save(oof_p, np.full((2, 4, 5), 80.0, dtype=np.float32))
    with pytest.raises(ValueError, match="integrity check failed"):
        _resolve_baseline_e01_wrmsse(
            meta_ok, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=5,
            require_cv_protocol_version=True,
        )


def test_pt02_l1_11_invalid_metadata_and_scores_rejected(tmp_path: Path) -> None:
    """Từ chối điểm âm, NaN, Inf, bool, sai exp_id, OOF âm và lệch mean vs fold_wrmsse."""
    sales_df, _, sales_mat, price_mat, _ = _make_synthetic_panel(n_series=4, n_days=40, seed=19)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    fold_splits = _make_expanding_splits([30, 35], horizon=5)

    oof_p = tmp_path / "oof_e08.npy"
    np.save(oof_p, np.ones((2, 4, 5), dtype=np.float32))
    sha = compute_file_sha256(oof_p)

    def _base_meta() -> dict[str, Any]:
        return {
            "exp_id": "E08",
            "model_name": "xgboost",
            "val_wrmsse_mean": 0.70,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [0.70, 0.70],
            "metric_version": train_mod.WRMSSE_METRIC_VERSION,
            "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": train_mod.STRUCTURAL_ZERO_RULE_VERSION,
            "oof_path": oof_p.name,
            "oof_sha256": sha,
        }

    # Các trường hợp metadata hỏng đều phải trả None tại _try_load_cached_meta.
    bad_cases: list[dict[str, Any]] = [
        {**_base_meta(), "val_wrmsse_mean": -0.2, "fold_wrmsse": [-0.2, -0.2]},
        {**_base_meta(), "val_wrmsse_mean": float("nan")},
        {**_base_meta(), "val_wrmsse_mean": float("-inf")},
        {**_base_meta(), "val_wrmsse_mean": True},
        {**_base_meta(), "exp_id": "E11"},
        {**_base_meta(), "val_wrmsse_mean": 0.001, "fold_wrmsse": [0.9, 0.9]},
    ]
    for i, payload in enumerate(bad_cases):
        mp = tmp_path / f"bad_{i}.json"
        mp.write_text(json.dumps(payload), encoding="utf-8")
        assert (
            _try_load_cached_meta(
                mp,
                price_mat=price_mat,
                fold_splits=fold_splits,
                expected_exp_id="E08",
                expected_model_name="xgboost",
                require_cv_protocol_version=True,
                require_oof_fingerprint=True,
            )
            is None
        ), f"Bad case {i} should have been rejected!"

    # OOF chứa giá trị âm (-1.0) -> phải bị từ chối.
    oof_neg = tmp_path / "oof_neg.npy"
    np.save(oof_neg, np.full((2, 4, 5), -1.0, dtype=np.float32))
    mp_neg = tmp_path / "bad_neg_oof.json"
    mp_neg.write_text(
        json.dumps(
            {**_base_meta(), "oof_path": oof_neg.name, "oof_sha256": compute_file_sha256(oof_neg)}
        ),
        encoding="utf-8",
    )
    assert (
        _try_load_cached_meta(
            mp_neg, price_mat=price_mat, fold_splits=fold_splits, expected_exp_id="E08"
        )
        is None
    )

    # E01 lệch val_wrmsse_mean=0.001 vs fold_wrmsse=[0.9, 0.9] -> phải bị từ chối.
    mp_e01 = tmp_path / "e01_inconsistent.json"
    mp_e01.write_text(
        json.dumps(
            {
                "exp_id": "E01",
                "val_wrmsse_mean": 0.001,
                "fold_wrmsse": [0.9, 0.9],
                "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": oof_p.name,
                "oof_sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent E01 metadata"):
        _resolve_baseline_e01_wrmsse(
            mp_e01, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=5,
            require_cv_protocol_version=True,
        )

    # E01 OOF chứa giá trị âm dù SHA khớp -> phải bị từ chối.
    mp_e01_neg = tmp_path / "e01_neg_oof.json"
    mp_e01_neg.write_text(
        json.dumps(
            {
                "exp_id": "E01",
                "val_wrmsse_mean": 0.9,
                "fold_wrmsse": [0.9, 0.9],
                "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                "oof_path": oof_neg.name,
                "oof_sha256": compute_file_sha256(oof_neg),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid E01 OOF array"):
        _resolve_baseline_e01_wrmsse(
            mp_e01_neg, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=5,
            require_cv_protocol_version=True,
        )


# ---------------------------------------------------------------------------
# PT02-L1-12 — Cache hit luôn cập nhật baseline, delta, decision & CSV
# ---------------------------------------------------------------------------


def test_pt02_l1_12_cache_hit_refreshes_baseline_decision_and_delta(tmp_path: Path) -> None:
    """Khi baseline đổi nhưng OOF hợp lệ (cache hit), tính lại delta/decision & cập nhật CSV."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path / "ws_ref", with_e01=True, e01_score=2.0
    )
    # Đặt OOF E01 thật có WRMSSE cao (~2.x) để E02 đạt keep ở lượt 1 (không giả mạo điểm).
    e01_oof_p = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    np.save(
        e01_oof_p,
        np.full(
            (len(fold_splits), sales_mat.shape[0], len(fold_splits[0]["val_idx"])),
            15.0,
            dtype=np.float32,
        ),
    )
    e01_meta_p = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_meta = json.loads(e01_meta_p.read_text(encoding="utf-8"))
    e01_meta["oof_sha256"] = compute_file_sha256(e01_oof_p)
    e01_meta["eval_context_sha256"] = "force_rescore_1"
    e01_meta_p.write_text(json.dumps(e01_meta, indent=2), encoding="utf-8")

    cfg["stage4"]["lgbm_ablation"] = {
        "n_estimators": 5,
        "early_stopping_rounds": 2,
        "learning_rate": 0.15,
        "num_leaves": 7,
        "min_child_samples": 3,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }
    # Lần 1: E01 OOF kém -> E02 tốt hơn E01 -> decision="keep".
    out1 = run_stage4_suite(config=cfg, paths=paths, experiments=["E02"])
    e02_1 = out1["experiments"]["E02"]
    assert e02_1["decision"] == "keep"
    e02_sha = e02_1["oof_sha256"]

    # Đổi E01 sang OOF hoàn hảo (khớp nhãn thật => WRMSSE = 0.0) mà giữ nguyên OOF E02.
    perfect_oof = np.stack(
        [sales_mat[:, sp["val_idx"]] for sp in fold_splits], axis=0
    ).astype(np.float32)
    np.save(e01_oof_p, perfect_oof)
    e01_meta = json.loads(e01_meta_p.read_text(encoding="utf-8"))
    e01_meta["oof_sha256"] = compute_file_sha256(e01_oof_p)
    e01_meta["val_wrmsse_mean"] = 0.0
    e01_meta["val_wrmsse_std"] = 0.0
    e01_meta["fold_wrmsse"] = [0.0] * len(fold_splits)
    e01_meta_p.write_text(json.dumps(e01_meta, indent=2), encoding="utf-8")

    # Lần 2 (cache hit): OOF E02 giữ nguyên nhưng decision phải chuyển thành "discard", delta > 0!
    out2 = run_stage4_suite(config=cfg, paths=paths, experiments=["E02"])
    e02_2 = out2["experiments"]["E02"]
    assert e02_2["oof_sha256"] == e02_sha
    assert e02_2["reference_wrmsse"] == pytest.approx(0.0)
    assert e02_2["delta_wrmsse"] == pytest.approx(e02_2["val_wrmsse_mean"] - 0.0)
    assert e02_2["decision"] == "discard"

    # Kiểm tra metadata trên đĩa và reports/experiments.csv đều đã cập nhật nhất quán.
    disk_meta = json.loads(Path(e02_2["meta_path"]).read_text(encoding="utf-8"))
    assert disk_meta["decision"] == "discard"
    assert disk_meta["reference_wrmsse"] == pytest.approx(0.0)
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    e02_row = csv_df[csv_df["exp_id"] == "E02"].iloc[-1]
    assert e02_row["decision"] == "discard"
    assert float(e02_row["reference_wrmsse"]) == pytest.approx(0.0)
    assert float(e02_row["delta_wrmsse"]) == pytest.approx(e02_2["delta_wrmsse"])


# ---------------------------------------------------------------------------
# PT02-L1-14 — Seed và đầu ra E10/L9 bất biến theo hoán vị thứ tự fold
# ---------------------------------------------------------------------------


def test_pt02_l1_14_fold_order_invariant_seeds_and_outputs(tmp_path: Path) -> None:
    """Đảo thứ tự fold + OOF đồng bộ giữ nguyên kết quả E10 (kể cả khi nhiều nghiệm tối ưu)."""
    sales_df, _, _, _, _ = _make_synthetic_panel(n_series=4, n_days=80, seed=41)
    sales_mat = np.full((4, 80), 11.0, dtype=np.float32)
    price_mat = np.full((4, 80), 2.0, dtype=np.float32)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)

    # 3 fold với nhiều nghiệm tối ưu tương đương trên f0 (y=11, cands=[5, 15, 9]).
    splits_orig = _make_expanding_splits([55, 60, 65], horizon=5)
    cands_orig = {
        "M0": np.stack(
            [
                np.full((4, 5), 5.0, dtype=np.float32),
                np.full((4, 5), 10.0, dtype=np.float32),
                np.full((4, 5), 8.0, dtype=np.float32),
            ]
        ),
        "M1": np.stack(
            [
                np.full((4, 5), 15.0, dtype=np.float32),
                np.full((4, 5), 20.0, dtype=np.float32),
                np.full((4, 5), 14.0, dtype=np.float32),
            ]
        ),
        "M2": np.stack(
            [
                np.full((4, 5), 9.0, dtype=np.float32),
                np.full((4, 5), 50.0, dtype=np.float32),
                np.full((4, 5), 12.0, dtype=np.float32),
            ]
        ),
    }
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 5},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "ensemble": {"n_random_starts": 20, "max_opt_iter": 100, "check_reconciliation": True}
        },
    }
    res_orig = run_e10_oof_blend_and_reconciliation(
        candidate_oofs=cands_orig,
        sales_val_df=sales_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=splits_orig,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "e10_orig"),
        best_single_wrmsse=5.0,
        log_to_csv=False,
    )
    oof_orig = np.load(res_orig["oof_path"])

    # Hoán vị ngược thứ tự fold & OOF đồng bộ.
    perm = [2, 0, 1]
    splits_perm = [splits_orig[i] for i in perm]
    cands_perm = {k: v[perm] for k, v in cands_orig.items()}
    res_perm = run_e10_oof_blend_and_reconciliation(
        candidate_oofs=cands_perm,
        sales_val_df=sales_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=splits_perm,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "e10_perm"),
        best_single_wrmsse=5.0,
        log_to_csv=False,
    )
    oof_perm = np.load(res_perm["oof_path"])

    # Căn chỉnh lại theo fold_id và so sánh toàn bộ trọng số, scales, quyết định và OOF.
    for new_pos, orig_pos in enumerate(perm):
        np.testing.assert_allclose(
            res_perm["lofo_weights_per_fold"][new_pos],
            res_orig["lofo_weights_per_fold"][orig_pos],
            atol=1e-6,
        )
        assert res_perm["reconciliation_applied_per_fold"][new_pos] == (
            res_orig["reconciliation_applied_per_fold"][orig_pos]
        )
        np.testing.assert_allclose(oof_perm[new_pos], oof_orig[orig_pos], atol=1e-6)
    for k in res_orig["consensus_weights"]:
        assert res_perm["consensus_weights"][k] == pytest.approx(
            res_orig["consensus_weights"][k], abs=1e-6
        )

    # Kiểm tra seed ổn định theo fold_id, không phụ thuộc vị trí.
    assert derive_stable_fold_seed(42, "E13", 2, "inner_es") == derive_stable_fold_seed(
        42, "E13", 2, "inner_es"
    )
    assert derive_stable_fold_seed(42, "E13", 2, "inner_es") != derive_stable_fold_seed(
        42, "E13", 2, "full_refit"
    )


# ---------------------------------------------------------------------------
# PT02-L1-15 — Tách lọc hàng train khỏi mặt nạ đầu ra; nhất quán tạo & nạp cache
# ---------------------------------------------------------------------------


def test_pt02_l1_15_output_mask_consistent_train_and_cache(tmp_path: Path) -> None:
    """Kể cả khi filter_structural_zeros=False hoặc E02 thua E01, đầu ra vẫn áp mask & đọc được."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path / "ws_mask", with_e01=True, e01_score=0.0001
    )
    # Đặt E01=0.0001 để E02 chắc chắn THUA E01.
    cfg["stage4"]["lgbm_ablation"] = {
        "n_estimators": 5,
        "early_stopping_rounds": 2,
        "learning_rate": 0.15,
        "num_leaves": 7,
        "min_child_samples": 3,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }
    cfg["stage4"]["ensemble"] = {
        "candidate_exp_ids": ["E05"],
        "n_random_starts": 4,
        "max_opt_iter": 20,
        "check_reconciliation": False,
    }
    out_all = run_stage4_suite(
        config=cfg, paths=paths, experiments=["E02", "E03", "E04", "E05", "E10"]
    )
    assert out_all["experiments"]["E02"]["decision"] == "discard"
    assert out_all["experiments"]["E05"]["structural_zero_version"] == (
        train_mod.STRUCTURAL_ZERO_RULE_VERSION
    )
    # Chạy riêng E10 ngay sau đó từ cache vừa tạo: phải nạp được E05 cleanly!
    out_e10_only = run_stage4_suite(config=cfg, paths=paths, experiments=["E10"])
    assert out_e10_only["experiments"]["E10"]["exp_id"] == "E10"

    # Kiểm tra runner với filter_structural_zeros=False nhưng enforce_release_zero_mask=True
    # trên panel có SKU chưa mở bán (price=NaN trên fold validation).
    sales_df, cal_df, s_mat, p_mat, day_cols = _make_synthetic_panel(n_series=4, n_days=65, seed=7)
    p_mat[0, 55:60] = np.nan
    s_mat[0, 55:60] = 0.0
    store = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=s_mat,
        price_mat=p_mat,
        day_cols=day_cols,
        lags=(7, 14),
        min_lag=7,
        rolling_windows=(7,),
    )
    res_unfiltered = run_lgbm_experiment(
        exp_id="E03",
        hypothesis="mask_test",
        model_name="lightgbm_tweedie",
        spec=Stage4FeatureSpec(filter_structural_zeros=False),
        lgb_params={
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "num_leaves": 7,
            "min_child_samples": 2,
            "n_jobs": 1,
        },
        n_estimators=5,
        early_stopping_rounds=2,
        store=store,
        evaluator=M5HierarchyMatrixEvaluator(sales_df),
        fold_splits=fold_splits,
        cfg=cfg,
        paths=M5Paths.from_root(tmp_path / "mask_direct"),
        reference_wrmsse=5.0,
        save_models=False,
        log_to_csv=False,
        enforce_release_zero_mask=True,
    )
    assert res_unfiltered["structural_zero_version"] == train_mod.STRUCTURAL_ZERO_RULE_VERSION
    oof_u = np.load(res_unfiltered["oof_path"])
    assert np.all(oof_u[0, 0, :] == 0.0)


# ---------------------------------------------------------------------------
# PT02-L1-16 — README khớp cấu hình mặc định v4 và gắn nhãn lịch sử v1/v2
# ---------------------------------------------------------------------------


def test_pt02_l1_16_readme_matches_v4_config_paths() -> None:
    """README mô tả đúng thư mục mặc định v4_temporal_selection_clean, không gọi v2 mặc định."""
    repo_paths = M5Paths.from_root(REPO_ROOT)
    cfg = _resolve_stage4_config(None, repo_paths)
    resolved = _apply_config_paths(repo_paths, cfg, explicit_override=None)
    assert resolved.models_dir.name == "v4_temporal_selection_clean"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "v4_temporal_selection_clean" in readme_text
    assert "strict_temporal_inner_val_v4" in readme_text
    assert "fixed_prespecified_ablation_v4" in readme_text
    assert "Bảng Tổng Kết Thí Nghiệm Lịch Sử" in readme_text
    # Không còn câu cũ khẳng định v2 là cấu hình mặc định.
    assert "đọc/ghi bộ kết quả phiên bản **`v2_m5_guide_wrmsse`**" not in readme_text
