"""Kiểm thử hồi quy cho toàn bộ 9 phát hiện sau phúc tra lần 2 (PT02-L2-01 đến PT02-L2-09).

Tất cả kiểm thử chạy trên dữ liệu tổng hợp trong thư mục tạm `tmp_path`,
không mở `sales_train_evaluation.csv` thật và không chạm artifact lịch sử.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
import pytest

import m5_forecasting.train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.temporal_integrity import (
    CONTEXT_FINGERPRINT_VERSION,
    DatasetFingerprintCache,
    validate_positive_int_config,
)
from m5_forecasting.train import (
    E01FeatureBuilder,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    build_l9_origin_dataset,
    build_price_matrix,
    run_e00_seasonal_naive,
    run_e01_lightgbm_baseline,
    run_optuna_lgbm_experiment,
    run_stage4_suite,
)
from tests.test_audit_02_fixes import (
    _make_expanding_splits,
    _make_synthetic_panel,
    _setup_minimal_stage4_workspace,
)


def _setup_lan2_workspace(tmp_path: Path) -> tuple[M5Paths, dict[str, Any], list[dict[str, Any]]]:
    """Khởi tạo workspace tổng hợp chuẩn khớp kịch bản phúc tra lần 2 (chưa có E01)."""
    paths, cfg, _, splits = _setup_minimal_stage4_workspace(tmp_path, with_e01=False)
    params = {
        "n_estimators": 10,
        "early_stopping_rounds": 3,
        "learning_rate": 0.18,
        "num_leaves": 9,
        "min_child_samples": 5,
        "n_jobs": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    }
    cfg["baseline"] = {"tier2_lightgbm_tweedie": dict(params, colsample_bytree=0.8)}
    cfg["stage4"].update(
        lgbm_ablation=params,
        xgboost={
            "n_estimators": 5,
            "early_stopping_rounds": 2,
            "learning_rate": 0.15,
            "max_depth": 3,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "prefer_gpu": False,
        },
        ensemble={
            "candidate_exp_ids": ["E05", "E08"],
            "n_random_starts": 5,
            "max_opt_iter": 30,
            "check_reconciliation": True,
        },
        e11_e13={
            "l9_dataset": {"stride": 2, "min_origin": 10},
            "l9_lgbm": {
                "n_estimators": 8,
                "early_stopping_rounds": 3,
                "n_jobs": 1,
                "num_leaves": 7,
                "min_child_samples": 2,
            },
        },
    )
    return paths, cfg, splits


def _run_real_e01(
    paths: M5Paths, cfg: dict[str, Any], splits: list[dict[str, Any]]
) -> dict[str, Any]:
    cal = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    days = [f"d_{d}" for d in range(1, 66)]
    sales = df[days].to_numpy(dtype=np.float32)
    price = build_price_matrix(df, cal, prices, days)
    return run_e01_lightgbm_baseline(
        sales,
        price,
        E01FeatureBuilder(df, cal, price, days),
        M5HierarchyMatrixEvaluator(df),
        splits,
        cfg,
        paths,
    )


def _run_real_e00(
    paths: M5Paths, cfg: dict[str, Any], splits: list[dict[str, Any]]
) -> dict[str, Any]:
    cal = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    days = [f"d_{d}" for d in range(1, 66)]
    sales = df[days].to_numpy(dtype=np.float32)
    price = build_price_matrix(df, cal, prices, days)
    return run_e00_seasonal_naive(
        sales,
        price,
        M5HierarchyMatrixEvaluator(df),
        splits,
        cfg,
        paths,
    )


# ---------------------------------------------------------------------------
# PT02-L2-01 — Ngữ cảnh E01 xuyên suốt Stage 3 -> Stage 4 & chấm lại đồng bộ
# ---------------------------------------------------------------------------


def test_pt02_l2_01_e01_provenance_rescore_and_rejection(tmp_path: Path) -> None:
    """Đổi nhãn d_61..d_65 giữ OOF E01 hợp lệ, chấm lại đồng bộ; đổi lịch/SKU/cfg thì từ chối."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_e01")
    e01_orig = _run_real_e01(paths, cfg, splits)
    assert e01_orig["context_fingerprint_version"] == CONTEXT_FINGERPRINT_VERSION
    assert e01_orig["fit_context_sha256"]
    assert e01_orig["eval_context_sha256"]
    assert len(e01_orig["fold_schedule"]) == len(splits)

    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10"]
    orig_suite = run_stage4_suite(paths=paths, config=cfg, experiments=ids)
    assert orig_suite["best_single_exp_id"] == "E01"

    # 1. Chỉ đổi nhãn đánh giá d_61..d_65 = 0 -> giữ OOF, chấm lại khớp chạy sạch.
    sales_path = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_path)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_path, index=False)

    hot = run_stage4_suite(paths=paths, config=cfg, experiments=ids)
    fresh = run_stage4_suite(paths=paths, config=cfg, experiments=ids, force=True)

    assert hot["best_single_exp_id"] == "E04"
    assert fresh["best_single_exp_id"] == "E04"
    assert hot["experiments"]["E03"]["decision"] == "keep"
    assert fresh["experiments"]["E03"]["decision"] == "keep"
    assert hot["experiments"]["E04"]["decision"] == "keep"
    assert fresh["experiments"]["E04"]["decision"] == "keep"
    assert hot["experiments"]["E02"]["reference_wrmsse"] == pytest.approx(
        fresh["experiments"]["E02"]["reference_wrmsse"], rel=1e-5
    )

    # Kiểm tra metadata E01 trên đĩa và CSV đã cập nhật đầy đủ 12 cấp & mean mới.
    e01_disk = json.loads(Path(e01_orig["meta_path"]).read_text(encoding="utf-8"))
    assert e01_disk["val_wrmsse_mean"] == pytest.approx(
        fresh["experiments"]["E02"]["reference_wrmsse"], rel=1e-5
    )
    assert len(e01_disk["fold_level_wrmsse"]) == len(splits)
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    e01_row = csv_df[csv_df["exp_id"] == "E01"].iloc[-1]
    assert float(e01_row["val_wrmsse_mean"]) == pytest.approx(e01_disk["val_wrmsse_mean"], rel=1e-5)

    # 2. Đổi cửa sổ trọng số W (5 -> 7): OOF E01 vẫn hợp lệ, tự chấm lại khớp chạy sạch.
    cfg_w7 = json.loads(json.dumps(cfg))
    cfg_w7["cv"]["weight_window_days"] = 7
    out_w7_cached = run_stage4_suite(paths=paths, config=cfg_w7, experiments=["E02"])
    _run_real_e01(paths, cfg_w7, splits)
    out_w7_fresh = run_stage4_suite(paths=paths, config=cfg_w7, experiments=["E02"], force=True)
    assert out_w7_cached["experiments"]["E02"]["reference_wrmsse"] == pytest.approx(
        out_w7_fresh["experiments"]["E02"]["reference_wrmsse"], rel=1e-5
    )

    # 3. Đảo thứ tự SKU -> fit_context_sha256 của E01 lệch -> Stage 4 PHẢI từ chối rõ ràng.
    df_rev = pd.read_csv(sales_path).iloc[::-1].reset_index(drop=True)
    df_rev.to_csv(sales_path, index=False)
    with pytest.raises(ValueError, match="E01 provenance check failed"):
        run_stage4_suite(paths=paths, config=cfg_w7, experiments=["E02"])

    # 4. Khôi phục thứ tự SKU nhưng đổi cấu hình E01 (n_estimators) -> PHẢI từ chối rõ ràng.
    df.to_csv(sales_path, index=False)
    cfg_bad_e01 = json.loads(json.dumps(cfg_w7))
    cfg_bad_e01["baseline"]["tier2_lightgbm_tweedie"]["n_estimators"] = 12
    with pytest.raises(ValueError, match="E01 provenance check failed"):
        run_stage4_suite(paths=paths, config=cfg_bad_e01, experiments=["E02"])


# ---------------------------------------------------------------------------
# PT02-L2-02 — Khóa cache, checkpoint & Optuna study gồm lịch, SNAP, sự kiện & phân cấp
# ---------------------------------------------------------------------------


def test_pt02_l2_02_calendar_snap_event_hierarchy_and_history_invalidation(tmp_path: Path) -> None:
    """Đổi SNAP, sự kiện, phân cấp (giữ nguyên ID & kích thước) đều làm đổi khóa fit/eval."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_feat")
    _run_real_e01(paths, cfg, splits)
    with patch.object(train_mod, "_cleanup_checkpoint_dir", lambda *args: None):
        orig = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]

    # 1. Đảo cờ SNAP ở d_56..d_65 -> khóa fit đổi, cache & checkpoint cũ KHÔNG được tái dùng.
    cal_path = paths.raw_data_dir / "calendar.csv"
    cal = pd.read_csv(cal_path)
    for col in ("snap_CA", "snap_TX", "snap_WI"):
        cal.loc[55:64, col] = 1 - cal.loc[55:64, col]
    cal.to_csv(cal_path, index=False)
    _run_real_e01(paths, cfg, splits)

    hot = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    assert hot["fit_context_sha256"] != orig["fit_context_sha256"]
    Path(hot["meta_path"]).rename(paths.models_dir / "prior_e02.json")
    resumed = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    fresh = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"], force=True)[
        "experiments"
    ]["E02"]
    assert resumed["val_wrmsse_mean"] == pytest.approx(fresh["val_wrmsse_mean"], rel=1e-6)
    assert hot["val_wrmsse_mean"] == pytest.approx(fresh["val_wrmsse_mean"], rel=1e-6)

    # 2. Giữ nguyên ID & kích thước, đổi dept_id hàng 1 -> khóa fit VÀ khóa eval đều đổi.
    sales_path = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_path)
    df.loc[1, "dept_id"] = "FOODS_1"
    df.to_csv(sales_path, index=False)
    _run_real_e01(paths, cfg, splits)
    hot_dept = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    fresh_dept = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"], force=True)[
        "experiments"
    ]["E02"]
    assert hot_dept["fit_context_sha256"] != hot["fit_context_sha256"]
    assert hot_dept["eval_context_sha256"] != hot["eval_context_sha256"]
    assert hot_dept["val_wrmsse_mean"] == pytest.approx(fresh_dept["val_wrmsse_mean"], rel=1e-6)

    # 3. Kiểm tra trực tiếp DatasetFingerprintCache phát hiện đổi event_name_1 & lịch sử rolling.
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=65, seed=17
    )
    # Rolling fold bắt đầu tại d_11 (idx 10), nhưng lag đọc lịch sử d_1..d_10!
    roll_splits = [
        {
            "fold": 0,
            "train_idx": np.arange(10, 55, dtype=np.int64),
            "val_idx": np.arange(55, 60, dtype=np.int64),
            "train_days": np.arange(11, 56, dtype=np.int64),
            "val_days": np.arange(56, 61, dtype=np.int64),
        }
    ]
    d_nums = list(range(1, 66))
    fp_base = DatasetFingerprintCache(
        sales_df,
        sales_mat,
        price_mat,
        roll_splits,
        d_nums=d_nums,
        calendar_df=cal_df,
        day_cols=day_cols,
    )
    cal_ev = cal_df.copy()
    cal_ev.loc[20, "event_name_1"] = "CustomHoliday"
    fp_ev = DatasetFingerprintCache(
        sales_df,
        sales_mat,
        price_mat,
        roll_splits,
        d_nums=d_nums,
        calendar_df=cal_ev,
        day_cols=day_cols,
    )
    sales_hist = sales_mat.copy()
    sales_hist[0, 2] += 5.0  # Đổi d_3 nằm trước train_start d_11 nhưng được lag đọc!
    fp_hist = DatasetFingerprintCache(
        sales_df,
        sales_hist,
        price_mat,
        roll_splits,
        d_nums=d_nums,
        calendar_df=cal_df,
        day_cols=day_cols,
    )
    k_base = fp_base.experiment_context_fingerprints(
        exp_id="E03", model_name="lgb", protocol_versions={}
    )
    k_ev = fp_ev.experiment_context_fingerprints(
        exp_id="E03", model_name="lgb", protocol_versions={}
    )
    k_hist = fp_hist.experiment_context_fingerprints(
        exp_id="E03", model_name="lgb", protocol_versions={}
    )
    assert k_ev["fit_context_sha256"] != k_base["fit_context_sha256"]
    assert k_hist["fit_context_sha256"] != k_base["fit_context_sha256"]


# ---------------------------------------------------------------------------
# PT02-L2-03 — Chấm lại cập nhật đầy đủ trọng số triển khai E10, L9 thô E12 & ghi chú
# ---------------------------------------------------------------------------


def test_pt02_l2_03_rescore_updates_e10_deployment_params_and_e12_raw_l9(tmp_path: Path) -> None:
    """Đổi nhãn cuối -> cache giữ OOF nhưng tính lại trọng số E10, cat scales, L9 thô & notes."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_rescore")
    _run_real_e01(paths, cfg, splits)
    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10", "E12"]
    orig = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    assert orig["E10"]["consensus_weights"]["E05_lightgbm_tweedie"] == pytest.approx(0.0, abs=1e-6)
    assert orig["E10"]["consensus_weights"]["E08_xgboost"] == pytest.approx(1.0, abs=1e-6)

    # Đổi nhãn d_61..d_65 = 0.
    sales_path = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_path)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_path, index=False)

    hot = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    fresh = run_stage4_suite(paths=paths, config=cfg, experiments=ids, force=True)["experiments"]

    # OOF hợp lệ phải thực sự được tái sử dụng (SHA giữ nguyên).
    for k in ids:
        assert hot[k]["oof_sha256"] == fresh[k]["oof_sha256"]

    # Tham số triển khai & điểm thành phần E10 phải khớp chạy sạch hoàn toàn.
    assert hot["E10"]["consensus_weights"] == pytest.approx(fresh["E10"]["consensus_weights"])
    assert hot["E10"]["consensus_weights"]["E05_lightgbm_tweedie"] == pytest.approx(1.0, abs=1e-6)
    assert hot["E10"]["consensus_weights"]["E08_xgboost"] == pytest.approx(0.0, abs=1e-6)
    assert hot["E10"]["consensus_cat_scales"] == pytest.approx(fresh["E10"]["consensus_cat_scales"])
    assert hot["E10"]["in_sample_blend_wrmsse"] == pytest.approx(
        fresh["E10"]["in_sample_blend_wrmsse"], rel=1e-5
    )
    assert hot["E10"]["bottom_up_fold_wrmsse"] == pytest.approx(
        fresh["E10"]["bottom_up_fold_wrmsse"], rel=1e-5
    )
    assert hot["E10"]["notes"] == fresh["E10"]["notes"]
    # L9 thô E12 phải khớp chạy sạch.
    assert hot["E12"]["l9_wrmsse_e12_raw"] == pytest.approx(fresh["E12"]["l9_wrmsse_e12_raw"])
    assert hot["E12"]["l9_wrmsse_e08_sum"] == pytest.approx(fresh["E12"]["l9_wrmsse_e08_sum"])


# ---------------------------------------------------------------------------
# PT02-L2-04 — Xác thực điểm checkpoint, metadata giả mạo nhất quán & E01 hỏng
# ---------------------------------------------------------------------------


def test_pt02_l2_04_score_verification_checkpoint_metadata_and_e01(tmp_path: Path) -> None:
    """Chặn/khôi phục điểm thật: checkpoint fold âm, metadata 0.0 nhất quán, E01 thiếu trường."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_verify")
    e01 = _run_real_e01(paths, cfg, splits)

    # 1. Checkpoint fold 0 bị sửa thành -0.5 (mean vẫn dương) -> phải chấm lại từ OOF thật.
    with patch.object(train_mod, "_cleanup_checkpoint_dir", lambda *args: None):
        orig_e02 = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"][
            "E02"
        ]
    Path(orig_e02["meta_path"]).rename(paths.models_dir / "old_e02.json")
    ck_p = next((paths.models_dir / ".checkpoints").rglob("fold_0.json"))
    ck_data = json.loads(ck_p.read_text(encoding="utf-8"))
    ck_data["wrmsse"] = -0.5
    ck_p.write_text(json.dumps(ck_data), encoding="utf-8")

    out_ck = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    res_ck = out_ck["experiments"]["E02"]
    assert res_ck["oof_sha256"] == orig_e02["oof_sha256"]
    assert all(v >= 0.0 for v in res_ck["fold_wrmsse"])
    assert res_ck["val_wrmsse_mean"] == pytest.approx(orig_e02["val_wrmsse_mean"], rel=1e-5)
    assert out_ck["best_single_exp_id"] == "E01"

    # 2. Metadata E02 bị sửa đồng bộ val_wrmsse_mean=0.0, std=0.0, fold_wrmsse=[0.0, 0.0].
    e02_meta_p = Path(res_ck["meta_path"])
    bad_e02 = json.loads(e02_meta_p.read_text(encoding="utf-8"))
    bad_e02.update(val_wrmsse_mean=0.0, val_wrmsse_std=0.0, fold_wrmsse=[0.0, 0.0])
    e02_meta_p.write_text(json.dumps(bad_e02), encoding="utf-8")

    out_healed = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    assert out_healed["experiments"]["E02"]["val_wrmsse_mean"] == pytest.approx(
        orig_e02["val_wrmsse_mean"], rel=1e-5
    )
    assert out_healed["best_single_exp_id"] == "E01"
    assert out_healed["experiments"]["E02"]["decision"] == "discard"

    # 3. E01 thiếu exp_id, thiếu fold_wrmsse, sai model_name -> phải bị từ chối bằng ValueError.
    e01_meta_p = Path(e01["meta_path"])
    orig_e01_text = e01_meta_p.read_text(encoding="utf-8")
    for mut in (
        lambda d: d.pop("exp_id", None),
        lambda d: d.pop("fold_wrmsse", None),
        lambda d: d.__setitem__("model_name", "other"),
    ):
        d_mut = json.loads(orig_e01_text)
        mut(d_mut)
        e01_meta_p.write_text(json.dumps(d_mut), encoding="utf-8")
        with pytest.raises(ValueError):
            run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])


# ---------------------------------------------------------------------------
# PT02-L2-05 — Kiểm phụ thuộc cả khi tải gián tiếp & đồng bộ cột CSV
# ---------------------------------------------------------------------------


def test_pt02_l2_05_indirect_cache_load_respects_dependencies_and_csv_columns(
    tmp_path: Path,
) -> None:
    """Chạy riêng E02 khi thiếu E08 không được đổi đối chứng E11 hay ghi đè metadata E11."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_deps")
    _run_real_e01(paths, cfg, splits)
    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E11", "E11-DIR", "E12"]
    clean = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]

    # Kiểm tra cột có cấu trúc trong experiments.csv khớp JSON & kết quả trả về.
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    for col in ("reference_exp_id", "reference_wrmsse", "delta_wrmsse", "decision"):
        assert col in csv_df.columns
    e11_row = csv_df[csv_df["exp_id"] == "E11"].iloc[-1]
    assert e11_row["reference_exp_id"] == "E08"
    assert float(e11_row["reference_wrmsse"]) == pytest.approx(clean["E11"]["reference_wrmsse"])
    assert float(e11_row["delta_wrmsse"]) == pytest.approx(clean["E11"]["delta_wrmsse"])
    assert e11_row["decision"] == clean["E11"]["decision"]

    # Tạm gỡ metadata E08 -> chạy riêng E02 không tải E11/E11-DIR/E12 và không sửa E11 trên đĩa!
    e08_p = Path(clean["E08"]["meta_path"])
    e11_p = Path(clean["E11"]["meta_path"])
    e11_disk_before = json.loads(e11_p.read_text(encoding="utf-8"))
    e08_p.rename(e08_p.with_suffix(".bak"))
    try:
        indirect = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]
        assert "E11" not in indirect
        assert "E11-DIR" not in indirect
        assert "E12" not in indirect
        e11_disk_after = json.loads(e11_p.read_text(encoding="utf-8"))
        assert e11_disk_after["reference_exp_id"] == e11_disk_before["reference_exp_id"] == "E08"
        assert e11_disk_after["decision"] == e11_disk_before["decision"]
        with pytest.raises(FileNotFoundError, match="E08"):
            run_stage4_suite(paths=paths, config=cfg, experiments=["E11"])
    finally:
        e08_p.with_suffix(".bak").rename(e08_p)

    # Tạm gỡ metadata E11 -> chạy riêng E02 không được tải E11-DIR.
    e11_p.rename(e11_p.with_suffix(".bak"))
    try:
        indirect2 = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]
        assert "E11-DIR" not in indirect2
        with pytest.raises(FileNotFoundError, match="E11"):
            run_stage4_suite(paths=paths, config=cfg, experiments=["E11-DIR"])
    finally:
        e11_p.with_suffix(".bak").rename(e11_p)


# ---------------------------------------------------------------------------
# PT02-L2-06 — Optuna đồng bộ RNG theo trial cuối & lịch sử đã hoàn tất
# ---------------------------------------------------------------------------


def test_pt02_l2_06_optuna_rng_sync_before_and_after_callback_and_incomplete_trial(
    tmp_path: Path,
) -> None:
    """Ngắt trước hoặc sau callback lưu RNG (hoặc còn trial dở) đều khớp 100% chạy liên tục."""
    df, cal, sales, prices, cols = _make_synthetic_panel(n_series=4, n_days=105, seed=23)
    store = Stage4FeatureStore(
        df, cal, sales, prices, cols, lags=(7, 14, 28), min_lag=7, rolling_windows=(7,)
    )
    cfg = {
        "project": {"seed": 43},
        "cv": {"weight_window_days": 7},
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
    base = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 3,
        "n_jobs": 1,
    }
    splits = _make_expanding_splits([98], 7)

    def _trial_sig(study_dict: dict[str, Any]) -> list[tuple[Any, ...]]:
        return [
            (t["trial"], t["status"], t["params"], t["wrmsse"])
            for t in study_dict["trials"]
        ]

    def _run(sub: str) -> tuple[dict[str, Any], np.ndarray, list[int]]:
        res = run_optuna_lgbm_experiment(
            "E09",
            "audit",
            Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True),
            base,
            store,
            M5HierarchyMatrixEvaluator(df),
            splits,
            cfg,
            M5Paths.from_root(tmp_path / sub),
            5.0,
            save_models=False,
            log_to_csv=False,
        )
        study_json = json.loads(Path(res["optuna_study_path"]).read_text(encoding="utf-8"))
        return (
            study_json["fold_studies"][0],
            np.load(res["oof_path"]),
            list(res["fold_best_iterations"]),
        )

    normal_s, normal_oof, normal_iters = _run("normal")

    # Ca 1: Ngắt TRƯỚC khi callback ghi tpe_sampler_state lần thứ 2 (SQLite đã có trial 0 & 1).
    orig_set_attr = optuna.study.Study.set_user_attr
    calls = 0

    def _interrupt_before_2nd(self: optuna.study.Study, key: str, value: Any) -> Any:
        nonlocal calls
        if key == "tpe_sampler_state":
            calls += 1
            if calls == 2:
                raise InterruptedError("before 2nd RNG write")
        return orig_set_attr(self, key, value)

    with patch.object(optuna.study.Study, "set_user_attr", _interrupt_before_2nd):
        with pytest.raises(InterruptedError):
            _run("before_cb")
    resumed_before_s, resumed_before_oof, resumed_before_iters = _run("before_cb")
    assert _trial_sig(resumed_before_s) == _trial_sig(normal_s)
    assert resumed_before_s["best_trial_number"] == normal_s["best_trial_number"]
    assert resumed_before_iters == normal_iters
    np.testing.assert_array_equal(resumed_before_oof, normal_oof)

    # Ca 2: Ngắt SAU khi callback ghi tpe_sampler_state lần thứ 2 -> tiếp tục đúng trial 2.
    calls = 0

    def _interrupt_after_2nd(self: optuna.study.Study, key: str, value: Any) -> Any:
        nonlocal calls
        out = orig_set_attr(self, key, value)
        if key == "tpe_sampler_state":
            calls += 1
            if calls == 2:
                raise InterruptedError("after 2nd RNG write")
        return out

    with patch.object(optuna.study.Study, "set_user_attr", _interrupt_after_2nd):
        with pytest.raises(InterruptedError):
            _run("after_cb")
    resumed_after_s, resumed_after_oof, resumed_after_iters = _run("after_cb")
    assert _trial_sig(resumed_after_s) == _trial_sig(normal_s)
    assert resumed_after_s["best_trial_number"] == normal_s["best_trial_number"]
    assert resumed_after_iters == normal_iters
    np.testing.assert_array_equal(resumed_after_oof, normal_oof)

    # Ca 3: Còn trial dở (FAIL) trong SQLite -> phải phát hiện và tạo lại study khớp chạy liên tục.
    calls = 0

    def _interrupt_after_1st(self: optuna.study.Study, key: str, value: Any) -> Any:
        nonlocal calls
        out = orig_set_attr(self, key, value)
        if key == "tpe_sampler_state":
            calls += 1
            if calls == 1:
                raise InterruptedError("after 1st trial")
        return out

    with patch.object(optuna.study.Study, "set_user_attr", _interrupt_after_1st):
        with pytest.raises(InterruptedError):
            _run("incomplete")
    # Chèn thêm 1 trial FAIL vào SQLite để mô phỏng tiến trình chết giữa chừng.
    db_file = next((tmp_path / "incomplete" / "models" / ".checkpoints").glob("e09_optuna_*.db"))
    storage_url = f"sqlite:///{db_file.resolve().as_posix()}"
    existing_study = optuna.load_study(
        study_name=optuna.get_all_study_names(storage=storage_url)[0],
        storage=storage_url,
    )
    existing_study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.FAIL,
            params={},
            distributions={},
        )
    )
    backend = getattr(existing_study._storage, "_backend", existing_study._storage)
    engine = getattr(backend, "engine", None)
    if engine is not None:
        engine.dispose()
    resumed_inc_s, resumed_inc_oof, resumed_inc_iters = _run("incomplete")
    assert _trial_sig(resumed_inc_s) == _trial_sig(normal_s)
    assert resumed_inc_s["best_trial_number"] == normal_s["best_trial_number"]
    assert resumed_inc_iters == normal_iters
    np.testing.assert_array_equal(resumed_inc_oof, normal_oof)


# ---------------------------------------------------------------------------
# PT02-L2-07 — Hàm mất mát của mô hình thắng lấy đúng từ bản ghi LightGBM thắng
# ---------------------------------------------------------------------------


def test_pt02_l2_07_best_objective_matches_winning_lgbm_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Kiểm 3 ca: E01 thắng khi downstream=poisson; E06a thắng rồi bị E09 vượt; hòa điểm."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_loss")
    b = _run_real_e01(paths, cfg, splits)
    cfg["stage4"]["downstream_loss"] = {"objective": "poisson"}
    out = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    assert out["best_lgbm_exp_id"] == "E01"
    assert out["best_objective"] == b["lgb_params"]["objective"] == "tweedie"
    assert out["best_tweedie_power"] == pytest.approx(b["lgb_params"]["tweedie_variance_power"])
    assert out["downstream_objective"] == "poisson"
    assert out["downstream_tweedie_power"] is None

    # Ca 2 & 3: E06a (tweedie p=1.2) thắng E01..E05, sau đó bị E09 (poisson) vượt -> đổi objective;
    # nếu E09 hòa điểm E06a -> giữ nguyên E06a và tweedie p=1.2.
    def _fake_lgb(exp_id: str, **_kwargs: Any) -> dict[str, Any]:
        scores = {"E02": 0.80, "E03": 0.78, "E04": 0.76, "E05": 0.74, "E06a": 0.50}
        sc = scores[exp_id]
        return {
            "exp_id": exp_id,
            "val_wrmsse_mean": sc,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [sc] * len(splits),
            "decision": "keep",
        }

    def _fake_optuna_win(**_kwargs: Any) -> dict[str, Any]:
        return {
            "exp_id": "E09",
            "val_wrmsse_mean": 0.45,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [0.45] * len(splits),
            "decision": "keep",
        }

    def _fake_optuna_tie(**_kwargs: Any) -> dict[str, Any]:
        return {
            "exp_id": "E09",
            "val_wrmsse_mean": 0.50,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [0.50] * len(splits),
            "decision": "discard",
        }

    monkeypatch.setattr(train_mod, "run_lgbm_experiment", _fake_lgb)
    monkeypatch.setattr(train_mod, "run_optuna_lgbm_experiment", _fake_optuna_win)
    out_win = run_stage4_suite(
        paths=paths,
        config=cfg,
        experiments=["E02", "E03", "E04", "E05", "E06a", "E09"],
        force=True,
    )
    assert out_win["best_lgbm_exp_id"] == "E09"
    assert out_win["best_objective"] == "poisson"
    assert out_win["best_tweedie_power"] is None

    monkeypatch.setattr(train_mod, "run_optuna_lgbm_experiment", _fake_optuna_tie)
    out_tie = run_stage4_suite(
        paths=paths,
        config=cfg,
        experiments=["E02", "E03", "E04", "E05", "E06a", "E09"],
        force=True,
    )
    assert out_tie["best_lgbm_exp_id"] == "E06a"
    assert out_tie["best_objective"] == "tweedie"
    assert out_tie["best_tweedie_power"] == pytest.approx(1.2)


# ---------------------------------------------------------------------------
# PT02-L2-08 — E09 chọn fold triển khai theo ngày cuối train thực gần nhất
# ---------------------------------------------------------------------------


def test_pt02_l2_08_e09_deployment_fold_uses_latest_train_end_day(tmp_path: Path) -> None:
    """Khi đảo ID (fold 0 kết thúc d_60, fold 1 kết thúc d_55), chọn fold 0 (d_60)."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_deploy")
    cfg["stage4"]["optuna"] = {
        "n_trials": 3,
        "search_n_estimators": 6,
        "search_early_stopping_rounds": 2,
        "final_n_estimators": 8,
        "final_early_stopping_rounds": 3,
        "space": {"num_leaves": [4, 11], "min_child_samples": [2, 6]},
    }
    folds_p = paths.processed_data_dir / "folds.csv"
    ff = pd.read_csv(folds_p)
    ff["fold"] = 1 - ff["fold"]
    ff.to_csv(folds_p, index=False)
    swapped_splits = [dict(sp, fold=1 - int(sp["fold"])) for sp in reversed(splits)]
    _run_real_e01(paths, cfg, swapped_splits)

    out = run_stage4_suite(
        paths=paths, config=cfg, experiments=["E02", "E03", "E04", "E05", "E06a", "E09"]
    )["experiments"]
    study = json.loads(Path(out["E09"]["optuna_study_path"]).read_text(encoding="utf-8"))
    assert study["deployment_source_fold"] == 0
    assert study["deployment_source_train_end_day"] == 60
    assert study["deployment_selection_policy"] == "latest_train_end_day_then_max_fold_id"


# ---------------------------------------------------------------------------
# PT02-L2-09 — Chặn weight_window_days sai kiểu (bool, float, 0, âm) trước fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_w", [True, False, 7.9, 7.0, 0, -5, "28", None])
def test_pt02_l2_09_invalid_weight_window_rejected_before_fit(
    tmp_path: Path, bad_w: Any
) -> None:
    """Validator dùng chung, builder L9 và run_stage4_suite đều từ chối W sai kiểu trước fit."""
    with pytest.raises(ValueError, match="weight_window_days"):
        validate_positive_int_config(bad_w, "weight_window_days")

    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=40, seed=5
    )
    splits = _make_expanding_splits([30], horizon=5)
    with pytest.raises(ValueError, match="weight_window_days"):
        build_l9_origin_dataset(
            sales_df, cal_df, sales_mat, price_mat, day_cols, splits, weight_window_days=bad_w
        )

    paths, cfg, _ = _setup_lan2_workspace(tmp_path / f"ws_w_{type(bad_w).__name__}_{bad_w}")
    cfg["cv"]["weight_window_days"] = bad_w
    with pytest.raises(ValueError, match="weight_window_days"):
        run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])


def test_pt02_l2_03_rescore_cold_start_diagnostics_and_e11_notes_sync(tmp_path: Path) -> None:
    """Chấm lại không gắn thừa cold_start cho E02, cập nhật đúng notes E11 và xóa khi mất E00."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_cs_rescore")
    _run_real_e01(paths, cfg, splits)
    e00_res = _run_real_e00(paths, cfg, splits)
    e00_p = Path(e00_res["oof_path"])
    e00_meta_p = Path(e00_res["meta_path"])

    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10", "E11"]
    orig = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    assert "cold_start_diagnostics" not in orig["E02"]
    assert "cold_start_diagnostics" in orig["E11"]

    sales_path = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_path)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_path, index=False)

    hot = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    fresh = run_stage4_suite(paths=paths, config=cfg, experiments=ids, force=True)["experiments"]
    assert "cold_start_diagnostics" not in hot["E02"]
    assert hot["E11"]["notes"] == fresh["E11"]["notes"]
    assert hot["E10"]["notes"] == fresh["E10"]["notes"]

    # Gỡ E00 OOF + metadata rồi đổi nhãn -> xóa cold_start cũ thay vì giữ số đo cũ sau khi đổi nhãn.
    e00_p.unlink()
    e00_meta_p.unlink()
    df[[f"d_{d}" for d in range(61, 66)]] = 1
    df.to_csv(sales_path, index=False)
    hot2 = run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    fresh2 = run_stage4_suite(paths=paths, config=cfg, experiments=ids, force=True)["experiments"]
    assert "cold_start_diagnostics" not in hot2["E10"]
    assert "cold_start_diagnostics" not in hot2["E11"]
    assert hot2["E10"]["notes"] == fresh2["E10"]["notes"]
    assert hot2["E11"]["notes"] == fresh2["E11"]["notes"]


def test_pt02_l2_03_bare_e00_oof_without_meta_not_measured(tmp_path: Path) -> None:
    """File oof_e00_seasonal_naive_7.npy trần thiếu meta phải trả về NOT_MEASURED."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_bare_e00")
    _run_real_e01(paths, cfg, splits)
    np.save(
        paths.models_dir / "oof_e00_seasonal_naive_7.npy",
        np.full((2, 4, 5), 1.0, dtype=np.float32),
    )

    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10", "E11"]
    out = run_stage4_suite(paths=paths, config=cfg, experiments=ids)
    for eid in ("E08", "E10", "E11"):
        assert out["eligibility_summary"][eid]["statuses"]["cold_start"] == "NOT_MEASURED"
        assert out["eligibility_summary"][eid]["model_eligibility"] == "PROVISIONAL_UNMEASURED"
        assert "cold_start_diagnostics" not in out["experiments"][eid]


def test_pt02_l2_04_tampered_e01_std_rejected_and_e02_level_wrmsse_healed(tmp_path: Path) -> None:
    """Chặn val_wrmsse_std âm/sai ở E01 và tự khôi phục fold_level_wrmsse bị sửa ở E02."""
    paths, cfg, splits = _setup_lan2_workspace(tmp_path / "ws_std_lv")
    e01 = _run_real_e01(paths, cfg, splits)
    e02 = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]

    # 1. Sửa fold_level_wrmsse[0][1] của E02 về 0.0 -> phải tự khôi phục từ OOF xác minh.
    e02_p = Path(e02["meta_path"])
    d2 = json.loads(e02_p.read_text(encoding="utf-8"))
    orig_l1 = float(d2["fold_level_wrmsse"]["0"]["1"])
    d2["fold_level_wrmsse"]["0"]["1"] = 0.0
    e02_p.write_text(json.dumps(d2), encoding="utf-8")

    healed = run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    lv0 = healed["fold_level_wrmsse"].get(0) or healed["fold_level_wrmsse"].get("0")
    got_l1 = float(lv0.get(1) if 1 in lv0 else lv0["1"])
    assert got_l1 == pytest.approx(orig_l1, rel=1e-5)

    # 2. Sửa val_wrmsse_std của E01 thành -99.0 -> phải bị từ chối bằng ValueError.
    e01_p = Path(e01["meta_path"])
    d1 = json.loads(e01_p.read_text(encoding="utf-8"))
    d1["val_wrmsse_std"] = -99.0
    e01_p.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid E01"):
        run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])


def test_pt02_l2_06_tpe_sampler_state_rejects_bool_trial_counters() -> None:
    """restore_tpe_sampler_state không được chấp nhận bool True như số nguyên 1."""
    from m5_forecasting.temporal_integrity import (
        restore_tpe_sampler_state,
        serialize_tpe_sampler_state,
    )

    sampler = optuna.samplers.TPESampler(seed=42)
    state = serialize_tpe_sampler_state(
        sampler, last_trial_number=1, completed_trial_count=1, trial_history_sha256="abc"
    )
    assert state is not None
    bad_last = dict(state, last_trial_number=True)
    assert not restore_tpe_sampler_state(
        sampler,
        bad_last,
        expected_last_trial_number=1,
        expected_completed_trial_count=1,
        expected_trial_history_sha256="abc",
    )
    bad_cnt = dict(state, completed_trial_count=True)
    assert not restore_tpe_sampler_state(
        sampler,
        bad_cnt,
        expected_last_trial_number=1,
        expected_completed_trial_count=1,
        expected_trial_history_sha256="abc",
    )
