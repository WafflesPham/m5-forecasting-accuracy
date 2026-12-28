"""Regression tests for the 5 issues identified in PHUC_TRA_TV2_01_LAN_2.md."""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.train import (
    RECONCILIATION_VERSION,
    STRUCTURAL_ZERO_RULE_VERSION,
    WRMSSE_METRIC_VERSION,
    M5HierarchyMatrixEvaluator,
    _apply_config_paths,
    _resolve_stage3_config,
    _resolve_stage4_config,
    _try_load_cached_meta,
    _validate_group_codes,
    generate_stage3_4_figures,
    reconcile_l9_to_l12,
    run_e00_seasonal_naive,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# LỖI 04 — Bảo vệ đường dẫn và dữ liệu v1 (Baseline không ghi đè v1)
# ---------------------------------------------------------------------------


def test_loi04_default_baseline_and_stage4_resolve_to_v2_and_preserve_custom_paths(
    tmp_path: Path,
) -> None:
    """Baseline mặc định, local.yaml và stage4 đều trỏ v4 (bảo vệ v1/v2/v3); custom giữ nguyên."""
    repo_paths = M5Paths.from_root(REPO_ROOT)
    expected_models = (REPO_ROOT / "models" / "v4_temporal_selection_clean").resolve()
    expected_reports = (REPO_ROOT / "reports" / "v4_temporal_selection_clean").resolve()
    expected_figures = (
        REPO_ROOT / "reports" / "v4_temporal_selection_clean" / "figures"
    ).resolve()

    # 1. Baseline mặc định (không truyền --config)
    cfg_base = _resolve_stage3_config(None, repo_paths)
    p_base = _apply_config_paths(repo_paths, cfg_base, explicit_override=None)
    assert p_base.models_dir.resolve() == expected_models
    assert p_base.reports_dir.resolve() == expected_reports
    assert p_base.figures_dir.resolve() == expected_figures

    # 2. Baseline có configs/local.yaml
    local_override = train_mod._read_yaml_dict(REPO_ROOT / "configs" / "local.yaml")
    cfg_local = _resolve_stage3_config(local_override, repo_paths)
    p_local = _apply_config_paths(repo_paths, cfg_local, explicit_override=local_override)
    assert p_local.models_dir.resolve() == expected_models
    assert p_local.reports_dir.resolve() == expected_reports
    assert p_local.figures_dir.resolve() == expected_figures

    # 3. Stage 4 mặc định
    cfg_s4 = _resolve_stage4_config(None, repo_paths)
    p_s4 = _apply_config_paths(repo_paths, cfg_s4, explicit_override=None)
    assert p_s4.models_dir.resolve() == expected_models
    assert p_s4.reports_dir.resolve() == expected_reports
    assert p_s4.figures_dir.resolve() == expected_figures

    # 4. tmp_path không có thư mục configs/ vẫn giữ nguyên đường dẫn mặc định của tmp_path
    tmp_paths = M5Paths.from_root(tmp_path / "isolated_tmp")
    p_tmp = _apply_config_paths(tmp_paths, cfg_base, explicit_override=None)
    assert p_tmp.models_dir.resolve() == (tmp_path / "isolated_tmp" / "models").resolve()
    assert p_tmp.reports_dir.resolve() == (tmp_path / "isolated_tmp" / "reports").resolve()

    # 5. Custom paths truyền tường minh không bị ghi đè
    custom_models = (tmp_path / "custom_m").resolve()
    custom_reports = (tmp_path / "custom_r").resolve()
    custom_figures = (tmp_path / "custom_f").resolve()
    custom_paths = M5Paths(
        root=REPO_ROOT,
        configs_dir=REPO_ROOT / "configs",
        raw_data_dir=REPO_ROOT / "data_raw",
        interim_data_dir=REPO_ROOT / "data" / "interim",
        processed_data_dir=REPO_ROOT / "data" / "processed",
        models_dir=custom_models,
        reports_dir=custom_reports,
        figures_dir=custom_figures,
    )
    p_custom = _apply_config_paths(custom_paths, cfg_base, explicit_override=None)
    assert p_custom.models_dir.resolve() == custom_models
    assert p_custom.reports_dir.resolve() == custom_reports
    assert p_custom.figures_dir.resolve() == custom_figures


def test_loi04_v1_sentinel_files_untouched_when_baseline_writes_with_default_config(
    tmp_path: Path,
) -> None:
    """Tạo kho v1 mẫu trong thư mục tạm, chạy luồng ghi E00 mặc định và xác nhận v1 không đổi."""
    ws = tmp_path / "ws"
    (ws / "configs").mkdir(parents=True)
    for fname in ("base.yaml", "cv_temporal.yaml", "baseline.yaml", "local.yaml", "stage4.yaml"):
        src = REPO_ROOT / "configs" / fname
        if src.is_file():
            shutil.copy2(src, ws / "configs" / fname)

    v1_models = ws / "models"
    v1_reports = ws / "reports"
    v1_models.mkdir(parents=True)
    v1_reports.mkdir(parents=True)
    v1_meta = v1_models / "e00_seasonal_naive_meta.json"
    v1_csv = v1_reports / "experiments.csv"
    v1_meta_sentinel = '{"sentinel": "v1_immutable"}\n'
    v1_csv_sentinel = "exp_id,val_wrmsse_mean\nE00,1.123518\n"
    v1_meta.write_text(v1_meta_sentinel, encoding="utf-8")
    v1_csv.write_text(v1_csv_sentinel, encoding="utf-8")

    ws_paths = M5Paths.from_root(ws)
    cfg = _resolve_stage3_config(None, ws_paths)
    resolved_paths = _apply_config_paths(ws_paths, cfg, explicit_override=None)

    sales_mat = np.full((2, 42), 2.0, dtype=np.float32)
    sales_mat[0, 35:] = 3.0
    price_mat = np.full((2, 42), 1.5, dtype=np.float64)
    meta_df = pd.DataFrame(
        [
            {"item_id": "I1", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I2", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
        ]
    )
    evaluator = M5HierarchyMatrixEvaluator(meta_df)
    fold_splits = [
        {
            "fold": 0,
            "train_days": np.arange(1, 36, dtype=np.int64),
            "val_days": np.arange(36, 43, dtype=np.int64),
            "train_idx": np.arange(0, 35, dtype=np.int64),
            "val_idx": np.arange(35, 42, dtype=np.int64),
        }
    ]
    run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        log_to_csv=True,
    )

    assert v1_meta.read_text(encoding="utf-8") == v1_meta_sentinel
    assert v1_csv.read_text(encoding="utf-8") == v1_csv_sentinel
    assert (
        ws / "models" / "v4_temporal_selection_clean" / "e00_seasonal_naive_meta.json"
    ).is_file()
    assert (ws / "reports" / "v4_temporal_selection_clean" / "experiments.csv").is_file()


# ---------------------------------------------------------------------------
# LỖI 01 — Cache SHA-256 fingerprint & phụ thuộc OOF đầu vào (E08 -> E10/E12/E13)
# ---------------------------------------------------------------------------


def test_loi01_oof_fingerprint_and_dependency_invalidation(tmp_path: Path) -> None:
    """Kiểm tra toàn diện SHA-256 OOF, đổi 1 ô giữ nguyên size, E08->E10/E12/E13 và raw L9."""
    compute_sha = train_mod.compute_file_sha256

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    e05_oof = np.ones((2, 2, 3), dtype=np.float32) * 1.5
    e08_oof = np.ones((2, 2, 3), dtype=np.float32) * 2.0
    e10_oof = np.ones((2, 2, 3), dtype=np.float32) * 1.8
    e12_raw = np.ones((2, 1, 3), dtype=np.float32) * 3.5
    e12_rec = np.ones((2, 2, 3), dtype=np.float32) * 1.9
    e13_raw = np.ones((2, 1, 3), dtype=np.float32) * 3.6
    e13_rec = np.ones((2, 2, 3), dtype=np.float32) * 1.95

    e05_p = models_dir / "oof_e05_lightgbm_tweedie.npy"
    e08_p = models_dir / "oof_e08_xgboost.npy"
    e10_p = models_dir / "oof_e10_oof_ensemble.npy"
    e12_raw_p = models_dir / "oof_e12_l9_raw.npy"
    e12_rec_p = models_dir / "oof_e12_l9_reconciled.npy"
    e13_raw_p = models_dir / "oof_e13_mlp_l9_raw.npy"
    e13_rec_p = models_dir / "oof_e13_mlp_l9_reconciled.npy"
    for p, arr in (
        (e05_p, e05_oof),
        (e08_p, e08_oof),
        (e10_p, e10_oof),
        (e12_raw_p, e12_raw),
        (e12_rec_p, e12_rec),
        (e13_raw_p, e13_raw),
        (e13_rec_p, e13_rec),
    ):
        np.save(p, arr)

    sha_e05 = compute_sha(e05_p)
    sha_e08 = compute_sha(e08_p)
    sha_e10 = compute_sha(e10_p)
    sha_e12_raw = compute_sha(e12_raw_p)
    sha_e12_rec = compute_sha(e12_rec_p)
    sha_e13_raw = compute_sha(e13_raw_p)
    sha_e13_rec = compute_sha(e13_rec_p)

    # Ghi metadata chuẩn có fingerprint
    e05_meta = models_dir / "e05_lightgbm_tweedie_meta.json"
    e08_meta = models_dir / "e08_xgboost_meta.json"
    e10_meta = models_dir / "e10_oof_ensemble_meta.json"
    e12_meta = models_dir / "e12_l9_reconciled_meta.json"
    e13_meta = models_dir / "e13_mlp_l9_meta.json"

    e05_meta.write_text(
        json.dumps(
            {
                "exp_id": "E05",
                "val_wrmsse_mean": 0.65,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": str(e05_p),
                "oof_sha256": sha_e05,
            }
        ),
        encoding="utf-8",
    )
    e08_meta.write_text(
        json.dumps(
            {
                "exp_id": "E08",
                "val_wrmsse_mean": 0.62,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": str(e08_p),
                "oof_sha256": sha_e08,
            }
        ),
        encoding="utf-8",
    )
    e10_meta.write_text(
        json.dumps(
            {
                "exp_id": "E10",
                "val_wrmsse_mean": 0.61,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "reconciliation_version": RECONCILIATION_VERSION,
                "oof_path": str(e10_p),
                "oof_sha256": sha_e10,
                "candidate_names": ["E05_lightgbm_tweedie", "E08_xgboost"],
                "input_oof_fingerprints": {
                    "E05_lightgbm_tweedie": sha_e05,
                    "E08_xgboost": sha_e08,
                },
            }
        ),
        encoding="utf-8",
    )
    e12_meta.write_text(
        json.dumps(
            {
                "exp_id": "E12",
                "val_wrmsse_mean": 0.60,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "reconciliation_version": RECONCILIATION_VERSION,
                "oof_path": str(e12_rec_p),
                "oof_sha256": sha_e12_rec,
                "raw_oof_path": str(e12_raw_p),
                "raw_oof_sha256": sha_e12_raw,
                "input_oof_fingerprints": {"base_e08": sha_e08},
            }
        ),
        encoding="utf-8",
    )
    e13_meta.write_text(
        json.dumps(
            {
                "exp_id": "E13",
                "val_wrmsse_mean": 0.59,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "reconciliation_version": RECONCILIATION_VERSION,
                "oof_path": str(e13_rec_p),
                "oof_sha256": sha_e13_rec,
                "raw_oof_path": str(e13_raw_p),
                "raw_oof_sha256": sha_e13_raw,
                "input_oof_fingerprints": {"base_e08": sha_e08},
            }
        ),
        encoding="utf-8",
    )

    # 1. Không đổi nội dung -> tất cả cache hợp lệ
    assert _try_load_cached_meta(e05_meta, require_oof_fingerprint=True) is not None
    assert _try_load_cached_meta(e08_meta, require_oof_fingerprint=True) is not None
    assert (
        _try_load_cached_meta(
            e10_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            expected_input_fingerprints={
                "E05_lightgbm_tweedie": sha_e05,
                "E08_xgboost": sha_e08,
            },
            expected_candidate_names=["E05_lightgbm_tweedie", "E08_xgboost"],
        )
        is not None
    )
    assert (
        _try_load_cached_meta(
            e12_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            require_raw_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": sha_e08},
        )
        is not None
    )
    assert (
        _try_load_cached_meta(
            e13_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            require_raw_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": sha_e08},
        )
        is not None
    )

    # 2. Metadata thiếu fingerprint -> bị từ chối khi require_oof_fingerprint=True
    no_fp_meta = models_dir / "e05_no_fp_meta.json"
    no_fp_meta.write_text(
        json.dumps(
            {
                "exp_id": "E05",
                "val_wrmsse_mean": 0.65,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": str(e05_p),
            }
        ),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(no_fp_meta, require_oof_fingerprint=True) is None

    # 3. Metadata có fingerprint sai -> bị từ chối
    bad_fp_meta = models_dir / "e05_bad_fp_meta.json"
    bad_fp_meta.write_text(
        json.dumps(
            {
                "exp_id": "E05",
                "val_wrmsse_mean": 0.65,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": str(e05_p),
                "oof_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(bad_fp_meta, require_oof_fingerprint=True) is None

    # 4. Đổi 1 ô hợp lệ trong E08 (giữ nguyên tên file và kích thước byte!)
    size_before = e08_p.stat().st_size
    e08_mod = e08_oof.copy()
    e08_mod[1, 0, 0] += 1.0
    np.save(e08_p, e08_mod)
    assert e08_p.stat().st_size == size_before
    sha_e08_new = compute_sha(e08_p)
    assert sha_e08_new != sha_e08

    # 4a. E08 cache cũ bị phát hiện sai hash
    assert _try_load_cached_meta(e08_meta, require_oof_fingerprint=True) is None

    # 4b. Giả lập E08 được tái tạo hợp lệ (cập nhật hash mới của E08):
    #     E08 hợp lệ, E05 không bị ảnh hưởng, nhưng E10/E12/E13 cũ đều mất hiệu lực!
    e08_payload = json.loads(e08_meta.read_text(encoding="utf-8"))
    e08_payload["oof_sha256"] = sha_e08_new
    e08_meta.write_text(json.dumps(e08_payload), encoding="utf-8")

    assert _try_load_cached_meta(e08_meta, require_oof_fingerprint=True) is not None
    assert _try_load_cached_meta(e05_meta, require_oof_fingerprint=True) is not None
    assert (
        _try_load_cached_meta(
            e10_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            expected_input_fingerprints={
                "E05_lightgbm_tweedie": sha_e05,
                "E08_xgboost": sha_e08_new,
            },
            expected_candidate_names=["E05_lightgbm_tweedie", "E08_xgboost"],
        )
        is None
    )
    assert (
        _try_load_cached_meta(
            e12_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            require_raw_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": sha_e08_new},
        )
        is None
    )
    assert (
        _try_load_cached_meta(
            e13_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            require_raw_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": sha_e08_new},
        )
        is None
    )

    # 5. Danh sách ứng viên E10 thay đổi -> E10 cache mất hiệu lực
    assert (
        _try_load_cached_meta(
            e10_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            expected_input_fingerprints={"E05_lightgbm_tweedie": sha_e05},
            expected_candidate_names=["E05_lightgbm_tweedie"],
        )
        is None
    )

    # 6. Raw L9 OOF thay đổi -> E12 cache mất hiệu lực (dù E08 giữ nguyên hash cũ)
    e12_raw_mod = e12_raw.copy()
    e12_raw_mod[0, 0, 0] += 0.5
    np.save(e12_raw_p, e12_raw_mod)
    assert (
        _try_load_cached_meta(
            e12_meta,
            require_oof_fingerprint=True,
            require_reconciliation_version=True,
            require_raw_oof_fingerprint=True,
            expected_input_fingerprints={"base_e08": sha_e08},
        )
        is None
    )


def test_loi01_migration_refuses_stale_or_mismatched_metadata(tmp_path: Path) -> None:
    """Migration không được tự động gắn fingerprint cho metadata cũ có điểm/OOF sai lệch."""
    ws = tmp_path / "mig_ws"
    (ws / "data_raw").mkdir(parents=True)
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)

    # Tạo bộ dữ liệu tối giản hợp lệ (2 SKU, 14 ngày, 1 fold)
    dates = pd.date_range("2011-01-29", periods=14, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [11101 + (i // 7) for i in range(14)],
            "weekday": dates.day_name(),
            "wday": [((i) % 7) + 1 for i in range(14)],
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

    prices_rows = []
    for item in ("I1", "I2"):
        for wk in (11101, 11102):
            prices_rows.append(
                {"store_id": "CA_1", "item_id": item, "wm_yr_wk": wk, "sell_price": 2.0}
            )
    pd.DataFrame(prices_rows).to_csv(ws / "data_raw" / "sell_prices.csv", index=False)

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
    pd.DataFrame(sales_rows).to_csv(ws / "data_raw" / "sales_train_validation.csv", index=False)
    (ws / "data_raw" / "sales_train_evaluation.csv").write_text("id\n", encoding="utf-8")
    (ws / "data_raw" / "sample_submission.csv").write_text("id\n", encoding="utf-8")

    folds_rows = [{"fold": 0, "d_num": i + 1, "split": "train"} for i in range(10)] + [
        {"fold": 0, "d_num": i + 1, "split": "val"} for i in range(10, 14)
    ]
    pd.DataFrame(folds_rows).to_csv(ws / "data" / "processed" / "folds.csv", index=False)

    # Tạo OOF E08 hợp lệ nhưng ghi điểm WRMSSE sai lệch cố ý -> migration phải từ chối!
    oof_p = ws / "models" / "oof_e08_xgboost.npy"
    np.save(oof_p, np.ones((1, 2, 4), dtype=np.float32) * 2.0)
    meta_p = ws / "models" / "e08_xgboost_meta.json"
    meta_p.write_text(
        json.dumps(
            {
                "exp_id": "E08",
                "val_wrmsse_mean": 0.123456,
                "fold_wrmsse": [0.123456],
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": str(oof_p),
            }
        ),
        encoding="utf-8",
    )

    ws_paths = M5Paths.from_root(ws)
    with pytest.raises(ValueError, match="Refusing to certify stale metadata"):
        train_mod.migrate_v2_metadata_integrity(
            paths=ws_paths,
            verify_scores=True,
            config={"data": {"valid_end_day": 14}, "cv": {"weight_window_days": 4}},
        )
    # Metadata không bị gắn oof_sha256 sau khi bị từ chối
    assert "oof_sha256" not in json.loads(meta_p.read_text(encoding="utf-8"))


def test_loi01_run_stage4_suite_end_to_end_cache_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `run_stage4_suite`: E08 tampered, E08 regenerated, raw L9 mutated, E01."""
    compute_sha = train_mod.compute_file_sha256
    ws = tmp_path / "s4_ws"
    (ws / "data_raw").mkdir(parents=True)
    (ws / "data" / "processed").mkdir(parents=True)
    models_dir = ws / "models"
    models_dir.mkdir(parents=True)

    # Tạo dữ liệu tối giản hợp lệ (2 SKU, 14 ngày, 1 fold)
    dates = pd.date_range("2011-01-29", periods=14, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": [11101 + (i // 7) for i in range(14)],
            "weekday": dates.day_name(),
            "wday": [((i) % 7) + 1 for i in range(14)],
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
    pd.DataFrame(prices_rows).to_csv(ws / "data_raw" / "sell_prices.csv", index=False)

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
    pd.DataFrame(sales_rows).to_csv(ws / "data_raw" / "sales_train_validation.csv", index=False)
    (ws / "data_raw" / "sales_train_evaluation.csv").write_text("id\n", encoding="utf-8")
    (ws / "data_raw" / "sample_submission.csv").write_text("id\n", encoding="utf-8")

    folds_rows = [{"fold": 0, "d_num": i + 1, "split": "train"} for i in range(10)] + [
        {"fold": 0, "d_num": i + 1, "split": "val"} for i in range(10, 14)
    ]
    pd.DataFrame(folds_rows).to_csv(ws / "data" / "processed" / "folds.csv", index=False)

    def _write_cached(
        exp_id: str,
        model_name: str,
        meta_name: str,
        val: float,
        *,
        extra: dict[str, object] | None = None,
    ) -> tuple[Path, Path, str]:
        slug = train_mod._exp_id_slug(exp_id)
        oof_p = models_dir / f"oof_{slug}_{model_name}.npy"
        np.save(oof_p, np.full((1, 2, 4), val, dtype=np.float32))
        sha = compute_sha(oof_p)
        payload: dict[str, object] = {
            "exp_id": exp_id,
            "model_name": model_name,
            "val_wrmsse_mean": 0.65,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [0.65],
            "train_time_sec": 1.0,
            "peak_ram_mb": 100.0,
            "decision": "keep",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
            "context_fingerprint_version": train_mod.CONTEXT_FINGERPRINT_VERSION,
            "oof_path": str(oof_p),
            "oof_sha256": sha,
        }
        if extra:
            payload.update(extra)
        meta_p = models_dir / meta_name
        meta_p.write_text(json.dumps(payload), encoding="utf-8")
        return meta_p, oof_p, sha

    # E01 baseline + E02..E06b + E05 + E08 + E10 + E12 + E13
    e01_meta, e01_oof, _ = _write_cached(
        "E01", "lightgbm_tweedie", "e01_lightgbm_tweedie_meta.json", 1.5
    )
    for pre_eid, pre_mname in (
        ("E02", "lightgbm_tweedie"),
        ("E03", "lightgbm_tweedie"),
        ("E04", "lightgbm_tweedie"),
        ("E06a", "lightgbm_tweedie_12"),
        ("E06b", "lightgbm_poisson"),
    ):
        _write_cached(pre_eid, pre_mname, f"{pre_eid.lower()}_{pre_mname}_meta.json", 1.55)
    _, _, sha_e05 = _write_cached(
        "E05", "lightgbm_tweedie", "e05_lightgbm_tweedie_meta.json", 1.6
    )
    e08_meta, e08_oof, sha_e08 = _write_cached("E08", "xgboost", "e08_xgboost_meta.json", 2.0)

    e12_raw_p = models_dir / "oof_e12_l9_raw.npy"
    e13_raw_p = models_dir / "oof_e13_mlp_l9_raw.npy"
    np.save(e12_raw_p, np.full((1, 1, 4), 3.0, dtype=np.float32))
    np.save(e13_raw_p, np.full((1, 1, 4), 3.2, dtype=np.float32))
    sha_e12_raw = compute_sha(e12_raw_p)
    sha_e13_raw = compute_sha(e13_raw_p)

    _write_cached(
        "E10",
        "oof_ensemble",
        "e10_oof_ensemble_meta.json",
        1.8,
        extra={
            "reconciliation_version": RECONCILIATION_VERSION,
            "ensemble_selection_version": train_mod.ENSEMBLE_SELECTION_VERSION,
            "candidate_names": ["E05_lightgbm_tweedie", "E08_xgboost"],
            "lofo_weights_per_fold": [[0.5, 0.5]],
            "lofo_cat_scales_per_fold": [{"FOODS": 1.0}],
            "reconciliation_applied": False,
            "input_oof_fingerprints": {
                "E05_lightgbm_tweedie": sha_e05,
                "E08_xgboost": sha_e08,
            },
        },
    )
    _write_cached(
        "E12",
        "l9_lightgbm_reconciled",
        "e12_l9_reconciled_meta.json",
        1.9,
        extra={
            "reconciliation_version": RECONCILIATION_VERSION,
            "ensemble_selection_version": train_mod.ENSEMBLE_SELECTION_VERSION,
            "l9_weight_window_version": train_mod.L9_WEIGHT_WINDOW_VERSION,
            "raw_oof_path": str(e12_raw_p),
            "raw_oof_sha256": sha_e12_raw,
            "input_oof_fingerprints": {"base_e08": sha_e08},
        },
    )
    _write_cached(
        "E13",
        "mlp_l9_entity_embeddings",
        "e13_mlp_l9_meta.json",
        1.95,
        extra={
            "reconciliation_version": RECONCILIATION_VERSION,
            "ensemble_selection_version": train_mod.ENSEMBLE_SELECTION_VERSION,
            "l9_weight_window_version": train_mod.L9_WEIGHT_WINDOW_VERSION,
            "raw_oof_path": str(e13_raw_p),
            "raw_oof_sha256": sha_e13_raw,
            "input_oof_fingerprints": {"base_e08": sha_e08},
        },
    )

    called: list[str] = []

    def _stub_e10(**_kwargs: object) -> dict[str, object]:
        called.append("E10")
        return {"exp_id": "E10", "model_name": "oof_ensemble", "val_wrmsse_mean": 0.61,
                "val_wrmsse_std": 0.0, "train_time_sec": 0.1, "peak_ram_mb": 10.0,
                "decision": "keep"}

    def _stub_e12(**_kwargs: object) -> dict[str, object]:
        called.append("E12")
        return {"exp_id": "E12", "model_name": "l9_lightgbm_reconciled", "val_wrmsse_mean": 0.60,
                "val_wrmsse_std": 0.0, "train_time_sec": 0.1, "peak_ram_mb": 10.0,
                "decision": "keep"}

    def _stub_e13(**_kwargs: object) -> dict[str, object]:
        called.append("E13")
        return {"exp_id": "E13", "model_name": "mlp_l9_entity_embeddings", "val_wrmsse_mean": 0.59,
                "val_wrmsse_std": 0.0, "train_time_sec": 0.1, "peak_ram_mb": 10.0,
                "decision": "keep"}

    monkeypatch.setattr(train_mod, "run_e10_oof_blend_and_reconciliation", _stub_e10)
    monkeypatch.setattr(train_mod, "run_e12_l9_reconciliation", _stub_e12)
    monkeypatch.setattr(train_mod, "run_e13_mlp_l9_reconciliation", _stub_e13)

    ws_paths = M5Paths.from_root(ws)
    suite_cfg = {
        "data": {"valid_end_day": 14},
        "cv": {"weight_window_days": 4},
        "stage4": {"ensemble": {"candidate_exp_ids": ["E05", "E08"]}},
    }
    from tests.test_audit_02_fixes import _stamp_v4_mock_context_fingerprints

    _stamp_v4_mock_context_fingerprints(ws_paths, suite_cfg)

    # Case 1: OOF không đổi -> E10, E12, E13 đều đọc từ cache, không gọi runner nào
    called.clear()
    out1 = train_mod.run_stage4_suite(
        config=suite_cfg, paths=ws_paths, experiments=["E10", "E12", "E13"]
    )
    assert called == []
    assert {"E05", "E08", "E10", "E12", "E13"}.issubset(set(out1["experiments"].keys()))

    # Case 2: Sửa 1 ô trong E08 mà KHÔNG cập nhật e08_meta (tampered) ->
    #         E10 không được âm thầm bỏ E08; E10/E12/E13 đều phải báo lỗi integrity!
    e08_orig = np.load(e08_oof)
    e08_mod = e08_orig.copy()
    e08_mod[0, 0, 0] += 1.0
    np.save(e08_oof, e08_mod)

    for exp_name in ("E10", "E12", "E13"):
        called.clear()
        with pytest.raises(ValueError, match="integrity validation"):
            train_mod.run_stage4_suite(config=suite_cfg, paths=ws_paths, experiments=[exp_name])
        assert called == []

    # Case 3: E08 được tái tạo hợp lệ (cập nhật oof_sha256 của E08) ->
    #         E05/E08 giữ cache, chỉ E10, E12, E13 bị vô hiệu hóa và tái tính!
    e08_payload = json.loads(e08_meta.read_text(encoding="utf-8"))
    e08_payload["oof_sha256"] = compute_sha(e08_oof)
    e08_meta.write_text(json.dumps(e08_payload), encoding="utf-8")

    called.clear()
    train_mod.run_stage4_suite(
        config=suite_cfg, paths=ws_paths, experiments=["E10", "E12", "E13"]
    )
    assert called == ["E10", "E12", "E13"]

    # Khôi phục E08 về trạng thái ban đầu để kiểm tra raw L9
    np.save(e08_oof, e08_orig)
    e08_payload["oof_sha256"] = sha_e08
    e08_meta.write_text(json.dumps(e08_payload), encoding="utf-8")

    # Case 4: Chỉ sửa oof_e12_l9_raw.npy -> chỉ E12 bị tái tính, E10 & E13 giữ cache
    e12_raw_orig = np.load(e12_raw_p)
    np.save(e12_raw_p, e12_raw_orig + 0.5)
    called.clear()
    train_mod.run_stage4_suite(
        config=suite_cfg, paths=ws_paths, experiments=["E10", "E12", "E13"]
    )
    assert called == ["E12"]
    np.save(e12_raw_p, e12_raw_orig)

    # Case 5: Chỉ sửa oof_e13_mlp_l9_raw.npy -> chỉ E13 bị tái tính, E10 & E12 giữ cache
    e13_raw_orig = np.load(e13_raw_p)
    np.save(e13_raw_p, e13_raw_orig + 0.5)
    called.clear()
    train_mod.run_stage4_suite(
        config=suite_cfg, paths=ws_paths, experiments=["E10", "E12", "E13"]
    )
    assert called == ["E13"]
    np.save(e13_raw_p, e13_raw_orig)

    # Case 6: Sửa OOF E01 mà không cập nhật e01_meta -> _resolve_baseline_e01_wrmsse từ chối
    np.save(e01_oof, np.load(e01_oof) + 0.5)
    with pytest.raises(ValueError, match="E01 OOF integrity check failed"):
        train_mod.run_stage4_suite(config=suite_cfg, paths=ws_paths, experiments=["E10"])


# ---------------------------------------------------------------------------
# LỖI 02 — E00 Fallback 28 ngày chấm lại bằng WRMSSE v2
# ---------------------------------------------------------------------------


def test_loi02_e00_fallback_wrmsse_recomputed_with_v2_on_synthetic_and_real_meta(
    tmp_path: Path,
) -> None:
    """Kiểm tra E00 fallback chấm bằng v2 (ddof=0), giữ nguyên E00 chính và đúng metric_version."""
    # 1. Synthetic check: run_e00_seasonal_naive ghi đủ fingerprint và điểm fallback khớp độc lập
    sales_mat = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 2.0, 4.0, 3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    price_mat = np.full_like(sales_mat, 2.0, dtype=np.float64)
    meta_df = pd.DataFrame(
        [
            {"item_id": "I1", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I2", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
        ]
    )
    evaluator = M5HierarchyMatrixEvaluator(meta_df)
    fold_splits = [
        {
            "fold": 0,
            "train_days": np.arange(1, 10, dtype=np.int64),
            "val_days": np.arange(10, 13, dtype=np.int64),
            "train_idx": np.arange(0, 9, dtype=np.int64),
            "val_idx": np.arange(9, 12, dtype=np.int64),
        },
        {
            "fold": 1,
            "train_days": np.arange(1, 12, dtype=np.int64),
            "val_days": np.arange(12, 15, dtype=np.int64),
            "train_idx": np.arange(0, 11, dtype=np.int64),
            "val_idx": np.arange(11, 14, dtype=np.int64),
        },
    ]
    paths = M5Paths.from_root(tmp_path)
    cfg = {
        "baseline": {"tier1_seasonal_naive": {"seasonality": 3, "fallback_seasonality": 5}},
        "cv": {"weight_window_days": 3},
    }
    res = run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        log_to_csv=False,
    )
    assert res["metric_version"] == WRMSSE_METRIC_VERSION
    assert isinstance(res.get("oof_sha256"), str) and len(res["oof_sha256"]) == 64
    assert (
        isinstance(res.get("fallback_oof_sha256"), str) and len(res["fallback_oof_sha256"]) == 64
    )

    fb_oof = np.load(res["fallback_oof_path"])
    indep_folds = [
        float(
            evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=fb_oof[i],
                weight_window_days=3,
            )["wrmsse"]
        )
        for i, sp in enumerate(fold_splits)
    ]
    assert np.allclose(res["fallback_fold_wrmsse"], indep_folds, atol=1e-12)
    assert res["fallback_val_wrmsse_mean"] == pytest.approx(float(np.mean(indep_folds)), abs=1e-12)
    assert res["fallback_val_wrmsse_std"] == pytest.approx(
        float(np.std(indep_folds, ddof=0)), abs=1e-12
    )

    # 2. Real v2 E00 metadata check: phải không còn mang điểm v1 (1.082477)
    real_e00_meta = json.loads(
        (REPO_ROOT / "models" / "v2_m5_guide_wrmsse" / "e00_seasonal_naive_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert real_e00_meta["metric_version"] == WRMSSE_METRIC_VERSION
    assert real_e00_meta["val_wrmsse_mean"] == pytest.approx(1.0712529748954207, abs=1e-9)
    assert real_e00_meta["fallback_val_wrmsse_mean"] < 1.05
    assert real_e00_meta["fallback_val_wrmsse_mean"] == pytest.approx(
        float(np.mean(real_e00_meta["fallback_fold_wrmsse"])), abs=1e-12
    )
    assert real_e00_meta["fallback_val_wrmsse_std"] == pytest.approx(
        float(np.std(real_e00_meta["fallback_fold_wrmsse"], ddof=0)), abs=1e-12
    )
    assert (
        isinstance(real_e00_meta.get("oof_sha256"), str)
        and len(real_e00_meta["oof_sha256"]) == 64
    )
    assert (
        isinstance(real_e00_meta.get("fallback_oof_sha256"), str)
        and len(real_e00_meta["fallback_oof_sha256"]) == 64
    )


# ---------------------------------------------------------------------------
# LỖI 03 — Lệnh tạo biểu đồ --mode figures đọc đúng v2 và xử lý thiếu artifact phụ
# ---------------------------------------------------------------------------


def test_loi03_figures_cli_resolves_v2_and_respects_config_and_handles_missing_aux(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI --mode figures mặc định đọc v2, tôn trọng --config và xử lý thiếu file phụ."""
    captured: list[M5Paths] = []

    def _spy_gen(paths: M5Paths | None = None, **_kwargs: object) -> dict[str, Path]:
        assert paths is not None
        captured.append(paths)
        return {"stage3_temporal_cv_splits": paths.figures_dir / "stage3_temporal_cv_splits.png"}

    monkeypatch.setattr(train_mod, "generate_stage3_4_figures", _spy_gen)

    # 1. Mặc định không truyền --config -> trỏ v4 (bảo vệ v1, v2 & v3)
    assert train_mod.main(["--mode", "figures"]) == 0
    assert (
        captured[-1].models_dir.resolve()
        == (REPO_ROOT / "models" / "v4_temporal_selection_clean").resolve()
    )
    assert (
        captured[-1].reports_dir.resolve()
        == (REPO_ROOT / "reports" / "v4_temporal_selection_clean").resolve()
    )
    assert (
        captured[-1].figures_dir.resolve()
        == (REPO_ROOT / "reports" / "v4_temporal_selection_clean" / "figures").resolve()
    )

    # 2. Truyền --config tùy chỉnh -> tôn trọng cấu hình
    custom_cfg = tmp_path / "custom_fig.yaml"
    custom_cfg.write_text(
        "paths:\n  models_dir: models/custom_m\n  reports_dir: reports/custom_r\n",
        encoding="utf-8",
    )
    assert train_mod.main(["--mode", "figures", "--config", str(custom_cfg)]) == 0
    assert captured[-1].models_dir.resolve() == (REPO_ROOT / "models" / "custom_m").resolve()
    assert captured[-1].reports_dir.resolve() == (REPO_ROOT / "reports" / "custom_r").resolve()
    assert (
        captured[-1].figures_dir.resolve()
        == (REPO_ROOT / "reports" / "custom_r" / "figures").resolve()
    )


def test_loi03_generate_figures_on_v2_skips_missing_aux_with_warning_without_touching_v1(
    tmp_path: Path,
) -> None:
    """Chạy generate_stage3_4_figures thật trên v2 vào out_dir tạm: sinh 7 hình, cảnh báo 2 file."""
    v2_paths = M5Paths(
        root=REPO_ROOT,
        configs_dir=REPO_ROOT / "configs",
        raw_data_dir=REPO_ROOT / "data_raw",
        interim_data_dir=REPO_ROOT / "data" / "interim",
        processed_data_dir=REPO_ROOT / "data" / "processed",
        models_dir=REPO_ROOT / "models" / "v2_m5_guide_wrmsse",
        reports_dir=REPO_ROOT / "reports" / "v2_m5_guide_wrmsse",
        figures_dir=tmp_path / "v2_figs",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generated = generate_stage3_4_figures(
            paths=v2_paths, output_dir=tmp_path / "v2_figs", dpi=100
        )

    expected_present = {
        "stage3_temporal_cv_splits",
        "stage3_baseline_comparison",
        "stage4_experiment_progression",
        "stage4_fe_and_hierarchy_impact",
        "stage4_loss_and_model_diversity",
        "stage4_ensemble_and_reconciliation",
        "stage4_l9_reconciliation_and_dl",
    }
    assert expected_present.issubset(set(generated.keys()))
    for name in expected_present:
        p = generated[name]
        assert p.is_file() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # Thiếu stage3_sanity_checks.json và e09_optuna_study.json -> phải bỏ qua minh bạch kèm cảnh báo
    assert "stage3_sanity_checks" not in generated
    assert "stage4_optuna_tuning" not in generated
    warn_text = " ".join(str(w.message) for w in caught)
    assert "stage3_sanity_checks" in warn_text
    assert "e09_optuna_study" in warn_text


# ---------------------------------------------------------------------------
# LỖI 05 — Validation group_codes chặn bool hỗn hợp và số phức
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_codes",
    [
        [0, True],
        [False, 1],
        [0, np.bool_(True)],
        np.array([True, False]),
        np.array([0, 1j]),
        np.array([0 + 0j, 1 + 0j]),
        [0, 1j],
        [0 + 0j, 1 + 0j],
        ["0", "1"],
        [0, "1"],
        np.array(["0", "1"]),
        [b"0", b"1"],
        [0, 0.9],
        [0, np.nan],
        [0, np.inf],
        [0, -1],
        [0, 2],
        [[0, 1]],
    ],
)
def test_loi05_validate_group_codes_rejects_invalid_types_and_values(bad_codes: object) -> None:
    """Từ chối bool/bool hỗn hợp, số phức (kể cả phần ảo 0), NaN/Inf, số lẻ, âm, OOB, sai shape."""
    with pytest.raises(ValueError):
        _validate_group_codes(bad_codes, n_series=2, n_groups=2)

    base_oof = np.ones((1, 2, 2), dtype=np.float64)
    l9_pred = np.ones((1, 2, 2), dtype=np.float64) * 2.0
    with pytest.raises(ValueError):
        reconcile_l9_to_l12(base_oof, l9_pred, bad_codes, lam=0.5)  # type: ignore[arg-type]


def test_loi05_validate_group_codes_preserves_valid_reconciliation() -> None:
    """Đầu vào nguyên hợp lệ (và float nguyên) hoạt động bình thường và cho kết quả nhất quán."""
    valid_inputs = (
        [0, 1],
        np.array([0, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int64),
        [0.0, 1.0],
    )
    for valid_codes in valid_inputs:
        gc = _validate_group_codes(valid_codes, n_series=2, n_groups=2)
        assert gc.dtype == np.int64
        assert np.array_equal(gc, np.array([0, 1], dtype=np.int64))

    base_oof = np.array([[[2.0, 4.0], [1.0, 3.0]]], dtype=np.float64)
    l9_pred = np.array([[[2.4, 4.8], [1.2, 3.6]]], dtype=np.float64)
    rec_int = reconcile_l9_to_l12(base_oof, l9_pred, np.array([0, 1], dtype=np.int32), lam=0.5)
    rec_list = reconcile_l9_to_l12(base_oof, l9_pred, [0, 1], lam=0.5)  # type: ignore[arg-type]
    assert np.allclose(rec_int, rec_list, atol=1e-12)
    # ratio = 1.2, damped = 1 + 0.5*(1.2 - 1) = 1.1
    assert np.allclose(rec_int, base_oof * 1.1, atol=1e-12)
