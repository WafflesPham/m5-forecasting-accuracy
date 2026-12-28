"""Kiểm thử hồi quy sau phúc tra độc lập lần 3 — TV2 Phần 02.

Bảo vệ dứt điểm 3 phát hiện còn tồn tại và 2 cải tiến an toàn:
- PT02-L3-01 (MEDIUM): Rescore E01 phải đồng bộ `reference_wrmsse`/`delta_wrmsse`/`decision`
  theo E00 đã xác minh trong ngữ cảnh hiện hành, hoặc đưa về `None`/`baseline` khi thiếu E00.
- PT02-L3-02 (LOW): Phát hiện thiếu/`None` ở `val_wrmsse_std`/`fold_level_wrmsse` và phát hiện
  sửa riêng tham số triển khai E10 (`consensus_weights`, `consensus_cat_scales`) hoặc điểm L9 thô
  E12/E13 ngay cả khi `eval_context_sha256` giữ nguyên.
- PT02-L3-03 (LOW): Chặn nhất quán 11 đầu vào `window_days` sai kiểu bằng `ValueError` ngay tại
  hai hàm tính trọng số cấp thấp (`M5HierarchyMatrixEvaluator.compute_weights` và
  `evaluate.compute_m5_hierarchy_weights`) cũng như `evaluate_fold` / `evaluate_m5_hierarchy`.
- Improvement #1: Giải phóng handle SQLite Optuna trên Windows kể cả khi bị ngắt giữa chừng.
- Improvement #2: Chuỗi `notes` của E01 phản ánh đúng `objective="poisson"` thay vì in cứng Tweedie.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from m5_forecasting import evaluate as ev_mod
from m5_forecasting import train as t
from tests.test_audit_02_fixes import (
    _make_synthetic_panel,
    _setup_minimal_stage4_workspace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

INVALID_WINDOW_VALUES = [
    pytest.param(True, id="bool_true"),
    pytest.param(False, id="bool_false"),
    pytest.param(7.9, id="float_frac"),
    pytest.param(7.0, id="float_whole"),
    pytest.param(0, id="zero"),
    pytest.param(-5, id="negative"),
    pytest.param("28", id="str_int"),
    pytest.param(None, id="none"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="pos_inf"),
    pytest.param(float("-inf"), id="neg_inf"),
]


def _read_json(p: Path | str) -> dict[str, Any]:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write_json(p: Path | str, data: dict[str, Any]) -> None:
    Path(p).write_text(json.dumps(data), encoding="utf-8")


def _setup_ws(
    root: Path,
) -> tuple[t.M5Paths, dict[str, Any], list[dict[str, Any]]]:
    paths, cfg, _, splits = _setup_minimal_stage4_workspace(root, with_e01=False)
    params = dict(
        n_estimators=10,
        early_stopping_rounds=3,
        learning_rate=0.18,
        num_leaves=9,
        min_child_samples=5,
        n_jobs=1,
        subsample=1.0,
        colsample_bytree=1.0,
    )
    cfg["baseline"] = {
        "tier1_seasonal_naive": {"seasonality": 7, "fallback_seasonality": 28, "clip_min": 0.0},
        "tier2_lightgbm_tweedie": dict(params, colsample_bytree=0.8),
    }
    cfg["stage4"].update(
        lgbm_ablation=params,
        xgboost=dict(
            n_estimators=5,
            early_stopping_rounds=2,
            learning_rate=0.15,
            max_depth=3,
            min_child_weight=1.0,
            subsample=1.0,
            colsample_bytree=1.0,
            prefer_gpu=False,
        ),
        ensemble=dict(
            candidate_exp_ids=["E05", "E08"],
            n_random_starts=5,
            max_opt_iter=30,
            check_reconciliation=True,
        ),
        e11_e13=dict(
            l9_dataset=dict(stride=2, min_origin=10),
            l9_lgbm=dict(
                n_estimators=8,
                early_stopping_rounds=3,
                n_jobs=1,
                num_leaves=7,
                min_child_samples=2,
            ),
        ),
    )
    return paths, cfg, splits


def _load_ws_matrices(
    paths: t.M5Paths,
    n_days: int = 65,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    cal = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    days = [f"d_{d}" for d in range(1, n_days + 1)]
    sales = df[days].to_numpy(dtype=np.float32)
    price = t.build_price_matrix(df, cal, prices, days)
    return df, cal, sales, price, days


def _run_real_e00(
    paths: t.M5Paths,
    cfg: dict[str, Any],
    splits: list[dict[str, Any]],
    *,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    df, _, sales, price, _ = _load_ws_matrices(paths)
    return t.run_e00_seasonal_naive(
        sales,
        price,
        t.M5HierarchyMatrixEvaluator(df),
        splits,
        cfg,
        paths,
        log_to_csv=log_to_csv,
    )


def _run_real_e01(
    paths: t.M5Paths,
    cfg: dict[str, Any],
    splits: list[dict[str, Any]],
    *,
    e00_val_wrmsse_mean: float | None = None,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    df, cal, sales, price, days = _load_ws_matrices(paths)
    return t.run_e01_lightgbm_baseline(
        sales,
        price,
        t.E01FeatureBuilder(df, cal, price, days),
        t.M5HierarchyMatrixEvaluator(df),
        splits,
        cfg,
        paths,
        e00_val_wrmsse_mean=e00_val_wrmsse_mean,
        log_to_csv=log_to_csv,
    )


# ===========================================================================
# 1. PT02-L3-01 (MEDIUM): E01 rescore & E00 reference synchronization
# ===========================================================================
def test_pt02_l3_01_e01_rescore_updates_verified_e00_reference_and_syncs_csv(
    tmp_path: Path,
) -> None:
    """E00 -> E01 -> đổi nhãn -> rescore cập nhật đúng ref E00, delta, decision, JSON, CSV."""
    paths, cfg, splits = _setup_ws(tmp_path / "ws")
    e00_orig = _run_real_e00(paths, cfg, splits)
    e01_orig = _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=e00_orig["val_wrmsse_mean"])
    orig_oof_sha = e01_orig["oof_sha256"]

    # Trước khi đổi nhãn: E01 tốt hơn E00 -> keep.
    assert e01_orig["val_wrmsse_mean"] < e00_orig["val_wrmsse_mean"]
    assert e01_orig["decision"] == "keep"

    # Đổi nhãn d_61..d_65 = 0 -> làm đảo chiều: E01 trở nên kém hơn E00 -> discard!
    sales_p = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_p)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_p, index=False)

    # Tính độc lập điểm E00 và E01 thật trên nhãn mới từ chính OOF gốc.
    df_new, _, sales_new, price_new, _ = _load_ws_matrices(paths)
    ev_new = t.M5HierarchyMatrixEvaluator(df_new)
    e00_oof = np.load(e00_orig["oof_path"])
    e01_oof = np.load(e01_orig["oof_path"])
    w = int(cfg["cv"]["weight_window_days"])
    true_e00_after = float(
        np.mean(
            [
                ev_new.evaluate_fold(
                    sales_new[:, sp["train_idx"]],
                    price_new[:, sp["train_idx"]],
                    sales_new[:, sp["val_idx"]],
                    e00_oof[i],
                    weight_window_days=w,
                )["wrmsse"]
                for i, sp in enumerate(splits)
            ]
        )
    )
    true_e01_after = float(
        np.mean(
            [
                ev_new.evaluate_fold(
                    sales_new[:, sp["train_idx"]],
                    price_new[:, sp["train_idx"]],
                    sales_new[:, sp["val_idx"]],
                    e01_oof[i],
                    weight_window_days=w,
                )["wrmsse"]
                for i, sp in enumerate(splits)
            ]
        )
    )
    assert true_e01_after > true_e00_after, "Expected label shift to flip E01 vs E00 ordering"
    true_delta = true_e01_after - true_e00_after

    # Chạy Stage 4 dùng cache (không ép retrain E01).
    suite_hot = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02", "E03", "E04"])
    e01_disk = _read_json(e01_orig["meta_path"])
    e00_disk = _read_json(e00_orig["meta_path"])

    # OOF hợp lệ của E01 không bị thay đổi.
    assert e01_disk["oof_sha256"] == orig_oof_sha
    assert e01_disk["eval_context_sha256"] != e01_orig["eval_context_sha256"]
    assert e01_disk["reference_exp_id"] == "E00"
    assert e01_disk["reference_wrmsse"] == pytest.approx(true_e00_after, abs=1e-6)
    assert e01_disk["delta_wrmsse"] == pytest.approx(true_delta, abs=1e-6)
    assert e01_disk["decision"] == "discard"
    assert e00_disk["val_wrmsse_mean"] == pytest.approx(true_e00_after, abs=1e-6)

    # E02 dùng đúng điểm E01 hiện hành sau rescore.
    assert suite_hot["experiments"]["E02"]["reference_wrmsse"] == pytest.approx(
        true_e01_after, abs=1e-6
    )

    # Đồng bộ JSON và experiments.csv cho cả E00 và E01.
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    e01_row = csv_df[csv_df["exp_id"] == "E01"].iloc[-1]
    assert e01_row["reference_exp_id"] == "E00"
    assert float(e01_row["reference_wrmsse"]) == pytest.approx(true_e00_after, abs=1e-6)
    assert float(e01_row["delta_wrmsse"]) == pytest.approx(true_delta, abs=1e-6)
    assert e01_row["decision"] == "discard"
    e00_row = csv_df[csv_df["exp_id"] == "E00"].iloc[-1]
    assert float(e00_row["val_wrmsse_mean"]) == pytest.approx(true_e00_after, abs=1e-6)

    # Chạy lại nhiều lần cho kết quả nhất quán (idempotent) và tải lại từ subprocess mới.
    suite_again = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02", "E03", "E04"])
    assert suite_again["experiments"]["E02"]["reference_wrmsse"] == pytest.approx(
        suite_hot["experiments"]["E02"]["reference_wrmsse"], abs=1e-9
    )
    e01_disk_2 = _read_json(e01_orig["meta_path"])
    assert e01_disk_2["reference_wrmsse"] == pytest.approx(true_e00_after, abs=1e-9)
    assert e01_disk_2["decision"] == "discard"

    sub_code = (
        f"import json; from pathlib import Path; "
        f"d = json.loads(Path(r'{e01_orig['meta_path']}').read_text(encoding='utf-8')); "
        f"print(d['reference_exp_id'], d['reference_wrmsse'], d['delta_wrmsse'], d['decision'])"
    )
    out = subprocess.check_output([sys.executable, "-B", "-c", sub_code], text=True).strip()
    ref_id_s, ref_w_s, delta_s, dec_s = out.split()
    assert ref_id_s == "E00"
    assert float(ref_w_s) == pytest.approx(true_e00_after, abs=1e-6)
    assert float(delta_s) == pytest.approx(true_delta, abs=1e-6)
    assert dec_s == "discard"


def test_pt02_l3_01_tie_decision_is_discard_and_better_is_keep(tmp_path: Path) -> None:
    """Kiểm tra 3 nhánh so sánh E01 vs E00: tốt hơn (keep), hòa (discard), kém hơn (discard)."""
    paths, cfg, splits = _setup_ws(tmp_path / "tie")
    e00_orig = _run_real_e00(paths, cfg, splits)
    e01_orig = _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=e00_orig["val_wrmsse_mean"])
    # 1. Tốt hơn E00 -> keep.
    t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    d1 = _read_json(e01_orig["meta_path"])
    assert d1["delta_wrmsse"] < 0.0 and d1["decision"] == "keep"

    # 2. Hòa điểm (E00 OOF == E01 OOF và SHA hợp lệ) -> delta == 0.0 -> discard.
    e01_oof_bytes = Path(e01_orig["oof_path"]).read_bytes()
    Path(e00_orig["oof_path"]).write_bytes(e01_oof_bytes)
    e00_meta = _read_json(e00_orig["meta_path"])
    e00_meta["oof_sha256"] = t.compute_file_sha256(Path(e00_orig["oof_path"]))
    _write_json(e00_orig["meta_path"], e00_meta)

    t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    d_tie = _read_json(e01_orig["meta_path"])
    assert d_tie["reference_exp_id"] == "E00"
    assert d_tie["delta_wrmsse"] == pytest.approx(0.0, abs=1e-9)
    assert d_tie["decision"] == "discard"


def test_pt02_l3_01_missing_corrupt_wrong_ctx_or_tampered_e00_clears_stale_ref(
    tmp_path: Path,
) -> None:
    """Thiếu/xóa/hỏng/sai context/OOF sửa/chỉ scalar E00 -> đưa về None & baseline."""
    # Case A: Chỉ truyền scalar ref=1.50 không có E00 artifact, sau đó đổi nhãn.
    p_sc, c_sc, sp_sc = _setup_ws(tmp_path / "scalar_only")
    e01_sc = _run_real_e01(p_sc, c_sc, sp_sc, e00_val_wrmsse_mean=1.50)
    df_s = pd.read_csv(p_sc.raw_data_dir / "sales_train_validation.csv")
    df_s[[f"d_{d}" for d in range(61, 66)]] = 0
    df_s.to_csv(p_sc.raw_data_dir / "sales_train_validation.csv", index=False)
    t.run_stage4_suite(paths=p_sc, config=c_sc, experiments=["E02"])
    d_sc = _read_json(e01_sc["meta_path"])
    assert d_sc["reference_exp_id"] is None
    assert d_sc["reference_wrmsse"] is None
    assert d_sc["delta_wrmsse"] is None
    assert d_sc["decision"] == "baseline"
    csv_sc = pd.read_csv(p_sc.reports_dir / "experiments.csv")
    row_sc = csv_sc[csv_sc["exp_id"] == "E01"].iloc[-1]
    assert pd.isna(row_sc["reference_wrmsse"])
    assert pd.isna(row_sc["delta_wrmsse"])
    assert row_sc["decision"] == "baseline"

    # Case B: E00 ban đầu hợp lệ, sau bị xóa/hỏng/sai context/OOF sửa (giữ nguyên eval_ctx).
    for mode in ("deleted", "corrupt_json", "wrong_fit_ctx", "tampered_oof", "missing_provenance"):
        p_m, c_m, sp_m = _setup_ws(tmp_path / f"mode_{mode}")
        e00_m = _run_real_e00(p_m, c_m, sp_m)
        e01_m = _run_real_e01(p_m, c_m, sp_m, e00_val_wrmsse_mean=e00_m["val_wrmsse_mean"])
        e00_meta_p = Path(e00_m["meta_path"])
        e00_oof_p = Path(e00_m["oof_path"])

        if mode == "deleted":
            e00_meta_p.unlink()
        elif mode == "corrupt_json":
            e00_meta_p.write_text("{corrupt", encoding="utf-8")
        elif mode == "wrong_fit_ctx":
            dm = _read_json(e00_meta_p)
            dm["fit_context_sha256"] = "0" * 64
            _write_json(e00_meta_p, dm)
        elif mode == "tampered_oof":
            arr = np.load(e00_oof_p)
            arr[0, 0, 0] += 5.0
            np.save(e00_oof_p, arr)
        elif mode == "missing_provenance":
            dm = _read_json(e00_meta_p)
            dm.pop("fit_context_sha256", None)
            _write_json(e00_meta_p, dm)

        t.run_stage4_suite(paths=p_m, config=c_m, experiments=["E02"])
        d_after = _read_json(e01_m["meta_path"])
        assert d_after["reference_exp_id"] is None, mode
        assert d_after["reference_wrmsse"] is None, mode
        assert d_after["delta_wrmsse"] is None, mode
        assert d_after["decision"] == "baseline", mode


def test_pt02_l3_01_e00_created_after_e01_is_picked_up(tmp_path: Path) -> None:
    """E00 được tạo sau E01 -> Stage 4 xác minh E00 và cập nhật so sánh cho E01."""
    paths, cfg, splits = _setup_ws(tmp_path / "e00_after")
    e01_orig = _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=None)
    assert e01_orig["decision"] == "baseline"
    e00_later = _run_real_e00(paths, cfg, splits)
    t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    d = _read_json(e01_orig["meta_path"])
    assert d["reference_exp_id"] == "E00"
    assert d["reference_wrmsse"] == pytest.approx(e00_later["val_wrmsse_mean"], abs=1e-6)
    assert d["delta_wrmsse"] == pytest.approx(
        d["val_wrmsse_mean"] - e00_later["val_wrmsse_mean"], abs=1e-6
    )
    assert d["decision"] == ("keep" if d["delta_wrmsse"] < 0.0 else "discard")


# ===========================================================================
# 2. PT02-L3-02 (LOW): Missing/None std & level + tampered E10/E12 fields
# ===========================================================================
@pytest.mark.parametrize(
    "mutation",
    ["del_std", "none_std", "del_level", "none_level", "both_missing"],
)
def test_pt02_l3_02_e01_missing_or_none_std_and_level_healed(
    tmp_path: Path, mutation: str
) -> None:
    """E01 thiếu/None ở `val_wrmsse_std` hoặc `fold_level_wrmsse` (giữ eval_ctx) phải khôi phục."""
    paths, cfg, splits = _setup_ws(tmp_path / f"e01_{mutation}")
    e01 = _run_real_e01(paths, cfg, splits)
    true_std = float(e01["val_wrmsse_std"])
    meta_p = Path(e01["meta_path"])
    dm = _read_json(meta_p)
    if mutation == "del_std":
        dm.pop("val_wrmsse_std", None)
    elif mutation == "none_std":
        dm["val_wrmsse_std"] = None
    elif mutation == "del_level":
        dm.pop("fold_level_wrmsse", None)
    elif mutation == "none_level":
        dm["fold_level_wrmsse"] = None
    elif mutation == "both_missing":
        dm["val_wrmsse_std"] = None
        dm.pop("fold_level_wrmsse", None)
    _write_json(meta_p, dm)

    t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    healed = _read_json(meta_p)
    assert healed["val_wrmsse_std"] == pytest.approx(true_std, abs=1e-6)
    assert isinstance(healed.get("fold_level_wrmsse"), dict)
    assert len(healed["fold_level_wrmsse"]) == len(splits)
    for fk in healed["fold_level_wrmsse"]:
        assert len(healed["fold_level_wrmsse"][fk]) == 12


@pytest.mark.parametrize(
    "mutation",
    ["del_std", "none_std", "del_level", "none_level"],
)
def test_pt02_l3_02_e02_missing_or_none_std_and_level_healed(
    tmp_path: Path, mutation: str
) -> None:
    """E02 thiếu/None ở `val_wrmsse_std` hoặc `fold_level_wrmsse` (giữ eval_ctx) phải khôi phục."""
    paths, cfg, splits = _setup_ws(tmp_path / f"e02_{mutation}")
    _run_real_e01(paths, cfg, splits)
    e02 = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    true_std = float(e02["val_wrmsse_std"])
    meta_p = Path(e02["meta_path"])
    dm = _read_json(meta_p)
    if mutation == "del_std":
        dm.pop("val_wrmsse_std", None)
    elif mutation == "none_std":
        dm["val_wrmsse_std"] = None
    elif mutation == "del_level":
        dm.pop("fold_level_wrmsse", None)
    elif mutation == "none_level":
        dm["fold_level_wrmsse"] = None
    _write_json(meta_p, dm)

    loaded = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])["experiments"]["E02"]
    assert loaded["val_wrmsse_std"] == pytest.approx(true_std, abs=1e-6)
    assert isinstance(loaded.get("fold_level_wrmsse"), dict)
    assert len(loaded["fold_level_wrmsse"]) == len(splits)
    disk = _read_json(meta_p)
    assert disk["val_wrmsse_std"] == pytest.approx(true_std, abs=1e-6)


def test_pt02_l3_02_e10_tampered_weights_scales_and_e12_raw_detected_with_same_eval_ctx(
    tmp_path: Path,
) -> None:
    """Sửa RIÊNG `consensus_weights` / `consensus_cat_scales` (E10) hoặc `l9_wrmsse_e12_raw` (E12)
    khi giữ nguyên `eval_context_sha256`, `std`, `fold_level_wrmsse` phải bị phát hiện & khôi phục.
    """
    paths, cfg, splits = _setup_ws(tmp_path / "e10_e12_tamper")
    _run_real_e00(paths, cfg, splits)
    _run_real_e01(paths, cfg, splits)
    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10", "E12"]
    clean = t.run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]

    e10_p = Path(clean["E10"]["meta_path"])
    e10_clean = _read_json(e10_p)
    true_w = dict(e10_clean["consensus_weights"])
    true_scales = dict(e10_clean["consensus_cat_scales"])
    true_e10_std = float(e10_clean["val_wrmsse_std"])

    # 1. Sửa RIÊNG consensus_weights (giữ nguyên std, fold_level_wrmsse, eval_context_sha256).
    tampered_w = json.loads(json.dumps(e10_clean))
    tampered_w["consensus_weights"] = {"E05_lightgbm_tweedie": 0.123, "E08_xgboost": 0.877}
    _write_json(e10_p, tampered_w)
    loaded_w = t.run_stage4_suite(
        paths=paths, config=cfg, experiments=["E10"]
    )["experiments"]["E10"]
    for k, v in true_w.items():
        assert loaded_w["consensus_weights"][k] == pytest.approx(v, abs=1e-5)

    # 2. Sửa RIÊNG consensus_cat_scales (giữ nguyên std, fold_level_wrmsse, eval_context_sha256).
    tampered_sc = json.loads(json.dumps(e10_clean))
    first_cat = next(iter(tampered_sc["consensus_cat_scales"]))
    tampered_sc["consensus_cat_scales"][first_cat] = 0.777
    _write_json(e10_p, tampered_sc)
    loaded_sc = t.run_stage4_suite(
        paths=paths, config=cfg, experiments=["E10"]
    )["experiments"]["E10"]
    for k, v in true_scales.items():
        assert loaded_sc["consensus_cat_scales"][k] == pytest.approx(v, abs=1e-5)

    # 3. Đồng thời sửa weights + đặt None std + xóa fold_level_wrmsse.
    tampered_combo = json.loads(json.dumps(e10_clean))
    tampered_combo["val_wrmsse_std"] = None
    tampered_combo.pop("fold_level_wrmsse", None)
    tampered_combo["consensus_weights"] = {"E05_lightgbm_tweedie": 0.123, "E08_xgboost": 0.877}
    _write_json(e10_p, tampered_combo)
    loaded_combo = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E10"])["experiments"][
        "E10"
    ]
    assert loaded_combo["val_wrmsse_std"] == pytest.approx(true_e10_std, abs=1e-6)
    assert len(loaded_combo["fold_level_wrmsse"]) == len(splits)
    for k, v in true_w.items():
        assert loaded_combo["consensus_weights"][k] == pytest.approx(v, abs=1e-5)

    # 4. Sửa RIÊNG l9_wrmsse_e12_raw (giữ nguyên std, fold_level_wrmsse, eval_context_sha256).
    e12_p = Path(clean["E12"]["meta_path"])
    e12_clean = _read_json(e12_p)
    true_e12_raw = float(e12_clean["l9_wrmsse_e12_raw"])
    tampered_e12 = json.loads(json.dumps(e12_clean))
    tampered_e12["l9_wrmsse_e12_raw"] = 0.001
    _write_json(e12_p, tampered_e12)
    loaded_e12 = t.run_stage4_suite(paths=paths, config=cfg, experiments=["E12"])["experiments"][
        "E12"
    ]
    assert loaded_e12["l9_wrmsse_e12_raw"] == pytest.approx(true_e12_raw, abs=1e-5)

    # 5. Cache hợp lệ sau khôi phục vẫn cho cache hit thật (0 lần lgb.train cho E02/E12).
    fit_calls = 0
    real_lgb_train = lgb.train

    def _counting_train(*args: Any, **kwargs: Any) -> Any:
        nonlocal fit_calls
        fit_calls += 1
        return real_lgb_train(*args, **kwargs)

    with patch.object(lgb, "train", side_effect=_counting_train):
        t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02", "E10", "E12"])
    assert fit_calls == 0


def test_pt02_l3_02_invalid_metadata_and_invalid_oof_rejected(tmp_path: Path) -> None:
    """Khi cả metadata lẫn OOF đều không hợp lệ thì E01 bị từ chối bằng ValueError."""
    paths, cfg, splits = _setup_ws(tmp_path / "bad_both")
    e01 = _run_real_e01(paths, cfg, splits)
    dm = _read_json(e01["meta_path"])
    dm["val_wrmsse_std"] = None
    _write_json(e01["meta_path"], dm)
    arr = np.load(e01["oof_path"])
    arr[0, 0, 0] = -1.0
    np.save(e01["oof_path"], arr)
    with pytest.raises(ValueError):
        t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])


# ===========================================================================
# 3. PT02-L3-03 (LOW): Low-level weight functions reject 11 invalid inputs
# ===========================================================================
def _build_small_weight_inputs() -> tuple[
    pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    sales_df, _, sales_mat, price_mat, _ = _make_synthetic_panel(n_series=4, n_days=40, seed=17)
    sales_pos = sales_mat + 1.0
    # Tạo bảng long cho evaluate.compute_m5_hierarchy_weights & evaluate_m5_hierarchy.
    rows = []
    val_true_rows = []
    val_pred_rows = []
    for i, row in sales_df.iterrows():
        for d_idx in range(35):
            rows.append(
                {
                    "item_id": row["item_id"],
                    "dept_id": row["dept_id"],
                    "cat_id": row["cat_id"],
                    "store_id": row["store_id"],
                    "state_id": row["state_id"],
                    "d_num": d_idx + 1,
                    "sales": float(sales_pos[i, d_idx]),
                    "sell_price": float(price_mat[i, d_idx]),
                }
            )
        for d_idx in range(35, 40):
            base_meta = {
                "item_id": row["item_id"],
                "dept_id": row["dept_id"],
                "cat_id": row["cat_id"],
                "store_id": row["store_id"],
                "state_id": row["state_id"],
                "d_num": d_idx + 1,
            }
            val_true_rows.append({**base_meta, "sales": float(sales_pos[i, d_idx])})
            val_pred_rows.append({**base_meta, "pred": float(sales_pos[i, d_idx]) + 0.5})
    return (
        sales_df,
        sales_pos,
        price_mat,
        pd.DataFrame(rows),
        pd.DataFrame(val_true_rows),
        pd.DataFrame(val_pred_rows),
    )


@pytest.mark.parametrize("bad_w", INVALID_WINDOW_VALUES)
def test_pt02_l3_03_low_level_weight_and_eval_functions_raise_value_error(bad_w: Any) -> None:
    """Cả 4 điểm vào (compute_weights, compute_m5_hierarchy_weights, evaluate_fold,
    evaluate_m5_hierarchy) đều từ chối 11 giá trị sai bằng ValueError nhất quán.
    """
    sales_df, sales_pos, price_mat, train_long, val_true, val_pred = _build_small_weight_inputs()
    ev = t.M5HierarchyMatrixEvaluator(sales_df)

    with pytest.raises(ValueError):
        ev.compute_weights(sales_pos[:, :35], price_mat[:, :35], window_days=bad_w)

    with pytest.raises(ValueError):
        ev_mod.compute_m5_hierarchy_weights(train_long, window_days=bad_w)

    with pytest.raises(ValueError):
        ev.evaluate_fold(
            sales_pos[:, :35],
            price_mat[:, :35],
            sales_pos[:, 35:40],
            sales_pos[:, 35:40] + 0.5,
            weight_window_days=bad_w,
        )

    with pytest.raises(ValueError):
        ev_mod.evaluate_m5_hierarchy(train_long, val_true, val_pred, weight_window_days=bad_w)


@pytest.mark.parametrize("valid_w", [1, 7, 28, 35, 150])
def test_pt02_l3_03_valid_window_days_match_independent_calculation_and_each_other(
    valid_w: int,
) -> None:
    """W hợp lệ (kể cả W > lịch sử và W != horizon) khớp phép tính độc lập & giữa 2 đường."""
    sales_df, sales_pos, price_mat, train_long, val_true, val_pred = _build_small_weight_inputs()
    ev = t.M5HierarchyMatrixEvaluator(sales_df)

    w_mat = ev.compute_weights(sales_pos[:, :35], price_mat[:, :35], window_days=valid_w)
    w_df = ev_mod.compute_m5_hierarchy_weights(train_long, window_days=valid_w)

    assert np.isclose(w_mat.sum(), 1.0, atol=1e-12)
    assert np.isclose(w_df["weight"].sum(), 1.0, atol=1e-12)

    # Đối chiếu độc lập cấp đáy (level 12): tỷ trọng doanh thu W ngày cuối chia 12.
    eff_w = min(valid_w, 35)
    rev_bottom = np.sum(
        sales_pos[:, 35 - eff_w : 35].astype(np.float64)
        * price_mat[:, 35 - eff_w : 35].astype(np.float64),
        axis=1,
    )
    expected_l12 = (rev_bottom / rev_bottom.sum()) / 12.0
    l12_mask = ev.level_ids == 12
    np.testing.assert_allclose(w_mat[l12_mask], expected_l12, rtol=1e-10, atol=1e-12)

    # Đối chiếu chéo toàn bộ WRMSSE giữa evaluate_fold và evaluate_m5_hierarchy.
    res_mat = ev.evaluate_fold(
        sales_pos[:, :35],
        price_mat[:, :35],
        sales_pos[:, 35:40],
        sales_pos[:, 35:40] + 0.5,
        weight_window_days=valid_w,
    )
    res_df = ev_mod.evaluate_m5_hierarchy(
        train_long, val_true, val_pred, weight_window_days=valid_w
    )
    assert res_mat["wrmsse"] == pytest.approx(res_df["wrmsse"], rel=1e-9, abs=1e-10)


# ===========================================================================
# 4. Improvements: Optuna SQLite handle cleanup & E01 Poisson notes
# ===========================================================================
def test_improvement_optuna_sqlite_handle_released_on_interrupt_windows() -> None:
    """Ngắt giữa chừng E09 Optuna rồi xóa TemporaryDirectory không cần ignore_cleanup_errors."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        paths, cfg, splits = _setup_ws(root / "opt_clean")
        _run_real_e01(paths, cfg, splits)
        cfg["stage4"]["optuna"] = {
            "n_trials": 4,
            "n_estimators": 6,
            "early_stopping_rounds": 2,
            "final_n_estimators": 8,
            "final_early_stopping_rounds": 2,
            "search_space": {
                "learning_rate": [0.05, 0.2],
                "num_leaves": [7, 15],
                "min_child_samples": [2, 6],
                "colsample_bytree": [0.7, 1.0],
                "subsample": [0.7, 1.0],
                "subsample_freq": [0, 1],
                "reg_alpha": [1e-4, 1.0],
                "reg_lambda": [1e-4, 1.0],
            },
        }
        # Chạy E02..E06a trước để thỏa tiền đề E09.
        t.run_stage4_suite(
            paths=paths, config=cfg, experiments=["E02", "E03", "E04", "E05", "E06a"]
        )

        call_count = 0
        real_train = lgb.train

        def _interrupt_after_two(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("simulated_optuna_interrupt")
            return real_train(*args, **kwargs)

        with patch.object(lgb, "train", side_effect=_interrupt_after_two):
            with pytest.raises(RuntimeError, match="simulated_optuna_interrupt"):
                t.run_stage4_suite(paths=paths, config=cfg, experiments=["E09"])
    # Ra khỏi `with tempfile.TemporaryDirectory()` thành công (không WinError 32).


def test_improvement_e01_poisson_notes_reflect_actual_objective(tmp_path: Path) -> None:
    """E01 chạy objective='poisson' ghi đúng objective=poisson trong JSON/result/CSV."""
    paths, cfg, splits = _setup_ws(tmp_path / "e01_poi")
    cfg["baseline"]["tier2_lightgbm_tweedie"]["objective"] = "poisson"
    cfg["baseline"]["tier2_lightgbm_tweedie"].pop("tweedie_variance_power", None)

    res = _run_real_e01(paths, cfg, splits, log_to_csv=True)
    disk = _read_json(res["meta_path"])
    csv_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    csv_note = str(csv_df[csv_df["exp_id"] == "E01"].iloc[-1]["notes"])
    for note_str in (str(res["notes"]), str(disk["notes"]), csv_note):
        assert "poisson" in note_str.lower()
        assert "tweedie" not in note_str.lower()


@pytest.mark.parametrize("fallback_mode", ["missing_oof_sha", "legacy_metric_version"])
def test_pt02_l3_01_e01_fallback_rescore_branches_update_e00_ref(
    tmp_path: Path, fallback_mode: str
) -> None:
    """Nhánh thiếu oof_sha256 hoặc metric_version cũ trong _resolve_baseline_e01_meta
    vẫn phải đồng bộ reference_wrmsse/delta/decision với E00 hiện hành (không giữ ref cũ).
    """
    paths, cfg, splits = _setup_ws(tmp_path / f"e01_{fallback_mode}")
    e00 = _run_real_e00(paths, cfg, splits)
    e01 = _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=e00["val_wrmsse_mean"])
    dm = _read_json(e01["meta_path"])
    if fallback_mode == "missing_oof_sha":
        dm.pop("oof_sha256", None)
    else:
        dm["metric_version"] = "legacy_v1"
    _write_json(e01["meta_path"], dm)

    sales_p = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_p)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_p, index=False)

    df2, _, sales2, price2, _ = _load_ws_matrices(paths)
    ev2 = t.M5HierarchyMatrixEvaluator(df2)
    w = int(cfg["cv"]["weight_window_days"])
    e00_oof = np.load(e00["oof_path"])
    true_e00_after = float(
        np.mean(
            [
                ev2.evaluate_fold(
                    sales2[:, sp["train_idx"]],
                    price2[:, sp["train_idx"]],
                    sales2[:, sp["val_idx"]],
                    e00_oof[i],
                    weight_window_days=w,
                )["wrmsse"]
                for i, sp in enumerate(splits)
            ]
        )
    )

    res = t._resolve_baseline_e01_meta(
        Path(e01["meta_path"]),
        ev2,
        sales2,
        price2,
        splits,
        weight_window_days=w,
        paths=paths,
        update_artifacts_on_rescore=True,
    )
    assert res["reference_exp_id"] == "E00"
    assert res["reference_wrmsse"] == pytest.approx(true_e00_after, abs=1e-6)
    assert res["delta_wrmsse"] == pytest.approx(res["val_wrmsse_mean"] - true_e00_after, abs=1e-6)
    assert res["decision"] == ("keep" if res["delta_wrmsse"] < 0.0 else "discard")


def test_pt02_l3_01_e00_fallback_scores_rescored_on_label_shift(tmp_path: Path) -> None:
    """Khi E00 được cập nhật eval_context_sha256, điểm fallback s=28 cũng được chấm lại."""
    paths, cfg, splits = _setup_ws(tmp_path / "e00_fb")
    e00 = _run_real_e00(paths, cfg, splits)
    old_fb_mean = float(e00["fallback_val_wrmsse_mean"])
    _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=e00["val_wrmsse_mean"])

    sales_p = paths.raw_data_dir / "sales_train_validation.csv"
    df = pd.read_csv(sales_p)
    df[[f"d_{d}" for d in range(61, 66)]] = 0
    df.to_csv(sales_p, index=False)

    df2, _, sales2, price2, _ = _load_ws_matrices(paths)
    ev2 = t.M5HierarchyMatrixEvaluator(df2)
    w = int(cfg["cv"]["weight_window_days"])
    fb_oof = np.load(e00["fallback_oof_path"])
    true_fb_after = float(
        np.mean(
            [
                ev2.evaluate_fold(
                    sales2[:, sp["train_idx"]],
                    price2[:, sp["train_idx"]],
                    sales2[:, sp["val_idx"]],
                    fb_oof[i],
                    weight_window_days=w,
                )["wrmsse"]
                for i, sp in enumerate(splits)
            ]
        )
    )
    assert abs(true_fb_after - old_fb_mean) > 1e-3

    t.run_stage4_suite(paths=paths, config=cfg, experiments=["E02"])
    e00_after = _read_json(e00["meta_path"])
    assert e00_after["fallback_val_wrmsse_mean"] == pytest.approx(true_fb_after, abs=1e-6)


def test_pt02_l3_02_try_load_cached_meta_without_evaluator_rejects_incomplete_or_tampered(
    tmp_path: Path,
) -> None:
    """Khi gọi _try_load_cached_meta không có evaluator (không thể tự chấm lại), metadata v4
    thiếu/None std, thiếu/None fold_level_wrmsse hoặc sửa consensus_weights phải bị từ chối.
    """
    paths, cfg, splits = _setup_ws(tmp_path / "no_eval_reject")
    _run_real_e00(paths, cfg, splits)
    _run_real_e01(paths, cfg, splits)
    ids = ["E02", "E03", "E04", "E05", "E06a", "E08", "E10"]
    clean = t.run_stage4_suite(paths=paths, config=cfg, experiments=ids)["experiments"]
    e10_p = Path(clean["E10"]["meta_path"])
    e10_clean = _read_json(e10_p)

    # Metadata nguyên vẹn vẫn nạp được khi evaluator=None.
    assert t._try_load_cached_meta(e10_p, expected_exp_id="E10") is not None

    for mut_name, mut_fn in (
        ("del_std", lambda d: d.pop("val_wrmsse_std", None)),
        ("none_std", lambda d: d.__setitem__("val_wrmsse_std", None)),
        ("del_level", lambda d: d.pop("fold_level_wrmsse", None)),
        ("none_level", lambda d: d.__setitem__("fold_level_wrmsse", None)),
        (
            "tamper_weights",
            lambda d: d.__setitem__(
                "consensus_weights", {"E05_lightgbm_tweedie": 0.123, "E08_xgboost": 0.877}
            ),
        ),
        ("del_dep_sha", lambda d: d.pop("eval_dependent_sha256", None)),
    ):
        dm = json.loads(json.dumps(e10_clean))
        mut_fn(dm)
        _write_json(e10_p, dm)
        assert t._try_load_cached_meta(e10_p, expected_exp_id="E10") is None, mut_name
