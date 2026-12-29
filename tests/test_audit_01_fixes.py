"""Regression tests cho Phần 01 (Mục 01, 05, 07, 17): Chấm điểm WRMSSE và phân bổ dự báo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_forecasting.evaluate import (
    compute_m5_hierarchy_weights,
    compute_rmsse,
    compute_wrmsse,
    evaluate_m5_hierarchy,
)
from m5_forecasting.train import (
    M5HierarchyMatrixEvaluator,
    _eval_agg_pred_wrmsse,
    _precompute_fold_wrmsse_context,
    apply_causal_release_zero_mask,
    audit_oof_release_zero_compliance,
    evaluate_m5_hierarchy_matrix,
    reconcile_l9_to_l12,
    score_l9_wrmsse,
)

# ==============================================================================
# Mục 01 — Công thức WRMSSE và RMSSE theo M5 Competitors' Guide (trang 6)
# ==============================================================================


def test_m01_compute_rmsse_leading_zeros_and_edge_cases() -> None:
    """Mẫu số RMSSE phải bắt đầu từ ngày đầu tiên có doanh số dương, giữ các số 0 sau đó."""
    # Ví dụ số học chuẩn: y_train = [0, 0, 2, 3], sai số = 1 -> D = (3-2)^2 / 1 = 1 -> RMSSE = 1.0.
    rmsse_lead = compute_rmsse(
        np.array([0.0, 0.0, 2.0, 3.0]),
        np.array([4.0]),
        np.array([3.0]),
    )
    assert rmsse_lead == pytest.approx(1.0, abs=1e-12)

    # Giữ nguyên các số 0 xuất hiện SAU ngày bán đầu tiên: [0, 2, 0, 0, 3] -> active = [2, 0, 0, 3]
    # diff = [-2, 0, 3], D = (4 + 0 + 9) / 3 = 13/3, MSE = 1 -> RMSSE = sqrt(3/13).
    rmsse_inner_zeros = compute_rmsse(
        np.array([0.0, 2.0, 0.0, 0.0, 3.0]),
        np.array([3.0]),
        np.array([2.0]),
    )
    assert rmsse_inner_zeros == pytest.approx(np.sqrt(3.0 / 13.0), abs=1e-12)

    # Chuỗi toàn số 0: MSE = 0 -> 0.0; MSE > 0 -> hữu hạn dương (mẫu số kẹp 1e-12).
    assert compute_rmsse(np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.0]), np.array([0.0])) == 0.0
    err_all_zero = compute_rmsse(np.array([0.0, 0.0, 0.0, 0.0]), np.array([1.0]), np.array([0.0]))
    assert err_all_zero == pytest.approx(np.sqrt(1.0 / 1e-12), rel=1e-9)

    # Chỉ có 1 điểm dương duy nhất ở ngày cuối cùng (không đủ sai phân sau s): D = 0.
    assert compute_rmsse(np.array([0.0, 0.0, 0.0, 5.0]), np.array([5.0]), np.array([5.0])) == 0.0
    err_last_only = compute_rmsse(np.array([0.0, 0.0, 0.0, 5.0]), np.array([6.0]), np.array([5.0]))
    assert err_last_only == pytest.approx(np.sqrt(1.0 / 1e-12), rel=1e-9)

    # Chuỗi hằng dương sau ngày bán đầu tiên: [0, 0, 3, 3, 3] -> active = [3, 3, 3], D = 0.
    assert (
        compute_rmsse(np.array([0.0, 0.0, 3.0, 3.0, 3.0]), np.array([3.0]), np.array([3.0])) == 0.0
    )
    err_const = compute_rmsse(
        np.array([0.0, 0.0, 3.0, 3.0, 3.0]), np.array([4.0]), np.array([3.0])
    )
    assert err_const == pytest.approx(np.sqrt(1.0 / 1e-12), rel=1e-9)

    # Chuỗi trọng số 0 với mẫu số 0 không được tạo NaN trong WRMSSE.
    wrmsse = compute_wrmsse(
        np.array([rmsse_lead, err_all_zero]),
        np.array([1.0, 0.0]),
    )
    assert np.isfinite(wrmsse)
    assert wrmsse == pytest.approx(1.0, abs=1e-12)


def test_m01_hierarchy_evaluators_consistent_with_leading_zeros() -> None:
    """Mọi bộ chấm WRMSSE phải khớp nhau sau cộng gộp phân cấp với chuỗi nhiều số 0 đầu."""
    meta_df = pd.DataFrame(
        [
            {"item_id": "I1", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I2", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I3", "dept_id": "D2", "cat_id": "C2", "store_id": "S2", "state_id": "TX"},
            {"item_id": "I4", "dept_id": "D2", "cat_id": "C2", "store_id": "S2", "state_id": "TX"},
            {"item_id": "I5", "dept_id": "D3", "cat_id": "C2", "store_id": "S2", "state_id": "TX"},
        ]
    )
    # T = 10 ngày train, H = 3 ngày val.
    # I1: bán từ ngày 0; I2: bán từ ngày 6 (cùng nhóm D1|S1 nên L9 bắt đầu từ ngày 0).
    # I3: bán từ ngày 5; I4: toàn 0 (nhóm D2|S2 có L9 bắt đầu từ ngày 5 -> có 5 số 0 đầu ở L9!).
    # I5: chỉ bán 1 ngày cuối (t = 9) -> không đủ sai phân sau s ở cấp đáy & L9.
    train_sales = np.array(
        [
            [2.0, 1.0, 3.0, 0.0, 2.0, 1.0, 4.0, 2.0, 3.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 1.0, 4.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 2.0, 4.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    train_prices = np.array(
        [
            [2.0] * 10,
            [np.nan] * 5 + [3.0] * 5,
            [np.nan] * 4 + [1.5] * 6,
            [np.nan] * 10,
            [np.nan] * 9 + [4.0],
        ],
        dtype=np.float64,
    )
    val_true = np.array(
        [
            [2.0, 3.0, 1.0],
            [2.0, 1.0, 3.0],
            [1.0, 2.0, 2.0],
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    val_pred = np.array(
        [
            [1.5, 2.5, 1.5],
            [1.0, 2.0, 2.0],
            [2.0, 1.5, 1.0],
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],  # sai số 0 trên chuỗi I5 (D=0)
        ],
        dtype=np.float64,
    )

    # Dựng DataFrame dạng dài cho evaluate_m5_hierarchy.
    tr_rows, va_true_rows, va_pred_rows = [], [], []
    for i, row in meta_df.iterrows():
        base = row.to_dict()
        for t in range(train_sales.shape[1]):
            tr_rows.append(
                {
                    **base,
                    "d_num": t + 1,
                    "sales": train_sales[i, t],
                    "sell_price": train_prices[i, t],
                }
            )
        for h in range(val_true.shape[1]):
            d = train_sales.shape[1] + h + 1
            va_true_rows.append({**base, "d_num": d, "sales": val_true[i, h]})
            va_pred_rows.append({**base, "d_num": d, "pred": val_pred[i, h]})

    long_res = evaluate_m5_hierarchy(
        pd.DataFrame(tr_rows),
        pd.DataFrame(va_true_rows),
        pd.DataFrame(va_pred_rows),
        weight_window_days=4,
    )
    mat_res = evaluate_m5_hierarchy_matrix(
        meta_df, train_sales, train_prices, val_true, val_pred, weight_window_days=4
    )

    evaluator = M5HierarchyMatrixEvaluator(meta_df)
    # Kiểm tra cả chunk size nhỏ (= 2) để bắt lỗi biên khối.
    chunked_res = evaluator.evaluate_fold(
        train_sales,
        train_prices,
        val_true,
        val_pred,
        weight_window_days=4,
        diff_chunk_size=2,
    )

    # Kiểm tra _precompute_fold_wrmsse_context + _eval_agg_pred_wrmsse.
    full_sales = np.hstack([train_sales, val_true])
    full_prices = np.hstack([train_prices, np.ones_like(val_true)])
    splits = [{"fold": 0, "train_idx": np.arange(10), "val_idx": np.arange(10, 13)}]
    ctx = _precompute_fold_wrmsse_context(
        evaluator, full_sales, full_prices, splits, weight_window_days=4
    )[0]
    agg_pred = np.asarray(evaluator.agg_matrix @ val_pred, dtype=np.float64)
    ctx_wrmsse = _eval_agg_pred_wrmsse(agg_pred, ctx)

    assert mat_res["wrmsse"] == pytest.approx(long_res["wrmsse"], abs=1e-12)
    assert chunked_res["wrmsse"] == pytest.approx(long_res["wrmsse"], abs=1e-12)
    assert ctx_wrmsse == pytest.approx(long_res["wrmsse"], abs=1e-12)
    for lvl in range(1, 13):
        assert mat_res["level_wrmsse"][lvl] == pytest.approx(
            long_res["level_wrmsse"][lvl], abs=1e-12
        )

    # Xác minh thủ công mẫu số cấp đáy của I2 (bán từ t=6: [2, 3, 1, 4], diff=[1, -2, 3], D=14/3)
    # và cấp L9 của nhóm S2|D2 (bán từ t=5: [3, 0, 2, 4, 1], diff=[-3, 2, 2, -3], D=26/4 = 6.5).
    denoms = evaluator.compute_rmsse_denominators(train_sales, diff_chunk_size=2)
    keys = list(zip(evaluator.level_ids.tolist(), evaluator.series_ids))
    idx_i2 = keys.index((12, "I2|S1"))
    idx_s2_d2 = keys.index((9, "S2|D2"))
    idx_i4 = keys.index((12, "I4|S2"))
    idx_i5 = keys.index((12, "I5|S2"))
    assert denoms[idx_i2] == pytest.approx(14.0 / 3.0, abs=1e-12)
    assert denoms[idx_s2_d2] == pytest.approx(6.5, abs=1e-12)
    assert denoms[idx_i4] == 0.0
    assert denoms[idx_i5] == 0.0


def test_m01_score_l9_wrmsse_matches_level9_with_leading_zeros() -> None:
    """Kiểm tra `score_l9_wrmsse` dùng mẫu số M5 khớp `level_wrmsse[9]` khi L9 có số 0 đầu."""
    from m5_forecasting.evaluate import compute_rmsse_denominators_2d

    # 2 nhóm L9: nhóm 0 bán từ t=0, nhóm 1 bán từ t=4 (có 4 số 0 đầu).
    sales_l9 = np.array(
        [
            [2.0, 4.0, 3.0, 5.0, 2.0, 6.0, 4.0, 3.0],  # 6 ngày train + 2 ngày val
            [0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 3.0, 5.0],
        ],
        dtype=np.float64,
    )
    tr_idx = np.arange(6)
    va_idx = np.arange(6, 8)
    l9_pred = np.array([[[3.0, 4.0], [2.0, 4.0]]], dtype=np.float64)
    scales_g = compute_rmsse_denominators_2d(sales_l9[:, tr_idx])
    assert scales_g[1] == pytest.approx(4.0, abs=1e-12)  # [2, 4] -> diff=[2] -> D=4.0

    weights = np.array([0.4, 0.6], dtype=np.float64)
    ds = {
        "folds": [{"group_scales": scales_g, "group_weights": weights}],
        "val_indices": [va_idx],
    }
    got = score_l9_wrmsse(l9_pred, sales_l9, ds)[0]
    exp_0 = compute_rmsse(sales_l9[0, tr_idx], sales_l9[0, va_idx], l9_pred[0, 0])
    exp_1 = compute_rmsse(sales_l9[1, tr_idx], sales_l9[1, va_idx], l9_pred[0, 1])
    assert got == pytest.approx(weights[0] * exp_0 + weights[1] * exp_1, abs=1e-12)


# ==============================================================================
# Mục 05 — Phân bổ dự báo L9 -> L12 (lọc SKU chưa mở bán trước khi tổng hợp nền)
# ==============================================================================


def test_m05_reconcile_l9_to_l12_masks_unreleased_before_base_sum() -> None:
    """Ví dụ số học Mục 05: nền [6, 4], chỉ SKU 0 có giá, L9 = 8, lam = 0.5 -> [7, 0]."""
    base_oof = np.array([[[6.0], [4.0]]], dtype=np.float64)  # (1, 2, 1)
    l9_pred = np.array([[[8.0]]], dtype=np.float64)  # (1, 1, 1)
    group_codes = np.array([0, 0], dtype=np.int32)
    price_masks = [np.array([[2.5], [np.nan]], dtype=np.float64)]

    rec = reconcile_l9_to_l12(
        base_oof=base_oof,
        l9_pred=l9_pred,
        group_codes=group_codes,
        lam=0.5,
        price_val_masks=price_masks,
        clip_bounds=(0.75, 1.25),
    )
    assert rec[0, 0, 0] == pytest.approx(7.0, abs=1e-12)
    assert rec[0, 1, 0] == 0.0
    assert rec[0, :, 0].sum() == pytest.approx(7.0, abs=1e-12)


def test_m05_reconcile_l9_to_l12_edge_cases() -> None:
    """Kiểm tra biên Mục 05: giá lỗi (NaN/<=0/Inf), B=0, lam=0/1 và clipping."""
    # 3 nhóm:
    # - Nhóm 0 (SKU 0..2): SKU 0 giá dương, SKU 1 giá <= 0, SKU 2 giá +Inf -> chỉ SKU 0 hợp lệ.
    # - Nhóm 1 (SKU 3, 4): tổng nền hợp lệ B = 0 (SKU 3 dự báo 0, SKU 4 chưa mở bán).
    # - Nhóm 2 (SKU 5, 6): cả 2 hợp lệ, kiểm tra clipping và bảo toàn tổng B * r.
    base_oof = np.array(
        [[[6.0], [4.0], [5.0], [0.0], [10.0], [4.0], [6.0]]], dtype=np.float64
    )
    l9_pred = np.array([[[8.0], [20.0], [30.0]]], dtype=np.float64)
    group_codes = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    prices = [
        np.array([[2.0], [0.0], [np.inf], [3.0], [np.nan], [1.5], [2.5]], dtype=np.float64)
    ]

    # lam = 0.0 -> giữ nguyên dự báo nền đã lọc mask.
    rec_lam0 = reconcile_l9_to_l12(base_oof, l9_pred, group_codes, lam=0.0, price_val_masks=prices)
    np.testing.assert_allclose(
        rec_lam0[0, :, 0], [6.0, 0.0, 0.0, 0.0, 0.0, 4.0, 6.0], atol=1e-12
    )

    # lam = 1.0 -> đích là L9, kẹp trong [0.75, 1.25].
    rec_lam1 = reconcile_l9_to_l12(
        base_oof, l9_pred, group_codes, lam=1.0, price_val_masks=prices, clip_bounds=(0.75, 1.25)
    )
    # Nhóm 0: B = 6, T = 8 -> ratio = clip(8/6, 0.75, 1.25) = 1.25 -> SKU 0 = 6 * 1.25 = 7.5.
    assert rec_lam1[0, 0, 0] == pytest.approx(7.5, abs=1e-12)
    assert rec_lam1[0, 1, 0] == 0.0
    assert rec_lam1[0, 2, 0] == 0.0
    # Nhóm 1: B = 0 -> không được phân bổ cho SKU chưa mở bán hay SKU nền 0.
    assert rec_lam1[0, 3, 0] == 0.0
    assert rec_lam1[0, 4, 0] == 0.0
    # Nhóm 2: B = 10, T = 30 -> ratio bị kẹp ở 1.25 -> tổng phải bằng B * r = 12.5.
    assert rec_lam1[0, 5, 0] == pytest.approx(5.0, abs=1e-12)
    assert rec_lam1[0, 6, 0] == pytest.approx(7.5, abs=1e-12)
    assert rec_lam1[0, 5:7, 0].sum() == pytest.approx(10.0 * 1.25, abs=1e-12)


# ==============================================================================
# Mục 17 — Kiểm tra tính hợp lệ dữ liệu đầu vào bộ chấm điểm dạng bảng dài
# ==============================================================================


def _build_minimal_valid_long_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tạo bộ bảng dài tối thiểu hợp lệ với dự báo hoàn hảo (`WRMSSE == 0.0`)."""
    catalog = [
        ("I1", "D1", "C1", "S1", "CA", 2.0),
        ("I2", "D2", "C2", "S2", "TX", 3.0),
    ]
    tr_rows, va_true_rows, va_pred_rows = [], [], []
    for idx, (item_id, dept_id, cat_id, store_id, state_id, price) in enumerate(catalog):
        base = {
            "item_id": item_id,
            "dept_id": dept_id,
            "cat_id": cat_id,
            "store_id": store_id,
            "state_id": state_id,
        }
        for d in range(1, 7):
            tr_rows.append(
                {**base, "d_num": d, "sales": float((d + idx) % 3 + 1), "sell_price": price}
            )
        for d in range(7, 9):
            y = float((d + idx) % 3 + 1)
            va_true_rows.append({**base, "d_num": d, "sales": y})
            va_pred_rows.append({**base, "d_num": d, "pred": y})
    return pd.DataFrame(tr_rows), pd.DataFrame(va_true_rows), pd.DataFrame(va_pred_rows)


def test_m17_evaluate_m5_hierarchy_rejects_bad_keys_and_missing_prices() -> None:
    """Bộ chấm bảng dài phải từ chối SKU thiếu/thừa/trùng, thiếu ô, giá thiếu và NaN/Inf."""
    train_df, val_true_df, val_pred_df = _build_minimal_valid_long_frames()

    # Baseline hợp lệ: dự báo khớp thực tế -> WRMSSE = 0.0.
    base_res = evaluate_m5_hierarchy(train_df, val_true_df, val_pred_df, weight_window_days=3)
    assert base_res["wrmsse"] == pytest.approx(0.0, abs=1e-12)

    # 1. Thêm SKU ngoài danh mục vào val_pred_df -> phải báo lỗi.
    extra_sku = pd.DataFrame(
        [
            {
                "item_id": "EXTRA_ITEM",
                "dept_id": "D1",
                "cat_id": "C1",
                "store_id": "S1",
                "state_id": "CA",
                "d_num": d,
                "pred": 5.0,
            }
            for d in (7, 8)
        ]
    )
    with pytest.raises(ValueError, match="catalog|SKU|mismatch"):
        evaluate_m5_hierarchy(
            train_df, val_true_df, pd.concat([val_pred_df, extra_sku], ignore_index=True), 3
        )

    # 2. Thiếu 1 SKU trong val_pred_df -> phải báo lỗi.
    missing_sku_pred = val_pred_df[val_pred_df["item_id"] != "I2"].copy()
    with pytest.raises(ValueError, match="catalog|SKU|mismatch"):
        evaluate_m5_hierarchy(train_df, val_true_df, missing_sku_pred, 3)

    # 3. Bỏ 1 hàng (thiếu cặp SKU x ngày) trong val_pred_df -> không được tự điền 0.
    dropped_row_pred = val_pred_df.iloc[:-1].copy()
    with pytest.raises(ValueError, match="Missing"):
        evaluate_m5_hierarchy(train_df, val_true_df, dropped_row_pred, 3)

    # 4. Lặp 1 hàng (trùng khóa item x store x ngày) trong val_pred_df -> không được cộng dồn.
    dup_row_pred = pd.concat([val_pred_df, val_pred_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_m5_hierarchy(train_df, val_true_df, dup_row_pred, 3)

    # 5. Doanh số dương nhưng giá bán là NaN trong cửa sổ trọng số -> phải báo lỗi.
    nan_price_train = train_df.copy()
    nan_price_train.loc[
        (nan_price_train["item_id"] == "I1") & (nan_price_train["d_num"] == 6), "sell_price"
    ] = np.nan
    with pytest.raises(ValueError, match="sell_price"):
        evaluate_m5_hierarchy(nan_price_train, val_true_df, val_pred_df, weight_window_days=3)

    # 6. Giá trị NaN hoặc Inf trong dự báo -> phải báo lỗi.
    nan_pred = val_pred_df.copy()
    nan_pred.loc[0, "pred"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_m5_hierarchy(train_df, val_true_df, nan_pred, weight_window_days=3)

    inf_pred = val_pred_df.copy()
    inf_pred.loc[0, "pred"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        evaluate_m5_hierarchy(train_df, val_true_df, inf_pred, weight_window_days=3)


# ==============================================================================
# Mục 07 — Tính nhất quán OOF và quy tắc xử lý SKU chưa mở bán
# ==============================================================================


def test_m07_release_zero_mask_and_oof_compliance_audit() -> None:
    """Kiểm tra `apply_causal_release_zero_mask` và `audit_oof_release_zero_compliance`."""
    # 2 fold, 3 SKU, horizon = 2 ngày; SKU 2 chưa mở bán ở fold 0 (NaN, 0.0) và có +Inf ở fold 1.
    price_mat = np.array(
        [
            [2.0, 2.0, 2.0, 2.0],
            [1.5, 1.5, -1.0, 1.5],
            [np.nan, 0.0, np.inf, 3.0],
        ],
        dtype=np.float64,
    )
    splits = [
        {"fold": 0, "val_idx": np.array([0, 1])},
        {"fold": 1, "val_idx": np.array([2, 3])},
    ]
    raw_oof = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [0.5, 0.8]],
            [[1.0, 2.0], [0.3, 4.0], [0.9, 1.2]],
        ],
        dtype=np.float64,
    )

    # Trước khi lọc: có 4 ô chưa mở bán mang dự báo dương (2 ở fold 0, 2 ở fold 1).
    raw_audit = audit_oof_release_zero_compliance(raw_oof, price_mat, splits)
    assert raw_audit["compliant"] is False
    assert raw_audit["n_unreleased_positive"] == 4
    assert raw_audit["per_fold_positive"] == [2, 2]
    assert raw_audit["max_unreleased_pred"] == pytest.approx(0.9)

    # Sau khi áp dụng apply_causal_release_zero_mask: tuân thủ tuyệt đối (0 ô dương chưa mở bán).
    masked_oof = np.stack(
        [
            apply_causal_release_zero_mask(raw_oof[f], price_mat[:, sp["val_idx"]])
            for f, sp in enumerate(splits)
        ],
        axis=0,
    )
    masked_audit = audit_oof_release_zero_compliance(masked_oof, price_mat, splits)
    assert masked_audit["compliant"] is True
    assert masked_audit["n_unreleased_positive"] == 0
    assert masked_audit["n_unreleased_nonzero"] == 0
    assert masked_audit["per_fold_positive"] == [0, 0]
    assert masked_oof[1, 2, 1] == pytest.approx(1.2)

    # NaN trong OOF (kể cả trên ô chưa mở bán) phải bị từ chối rõ ràng thay vì báo compliant=True.
    nan_oof = masked_oof.copy()
    nan_oof[0, 2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        audit_oof_release_zero_compliance(nan_oof, price_mat, splits)

    # Giá trị âm trên ô chưa mở bán cũng vi phạm quy tắc pred == 0.0.
    neg_oof = masked_oof.copy()
    neg_oof[0, 2, 0] = -0.5
    neg_audit = audit_oof_release_zero_compliance(neg_oof, price_mat, splits)
    assert neg_audit["compliant"] is False
    assert neg_audit["n_unreleased_nonzero"] == 1


def test_m05_reconcile_l9_to_l12_rejects_non_finite_and_invalid_params() -> None:
    """`reconcile_l9_to_l12` phải từ chối NaN/Inf, lam ngoài [0, 1] và clip_bounds sai."""
    base_ok = np.array([[[6.0], [4.0]]], dtype=np.float64)
    l9_ok = np.array([[[8.0]]], dtype=np.float64)
    gc = np.array([0, 0], dtype=np.int32)
    pm = [np.array([[2.0], [np.nan]], dtype=np.float64)]

    with pytest.raises(ValueError, match="finite"):
        reconcile_l9_to_l12(base_ok, np.array([[[np.nan]]]), gc, 0.5, pm)
    with pytest.raises(ValueError, match="finite"):
        reconcile_l9_to_l12(base_ok, np.array([[[np.inf]]]), gc, 0.0, pm)
    with pytest.raises(ValueError, match="finite"):
        reconcile_l9_to_l12(np.array([[[np.nan], [4.0]]]), l9_ok, gc, 0.5, pm)
    with pytest.raises(ValueError, match="lam"):
        reconcile_l9_to_l12(base_ok, l9_ok, gc, -0.1, pm)
    with pytest.raises(ValueError, match="lam"):
        reconcile_l9_to_l12(base_ok, l9_ok, gc, 1.5, pm)
    with pytest.raises(ValueError, match="clip_bounds"):
        reconcile_l9_to_l12(base_ok, l9_ok, gc, 0.5, pm, clip_bounds=(1.25, 0.75))
    with pytest.raises(ValueError, match="group_codes"):
        reconcile_l9_to_l12(base_ok, l9_ok, np.array([0, 2], dtype=np.int32), 0.5, pm)


def test_m17_weights_and_matrix_evaluator_reject_inf_day_missing_meta_and_zero_price() -> None:
    """Từ chối d_num=Inf, khóa metadata null/mâu thuẫn và giá == 0 khi sales > 0."""
    train_df, val_true_df, val_pred_df = _build_minimal_valid_long_frames()

    # d_num = +Inf phải ném ValueError (không âm thầm pass hay ném OverflowError).
    inf_day_train = train_df.copy()
    inf_day_train["d_num"] = inf_day_train["d_num"].astype(float)
    inf_day_train.loc[0, "d_num"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        compute_m5_hierarchy_weights(inf_day_train, window_days=3)
    with pytest.raises(ValueError, match="finite"):
        evaluate_m5_hierarchy(inf_day_train, val_true_df, val_pred_df, weight_window_days=3)

    # Khóa metadata bị null (item_id=None) không được bị pandas groupby âm thầm loại bỏ.
    null_meta_train = train_df.copy()
    null_meta_train.loc[0, "item_id"] = None
    with pytest.raises(ValueError, match="missing key"):
        compute_m5_hierarchy_weights(null_meta_train, window_days=3)

    # Metadata mâu thuẫn cho cùng (item_id, store_id).
    bad_meta_train = train_df.copy()
    bad_meta_train.loc[0, "dept_id"] = "WRONG_DEPT"
    with pytest.raises(ValueError, match="Inconsistent"):
        compute_m5_hierarchy_weights(bad_meta_train, window_days=3)

    # M5HierarchyMatrixEvaluator.compute_weights phải đồng nhất với evaluate.py:
    # từ chối sell_price == 0.0 tại ô có sales > 0 trong cửa sổ trọng số.
    meta_df = pd.DataFrame(
        [
            {"item_id": "I1", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I2", "dept_id": "D2", "cat_id": "C2", "store_id": "S2", "state_id": "TX"},
        ]
    )
    evaluator = M5HierarchyMatrixEvaluator(meta_df)
    with pytest.raises(ValueError, match="sell_price"):
        evaluator.compute_weights(
            train_sales_2d=np.array([[1.0, 2.0], [1.0, 1.0]]),
            train_prices_2d=np.array([[2.0, 0.0], [3.0, 3.0]]),
            window_days=2,
        )


# ==============================================================================
# Phúc tra Phần 01 — Regression tests bổ sung trước khi sửa
# ==============================================================================


def test_phuctra_group_codes_rejects_fractional_nan_inf_bool_and_oob() -> None:
    """`reconcile_l9_to_l12` phải từ chối mã nhóm phân số ([0, 0.9]), NaN, Inf, bool, âm, OOB."""
    base_ok = np.array([[[6.0], [4.0]]], dtype=np.float64)
    l9_ok = np.array([[[12.0], [1.0]]], dtype=np.float64)
    pm = [np.array([[2.0], [2.0]], dtype=np.float64)]

    # Tái hiện trực tiếp ví dụ trong PHUC_TRA_TV2_01.md: [0, 0.9] không được ép thành [0, 0].
    with pytest.raises(ValueError, match="group_codes"):
        reconcile_l9_to_l12(base_ok, l9_ok, np.array([0.0, 0.9]), 1.0, pm)

    for bad_gc in (
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
        np.array([0.0, -np.inf]),
        np.array([-1, 0]),
        np.array([0, 2]),
        np.array([0]),
        np.array([[0, 1]]),
        np.array([False, True]),
        np.array([0, True], dtype=object),
    ):
        with pytest.raises(ValueError, match="group_codes"):
            reconcile_l9_to_l12(base_ok, l9_ok, bad_gc, 0.5, pm)

    # Mã nhóm nguyên hợp lệ phải giữ nguyên kết quả phân bổ chính xác.
    rec_valid = reconcile_l9_to_l12(
        base_ok, np.array([[[8.0], [4.0]]]), np.array([0, 1], dtype=np.int32), 0.5, pm
    )
    assert rec_valid[0, 0, 0] == pytest.approx(7.0, abs=1e-12)
    assert rec_valid[0, 1, 0] == pytest.approx(4.0, abs=1e-12)


def test_phuctra_long_train_missing_rows_and_missing_entire_day_rejected() -> None:
    """Bộ chấm bảng dài không được âm thầm điền 0 khi thiếu ô train hoặc thiếu cả một ngày."""
    train_df, val_true_df, val_pred_df = _build_minimal_valid_long_frames()
    val_pred_err = val_pred_df.copy()
    val_pred_err["pred"] = val_pred_err["pred"] + 1.0

    # Đầy đủ -> hợp lệ (điểm đối chứng 0.749778 như trong báo cáo phúc tra).
    full_res = evaluate_m5_hierarchy(train_df, val_true_df, val_pred_err, weight_window_days=3)
    assert full_res["wrmsse"] == pytest.approx(0.749778, abs=1e-5)

    # 1. Xóa dòng I1 ngày 5 -> phải báo lỗi mặc định (không tự fillna(0.0)).
    drop_one = train_df[~((train_df["item_id"] == "I1") & (train_df["d_num"] == 5))].copy()
    with pytest.raises(ValueError, match="Missing"):
        evaluate_m5_hierarchy(drop_one, val_true_df, val_pred_err, weight_window_days=3)
    with pytest.raises(ValueError, match="Missing"):
        compute_m5_hierarchy_weights(drop_one, window_days=3)

    # Chế độ thưa có kiểm soát `allow_sparse_train=True` phải cho kết quả tường minh.
    sparse_res = evaluate_m5_hierarchy(
        drop_one, val_true_df, val_pred_err, weight_window_days=3, allow_sparse_train=True
    )
    assert np.isfinite(sparse_res["wrmsse"])

    # 2. Xóa toàn bộ ngày 5 của tất cả SKU -> phải bị phát hiện và từ chối!
    drop_day5 = train_df[train_df["d_num"] != 5].copy()
    with pytest.raises(ValueError, match="day|contiguous|missing|schedule"):
        evaluate_m5_hierarchy(drop_day5, val_true_df, val_pred_err, weight_window_days=3)

    # 3. Chuỗi ngừng bán hợp lệ biểu diễn tường minh bằng sales=0.0 phải chạy ở chế độ mặc định.
    discontinued_train = train_df.copy()
    discontinued_train.loc[
        (discontinued_train["item_id"] == "I2") & (discontinued_train["d_num"] >= 4), "sales"
    ] = 0.0
    disc_res = evaluate_m5_hierarchy(
        discontinued_train, val_true_df, val_pred_err, weight_window_days=3
    )
    assert np.isfinite(disc_res["wrmsse"])


def test_phuctra_d_num_normalization_types_order_overlap_and_schedule() -> None:
    """Chuẩn hóa d_num trước sort/dedup/pivot; khớp int & str; chặn lỗi ngày."""
    train_df, val_true_df, val_pred_df = _build_minimal_valid_long_frames()
    val_pred_err = val_pred_df.copy()
    val_pred_err["pred"] = val_pred_err["pred"] + 1.0

    # Dịch d_num +5 -> train: 6..11, val: 12..13 (có số 1 và 2 chữ số để bắt lỗi sort từ điển).
    tr_shift = train_df.copy()
    va_true_shift = val_true_df.copy()
    va_pred_shift = val_pred_err.copy()
    tr_shift["d_num"] = tr_shift["d_num"] + 5
    va_true_shift["d_num"] = va_true_shift["d_num"] + 5
    va_pred_shift["d_num"] = va_pred_shift["d_num"] + 5

    res_int = evaluate_m5_hierarchy(tr_shift, va_true_shift, va_pred_shift, weight_window_days=3)

    # Chuỗi số nguyên hợp lệ ("6", "7", ..., "11") và đảo thứ tự dòng phải cho CÙNG WRMSSE.
    tr_str = tr_shift.copy()
    tr_str["d_num"] = tr_str["d_num"].astype(str)
    tr_str = tr_str.iloc[::-1].reset_index(drop=True)
    va_true_str = va_true_shift.copy()
    va_true_str["d_num"] = va_true_str["d_num"].astype(str)
    va_pred_str = va_pred_shift.copy()
    va_pred_str["d_num"] = va_pred_str["d_num"].astype(str)
    res_str = evaluate_m5_hierarchy(tr_str, va_true_str, va_pred_str, weight_window_days=3)
    assert res_str["wrmsse"] == pytest.approx(res_int["wrmsse"], abs=1e-12)

    # Ngày có phần thập phân (7.9) -> phải từ chối, không âm thầm int(7.9) -> 7.
    frac_pred = val_pred_err.copy()
    frac_pred["d_num"] = frac_pred["d_num"].astype(float) + 0.9
    with pytest.raises(ValueError, match="d_num|integer|fractional"):
        evaluate_m5_hierarchy(train_df, val_true_df, frac_pred, weight_window_days=3)

    # Chuỗi thập phân ("7.9") -> phải từ chối.
    frac_str = val_pred_err.copy()
    frac_str["d_num"] = frac_str["d_num"].map(lambda x: f"{x}.9")
    with pytest.raises(ValueError, match="d_num|integer"):
        evaluate_m5_hierarchy(train_df, val_true_df, frac_str, weight_window_days=3)

    # Trùng khóa sau chuẩn hóa kiểu (int 6 và str "6").
    dup_mixed = pd.concat([tr_shift, tr_shift.iloc[[0]].assign(d_num="6")], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        compute_m5_hierarchy_weights(dup_mixed, window_days=3)

    # Ngày âm và ngày 0 -> từ chối.
    neg_train = train_df.copy()
    neg_train["d_num"] = neg_train["d_num"] - 2
    with pytest.raises(ValueError, match="d_num|positive"):
        evaluate_m5_hierarchy(neg_train, val_true_df, val_pred_err, weight_window_days=3)

    # Train và validation chồng lấn (val ngày 5-6 trùng train 1-6) -> từ chối.
    overlap_true = val_true_df.copy()
    overlap_pred = val_pred_err.copy()
    overlap_true["d_num"] = overlap_true["d_num"] - 2
    overlap_pred["d_num"] = overlap_pred["d_num"] - 2
    with pytest.raises(ValueError, match="overlap|precede|after"):
        evaluate_m5_hierarchy(train_df, overlap_true, overlap_pred, weight_window_days=3)

    # Validation thiếu ngày cuối so với lịch kỳ vọng (expected_val_days / expected_horizon).
    short_true = val_true_df[val_true_df["d_num"] == 7].copy()
    short_pred = val_pred_err[val_pred_err["d_num"] == 7].copy()
    with pytest.raises(ValueError, match="expected_val_days|schedule|horizon"):
        evaluate_m5_hierarchy(
            train_df,
            short_true,
            short_pred,
            weight_window_days=3,
            expected_val_days=[7, 8],
        )
    with pytest.raises(ValueError, match="expected_horizon|horizon"):
        evaluate_m5_hierarchy(
            train_df,
            short_true,
            short_pred,
            weight_window_days=3,
            expected_horizon=2,
        )
    # expected_horizon dạng float (vd. 2.5) phải bị từ chối thay vì âm thầm int(2.5) -> 2.
    with pytest.raises(ValueError, match="expected_horizon"):
        evaluate_m5_hierarchy(
            train_df,
            val_true_df,
            val_pred_err,
            weight_window_days=3,
            expected_horizon=2.5,  # type: ignore[arg-type]
        )

    # d_num kiểu pandas nullable Int64, StringDtype và Categorical chuỗi số nguyên phải nhất quán.
    for conv in (
        lambda s: s.astype("Int64"),
        lambda s: s.astype(str).astype("string"),
        lambda s: pd.Categorical(s.astype(str)),
    ):
        tr_t = tr_shift.copy()
        va_t = va_true_shift.copy()
        pr_t = va_pred_shift.copy()
        tr_t["d_num"] = conv(tr_t["d_num"])
        va_t["d_num"] = conv(va_t["d_num"])
        pr_t["d_num"] = conv(pr_t["d_num"])
        res_t = evaluate_m5_hierarchy(tr_t, va_t, pr_t, weight_window_days=3)
        assert res_t["wrmsse"] == pytest.approx(res_int["wrmsse"], abs=1e-12)


def test_phuctra_oof_mask_idempotent_and_validation_edges() -> None:
    """Kiểm tra idempotency của apply_causal_release_zero_mask và các biên OOF."""
    prices = np.array([[2.5, 0.0, -1.0, np.nan, np.inf]], dtype=np.float64)
    preds = np.array([[3.2, 1.1, -0.4, 2.0, 0.7]], dtype=np.float64)

    once = apply_causal_release_zero_mask(preds, prices)
    twice = apply_causal_release_zero_mask(once, prices)
    np.testing.assert_array_equal(once, twice)
    assert once[0, 0] == pytest.approx(3.2)  # ô hợp lệ không bị đổi
    assert np.all(once[0, 1:] == 0.0)

    # OOF sai kích thước phải báo ValueError.
    with pytest.raises(ValueError, match="shape|fold"):
        audit_oof_release_zero_compliance(
            np.zeros((1, 2, 5)),
            prices,
            [{"fold": 0, "val_idx": np.arange(5)}],
        )
    with pytest.raises(ValueError, match="finite"):
        audit_oof_release_zero_compliance(
            np.array([[[1.0, np.inf, 0.0, 0.0, 0.0]]]),
            prices,
            [{"fold": 0, "val_idx": np.arange(5)}],
        )


def test_phuctra_metric_version_cache_checkpoint_and_e01_sync(tmp_path: Path) -> None:
    """Từ chối metadata/checkpoint phiên bản cũ hoặc thiếu version; không trộn metric E01 cũ."""
    import json

    from m5_forecasting.config import M5Paths
    from m5_forecasting.train import (
        STRUCTURAL_ZERO_RULE_VERSION,
        WRMSSE_METRIC_VERSION,
        _fold_checkpoint_dir,
        _load_fold_checkpoint,
        _resolve_baseline_e01_wrmsse,
        _save_experiment_artifacts,
        _save_fold_checkpoint,
        _try_load_cached_meta,
        compute_file_sha256,
    )

    paths = M5Paths.from_root(tmp_path)
    paths.models_dir.mkdir(parents=True, exist_ok=True)

    # Dữ liệu giá nhỏ: 1 fold, 2 SKU, 2 ngày; SKU 1 ngày 0 chưa mở bán (price=NaN).
    sales_mat = np.array([[1.0, 2.0, 3.0, 2.0, 4.0], [0.0, 0.0, 2.0, 1.0, 2.0]], dtype=np.float32)
    price_mat = np.array(
        [[2.0, 2.0, 2.0, 2.0, 2.0], [np.nan, np.nan, 3.0, np.nan, 3.0]], dtype=np.float64
    )
    fold_splits = [{"fold": 0, "train_idx": np.arange(0, 3), "val_idx": np.arange(3, 5)}]
    meta_df = pd.DataFrame(
        [
            {"item_id": "I1", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
            {"item_id": "I2", "dept_id": "D1", "cat_id": "C1", "store_id": "S1", "state_id": "CA"},
        ]
    )
    evaluator = M5HierarchyMatrixEvaluator(meta_df)

    oof_clean = np.array([[[2.0, 4.0], [0.0, 2.0]]], dtype=np.float32)
    oof_dirty = np.array([[[2.0, 4.0], [0.5, 2.0]]], dtype=np.float32)
    oof_clean_p = paths.models_dir / "oof_e02_clean.npy"
    oof_dirty_p = paths.models_dir / "oof_e02_dirty.npy"
    np.save(oof_clean_p, oof_clean)
    np.save(oof_dirty_p, oof_dirty)

    # 1. Metadata không có metric_version -> bị từ chối.
    legacy_no_ver = paths.models_dir / "e02_no_ver_meta.json"
    legacy_no_ver.write_text(
        json.dumps({"exp_id": "E02", "val_wrmsse_mean": 0.7, "oof_path": str(oof_clean_p)}),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(legacy_no_ver) is None

    # 2. Metadata có metric_version cũ -> bị từ chối.
    legacy_old_ver = paths.models_dir / "e02_old_ver_meta.json"
    legacy_old_ver.write_text(
        json.dumps(
            {
                "exp_id": "E02",
                "val_wrmsse_mean": 0.7,
                "metric_version": "legacy_v1",
                "oof_path": str(oof_clean_p),
            }
        ),
        encoding="utf-8",
    )
    assert _try_load_cached_meta(legacy_old_ver) is None

    # 3. Metadata mới nhưng OOF vi phạm structural zero -> bị từ chối khi kiểm tra giá.
    dirty_meta = paths.models_dir / "e02_dirty_meta.json"
    dirty_meta.write_text(
        json.dumps(
            {
                "exp_id": "E02",
                "val_wrmsse_mean": 0.7,
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "feature_spec": {"filter_structural_zeros": True},
                "oof_path": str(oof_dirty_p),
            }
        ),
        encoding="utf-8",
    )
    assert (
        _try_load_cached_meta(
            dirty_meta,
            price_mat=price_mat,
            fold_splits=fold_splits,
            require_release_zero_compliance=True,
        )
        is None
    )

    # 4. Metadata mới + OOF sạch -> được chấp nhận.
    clean_meta = paths.models_dir / "e02_clean_meta.json"
    clean_meta.write_text(
        json.dumps(
            {
                "exp_id": "E02",
                "val_wrmsse_mean": 0.0,
                "fold_wrmsse": [0.0],
                "metric_version": WRMSSE_METRIC_VERSION,
                "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                "feature_spec": {"filter_structural_zeros": True},
                "oof_path": str(oof_clean_p),
                "oof_sha256": compute_file_sha256(oof_clean_p),
            }
        ),
        encoding="utf-8",
    )
    loaded_clean = _try_load_cached_meta(
        clean_meta,
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
    )
    assert loaded_clean is not None

    # 5. Checkpoint cũ không có metric_version hoặc vi phạm mask -> bị từ chối khi resume.
    ckpt_dir = _fold_checkpoint_dir(paths, "E02", "lightgbm_tweedie")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.save(ckpt_dir / "fold_0_pred.npy", oof_clean[0])
    (ckpt_dir / "fold_0.json").write_text(
        json.dumps({"wrmsse": 0.99, "level_wrmsse": {"1": 0.5}, "best_iter": 10, "fold_dt": 1.0}),
        encoding="utf-8",
    )
    assert _load_fold_checkpoint(ckpt_dir, 0, (2, 2)) is None

    # Checkpoint có metric_version đúng nhưng dự báo vi phạm mask -> bị từ chối.
    _save_fold_checkpoint(
        ckpt_dir,
        0,
        {"wrmsse": 0.5, "level_wrmsse": {1: 0.5}, "best_iter": 10, "fold_dt": 1.0},
        oof_dirty[0],
        filter_structural_zeros=True,
    )
    assert (
        _load_fold_checkpoint(
            ckpt_dir,
            0,
            (2, 2),
            val_prices_2d=price_mat[:, fold_splits[0]["val_idx"]],
            require_release_zero_compliance=True,
        )
        is None
    )

    # 6. `_save_experiment_artifacts` phải chặn ghi OOF vi phạm structural zeros khi bật lọc.
    with pytest.raises(ValueError, match="unreleased|compliance|structural"):
        _save_experiment_artifacts(
            exp_id="E02",
            model_name="lightgbm_tweedie",
            hypothesis="test",
            oof_preds=oof_dirty,
            fold_wrmsse=[0.5],
            fold_level_wrmsse={0: {1: 0.5}},
            train_time_sec=1.0,
            peak_ram_mb=100.0,
            decision="keep",
            notes="test",
            extra_meta={},
            paths=paths,
            thresholds={"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0},
            log_to_csv=False,
            price_mat=price_mat,
            fold_splits=fold_splits,
            require_release_zero_compliance=True,
        )

    # 7. E01 baseline cũ (khác metric_version): KHÔNG dùng điểm cũ (9.99), phải chấm lại từ OOF.
    e01_oof_p = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    np.save(e01_oof_p, oof_dirty)  # E01 chủ đích không bật lọc
    e01_meta_p = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_meta_p.write_text(
        json.dumps(
            {
                "exp_id": "E01",
                "val_wrmsse_mean": 9.99,
                "oof_path": str(e01_oof_p),
            }
        ),
        encoding="utf-8",
    )
    expected_e01 = evaluator.evaluate_fold(
        sales_mat[:, fold_splits[0]["train_idx"]],
        price_mat[:, fold_splits[0]["train_idx"]],
        sales_mat[:, fold_splits[0]["val_idx"]],
        oof_dirty[0].astype(np.float64),
        weight_window_days=2,
    )["wrmsse"]
    got_e01 = _resolve_baseline_e01_wrmsse(
        e01_meta_p, evaluator, sales_mat, price_mat, fold_splits, weight_window_days=2
    )
    assert got_e01 == pytest.approx(expected_e01, abs=1e-12)
    assert got_e01 != pytest.approx(9.99, abs=1e-3)


def test_phuctra_e12_rejects_unfiltered_e08_base_oof_and_l9_consistency(tmp_path: Path) -> None:
    """`run_e12_l9_reconciliation` phải từ chối E08 chưa lọc và giữ nhất quán tổng L9."""
    from m5_forecasting.config import M5Paths
    from m5_forecasting.train import (
        build_l9_origin_dataset,
        run_e12_l9_reconciliation,
        score_l9_wrmsse,
    )

    n_days = 90
    horizon = 5
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    d_nums = np.arange(1, n_days + 1, dtype=np.int64)
    day_cols = [f"d_{int(d)}" for d in d_nums]
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + ((d_nums - 1) // 7),
            "weekday": dates.day_name(),
            "wday": ((d_nums - 1) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": day_cols,
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": (d_nums % 5 == 0).astype(np.int64),
            "snap_TX": (d_nums % 6 == 0).astype(np.int64),
            "snap_WI": (d_nums % 7 == 0).astype(np.int64),
        }
    )
    rng = np.random.default_rng(7)
    rows = [
        {
            "id": "I1_S1", "item_id": "I1", "dept_id": "D1",
            "cat_id": "C1", "store_id": "S1", "state_id": "CA",
        },
        {
            "id": "I2_S1", "item_id": "I2", "dept_id": "D1",
            "cat_id": "C1", "store_id": "S1", "state_id": "CA",
        },
        {
            "id": "I3_S2", "item_id": "I3", "dept_id": "D2",
            "cat_id": "C2", "store_id": "S2", "state_id": "TX",
        },
    ]
    sales_mat = rng.integers(1, 5, size=(3, n_days)).astype(np.float32)
    sales_mat[1, :80] = 0.0
    price_mat = np.full((3, n_days), 2.5, dtype=np.float64)
    price_mat[1, :80] = np.nan  # SKU I2 chưa mở bán trong fold 0 (75..80)
    sales_df = pd.DataFrame(rows)
    for i, c in enumerate(day_cols):
        sales_df[c] = sales_mat[:, i]

    fold_splits = [
        {"fold": 0, "train_idx": np.arange(0, 75), "val_idx": np.arange(75, 80)},
        {"fold": 1, "train_idx": np.arange(0, 80), "val_idx": np.arange(80, 85)},
        {"fold": 2, "train_idx": np.arange(0, 85), "val_idx": np.arange(85, 90)},
    ]
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    dirty_base = np.stack(
        [np.maximum(sales_mat[:, sp["val_idx"]] + 0.5, 0.0) for sp in fold_splits]
    ).astype(np.float32)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": horizon},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "e11_e13": {
                "l9_dataset": {"stride": 2, "min_origin": 365, "clip_bounds": [0.75, 1.25]},
                "l9_lgbm": {
                    "n_estimators": 8,
                    "early_stopping_rounds": 4,
                    "num_leaves": 7,
                    "min_child_samples": 2,
                    "n_jobs": 1,
                },
            }
        },
    }
    e12_paths = M5Paths.from_root(tmp_path / "e12_check")

    # E08 chưa lọc (dương tại ô chưa mở bán của I2 fold 0) phải bị từ chối ngay (fail-fast)
    # mà KHÔNG tạo tệp `oof_e12_l9_raw.npy` trên đĩa.
    with pytest.raises(ValueError, match="structural-zero|compliance"):
        run_e12_l9_reconciliation(
            base_oof=dirty_base,
            sales_val_df=sales_df,
            calendar_df=cal_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=e12_paths,
            reference_wrmsse=1.0,
            save_models=False,
            log_to_csv=False,
        )
    assert not (e12_paths.models_dir / "oof_e12_l9_raw.npy").exists()

    # E10 ensemble cũng phải từ chối ứng viên OOF (vd. E08) chưa lọc structural zeros.
    from m5_forecasting.train import run_e10_oof_blend_and_reconciliation

    with pytest.raises(ValueError, match="structural-zero|compliance"):
        run_e10_oof_blend_and_reconciliation(
            candidate_oofs={"E08_xgboost": dirty_base},
            sales_val_df=sales_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=M5Paths.from_root(tmp_path / "e10_reject"),
            best_single_wrmsse=1.0,
            log_to_csv=False,
        )

    # E08 đã lọc hợp lệ -> E12 chạy thành công và điểm L9 đối chứng khớp tổng L9 của E08 đã lọc.
    clean_base = np.stack(
        [
            apply_causal_release_zero_mask(dirty_base[f], price_mat[:, sp["val_idx"]])
            for f, sp in enumerate(fold_splits)
        ]
    ).astype(np.float32)
    e12_res = run_e12_l9_reconciliation(
        base_oof=clean_base,
        sales_val_df=sales_df,
        calendar_df=cal_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=e12_paths,
        reference_wrmsse=1.0,
        save_models=False,
        log_to_csv=False,
    )
    ds = build_l9_origin_dataset(
        sales_df,
        cal_df,
        sales_mat,
        price_mat,
        day_cols,
        fold_splits,
        stride=2,
        min_origin=365,
        weight_window_days=horizon,
    )
    n_g = len(ds["l9_meta"])
    expected_base_l9 = np.stack(
        [
            np.vstack(
                [clean_base[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)]
            )
            for f in range(len(fold_splits))
        ]
    )
    expected_l9_score = float(score_l9_wrmsse(expected_base_l9, ds["sales_l9"], ds).mean())
    assert e12_res["l9_wrmsse_e08_sum"] == pytest.approx(expected_l9_score, abs=1e-6)
    assert e12_res["oof_release_zero_audit"]["compliant"] is True
