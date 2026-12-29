"""Đánh giá `WRMSSE` 12 cấp chính xác, kiểm định thống kê và phân tích lỗi cho M5.

Nằm ở bước `evaluate` (Giai đoạn 5) của luồng `data -> train -> evaluate` (kế hoạch 8 giai đoạn).
Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`, theo `docs/RUBRIC_AND_TEAM_PLAN.md`).
Ràng buộc chống rò rỉ chính: trọng số đô-la và mẫu số `RMSSE` chỉ tính từ tập `train` (`L2`),
không đụng tới tập kiểm thử niêm phong `d_1914..d_1941` (`L1.1`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from m5_forecasting.config import DEFAULT_SEED, M5_FORECAST_HORIZON, M5Paths
from m5_forecasting.temporal_integrity import validate_positive_int_config

# 12 cấp phân cấp chuẩn của cuộc thi M5: từ tổng toàn bộ (cấp 1) đến item|store (cấp 12).
M5_HIERARCHY_LEVEL_COLS: tuple[tuple[str, ...], ...] = (
    (),
    ("state_id",),
    ("store_id",),
    ("cat_id",),
    ("dept_id",),
    ("state_id", "cat_id"),
    ("state_id", "dept_id"),
    ("store_id", "cat_id"),
    ("store_id", "dept_id"),
    ("item_id",),
    ("item_id", "state_id"),
    ("item_id", "store_id"),
)


_INT_STR_PATTERN = re.compile(r"^[+-]?\d+$")


def _normalize_d_num(series: pd.Series, table_name: str = "input") -> pd.Series:
    """Chuẩn hóa cột `d_num` về số nguyên dương `int64` trước khi kiểm tra khóa, sắp xếp hoặc pivot.

    Chấp nhận số nguyên dương hoặc chuỗi số nguyên hợp lệ (vd. `"6"`, `"10"`).
    Từ chối `NaN`, `Inf`, `bool`, giá trị có phần thập phân (`7.9`, `"7.9"`) và số `<= 0`.
    """
    if series.isna().any():
        raise ValueError(f"{table_name} contains missing key values in column 'd_num'")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"{table_name} contains boolean values in column 'd_num'")

    if pd.api.types.is_integer_dtype(series):
        arr = series.to_numpy(dtype=np.int64)
    elif pd.api.types.is_float_dtype(series):
        f_arr = series.to_numpy(dtype=np.float64)
        if not np.isfinite(f_arr).all():
            raise ValueError(f"{table_name} contains non-finite values in column 'd_num'")
        if not np.all(np.floor(f_arr) == f_arr):
            raise ValueError(
                f"{table_name} contains fractional values in column 'd_num'; expected integers"
            )
        arr = f_arr.astype(np.int64)
    else:
        parsed: list[int] = []
        for raw in series.tolist():
            if isinstance(raw, (bool, np.bool_)):
                raise ValueError(f"{table_name} contains boolean values in column 'd_num'")
            if isinstance(raw, (int, np.integer)):
                parsed.append(int(raw))
            elif isinstance(raw, (float, np.floating)):
                f_val = float(raw)
                if not np.isfinite(f_val):
                    raise ValueError(f"{table_name} contains non-finite values in column 'd_num'")
                if not f_val.is_integer():
                    raise ValueError(
                        f"{table_name} contains fractional values in column 'd_num'; "
                        "expected integers"
                    )
                parsed.append(int(f_val))
            elif isinstance(raw, str):
                token = raw.strip()
                if not _INT_STR_PATTERN.match(token):
                    raise ValueError(
                        f"{table_name} contains non-integer d_num string {raw!r}; "
                        "expected positive integer"
                    )
                parsed.append(int(token))
            else:
                raise ValueError(
                    f"{table_name} contains invalid d_num value {raw!r}; expected positive integer"
                )
        arr = np.asarray(parsed, dtype=np.int64)

    if arr.size > 0 and np.any(arr <= 0):
        raise ValueError(f"{table_name} contains non-positive values in column 'd_num'")
    return pd.Series(arr, index=series.index, name=series.name, dtype=np.int64)


def _normalize_expected_days(days: Sequence[int] | None, param_name: str) -> list[int] | None:
    """Chuẩn hóa danh sách ngày kỳ vọng về danh sách số nguyên dương đã sắp xếp không trùng."""
    if days is None:
        return None
    day_series = pd.Series(list(days))
    if day_series.empty:
        raise ValueError(f"{param_name} must not be empty")
    norm = _normalize_d_num(day_series, table_name=param_name)
    if norm.duplicated().any():
        raise ValueError(f"{param_name} must not contain duplicate day indices")
    return sorted(int(v) for v in norm.tolist())


def _format_series_id(key: Any, group_cols: tuple[str, ...]) -> str:
    """Định dạng khóa nhóm thành chuỗi `series_id` chuẩn hóa cho từng cấp phân cấp."""
    if not group_cols:
        return "TOTAL"
    if len(group_cols) == 1:
        return str(key)
    return "|".join(str(part) for part in key)


def aggregate_hierarchy_levels(
    bottom_df: pd.DataFrame,
    value_cols: Sequence[str],
    metadata_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id", "store_id", "state_id"),
) -> pd.DataFrame:
    """Cộng gộp các chuỗi cấp đáy lên đầy đủ 12 cấp phân cấp M5.

    Tham số:
        bottom_df: DataFrame cấp đáy chứa các cột `metadata_cols` và `value_cols`.
        value_cols: Danh sách cột số cần tính tổng trong từng cấp phân cấp.
        metadata_cols: Bộ tên cột định danh phân cấp bắt buộc phải có.

    Trả về:
        DataFrame dạng chồng gồm `["level_id", "series_id", *value_cols]` cho các cấp `1..12`.

    Ngoại lệ:
        ValueError: Nếu `value_cols` rỗng hoặc thiếu cột metadata/cột giá trị.
    """
    val_cols = list(value_cols)
    if not val_cols:
        raise ValueError("value_cols must not be empty")
    missing_meta = [col for col in metadata_cols if col not in bottom_df.columns]
    if missing_meta:
        raise ValueError(f"Missing hierarchy metadata column(s): {missing_meta}")
    missing_vals = [col for col in val_cols if col not in bottom_df.columns]
    if missing_vals:
        raise ValueError(f"Missing value column(s): {missing_vals}")

    frames: list[pd.DataFrame] = []
    for level_id, group_cols in enumerate(M5_HIERARCHY_LEVEL_COLS, start=1):
        if not group_cols:
            summed = bottom_df[val_cols].sum(axis=0).to_frame().T
            summed.insert(0, "series_id", "TOTAL")
            summed.insert(0, "level_id", level_id)
        else:
            # Dùng `sort=True` để thứ tự chuỗi tất định giữa các lần chạy;
            # `observed=True` bỏ qua tổ hợp category không tồn tại nhằm tiết kiệm RAM.
            grouped = (
                bottom_df.groupby(list(group_cols), sort=True, observed=True)[val_cols]
                .sum()
                .reset_index()
            )
            if len(group_cols) == 1:
                series_ids = grouped[group_cols[0]].astype(str)
            else:
                # Ghép khóa đa cột bằng `"|"` để tạo `series_id` duy nhất trong mỗi cấp.
                series_ids = grouped[list(group_cols)].apply(
                    lambda row: "|".join(str(v) for v in row), axis=1
                )
            summed = grouped[val_cols].copy()
            summed.insert(0, "series_id", series_ids)
            summed.insert(0, "level_id", level_id)
        frames.append(summed)

    return pd.concat(frames, ignore_index=True)


def compute_m5_hierarchy_weights(
    train_sales_dollar_df: pd.DataFrame,
    price_col: str = "sell_price",
    sales_col: str = "sales",
    window_days: int = M5_FORECAST_HORIZON,
    *,
    allow_sparse_train: bool = False,
) -> pd.DataFrame:
    """Tính trọng số doanh thu đô-la cho 12 cấp M5 chỉ từ dữ liệu huấn luyện.

    Mỗi cấp có tổng trọng số bằng `1/12` để tổng trên cả 12 cấp đúng bằng `1.0`.
    Việc chỉ sử dụng dữ liệu `train` giúp tuân thủ chống rò rỉ `L2`.

    Tham số:
        train_sales_dollar_df: DataFrame huấn luyện chứa cột giá bán và doanh số.
        price_col: Tên cột giá bán đơn vị.
        sales_col: Tên cột sản lượng bán.
        window_days: Số ngày cuối của tập huấn luyện dùng để tính trọng số doanh thu.

    Trả về:
        DataFrame gồm các cột `["level_id", "series_id", "weight"]`.

    Ngoại lệ:
        ValueError: Nếu `window_days < 1`, thiếu cột bắt buộc, hoặc doanh thu âm.
    """
    window_days = validate_positive_int_config(window_days, "window_days")
    if train_sales_dollar_df.empty:
        raise ValueError("train_sales_dollar_df must not be empty")
    for required in (price_col, sales_col):
        if required not in train_sales_dollar_df.columns:
            raise ValueError(f"Missing required column: {required}")

    work = train_sales_dollar_df.copy()
    metadata_cols = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
    missing_meta = [col for col in metadata_cols if col not in work.columns]
    if missing_meta:
        raise ValueError(f"Missing hierarchy metadata column(s): {missing_meta}")
    for col in metadata_cols:
        if work[col].isna().any():
            raise ValueError(f"train_df contains missing key values in column '{col}'")
    meta_unique = work[list(metadata_cols)].drop_duplicates()
    if meta_unique.duplicated(subset=["item_id", "store_id"]).any():
        raise ValueError("Inconsistent hierarchy metadata for (item_id, store_id) in train_df")

    sales_arr = work[sales_col].to_numpy(dtype=np.float64)
    prices_arr = work[price_col].to_numpy(dtype=np.float64)
    if not np.isfinite(sales_arr).all():
        raise ValueError(f"{sales_col} must be finite")
    if np.any(sales_arr < 0.0):
        raise ValueError(f"{sales_col} must be non-negative")

    # Chống rò rỉ L2: chỉ lấy doanh thu `window_days` (mặc định 28) ngày cuối của tập train.
    if "d_num" in work.columns:
        work["d_num"] = _normalize_d_num(work["d_num"], table_name="train_df")
        if work.duplicated(subset=["item_id", "store_id", "d_num"]).any():
            raise ValueError("Duplicate (item_id, store_id, d_num) keys found in train_df")
        unique_days = np.sort(work["d_num"].unique())
        if not allow_sparse_train:
            expected_cells = len(meta_unique) * len(unique_days)
            if len(work) != expected_cells:
                raise ValueError("Missing (item_id, store_id, d_num) cells in train_df")
            if len(unique_days) > 1 and not np.all(np.diff(unique_days) == 1):
                raise ValueError(
                    "train_df has non-contiguous d_num schedule (missing entire day(s))"
                )
        selected_days = unique_days[-window_days:]
        in_window = work["d_num"].isin(selected_days).to_numpy()
    else:
        in_window = np.ones(len(work), dtype=bool)

    win_sales = sales_arr[in_window]
    win_prices = prices_arr[in_window]
    if np.any((win_sales > 0.0) & ((~np.isfinite(win_prices)) | (win_prices <= 0.0))):
        raise ValueError(
            "Positive train sales encountered with missing or non-positive sell_price "
            "in weight window"
        )
    safe_win_prices = np.where(np.isnan(win_prices), 0.0, win_prices)
    if np.any(safe_win_prices < 0.0) or not np.isfinite(safe_win_prices).all():
        raise ValueError("Train prices in weight window must be finite and non-negative")

    dollar_sales = np.zeros(len(work), dtype=np.float64)
    dollar_sales[in_window] = win_sales * safe_win_prices

    work["__dollar_sales__"] = dollar_sales

    agg = aggregate_hierarchy_levels(work, value_cols=["__dollar_sales__"])
    n_levels = len(M5_HIERARCHY_LEVEL_COLS)
    level_target = 1.0 / n_levels

    weights = np.empty(len(agg), dtype=np.float64)
    for _, idx in agg.groupby("level_id", sort=False).groups.items():
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        lvl_dollars = agg.loc[idx_arr, "__dollar_sales__"].to_numpy(dtype=np.float64)
        total_dollar = float(np.sum(lvl_dollars))
        if total_dollar > 0.0:
            weights[idx_arr] = (lvl_dollars / total_dollar) * level_target
        else:
            # Nếu cả cấp không có doanh thu trong cửa sổ, chia đều `1/12` để tránh chia cho 0.
            weights[idx_arr] = level_target / len(idx_arr)

    agg["weight"] = weights
    return agg[["level_id", "series_id", "weight"]].reset_index(drop=True)


def compute_rmsse_denominator(y_train: np.ndarray) -> float:
    """Tính mẫu số `RMSSE` chuẩn M5 kể từ ngày đầu tiên có doanh số dương.

    Theo M5 Competitors' Guide (trang 6), với chỉ số ngày bán đầu tiên `s` (0-based,
    `y_train[s] > 0`) và độ dài lịch sử `T = len(y_train)`:
        `D = mean((y_train[t] - y_train[t - 1])^2)` với `t = s + 1 .. T - 1`.
    Trả về `0.0` nếu chuỗi toàn số 0 hoặc không có đủ sai phân kể từ ngày bán đầu tiên.
    """
    train_arr = np.asarray(y_train, dtype=np.float64)
    if train_arr.ndim != 1 or len(train_arr) < 2:
        raise ValueError("y_train must be a 1D array with at least 2 observations")
    if not np.isfinite(train_arr).all():
        raise ValueError("y_train must be finite")
    if np.any(train_arr < 0.0):
        raise ValueError("y_train must be non-negative")

    nz_idx = np.flatnonzero(train_arr > 0.0)
    if nz_idx.size == 0:
        return 0.0
    first_nz = int(nz_idx[0])
    if first_nz >= len(train_arr) - 1:
        return 0.0
    active = train_arr[first_nz:]
    return float(np.mean(np.diff(active) ** 2))


def compute_rmsse_denominators_2d(y_train_2d: np.ndarray) -> np.ndarray:
    """Tính vector mẫu số `RMSSE` chuẩn M5 cho ma trận chuỗi 2D `(n_series, n_train)`."""
    arr = np.asarray(y_train_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("y_train_2d must be a 2D array with at least 2 time steps")
    if not np.isfinite(arr).all():
        raise ValueError("y_train_2d must be finite")
    if np.any(arr < 0.0):
        raise ValueError("y_train_2d must be non-negative")

    n_series, n_train = arr.shape
    nz_mask = arr > 0.0
    has_nz = nz_mask.any(axis=1)
    first_nz = np.where(has_nz, np.argmax(nz_mask, axis=1), n_train)

    diffs = np.diff(arr, axis=1)
    t_idx = np.arange(1, n_train, dtype=np.int64)[None, :]
    active_mask = t_idx > first_nz[:, None]
    sum_sq_diff = np.sum(np.where(active_mask, diffs * diffs, 0.0), axis=1)
    active_diffs = np.maximum(0, (n_train - 1) - first_nz)
    return np.where(active_diffs > 0, sum_sq_diff / np.maximum(active_diffs, 1), 0.0)


def compute_rmsse(
    y_train: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Tính chỉ số `RMSSE` chuẩn M5 cho một chuỗi thời gian đơn lẻ.

    Tham số:
        y_train: Lịch sử doanh số huấn luyện 1D (cần ít nhất 2 điểm để lấy sai phân bậc 1).
        y_true: Giá trị thực tế 1D trên kỳ đánh giá.
        y_pred: Giá trị dự báo 1D tương ứng với `y_true`.

    Trả về:
        Giá trị `RMSSE` không âm.

    Ngoại lệ:
        ValueError: Nếu sai kích thước mảng, có giá trị không hữu hạn, hoặc `y_train`/`y_true` âm.
    """
    train_arr = np.asarray(y_train, dtype=np.float64)
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if train_arr.ndim != 1 or len(train_arr) < 2:
        raise ValueError("y_train must be a 1D array with at least 2 observations")
    if (
        true_arr.ndim != 1
        or pred_arr.ndim != 1
        or len(true_arr) != len(pred_arr)
        or len(true_arr) < 1
    ):
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    if not (
        np.isfinite(train_arr).all()
        and np.isfinite(true_arr).all()
        and np.isfinite(pred_arr).all()
    ):
        raise ValueError("Inputs to compute_rmsse must be finite")
    if np.any(train_arr < 0.0) or np.any(true_arr < 0.0):
        raise ValueError("y_train and y_true must be non-negative")

    # Công thức M5 (M5 Competitors' Guide, trang 6):
    # mẫu số chỉ tính từ ngày bán dương đầu tiên `s` đến cuối tập train `T`.
    numerator = float(np.mean((true_arr - pred_arr) ** 2))
    denominator = compute_rmsse_denominator(train_arr)
    if denominator == 0.0:
        # Không đủ sai phân hoặc chuỗi sau `s` phẳng hoàn toàn:
        # sai số 0 trả về 0.0, ngược lại kẹp mẫu số `1e-12` để giữ kết quả hữu hạn.
        if numerator == 0.0:
            return 0.0
        denominator = 1e-12
    return float(np.sqrt(numerator / denominator))


def compute_wrmsse(series_rmsse: np.ndarray, weights: np.ndarray) -> float:
    """Tính `WRMSSE` có trọng số trên nhiều chuỗi với trọng số không âm có tổng bằng `1.0`.

    Tham số:
        series_rmsse: Mảng 1D chứa `RMSSE` của từng chuỗi.
        weights: Mảng 1D trọng số tương ứng, không âm và tổng xấp xỉ `1.0`.

    Trả về:
        Tổng có trọng số `WRMSSE`.

    Ngoại lệ:
        ValueError: Nếu hai mảng lệch shape, rỗng, không hữu hạn, có số âm hoặc tổng khác `1.0`.
    """
    rmsse_arr = np.asarray(series_rmsse, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)

    if rmsse_arr.ndim != 1 or weight_arr.ndim != 1 or rmsse_arr.shape != weight_arr.shape:
        raise ValueError("series_rmsse and weights must be 1D arrays of identical shape")
    if rmsse_arr.size == 0:
        raise ValueError("series_rmsse and weights must not be empty")
    if not (np.isfinite(rmsse_arr).all() and np.isfinite(weight_arr).all()):
        raise ValueError("series_rmsse and weights must be finite")
    if np.any(weight_arr < 0.0):
        raise ValueError("weights must be non-negative")
    if not np.isclose(weight_arr.sum(), 1.0, atol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {weight_arr.sum():.8f}")

    return float(np.sum(rmsse_arr * weight_arr))


def _pivot_long_to_wide(
    df: pd.DataFrame,
    value_col: str,
    metadata_cols: tuple[str, ...],
    *,
    require_complete_grid: bool = True,
    table_name: str = "input",
) -> tuple[pd.DataFrame, list[str]]:
    """Xoay DataFrame dạng dài sang dạng rộng theo `d_num` kèm kiểm định tính toàn vẹn khóa."""
    required = [*metadata_cols, "d_num", value_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in {table_name}: {missing}")
    if df.empty:
        raise ValueError(f"{table_name} must not be empty")

    for col in metadata_cols:
        if df[col].isna().any():
            raise ValueError(f"{table_name} contains missing key values in column '{col}'")

    work = df.copy()
    work["d_num"] = _normalize_d_num(work["d_num"], table_name=table_name)

    vals = work[value_col].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError(f"{table_name} contains non-finite values in column '{value_col}'")

    if {"item_id", "store_id"}.issubset(metadata_cols):
        if work.duplicated(subset=["item_id", "store_id", "d_num"]).any():
            raise ValueError(
                f"Duplicate (item_id, store_id, d_num) keys found in {table_name}"
            )
        meta_unique = work[list(metadata_cols)].drop_duplicates()
        if meta_unique.duplicated(subset=["item_id", "store_id"]).any():
            raise ValueError(
                f"Inconsistent hierarchy metadata for (item_id, store_id) in {table_name}"
            )
    elif work.duplicated(subset=[*metadata_cols, "d_num"]).any():
        raise ValueError(f"Duplicate metadata/day keys found in {table_name}")

    pivoted = work.pivot(
        index=list(metadata_cols),
        columns="d_num",
        values=value_col,
    )
    if require_complete_grid and pivoted.isna().any().any():
        raise ValueError(f"Missing (item_id, store_id, d_num) cells in {table_name}")
    if not require_complete_grid:
        pivoted = pivoted.fillna(0.0)

    # Sắp xếp cột `d_num` tăng dần theo số nguyên để `np.diff` trong `RMSSE` luôn đúng trình tự.
    pivoted = pivoted.sort_index(axis=1)
    day_cols = [f"d_{int(c)}" for c in pivoted.columns]
    pivoted.columns = day_cols
    return pivoted.reset_index(), day_cols


def evaluate_m5_hierarchy(
    train_df: pd.DataFrame,
    val_true_df: pd.DataFrame,
    val_pred_df: pd.DataFrame,
    weight_window_days: int = M5_FORECAST_HORIZON,
    *,
    allow_sparse_train: bool = False,
    expected_train_days: Sequence[int] | None = None,
    expected_val_days: Sequence[int] | None = None,
    expected_horizon: int | None = None,
) -> dict[str, Any]:
    """Chạy đánh giá `WRMSSE` 12 cấp đầy đủ trên các DataFrame dạng dài.

    Tham số:
        train_df: Dữ liệu huấn luyện dài chứa `sales`, `sell_price`, `d_num` và cột phân cấp.
        val_true_df: Dữ liệu thực tế kỳ đánh giá.
        val_pred_df: Dữ liệu dự báo (dùng cột `pred` nếu có, ngược lại dùng cột `sales`).
        weight_window_days: Số ngày cuối tập train dùng tính trọng số đô-la (`L2`).
        allow_sparse_train: Mặc định `False` (yêu cầu lưới train đầy đủ, không âm thầm điền `0`).
            Chỉ bật `True` khi dữ liệu train thưa có kiểm soát cho chuỗi ngừng bán.
        expected_train_days: Lịch ngày `d_num` kỳ vọng của tập train (nếu có).
        expected_val_days: Lịch ngày `d_num` kỳ vọng của tập validation (nếu có).
        expected_horizon: Chân trời dự báo kỳ vọng của kỳ validation (nếu có).

    Trả về:
        Từ điển gồm `wrmsse` tổng, `level_wrmsse` cho từng cấp `1..12` và `n_series`.

    Ngoại lệ:
        ValueError: Nếu cột ngày lệch nhau, sai khóa, chồng lấn train/val hoặc thiếu lưới.
    """
    metadata_cols = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
    weight_window_days = validate_positive_int_config(weight_window_days, "weight_window_days")
    exp_train = _normalize_expected_days(expected_train_days, "expected_train_days")
    exp_val = _normalize_expected_days(expected_val_days, "expected_val_days")
    if expected_horizon is not None and (
        isinstance(expected_horizon, bool)
        or not isinstance(expected_horizon, (int, np.integer))
        or int(expected_horizon) < 1
    ):
        raise ValueError(f"expected_horizon must be a positive integer, got {expected_horizon}")

    weights_df = compute_m5_hierarchy_weights(
        train_df,
        price_col="sell_price",
        sales_col="sales",
        window_days=weight_window_days,
        allow_sparse_train=allow_sparse_train,
    )

    train_wide, train_days = _pivot_long_to_wide(
        train_df,
        "sales",
        metadata_cols,
        require_complete_grid=not allow_sparse_train,
        table_name="train_df",
    )
    true_wide, true_days = _pivot_long_to_wide(
        val_true_df, "sales", metadata_cols, require_complete_grid=True, table_name="val_true_df"
    )
    pred_col = "pred" if "pred" in val_pred_df.columns else "sales"
    pred_wide, pred_days = _pivot_long_to_wide(
        val_pred_df, pred_col, metadata_cols, require_complete_grid=True, table_name="val_pred_df"
    )

    if true_days != pred_days:
        raise ValueError("Validation true and prediction DataFrames have mismatched day columns")

    train_days_int = [int(c[2:]) for c in train_days]
    true_days_int = [int(c[2:]) for c in true_days]
    if not allow_sparse_train and len(train_days_int) > 1:
        if not np.all(np.diff(train_days_int) == 1):
            raise ValueError("train_df has non-contiguous d_num schedule (missing entire day(s))")
    if len(true_days_int) > 1 and not np.all(np.diff(true_days_int) == 1):
        raise ValueError("val_true_df has non-contiguous d_num schedule (missing entire day(s))")
    if max(train_days_int) >= min(true_days_int):
        raise ValueError(
            "Train and validation d_num schedules must not overlap and train must precede "
            f"validation (train max={max(train_days_int)}, val min={min(true_days_int)})"
        )
    if exp_train is not None and train_days_int != exp_train:
        raise ValueError(
            f"train_df days {train_days_int} do not match expected_train_days {exp_train}"
        )
    if exp_val is not None and true_days_int != exp_val:
        raise ValueError(
            f"val_true_df days {true_days_int} do not match expected_val_days {exp_val}"
        )
    if expected_horizon is not None and len(true_days_int) != int(expected_horizon):
        raise ValueError(
            f"Validation horizon ({len(true_days_int)}) does not match expected_horizon "
            f"({int(expected_horizon)})"
        )

    train_skus = set(train_wide[list(metadata_cols)].itertuples(index=False, name=None))
    true_skus = set(true_wide[list(metadata_cols)].itertuples(index=False, name=None))
    pred_skus = set(pred_wide[list(metadata_cols)].itertuples(index=False, name=None))
    if true_skus != train_skus:
        raise ValueError("SKU catalog mismatch between train_df and val_true_df")
    if pred_skus != train_skus:
        raise ValueError("SKU catalog mismatch between train_df and val_pred_df")

    train_agg = aggregate_hierarchy_levels(train_wide, train_days, metadata_cols)
    true_agg = aggregate_hierarchy_levels(true_wide, true_days, metadata_cols)
    pred_agg = aggregate_hierarchy_levels(pred_wide, pred_days, metadata_cols)

    train_prefixed = train_agg.rename(columns={c: f"train_{c}" for c in train_days})
    true_prefixed = true_agg.rename(columns={c: f"true_{c}" for c in true_days})
    pred_prefixed = pred_agg.rename(columns={c: f"pred_{c}" for c in pred_days})

    # Gộp `inner` và kiểm tra độ dài khớp tuyệt đối trên cả 4 bảng đã tổng hợp.
    merged = (
        weights_df.merge(train_prefixed, on=["level_id", "series_id"], how="inner")
        .merge(true_prefixed, on=["level_id", "series_id"], how="inner")
        .merge(pred_prefixed, on=["level_id", "series_id"], how="inner")
    )
    if not (
        len(merged) == len(weights_df) == len(train_agg) == len(true_agg) == len(pred_agg)
    ):
        raise ValueError("Hierarchy series mismatch between train, val_true, and val_pred")

    train_mat = merged[[f"train_{c}" for c in train_days]].to_numpy(dtype=np.float64)
    true_mat = merged[[f"true_{c}" for c in true_days]].to_numpy(dtype=np.float64)
    pred_mat = merged[[f"pred_{c}" for c in pred_days]].to_numpy(dtype=np.float64)

    rmsse_vals = np.array(
        [
            compute_rmsse(train_mat[i], true_mat[i], pred_mat[i])
            for i in range(len(merged))
        ],
        dtype=np.float64,
    )
    weight_vals = merged["weight"].to_numpy(dtype=np.float64)
    total_wrmsse = compute_wrmsse(rmsse_vals, weight_vals)

    level_wrmsse: dict[int, float] = {}
    n_levels = len(M5_HIERARCHY_LEVEL_COLS)
    for level_id in range(1, n_levels + 1):
        mask = merged["level_id"].to_numpy() == level_id
        # Nhân lại với `n_levels` (12) vì trọng số mỗi cấp vốn chỉ cộng thành `1/12`.
        level_wrmsse[level_id] = float(np.sum(rmsse_vals[mask] * weight_vals[mask]) * n_levels)

    return {
        "wrmsse": total_wrmsse,
        "level_wrmsse": level_wrmsse,
        "n_series": int(len(merged)),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train_hist: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Tính `WRMSSE`, trung bình/độ lệch chuẩn `RMSSE`, `MAE` và `RMSE` trên mảng 2D.

    Tham số:
        y_true: Mảng 2D giá trị thực tế `(n_series, horizon)`.
        y_pred: Mảng 2D giá trị dự báo cùng kích thước với `y_true`.
        y_train_hist: Mảng 2D lịch sử huấn luyện có cùng số hàng `n_series`.
        weights: Mảng 1D trọng số từng chuỗi.

    Trả về:
        Từ điển gồm `wrmsse`, `rmsse_mean`, `rmsse_std`, `mae` và `rmse`.

    Ngoại lệ:
        ValueError: Nếu kích thước mảng đầu vào không hợp lệ.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    hist_arr = np.asarray(y_train_hist, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)

    if true_arr.ndim != 2 or pred_arr.ndim != 2 or true_arr.shape != pred_arr.shape:
        raise ValueError("y_true and y_pred must be 2D arrays of identical shape")
    if hist_arr.ndim != 2 or hist_arr.shape[0] != true_arr.shape[0]:
        raise ValueError("y_train_hist must be 2D with same row count as y_true")

    series_rmsse = np.array(
        [
            compute_rmsse(hist_arr[i], true_arr[i], pred_arr[i])
            for i in range(true_arr.shape[0])
        ],
        dtype=np.float64,
    )
    return {
        "wrmsse": compute_wrmsse(series_rmsse, weight_arr),
        "rmsse_mean": float(np.mean(series_rmsse)),
        "rmsse_std": float(np.std(series_rmsse)),
        "mae": float(np.mean(np.abs(true_arr - pred_arr))),
        "rmse": float(np.sqrt(np.mean((true_arr - pred_arr) ** 2))),
    }


def bootstrap_confidence_interval(
    scores_a: np.ndarray,
    scores_b: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Tính khoảng tin cậy percentile bootstrap tất định cho trung bình hoặc hiệu cặp điểm.

    Tham số:
        scores_a: Mảng 1D điểm số của mô hình A.
        scores_b: Mảng 1D tùy chọn của mô hình B; nếu có sẽ bootstrap trên hiệu `A - B`.
        n_boot: Số lần lấy mẫu lặp lại có hoàn lại.
        alpha: Mức ý nghĩa (ví dụ `0.05` tương ứng khoảng tin cậy 95%).
        seed: Hạt giống ngẫu nhiên để đảm bảo kết quả tái lập.

    Trả về:
        Bộ ba `(point_est, ci_low, ci_high)`.

    Ngoại lệ:
        ValueError: Nếu tham số `n_boot`/`alpha` sai miền hoặc dữ liệu không hữu hạn/lệch shape.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    arr_a = np.asarray(scores_a, dtype=np.float64)
    if arr_a.ndim != 1 or arr_a.size == 0 or not np.isfinite(arr_a).all():
        raise ValueError("scores_a must be a non-empty finite 1D array")

    if scores_b is not None:
        arr_b = np.asarray(scores_b, dtype=np.float64)
        if arr_b.shape != arr_a.shape or not np.isfinite(arr_b).all():
            raise ValueError("scores_b must be a finite 1D array matching scores_a shape")
        values = arr_a - arr_b
    else:
        values = arr_a

    # Dùng `default_rng(seed)` riêng để kết quả bootstrap không phụ thuộc RNG toàn cục.
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[boot_indices].mean(axis=1)

    point_est = float(np.mean(values))
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return point_est, ci_low, ci_high


def alpaydin_5x2cv_f_test(diff_matrix: np.ndarray) -> tuple[float, float]:
    """Chạy kiểm định F kết hợp 5×2cv của Alpaydin trên ma trận chênh lệch `(5, 2)`.

    Tham số:
        diff_matrix: Mảng 2D shape `(5, 2)` chứa hiệu điểm số giữa hai mô hình qua 5 lần chia 2.

    Trả về:
        Bộ đôi `(f_stat, p_value)` với bậc tự do `(10, 5)`.

    Ngoại lệ:
        ValueError: Nếu ma trận không có shape `(5, 2)` hoặc chứa giá trị không hữu hạn.
    """
    mat = np.asarray(diff_matrix, dtype=np.float64)
    if mat.shape != (5, 2):
        raise ValueError(f"diff_matrix must have shape (5, 2), got {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("diff_matrix must contain only finite values")

    # Công thức Alpaydin (1999): F = sum(p_ij^2) / (2 * sum(s_i^2)), phân phối F(10, 5).
    p_bar = mat.mean(axis=1, keepdims=True)
    variances = np.sum((mat - p_bar) ** 2, axis=1)
    denom = 2.0 * float(np.sum(variances))
    numer = float(np.sum(mat**2))

    if denom == 0.0:
        if numer == 0.0:
            return 0.0, 1.0
        return float("inf"), 0.0

    f_stat = numer / denom
    p_value = float(stats.f.sf(f_stat, dfn=10, dfd=5))
    return float(f_stat), p_value


def paired_wilcoxon_or_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    method: Literal["wilcoxon", "ttest"] = "wilcoxon",
) -> tuple[float, float]:
    """Chạy kiểm định cặp Wilcoxon signed-rank hoặc paired t-test an toàn.

    Tham số:
        scores_a: Mảng 1D điểm số của mô hình A.
        scores_b: Mảng 1D điểm số của mô hình B cùng độ dài.
        method: Phương pháp kiểm định (`"wilcoxon"` hoặc `"ttest"`).

    Trả về:
        Bộ đôi `(statistic, p_value)`.

    Ngoại lệ:
        ValueError: Nếu dữ liệu không phải mảng 1D cùng shape, ít hơn 2 cặp, hoặc sai `method`.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)

    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError("scores_a and scores_b must be 1D arrays of equal shape")
    if arr_a.size < 2:
        raise ValueError("At least 2 paired observations are required")
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        raise ValueError("scores_a and scores_b must be finite")
    if method not in ("wilcoxon", "ttest"):
        raise ValueError(f"method must be 'wilcoxon' or 'ttest', got {method!r}")

    # Ngắt sớm khi mọi cặp hiệu bằng 0 (hoặc hằng số với t-test) để tránh lỗi suy biến/NaN.
    diff = arr_a - arr_b
    if np.allclose(diff, 0.0):
        return 0.0, 1.0

    if method == "wilcoxon":
        res = stats.wilcoxon(arr_a, arr_b)
    else:
        if np.ptp(diff) == 0.0:
            if diff[0] == 0.0:
                return 0.0, 1.0
            return float(np.copysign(np.inf, diff[0])), 0.0
        res = stats.ttest_rel(arr_a, arr_b)
    return float(res.statistic), float(res.pvalue)


class CheckStatus(str, Enum):
    """Trạng thái chuẩn hóa cho các tiêu chí kiểm tra thỏa mãn và hợp lệ mô hình."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_MEASURED = "NOT_MEASURED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NO_SAMPLES = "NO_SAMPLES"
    INVALID = "INVALID"


def _parse_finite_float(value: Any) -> tuple[bool, float | None]:
    """Phân tích giá trị số thực hữu hạn nghiêm ngặt (từ chối None, bool, NaN, ±Inf)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return False, None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return False, None
    if not math.isfinite(fval):
        return False, None
    return True, fval


def check_satisficing_metrics(
    metrics: Mapping[str, Any],
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    """Đánh giá các chỉ số thỏa mãn (Satisficing Metrics) theo ngưỡng trên/dưới.

    Theo khung Andrew Ng: ngoài chỉ số tối ưu `WRMSSE`, mô hình phải vượt qua 3 ràng buộc
    cốt lõi về thời gian huấn luyện (`train_time_sec <= max_train_time_sec`), bộ nhớ RAM
    đỉnh (`0 < peak_ram_mb <= max_ram_mb`) và tính không âm/hợp lệ của dự báo
    (`min_pred >= thresholds["min_pred"]`, kèm `all_preds_finite` nếu được cung cấp).
    Hỗ trợ thêm khóa độ trễ tùy chọn (`p95_latency_ms <= max_latency_ms`) khi được khai báo.

    Tham số:
        metrics: Từ điển các giá trị đo được từ lần chạy.
        thresholds: Từ điển ngưỡng cho phép tương ứng.

    Trả về:
        Từ điển gồm các khóa boolean tương thích ngược (`train_time_ok`, `ram_ok`,
        `non_negative_ok`, `all_passed`, và `latency_ok` nếu áp dụng), cùng `statuses`,
        `overall_status` và `status_details` dùng chuẩn `CheckStatus`.
    """
    m: Mapping[str, Any] = metrics if isinstance(metrics, Mapping) else {}
    t: Mapping[str, Any] = thresholds if isinstance(thresholds, Mapping) else {}

    _unmeasured_hints = {"unavailable", "partial_resumed", "not_measured"}

    # 1. Runtime: train_time_sec (finite >= 0) <= max_train_time_sec (finite >= 0)
    runtime_hint = (
        str(m.get("runtime_status", "")).strip().lower()
        if m.get("runtime_status") is not None
        else ""
    )
    runtime_unmeasured_hint = (
        "train_time_sec" in m
        and m["train_time_sec"] is None
        and runtime_hint in _unmeasured_hints
    )
    runtime_val: float | None = None
    max_time_val: float | None = None
    runtime_invalid_reason = ""
    if "train_time_sec" in m and not runtime_unmeasured_hint:
        ok_rt, parsed_rt = _parse_finite_float(m["train_time_sec"])
        if not ok_rt or parsed_rt is None or parsed_rt < 0.0:
            runtime_invalid_reason = f"invalid train_time_sec: {m['train_time_sec']!r}"
        else:
            runtime_val = parsed_rt
    if "max_train_time_sec" in t and not runtime_invalid_reason:
        ok_mt, parsed_mt = _parse_finite_float(t["max_train_time_sec"])
        if not ok_mt or parsed_mt is None or parsed_mt < 0.0:
            runtime_invalid_reason = f"invalid max_train_time_sec: {t['max_train_time_sec']!r}"
        else:
            max_time_val = parsed_mt

    if runtime_invalid_reason:
        runtime_status = CheckStatus.INVALID.value
        train_time_ok = False
        runtime_reason = runtime_invalid_reason
    elif (
        "train_time_sec" not in m
        or "max_train_time_sec" not in t
        or runtime_unmeasured_hint
        or runtime_val is None
        or max_time_val is None
    ):
        runtime_status = CheckStatus.NOT_MEASURED.value
        train_time_ok = False
        runtime_reason = "missing train_time_sec or max_train_time_sec"
    elif runtime_val <= max_time_val:
        runtime_status = CheckStatus.PASS.value
        train_time_ok = True
        runtime_reason = "ok"
    else:
        runtime_status = CheckStatus.FAIL.value
        train_time_ok = False
        runtime_reason = f"train_time_sec {runtime_val} > max_train_time_sec {max_time_val}"

    # 2. RAM: peak_ram_mb (finite > 0) <= max_ram_mb (finite > 0)
    ram_hint = (
        str(m.get("ram_status", "")).strip().lower()
        if m.get("ram_status") is not None
        else ""
    )
    ram_unmeasured_hint = (
        "peak_ram_mb" in m
        and m["peak_ram_mb"] is None
        and ram_hint in _unmeasured_hints
    )
    ram_val: float | None = None
    max_ram_val: float | None = None
    ram_invalid_reason = ""
    if "peak_ram_mb" in m and not ram_unmeasured_hint:
        ok_rm, parsed_rm = _parse_finite_float(m["peak_ram_mb"])
        if not ok_rm or parsed_rm is None or parsed_rm <= 0.0:
            ram_invalid_reason = f"invalid peak_ram_mb: {m['peak_ram_mb']!r}"
        else:
            ram_val = parsed_rm
    if "max_ram_mb" in t and not ram_invalid_reason:
        ok_mr, parsed_mr = _parse_finite_float(t["max_ram_mb"])
        if not ok_mr or parsed_mr is None or parsed_mr <= 0.0:
            ram_invalid_reason = f"invalid max_ram_mb: {t['max_ram_mb']!r}"
        else:
            max_ram_val = parsed_mr

    if ram_invalid_reason:
        ram_status = CheckStatus.INVALID.value
        ram_ok = False
        ram_reason = ram_invalid_reason
    elif (
        "peak_ram_mb" not in m
        or "max_ram_mb" not in t
        or ram_unmeasured_hint
        or ram_val is None
        or max_ram_val is None
    ):
        ram_status = CheckStatus.NOT_MEASURED.value
        ram_ok = False
        ram_reason = "missing peak_ram_mb or max_ram_mb"
    elif ram_val <= max_ram_val:
        ram_status = CheckStatus.PASS.value
        ram_ok = True
        ram_reason = "ok"
    else:
        ram_status = CheckStatus.FAIL.value
        ram_ok = False
        ram_reason = f"peak_ram_mb {ram_val} > max_ram_mb {max_ram_val}"

    # 3. Non-negative & prediction validity: min_pred >= thresholds["min_pred"] + all_preds_finite
    has_apf = "all_preds_finite" in m
    apf_invalid_reason = ""
    if has_apf:
        apf_raw = m["all_preds_finite"]
        if not isinstance(apf_raw, (bool, np.bool_)):
            apf_invalid_reason = f"invalid all_preds_finite type: {apf_raw!r}"
        elif not bool(apf_raw):
            apf_invalid_reason = "all_preds_finite is False"

    min_pred_val: float | None = None
    min_allowed_val: float | None = None
    pred_invalid_reason = ""
    if "min_pred" in m:
        ok_mp, parsed_mp = _parse_finite_float(m["min_pred"])
        if not ok_mp or parsed_mp is None:
            pred_invalid_reason = f"invalid min_pred: {m['min_pred']!r}"
        else:
            min_pred_val = parsed_mp
    if "min_pred" in t and not pred_invalid_reason:
        ok_ma, parsed_ma = _parse_finite_float(t["min_pred"])
        if not ok_ma or parsed_ma is None:
            pred_invalid_reason = f"invalid threshold min_pred: {t['min_pred']!r}"
        else:
            min_allowed_val = parsed_ma

    if apf_invalid_reason or pred_invalid_reason:
        non_neg_status = CheckStatus.INVALID.value
        pred_validity_status = CheckStatus.INVALID.value
        non_negative_ok = False
        combined_reason = apf_invalid_reason or pred_invalid_reason
        non_neg_reason = combined_reason
        pred_validity_reason = combined_reason
    elif (
        "min_pred" not in m
        or "min_pred" not in t
        or min_pred_val is None
        or min_allowed_val is None
    ):
        non_neg_status = CheckStatus.NOT_MEASURED.value
        pred_validity_status = CheckStatus.NOT_MEASURED.value
        non_negative_ok = False
        non_neg_reason = "missing min_pred in metrics or thresholds"
        pred_validity_reason = "missing min_pred or all_preds_finite"
    elif min_pred_val >= min_allowed_val:
        non_neg_status = CheckStatus.PASS.value
        non_negative_ok = True
        non_neg_reason = "ok"
        if has_apf:
            pred_validity_status = CheckStatus.PASS.value
            pred_validity_reason = "ok"
        else:
            pred_validity_status = CheckStatus.NOT_MEASURED.value
            pred_validity_reason = "all_preds_finite omitted"
    else:
        non_neg_status = CheckStatus.FAIL.value
        pred_validity_status = CheckStatus.FAIL.value
        non_negative_ok = False
        fail_msg = f"min_pred {min_pred_val} < threshold {min_allowed_val}"
        non_neg_reason = fail_msg
        pred_validity_reason = fail_msg

    # 4. Optional latency: p95_latency_ms (finite >= 0) <= max_latency_ms (finite > 0)
    latency_applicable = ("max_latency_ms" in t) or ("p95_latency_ms" in m)
    latency_ok_val: bool | None = None
    if not latency_applicable:
        latency_status = CheckStatus.NOT_APPLICABLE.value
        latency_reason = "latency threshold not configured"
    else:
        latency_hint = (
            str(m.get("latency_status", "")).strip().lower()
            if m.get("latency_status") is not None
            else ""
        )
        latency_unmeasured_hint = (
            "p95_latency_ms" in m
            and m["p95_latency_ms"] is None
            and latency_hint in _unmeasured_hints
        )
        lat_val: float | None = None
        max_lat_val: float | None = None
        lat_invalid_reason = ""
        if "p95_latency_ms" in m and not latency_unmeasured_hint:
            ok_lat, parsed_lat = _parse_finite_float(m["p95_latency_ms"])
            if not ok_lat or parsed_lat is None or parsed_lat < 0.0:
                lat_invalid_reason = f"invalid p95_latency_ms: {m['p95_latency_ms']!r}"
            else:
                lat_val = parsed_lat
        if "max_latency_ms" in t and not lat_invalid_reason:
            ok_ml, parsed_ml = _parse_finite_float(t["max_latency_ms"])
            if not ok_ml or parsed_ml is None or parsed_ml <= 0.0:
                lat_invalid_reason = f"invalid max_latency_ms: {t['max_latency_ms']!r}"
            else:
                max_lat_val = parsed_ml

        if lat_invalid_reason:
            latency_status = CheckStatus.INVALID.value
            latency_ok_val = False
            latency_reason = lat_invalid_reason
        elif (
            "p95_latency_ms" not in m
            or "max_latency_ms" not in t
            or latency_unmeasured_hint
            or lat_val is None
            or max_lat_val is None
        ):
            latency_status = CheckStatus.NOT_MEASURED.value
            latency_ok_val = False
            latency_reason = "missing p95_latency_ms or max_latency_ms"
        elif lat_val <= max_lat_val:
            latency_status = CheckStatus.PASS.value
            latency_ok_val = True
            latency_reason = "ok"
        else:
            latency_status = CheckStatus.FAIL.value
            latency_ok_val = False
            latency_reason = f"p95_latency_ms {lat_val} > max_latency_ms {max_lat_val}"

    active_statuses = [runtime_status, ram_status, non_neg_status]
    if latency_applicable:
        active_statuses.append(latency_status)

    if CheckStatus.INVALID.value in active_statuses:
        overall_status = CheckStatus.INVALID.value
    elif CheckStatus.FAIL.value in active_statuses:
        overall_status = CheckStatus.FAIL.value
    elif CheckStatus.NOT_MEASURED.value in active_statuses:
        overall_status = CheckStatus.NOT_MEASURED.value
    elif CheckStatus.NO_SAMPLES.value in active_statuses:
        overall_status = CheckStatus.NO_SAMPLES.value
    else:
        overall_status = CheckStatus.PASS.value

    statuses = {
        "runtime": runtime_status,
        "ram": ram_status,
        "non_negative": non_neg_status,
        "pred_validity": pred_validity_status,
        "latency": latency_status,
    }
    status_details = {
        "runtime": {"status": runtime_status, "ok": train_time_ok, "reason": runtime_reason},
        "ram": {"status": ram_status, "ok": ram_ok, "reason": ram_reason},
        "non_negative": {
            "status": non_neg_status,
            "ok": non_negative_ok,
            "reason": non_neg_reason,
        },
        "pred_validity": {
            "status": pred_validity_status,
            "ok": pred_validity_status == CheckStatus.PASS.value,
            "reason": pred_validity_reason,
        },
        "latency": {
            "status": latency_status,
            "ok": latency_ok_val,
            "reason": latency_reason,
        },
    }

    results: dict[str, Any] = {
        "train_time_ok": train_time_ok,
        "ram_ok": ram_ok,
        "non_negative_ok": non_negative_ok,
    }
    if latency_applicable and latency_ok_val is not None:
        results["latency_ok"] = latency_ok_val

    results["all_passed"] = (
        train_time_ok is True
        and ram_ok is True
        and non_negative_ok is True
        and runtime_status == CheckStatus.PASS.value
        and ram_status == CheckStatus.PASS.value
        and non_neg_status == CheckStatus.PASS.value
        and (
            not latency_applicable
            or (latency_ok_val is True and latency_status == CheckStatus.PASS.value)
        )
    )
    results["overall_status"] = overall_status
    results["statuses"] = statuses
    results["status_details"] = status_details
    return results


def generate_error_analysis_template(
    error_df: pd.DataFrame,
    n_samples: int = 100,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Lấy mẫu lỗi tất định và gắn 5 cột phân loại nguyên nhân lỗi chuẩn M5.

    Tham số:
        error_df: DataFrame chứa các dòng dự báo kèm sai số để rà soát thủ công.
        n_samples: Số mẫu lỗi tối đa cần lấy (mặc định `100` mẫu cho phân tích lỗi Giai đoạn 5).
        seed: Hạt giống ngẫu nhiên đảm bảo tái lập bộ mẫu.

    Trả về:
        Bản sao DataFrame đã lấy mẫu, kèm 5 cột boolean phân loại lỗi và cột `notes`.

    Ngoại lệ:
        ValueError: Nếu `n_samples < 1`.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    sample_size = min(n_samples, len(error_df))
    sampled = (
        error_df.sample(n=sample_size, random_state=seed).copy()
        if sample_size > 0
        else error_df.copy()
    )
    # 5 nhóm nguyên nhân lỗi chính của M5 phục vụ ước lượng cận trên cải thiện (error analysis).
    taxonomy_cols = (
        "stockout_zero_inflation",
        "promo_price_spike",
        "holiday_event_shift",
        "cold_start_new_item",
        "outlier_bulk_order",
    )
    for col in taxonomy_cols:
        sampled[col] = False
    sampled["notes"] = ""
    return sampled


def run_evaluation(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> None:
    """Điểm vào được bảo vệ cho bước đánh giá Giai đoạn 5.

    Tham số:
        config: Cấu hình chạy đánh giá (chưa kích hoạt trước khi qua Gate 0–4).
        paths: Đường dẫn thư mục dự án (chưa kích hoạt trước khi qua Gate 0–4).

    Ngoại lệ:
        NotImplementedError: Luôn được ném cho đến khi Giai đoạn 0–4 được phê duyệt.
    """
    # Chặn chạy sớm để giữ nguyên tính toàn vẹn trước khi hoàn tất Gate 0–4.
    _ = config, paths
    raise NotImplementedError(
        "Stage 5 evaluation execution is disabled prior to Gate 0–4 approval."
    )


if __name__ == "__main__":
    run_evaluation()
