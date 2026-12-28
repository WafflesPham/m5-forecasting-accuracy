"""Các bộ biến đổi đặc trưng scikit-learn không rò rỉ dùng chung cho huấn luyện và serving.

Nằm giữa nút `data` và `train`/`evaluate` trong DAG `data -> train -> evaluate` (GĐ 2–4).
Do TV1 (Data Engineering, EDA & Anti-Leakage Lead) phụ trách theo kế hoạch nhóm.
Thực thi chống rò rỉ `L1.2` (LOO trong fold), `L2` (không dùng `sales` tạo `is_released`),
`L3.1` (`lag >= 28` cho dự báo trực tiếp 28 ngày) và `L3.2` (`groupby("id")` trước `shift`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import M5_FORECAST_HORIZON


class CausalLagRollingTransformer(BaseEstimator, TransformerMixin):
    """Tính đặc trưng `lag` và thống kê cuộn nhân quả dịch chặt tối thiểu `min_lag`.

    Chống rò rỉ tương lai `L3.1` cho dự báo trực tiếp 28 ngày bằng cách từ chối mọi
    `lag < min_lag` và dịch mục tiêu trước khi tính trung bình/độ lệch chuẩn cuộn.
    Đồng thời nhóm theo `group_cols` (`L3.2`) để tránh lan truyền chéo giữa các chuỗi SKU.
    """

    def __init__(
        self,
        lags: tuple[int, ...] = (28, 35, 42, 56),
        rolling_windows: tuple[int, ...] = (7, 28),
        min_lag: int = M5_FORECAST_HORIZON,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo cấu hình `lag`, cửa sổ cuộn và ràng buộc nhân quả `min_lag`."""
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.min_lag = min_lag
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _validate_params(self) -> None:
        """Kiểm tra tính hợp lệ của `min_lag`, danh sách `lags` và `rolling_windows`.

        Ngoại lệ:
            ValueError: Nếu `min_lag < 1`, `lags` rỗng, có `lag < min_lag` (vi phạm `L3.1`),
                hoặc có cửa sổ cuộn `< 1`.
        """
        if self.min_lag < 1:
            raise ValueError(f"min_lag must be >= 1, got {self.min_lag}")
        if not self.lags:
            raise ValueError("lags must not be empty")
        if min(self.lags) < self.min_lag:
            raise ValueError(
                f"Causal violation: min(lags)={min(self.lags)} < min_lag={self.min_lag}"
            )
        if any(w < 1 for w in self.rolling_windows):
            raise ValueError("All rolling_windows must be >= 1")

    def _required_history_len(self) -> int:
        """Tính số bước lịch sử cần lưu theo từng chuỗi từ `lags`, `min_lag`, `rolling_windows`."""
        max_lag_lookback = max(self.lags)
        max_roll_lookback = (
            self.min_lag + max(self.rolling_windows) - 1
            if self.rolling_windows
            else self.min_lag
        )
        return int(max(max_lag_lookback, max_roll_lookback))

    def _check_no_duplicate_keys(self, df: pd.DataFrame, stage: str) -> None:
        """Từ chối khóa `(group_cols, time_col)` trùng để tránh phép dịch phụ thuộc thứ tự dòng."""
        key_cols = [*self.group_cols, self.time_col]
        if df.duplicated(subset=key_cols).any():
            raise ValueError(
                f"Duplicate ({', '.join(key_cols)}) keys detected in "
                f"CausalLagRollingTransformer.{stage}; each group/time point must be unique."
            )

    def fit(self, X: pd.DataFrame, y: Any = None) -> CausalLagRollingTransformer:
        """Kiểm tra ràng buộc `lag` nhân quả và lưu đuôi lịch sử cần thiết theo từng chuỗi.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa `group_cols`, `time_col` và `target_col`.
            y: Tham số tương thích chuẩn scikit-learn (không sử dụng).

        Trả về:
            Chính đối tượng đã lưu `history_df_`, `history_len_` và `is_fitted_ = True`.

        Ngoại lệ:
            ValueError: Nếu vi phạm tham số nhân quả, thiếu cột bắt buộc hoặc trùng khóa thời gian.
        """
        _ = y
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")
        self._check_no_duplicate_keys(X, stage="fit")

        history_len = self._required_history_len()
        self.history_len_: int = history_len

        if len(X) == 0:
            self.history_df_ = X[required].iloc[:0].copy().reset_index(drop=True)
        else:
            sort_cols = [*self.group_cols, self.time_col]
            sorted_hist = X[required].sort_values(sort_cols, kind="mergesort")
            self.history_df_ = (
                sorted_hist.groupby(
                    list(self.group_cols), sort=False, group_keys=False, observed=True
                )
                .tail(history_len)
                .reset_index(drop=True)
            )
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Bổ sung cột `lag` và `roll_mean`/`roll_std` nhân quả, nối lịch sử khi tách riêng.

        Nếu `X` bắt đầu sau đuôi lịch sử đã fit, phần lịch sử có `time_col < min(X[time_col])`
        của từng chuỗi sẽ được ghép phía trước trước khi tính lag/rolling, sau đó chỉ trả lại
        đúng các dòng của `X` với thứ tự và index gốc (không nhân đôi biên, không thay đổi state).

        Tham số:
            X: Bảng dữ liệu đầu vào chứa `group_cols`, `time_col` (cột `target_col` tùy chọn khi
                biến đổi dữ liệu tương lai chưa có nhãn).

        Trả về:
            Bản sao `DataFrame` đã thêm đặc trưng `lag_*`, `roll_mean_*`, `roll_std_*`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
            ValueError: Nếu tham số không hợp lệ, thiếu cột bắt buộc hoặc trùng khóa thời gian.
        """
        check_is_fitted(self, ["is_fitted_", "history_df_", "history_len_"])
        self._validate_params()
        required = [*self.group_cols, self.time_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

        feat_cols: list[str] = [f"lag_{lag}" for lag in self.lags]
        for window in self.rolling_windows:
            feat_cols.append(f"roll_mean_{window}")
            feat_cols.append(f"roll_std_{window}")

        out = X.copy()
        if len(out) == 0:
            for col in feat_cols:
                out[col] = pd.Series(dtype=np.float64, index=out.index)
            return out

        self._check_no_duplicate_keys(X, stage="transform")

        # Chuẩn bị bảng làm việc gọn cho input (hỗ trợ cả trường hợp không có cột target_col).
        input_work = X[required].copy().reset_index(drop=True)
        if self.target_col in X.columns:
            input_work["__target__"] = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            input_work["__target__"] = np.nan
        input_work["__orig_pos__"] = np.arange(len(X), dtype=np.int64)

        # Nối lịch sử từ fit có time_col < min_t_in_X[group] để tránh nhân đôi khi transform(train)
        # hoặc khi caller đã ghép sẵn một phần lịch sử với kỳ dự báo. Nếu input có dòng chồng lấn
        # thời gian với lịch sử nhưng thiếu target (NaN), điền lại giá trị đã biết từ history_df_.
        frames_to_concat: list[pd.DataFrame] = []
        if len(self.history_df_) > 0:
            group_list = list(self.group_cols)
            if input_work["__target__"].isna().any():
                hist_lookup = self.history_df_[
                    [*group_list, self.time_col, self.target_col]
                ].rename(columns={self.target_col: "__hist_target__"})
                input_filled = input_work.merge(
                    hist_lookup, on=[*group_list, self.time_col], how="left"
                )
                input_work["__target__"] = input_filled["__target__"].fillna(
                    input_filled["__hist_target__"]
                )

            min_t_df = (
                input_work.groupby(group_list, sort=False, observed=True)[self.time_col]
                .min()
                .rename("__min_t__")
                .reset_index()
            )
            hist_merged = self.history_df_.merge(min_t_df, on=group_list, how="inner")
            keep_mask = hist_merged[self.time_col] < hist_merged["__min_t__"]
            # Bỏ lịch sử quá cũ vượt quá history_len_ trước min_t để tránh trải lưới gây tốn RAM
            # khi tồn tại khoảng trống cực lớn giữa lịch sử và input.
            if pd.api.types.is_integer_dtype(hist_merged[self.time_col]):
                keep_mask = keep_mask & (
                    (hist_merged["__min_t__"] - hist_merged[self.time_col]) <= self.history_len_
                )
            elif pd.api.types.is_datetime64_any_dtype(hist_merged[self.time_col]):
                td = hist_merged["__min_t__"] - hist_merged[self.time_col]
                if len(td) > 0 and (td % pd.Timedelta(days=1) == pd.Timedelta(0)).all():
                    keep_mask = keep_mask & (td <= pd.Timedelta(days=self.history_len_))
            hist_kept = hist_merged[keep_mask]
            if len(hist_kept) > 0:
                hist_work = hist_kept[required].copy().reset_index(drop=True)
                hist_work["__target__"] = hist_kept[self.target_col].to_numpy(dtype=np.float64)
                hist_work["__orig_pos__"] = np.int64(-1)
                frames_to_concat.append(hist_work)
        frames_to_concat.append(input_work)

        sort_cols = [*self.group_cols, self.time_col]
        combined = pd.concat(frames_to_concat, ignore_index=True).sort_values(
            sort_cols, kind="mergesort"
        )

        # Nếu time_col là số nguyên hoặc datetime theo ngày và có khoảng trống ngày, trải lại lưới
        # ngày liên tục để `shift(lag)` đúng theo đơn vị thời gian thực (không dịch nhầm hàng kề).
        is_int_time = pd.api.types.is_integer_dtype(combined[self.time_col])
        is_dt_time = pd.api.types.is_datetime64_any_dtype(combined[self.time_col])
        if is_int_time or is_dt_time:
            g_keys_check = [combined[col] for col in self.group_cols]
            t_diffs = (
                combined[self.time_col]
                .groupby(g_keys_check, sort=False, observed=True)
                .diff()
                .dropna()
            )
            need_int_grid = is_int_time and len(t_diffs) > 0 and bool((t_diffs != 1).any())
            need_dt_grid = (
                is_dt_time
                and len(t_diffs) > 0
                and bool((t_diffs % pd.Timedelta(days=1) == pd.Timedelta(0)).all())
                and bool((t_diffs > pd.Timedelta(days=1)).any())
            )
            if need_int_grid or need_dt_grid:
                reindexed_parts: list[pd.DataFrame] = []
                for g_vals, grp in combined.groupby(
                    list(self.group_cols), sort=False, observed=True
                ):
                    if need_int_grid:
                        t_min = int(grp[self.time_col].min())
                        t_max = int(grp[self.time_col].max())
                        grid_vals: Any = np.arange(t_min, t_max + 1, dtype=np.int64)
                    else:
                        grid_vals = pd.date_range(
                            grp[self.time_col].min(), grp[self.time_col].max(), freq="D"
                        )
                    full_grid = pd.DataFrame({self.time_col: grid_vals})
                    if len(self.group_cols) == 1:
                        g_tuple = (g_vals[0] if isinstance(g_vals, tuple) else g_vals,)
                    else:
                        g_tuple = tuple(g_vals)
                    for col_name, g_val in zip(self.group_cols, g_tuple):
                        full_grid[col_name] = g_val
                    merged_g = full_grid.merge(
                        grp[[self.time_col, "__target__", "__orig_pos__"]],
                        on=self.time_col,
                        how="left",
                    )
                    merged_g["__orig_pos__"] = merged_g["__orig_pos__"].fillna(-1).astype(np.int64)
                    reindexed_parts.append(merged_g)
                combined = pd.concat(reindexed_parts, ignore_index=True)

        # Bắt buộc groupby theo định danh chuỗi trước khi shift để chống rò rỉ chéo (L3.2).
        group_keys = [combined[col] for col in self.group_cols]
        grouped_target = combined["__target__"].groupby(group_keys, sort=False, observed=True)

        for lag in self.lags:
            combined[f"lag_{lag}"] = grouped_target.shift(lag)

        # Dịch trước min_lag rồi mới rolling để thống kê chỉ nhìn từ t - min_lag về trước (L3.1).
        base_shifted = grouped_target.shift(self.min_lag)
        shifted_grouped = base_shifted.groupby(group_keys, sort=False, observed=True)
        for window in self.rolling_windows:
            rolled = shifted_grouped.rolling(window=window, min_periods=1)
            combined[f"roll_mean_{window}"] = rolled.mean().reset_index(
                level=list(range(len(self.group_cols))), drop=True
            )
            # Dùng ddof=0 và fillna(0.0) vì cửa sổ 1 phần tử có std không xác định.
            combined[f"roll_std_{window}"] = (
                rolled.std(ddof=0)
                .reset_index(level=list(range(len(self.group_cols))), drop=True)
                .fillna(0.0)
            )

        # Chỉ giữ lại các dòng thuộc input `X` và khôi phục đúng thứ tự dòng & index gốc.
        input_only = combined[combined["__orig_pos__"] >= 0].sort_values(
            "__orig_pos__", kind="mergesort"
        )
        for col in feat_cols:
            out[col] = input_only[col].to_numpy(dtype=np.float64)
        out.index = X.index
        return out


class InFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Bộ mã hóa mục tiêu có làm mượt không rò rỉ với Leave-One-Out (LOO) khi `fit_transform`.

    Chỉ fit thống kê nhóm trên phần huấn luyện của từng `fold`. Ở `fit_transform`, áp dụng
    LOO để dòng train không tự rò rỉ nhãn của chính nó (`L1.2`). Ở `transform`, ánh xạ an toàn
    ngay cả khi không có cột `target_col` (tập Val/Test/Serving).
    """

    def __init__(
        self,
        group_cols: tuple[str, ...] = ("item_id", "store_id"),
        target_col: str = "sales",
        smoothing: float = 10.0,
        output_col: str = "te_sales",
    ) -> None:
        """Khởi tạo cột nhóm, cột mục tiêu, hệ số làm mượt và tên cột đầu ra."""
        self.group_cols = group_cols
        self.target_col = target_col
        self.smoothing = smoothing
        self.output_col = output_col

    def _resolve_target(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None,
    ) -> np.ndarray:
        """Trích xuất mảng mục tiêu `float64` từ `y` hoặc từ cột `target_col` của `X`.

        Tham số:
            X: Bảng đặc trưng đầu vào.
            y: Nhãn mục tiêu tùy chọn; ưu tiên dùng `y` nếu được truyền vào.

        Trả về:
            Mảng NumPy 1D kiểu `float64` có cùng độ dài với `X`.

        Ngoại lệ:
            ValueError: Nếu lệch độ dài `y`/`X` hoặc không tìm thấy cột mục tiêu.
        """
        if y is not None:
            arr = np.asarray(y, dtype=np.float64)
            if len(arr) != len(X):
                raise ValueError(f"y length ({len(arr)}) != X length ({len(X)})")
            return arr
        if self.target_col in X.columns:
            return X[self.target_col].to_numpy(dtype=np.float64)
        raise ValueError(
            f"Target must be supplied via `y` or column `{self.target_col}` in X"
        )

    def _group_key_series(self, X: pd.DataFrame) -> pd.Series:
        """Tạo `Series` khóa nhóm dạng chuỗi đơn hoặc tuple chuỗi từ `group_cols`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nhóm bắt buộc nào trong `X`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].astype(str)
        return pd.Series(
            list(zip(*(X[col].astype(str) for col in self.group_cols))),
            index=X.index,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> InFoldTargetEncoder:
        """Fit trung bình toàn cục và thống kê nhóm làm mượt chỉ trên dữ liệu huấn luyện.

        Tham số:
            X: Bảng đặc trưng của fold huấn luyện.
            y: Nhãn doanh số của fold huấn luyện (tùy chọn nếu đã có `target_col` trong `X`).

        Trả về:
            Chính đối tượng đã học `global_mean_` và `encoding_map_`.

        Ngoại lệ:
            ValueError: Nếu `smoothing < 0` hoặc `X` rỗng.
        """
        if self.smoothing < 0:
            raise ValueError(f"smoothing must be >= 0, got {self.smoothing}")
        if len(X) == 0:
            raise ValueError("Cannot fit InFoldTargetEncoder on an empty DataFrame")

        target = self._resolve_target(X, y)
        keys = self._group_key_series(X)

        self.global_mean_: float = float(np.mean(target))
        stats_df = pd.DataFrame({"__key__": keys.to_numpy(), "__y__": target})
        grouped = stats_df.groupby("__key__", sort=False)["__y__"].agg(["sum", "count"])

        self.group_sums_: dict[Any, float] = grouped["sum"].to_dict()
        self.group_counts_: dict[Any, int] = grouped["count"].astype(int).to_dict()
        # Làm mượt m-estimate kéo các nhóm ít mẫu về trung bình toàn cục để giảm phương sai.
        denom = grouped["count"] + self.smoothing
        encoded = np.where(
            denom > 0,
            (grouped["sum"] + self.smoothing * self.global_mean_) / denom,
            self.global_mean_,
        )
        self.encoding_map_: dict[Any, float] = dict(zip(grouped.index, encoded))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mã hóa nhóm bằng thống kê train đã fit; nhóm mới nhận giá trị `global_mean_`.

        Tham số:
            X: Bảng dữ liệu cần mã hóa (Val/Test/Serving).

        Trả về:
            Bản sao `DataFrame` đã bổ sung cột `output_col`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
        """
        check_is_fitted(self, ["global_mean_", "encoding_map_"])
        keys = self._group_key_series(X)
        out = X.copy()
        # Nhóm chưa xuất hiện ở Train được gán global_mean_ để tránh NaN khi suy luận.
        out[self.output_col] = keys.map(self.encoding_map_).fillna(self.global_mean_).astype(float)
        return out

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Fit thống kê đầy đủ cho Val/Serving nhưng trả về đặc trưng LOO cho tập Train.

        Tham số:
            X: Bảng đặc trưng của fold huấn luyện.
            y: Nhãn doanh số tương ứng (tùy chọn nếu đã có `target_col` trong `X`).

        Trả về:
            Bản sao `DataFrame` có cột `output_col` tính theo công thức Leave-One-Out.
        """
        self.fit(X, y)
        target = self._resolve_target(X, y)
        keys = self._group_key_series(X)

        sums = keys.map(self.group_sums_).to_numpy(dtype=np.float64)
        counts = keys.map(self.group_counts_).to_numpy(dtype=np.float64)

        # Trừ chính y_i khỏi CẢ thống kê nhóm lẫn prior toàn cục mu[-i] (TV2-P03-08 / L1.2).
        n_rows = len(target)
        if n_rows <= 1:
            # Với N = 1 không còn dòng nào khác nên dùng hằng số dự phòng 0.0 độc lập với nhãn y[0].
            loo_values = np.zeros(n_rows, dtype=np.float64)
        else:
            total_sum = float(np.sum(target))
            mu_minus_i = (total_sum - target) / float(n_rows - 1)
            loo_counts = counts - 1.0
            loo_sums = sums - target
            denom = loo_counts + self.smoothing

            # Nhóm singleton (counts <= 1) hoặc mẫu số <= 0 lùi về mu_minus_i (không chứa y_i).
            invalid_mask = (counts <= 1.0) | (denom <= 0.0)
            safe_denom = np.where(invalid_mask, 1.0, denom)
            loo_values = np.where(
                invalid_mask,
                mu_minus_i,
                (loo_sums + self.smoothing * mu_minus_i) / safe_denom,
            )

        out = X.copy()
        out[self.output_col] = loo_values.astype(float)
        return out


class PriceCalendarTransformer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng lịch chu kỳ xác định và động lượng giá nhân quả (không chạm `sales`).

    Hoàn toàn phi trạng thái (stateless) nên dùng an toàn giữa Training và Serving (`L2`).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> PriceCalendarTransformer:
        """Đánh dấu transformer sẵn sàng mà không học tham số từ dữ liệu."""
        _ = X, y
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Tính mã hóa chu kỳ cho `wday`/`month` và động lượng giá không dùng `sales`.

        Tham số:
            X: Bảng dữ liệu có thể chứa các cột `wday`, `month`, `sell_price`.

        Trả về:
            Bản sao `DataFrame` đã thêm các cột `*_sin`, `*_cos`, `price_rel_to_hist`,
            `price_momentum` (giữ nguyên thứ tự dòng gốc).

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
        """
        check_is_fitted(self)
        out = X.copy()

        # Mã hóa sin/cos giữ tính liên tục vòng tròn (Chủ nhật sát thứ Hai, tháng 12 sát tháng 1).
        if "wday" in out.columns:
            angle = 2.0 * np.pi * (out["wday"].to_numpy(dtype=np.float64) - 1.0) / 7.0
            out["wday_sin"] = np.sin(angle)
            out["wday_cos"] = np.cos(angle)

        if "month" in out.columns:
            angle = 2.0 * np.pi * (out["month"].to_numpy(dtype=np.float64) - 1.0) / 12.0
            out["month_sin"] = np.sin(angle)
            out["month_cos"] = np.cos(angle)

        if "sell_price" in out.columns:
            out["__orig_pos__"] = np.arange(len(out), dtype=np.int64)
            group_cols: list[str] = []
            if "store_id" in out.columns and "item_id" in out.columns:
                group_cols = ["store_id", "item_id"]
            elif "id" in out.columns:
                group_cols = ["id"]

            time_cols = [c for c in ("d_num", "wm_yr_wk") if c in out.columns]
            sort_cols = [*group_cols, *time_cols]
            # Dùng mergesort + expanding/shift(1) để động lượng giá nhân quả và xác định.
            sorted_df = out.sort_values(sort_cols, kind="mergesort") if sort_cols else out.copy()

            prices = sorted_df["sell_price"].astype(np.float64)
            if group_cols:
                group_keys = [sorted_df[c] for c in group_cols]
                grouped = prices.groupby(group_keys, sort=False)
                hist_mean = grouped.expanding(min_periods=1).mean().reset_index(
                    level=list(range(len(group_cols))), drop=True
                )
                prev_price = grouped.shift(1)
            else:
                hist_mean = prices.expanding(min_periods=1).mean()
                prev_price = prices.shift(1)

            # Thay giá 0 bằng NaN rồi fillna(0.0) để tránh chia cho 0 hoặc lỗi dòng đầu tiên.
            sorted_df["price_rel_to_hist"] = (
                prices / hist_mean.replace(0.0, np.nan) - 1.0
            ).fillna(0.0)
            sorted_df["price_momentum"] = (
                (prices - prev_price) / prev_price.replace(0.0, np.nan)
            ).fillna(0.0)

            out = sorted_df.sort_values("__orig_pos__", kind="mergesort").drop(
                columns=["__orig_pos__"]
            )
            out.index = X.index

        return out


class StructuralZeroTransformer(BaseEstimator, TransformerMixin):
    """Tạo cờ mở bán nhân quả `is_released` và cột chẩn đoán tùy chọn `is_structural_zero`.

    Học tuần mở bán đầu tiên `first_wm_yr_wk` của từng cặp `(store_id, item_id)` từ
    `release_df` hoặc các dòng train có `sell_price > 0`. Khi `transform()`, cờ
    `is_released` chỉ phụ thuộc `wm_yr_wk >= first_wm_yr_wk` (cặp mới gán `0`), hoàn toàn
    không chạm vào `sales` nên an toàn trước rò rỉ `L2`.
    """

    def __init__(
        self,
        release_df: pd.DataFrame | None = None,
        include_diagnostic_col: bool = False,
        store_col: str = "store_id",
        item_col: str = "item_id",
        week_col: str = "wm_yr_wk",
        price_col: str = "sell_price",
        sales_col: str = "sales",
    ) -> None:
        """Khởi tạo nguồn bảng tuần mở bán, chế độ cột chẩn đoán và tên các cột."""
        self.release_df = release_df
        self.include_diagnostic_col = include_diagnostic_col
        self.store_col = store_col
        self.item_col = item_col
        self.week_col = week_col
        self.price_col = price_col
        self.sales_col = sales_col

    def _validate_input_columns(self, X: pd.DataFrame) -> None:
        """Kiểm tra `X` có đủ cột cửa hàng, sản phẩm và tuần bắt buộc hay không.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `store_col`, `item_col`, `week_col`.
        """
        required = (self.store_col, self.item_col, self.week_col)
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
        release_df: pd.DataFrame | None = None,
    ) -> StructuralZeroTransformer:
        """Học `first_wm_yr_wk` cho từng cặp `(store_id, item_id)` mà không đọc `sales`.

        Tham số:
            X: Bảng dữ liệu huấn luyện (dùng khi không truyền `release_df`).
            y: Tham số tương thích chuẩn scikit-learn (không sử dụng).
            release_df: Bảng tuần mở bán tham chiếu tùy chọn (ưu tiên hơn `self.release_df`).

        Trả về:
            Chính đối tượng đã lưu ánh xạ `release_week_map_`.

        Ngoại lệ:
            ValueError: Nếu thiếu cột bắt buộc hoặc không có cả `release_df` lẫn `sell_price`.
        """
        _ = y
        self._validate_input_columns(X)

        # Ưu tiên release_df (học từ Train/sell_prices); dự phòng dùng sell_price > 0 (chống L2).
        source_df = release_df if release_df is not None else self.release_df
        if source_df is not None:
            for col in (self.store_col, self.item_col):
                if col not in source_df.columns:
                    raise ValueError(f"release_df missing required column: {col!r}")
            wk_col = "first_wm_yr_wk" if "first_wm_yr_wk" in source_df.columns else self.week_col
            if wk_col not in source_df.columns:
                raise ValueError(
                    f"release_df must contain 'first_wm_yr_wk' or {self.week_col!r}"
                )
            valid_rel = source_df[[self.store_col, self.item_col, wk_col]].dropna(subset=[wk_col])
            grouped = valid_rel.groupby(
                [valid_rel[self.store_col].astype(str), valid_rel[self.item_col].astype(str)],
                sort=False,
            )[wk_col].min()
        elif self.price_col in X.columns:
            priced_mask = X[self.price_col].notna() & (
                X[self.price_col].astype(np.float64) > 0.0
            )
            valid_rows = X.loc[priced_mask, [self.store_col, self.item_col, self.week_col]]
            grouped = valid_rows.groupby(
                [valid_rows[self.store_col].astype(str), valid_rows[self.item_col].astype(str)],
                sort=False,
            )[self.week_col].min()
        else:
            raise ValueError(
                "StructuralZeroTransformer.fit requires either `release_df` or a positive "
                f"`{self.price_col}` column in X"
            )

        self.release_week_map_: dict[tuple[str, str], int] = {
            (str(k[0]), str(k[1])): int(v) for k, v in grouped.items()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Gắn cờ `is_released` nhân quả (và `is_structural_zero` nếu bật chẩn đoán).

        Tham số:
            X: Bảng dữ liệu cần gán cờ mở bán.

        Trả về:
            Bản sao `DataFrame` có cột `is_released` (và `is_structural_zero` khi được bật).

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
            ValueError: Nếu thiếu cột cửa hàng, sản phẩm hoặc tuần.
        """
        check_is_fitted(self, ["release_week_map_"])
        self._validate_input_columns(X)

        out = X.copy()
        keys = zip(out[self.store_col].astype(str), out[self.item_col].astype(str))
        # Cặp (store, item) chưa từng xuất hiện mang mã -1 nên is_released = 0 (an toàn OOD).
        first_weeks = np.array(
            [self.release_week_map_.get(key, -1) for key in keys],
            dtype=np.int64,
        )
        obs_weeks = out[self.week_col].to_numpy(dtype=np.int64)
        is_released = ((first_weeks >= 0) & (obs_weeks >= first_weeks)).astype(np.int8)
        out["is_released"] = is_released

        # Chỉ tạo is_structural_zero để phân tích/lọc train; tuyệt đối không dùng làm feature.
        if self.include_diagnostic_col and self.sales_col in out.columns:
            sales_vals = out[self.sales_col].to_numpy(dtype=np.float64)
            out["is_structural_zero"] = ((is_released == 0) & (sales_vals == 0.0)).astype(np.int8)

        return out


def build_feature_pipeline(config: dict[str, Any] | None = None) -> Pipeline:
    """Xây dựng scikit-learn `Pipeline` đặc trưng dùng chung cho huấn luyện và serving.

    Giúp ngăn chặn Training-Serving Skew bằng cách tái sử dụng cùng thứ tự biến đổi.

    Tham số:
        config: Từ điển cấu hình YAML (đọc mục `features` và `data`). Nếu `None` dùng mặc định.

    Trả về:
        Đối tượng `sklearn.pipeline.Pipeline` gồm các bước lịch/giá, lag nhân quả,
        target encoding trong fold và (tùy chọn) cờ số 0 cấu trúc.
    """
    feat_cfg = (config or {}).get("features", {})
    te_cfg = feat_cfg.get("target_encoding", {})

    lags = tuple(feat_cfg.get("lags", (28, 35, 42, 56)))
    rolling_windows = tuple(feat_cfg.get("rolling_windows", (7, 28)))
    min_lag = int(feat_cfg.get("min_lag", M5_FORECAST_HORIZON))
    group_cols = tuple((config or {}).get("data", {}).get("group_cols", ("id",)))
    time_col = str((config or {}).get("data", {}).get("time_col", "d_num"))
    target_col = str((config or {}).get("data", {}).get("target_col", "sales"))

    te_groups = tuple(te_cfg.get("group_cols", ("item_id", "store_id")))
    te_smoothing = float(te_cfg.get("smoothing", 10.0))
    te_output = str(te_cfg.get("output_col", "te_sales"))

    # Thứ tự bước: lịch/giá phi trạng thái -> lag/rolling nhân quả -> TE LOO trong fold.
    steps: list[tuple[str, Any]] = [
        ("price_calendar", PriceCalendarTransformer()),
        (
            "causal_lag_rolling",
            CausalLagRollingTransformer(
                lags=lags,
                rolling_windows=rolling_windows,
                min_lag=min_lag,
                group_cols=group_cols,
                time_col=time_col,
                target_col=target_col,
            ),
        ),
        (
            "in_fold_target_encoder",
            InFoldTargetEncoder(
                group_cols=te_groups,
                target_col=target_col,
                smoothing=te_smoothing,
                output_col=te_output,
            ),
        ),
    ]
    # Chỉ bật cờ `is_released` qua config để phục vụ thử nghiệm đối chứng E02.
    if bool(feat_cfg.get("include_structural_zero_flag", False)):
        steps.append(("structural_zero", StructuralZeroTransformer()))

    return Pipeline(steps=steps)
