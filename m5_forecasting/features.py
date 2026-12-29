"""Các bộ biến đổi đặc trưng scikit-learn không rò rỉ dùng chung cho huấn luyện và serving.

Nằm giữa nút `data` và `train`/`evaluate` trong DAG `data -> train -> evaluate` (GĐ 2–4).
Do TV1 (Data Engineering, EDA & Anti-Leakage Lead) phụ trách theo kế hoạch nhóm.
Thực thi chống rò rỉ `L1.2` (LOO trong fold), `L2` (không dùng `sales` tạo `is_released`),
`L3.1` (`lag >= 28` cho dự báo trực tiếp 28 ngày) và `L3.2` (`groupby("id")` trước `shift`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

    def _validate_group_keys(self, df: pd.DataFrame, stage: str) -> None:
        """Từ chối giá trị thiếu trong `group_cols` để tránh mất dòng hoặc lệch chiều dài."""
        null_cols = [col for col in self.group_cols if df[col].isna().any()]
        if null_cols:
            raise ValueError(
                f"Missing values detected in group column(s) {null_cols} in "
                f"CausalLagRollingTransformer.{stage}; group keys must not be null."
            )

    def _normalize_time_series(
        self, s: pd.Series, stage: str
    ) -> tuple[np.ndarray, str | None]:
        """Chuẩn hóa `time_col` sang tọa độ ngày `int64` và xác thực miền/kiểu hợp lệ."""
        if s.isna().any():
            raise ValueError(
                f"Missing/NaT values detected in time_col '{self.time_col}' in "
                f"CausalLagRollingTransformer.{stage}."
            )
        if pd.api.types.is_bool_dtype(s):
            raise ValueError(
                f"Boolean time_col '{self.time_col}' is not supported in "
                f"CausalLagRollingTransformer.{stage}."
            )
        if len(s) == 0:
            if pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
                return np.empty(0, dtype=np.int64), "int"
            if pd.api.types.is_datetime64_any_dtype(s):
                if s.dt.tz is not None:
                    raise ValueError(
                        f"Timezone-aware datetime64 in time_col '{self.time_col}' is not "
                        f"supported in CausalLagRollingTransformer.{stage}."
                    )
                return np.empty(0, dtype=np.int64), "datetime"
            if s.dtype == object:
                return np.empty(0, dtype=np.int64), None
            raise ValueError(
                f"Unsupported time_col '{self.time_col}' dtype '{s.dtype}' in "
                f"CausalLagRollingTransformer.{stage}."
            )

        if pd.api.types.is_integer_dtype(s):
            if (
                pd.api.types.is_unsigned_integer_dtype(s)
                and int(s.max()) > np.iinfo(np.int64).max
            ):
                raise ValueError(
                    f"Integer overflow in time_col '{self.time_col}' in "
                    f"CausalLagRollingTransformer.{stage}."
                )
            return s.to_numpy(dtype=np.int64), "int"

        if pd.api.types.is_float_dtype(s):
            arr = s.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"Non-finite values (NaN/inf) detected in time_col '{self.time_col}' in "
                    f"CausalLagRollingTransformer.{stage}."
                )
            if not np.all(np.floor(arr) == arr):
                raise ValueError(
                    f"Fractional values detected in time_col '{self.time_col}' in "
                    f"CausalLagRollingTransformer.{stage}; time coordinates must be whole integers."
                )
            max_exact_float_int = float(1 << 53)
            if (
                float(np.min(arr)) < -max_exact_float_int
                or float(np.max(arr)) > max_exact_float_int
            ):
                raise ValueError(
                    f"Float time_col '{self.time_col}' exceeds exact integer precision (2**53) in "
                    f"CausalLagRollingTransformer.{stage}."
                )
            return arr.astype(np.int64), "int"

        if pd.api.types.is_datetime64_any_dtype(s):
            if s.dt.tz is not None:
                raise ValueError(
                    f"Timezone-aware datetime64 in time_col '{self.time_col}' is not "
                    f"supported in CausalLagRollingTransformer.{stage}."
                )
            day_floor = s.dt.floor("D")
            if not bool((s == day_floor).all()):
                raise ValueError(
                    f"Non-daily datetime64 timestamps detected in time_col '{self.time_col}' in "
                    f"CausalLagRollingTransformer.{stage}; timestamps must align to whole days."
                )
            day_int = day_floor.to_numpy(dtype="datetime64[D]").astype(np.int64)
            return day_int, "datetime"

        raise ValueError(
            f"Unsupported time_col '{self.time_col}' dtype '{s.dtype}' in "
            f"CausalLagRollingTransformer.{stage}; expected integer, integral float, "
            "or daily datetime64."
        )

    def _check_no_duplicate_keys(self, df: pd.DataFrame, time_key: str, stage: str) -> None:
        """Từ chối khóa `(group_cols, time_col)` trùng sau chuẩn hóa để tránh lệch thứ tự."""
        key_cols = [*self.group_cols, time_key]
        if df.duplicated(subset=key_cols).any():
            display_cols = ", ".join([*self.group_cols, self.time_col])
            raise ValueError(
                f"Duplicate ({display_cols}) keys detected in "
                f"CausalLagRollingTransformer.{stage}; each group/time point must be unique."
            )

    def fit(self, X: pd.DataFrame, y: Any = None) -> CausalLagRollingTransformer:
        """Kiểm tra ràng buộc `lag` nhân quả và lưu đuôi lịch sử cần thiết theo từng chuỗi.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa `group_cols`, `time_col` và `target_col`.
            y: Tham số tương thích chuẩn scikit-learn (không sử dụng).

        Trả về:
            Đối tượng đã lưu `history_df_`, `history_len_`, `time_kind_` và `is_fitted_ = True`.

        Ngoại lệ:
            ValueError: Nếu vi phạm tham số nhân quả, thiếu cột bắt buộc, khóa null/không hợp lệ
                hoặc trùng khóa thời gian.
        """
        _ = y
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

        self._validate_group_keys(X, stage="fit")
        t_int, time_kind = self._normalize_time_series(X[self.time_col], stage="fit")

        history_len = self._required_history_len()
        self.history_len_: int = history_len
        self.time_kind_: str | None = time_kind

        if len(X) == 0:
            self.history_df_ = X[required].iloc[:0].copy().reset_index(drop=True)
            self._history_t_int_: np.ndarray = np.empty(0, dtype=np.int64)
        else:
            work = X[required].copy().reset_index(drop=True)
            work["__t_int__"] = t_int
            self._check_no_duplicate_keys(work, time_key="__t_int__", stage="fit")
            sort_cols = [*self.group_cols, "__t_int__"]
            sorted_hist = work.sort_values(sort_cols, kind="mergesort")
            tailed = (
                sorted_hist.groupby(
                    list(self.group_cols), sort=False, group_keys=False, observed=True
                )
                .tail(history_len)
                .reset_index(drop=True)
            )
            self._history_t_int_ = tailed["__t_int__"].to_numpy(dtype=np.int64)
            self.history_df_ = tailed[required].copy()
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Bổ sung cột `lag` và `roll_mean`/`roll_std` nhân quả, nối lịch sử khi tách riêng.

        Bảo toàn mọi quan sát lịch sử cần thiết đã fit (kể cả khi `X` chồng lấn khuyết ngày)
        bằng anti-join trên khóa `(group_cols, time_col)`, ưu tiên `target_col` hợp lệ từ `X`
        tại khóa trùng và điền giá trị thiếu từ `history_df_`. Khi có khoảng trống thời gian,
        tách từng chuỗi thành các cụm liên thông theo ngưỡng `history_len_` để tránh cấp phát
        lưới dày tỷ lệ theo span thời gian toàn cục.

        Tham số:
            X: Bảng dữ liệu đầu vào chứa `group_cols`, `time_col` (cột `target_col` tùy chọn khi
                biến đổi dữ liệu tương lai chưa có nhãn).

        Trả về:
            Bản sao `DataFrame` đã thêm đặc trưng `lag_*`, `roll_mean_*`, `roll_std_*`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
            ValueError: Nếu tham số không hợp lệ, thiếu cột bắt buộc, khóa null/không hợp lệ,
                lệch kiểu thời gian với `fit` hoặc trùng khóa thời gian.
        """
        check_is_fitted(self, ["is_fitted_", "history_df_", "history_len_"])
        self._validate_params()
        required = [*self.group_cols, self.time_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

        self._validate_group_keys(X, stage="transform")
        t_int, time_kind = self._normalize_time_series(X[self.time_col], stage="transform")
        fitted_kind = getattr(self, "time_kind_", None)
        if fitted_kind is not None and time_kind is not None and time_kind != fitted_kind:
            raise ValueError(
                f"Incompatible time_col '{self.time_col}' type in "
                f"CausalLagRollingTransformer.transform: fitted on '{fitted_kind}', "
                f"got '{time_kind}'."
            )

        feat_cols: list[str] = [f"lag_{lag}" for lag in self.lags]
        for window in self.rolling_windows:
            feat_cols.append(f"roll_mean_{window}")
            feat_cols.append(f"roll_std_{window}")

        out = X.copy()
        if len(out) == 0:
            for col in feat_cols:
                out[col] = pd.Series(dtype=np.float64, index=out.index)
            return out

        group_list = list(self.group_cols)
        input_work = X[group_list].copy().reset_index(drop=True)
        input_work["__t_int__"] = t_int
        if self.target_col in X.columns:
            input_work["__target__"] = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            input_work["__target__"] = np.nan
        input_work["__orig_pos__"] = np.arange(len(X), dtype=np.int64)

        self._check_no_duplicate_keys(input_work, time_key="__t_int__", stage="transform")

        # Nối lịch sử đã fit bằng anti-join trên (*group_cols, __t_int__) trong biên cần thiết
        # [min_t - history_len_, max_t - min_lag] để bảo toàn ngày khuyết trong vùng overlap
        # mà không nhân đôi dòng và không dùng dữ liệu tương lai.
        frames_to_concat: list[pd.DataFrame] = []
        if len(self.history_df_) > 0:
            hist_t_int = getattr(self, "_history_t_int_", None)
            if hist_t_int is None or len(hist_t_int) != len(self.history_df_):
                hist_t_int, _ = self._normalize_time_series(
                    self.history_df_[self.time_col], stage="transform"
                )
            hist_base = self.history_df_[group_list].copy().reset_index(drop=True)
            hist_base["__t_int__"] = hist_t_int
            hist_base["__hist_target__"] = self.history_df_[self.target_col].to_numpy(
                dtype=np.float64
            )

            if input_work["__target__"].isna().any():
                input_filled = input_work.merge(
                    hist_base, on=[*group_list, "__t_int__"], how="left"
                )
                input_work["__target__"] = input_filled["__target__"].fillna(
                    input_filled["__hist_target__"]
                )

            bounds_df = (
                input_work.groupby(group_list, sort=False, observed=True)["__t_int__"]
                .agg(__min_t__="min", __max_t__="max")
                .reset_index()
            )
            hist_merged = hist_base.merge(bounds_df, on=group_list, how="inner")
            int64_min = np.iinfo(np.int64).min
            hist_t_arr = hist_merged["__t_int__"].to_numpy(dtype=np.int64)
            min_t_arr = hist_merged["__min_t__"].to_numpy(dtype=np.int64)
            max_t_arr = hist_merged["__max_t__"].to_numpy(dtype=np.int64)
            safe_min_t = np.maximum(min_t_arr, int64_min + self.history_len_)
            low_bound = np.where(
                min_t_arr <= int64_min + self.history_len_,
                int64_min,
                safe_min_t - self.history_len_,
            )
            valid_upper = max_t_arr >= int64_min + self.min_lag
            safe_max_t = np.maximum(max_t_arr, int64_min + self.min_lag)
            high_bound = safe_max_t - self.min_lag
            keep_mask = (hist_t_arr >= low_bound) & valid_upper & (hist_t_arr <= high_bound)
            hist_cand = hist_merged.loc[keep_mask, [*group_list, "__t_int__", "__hist_target__"]]
            if len(hist_cand) > 0:
                anti = hist_cand.merge(
                    input_work[[*group_list, "__t_int__"]],
                    on=[*group_list, "__t_int__"],
                    how="left",
                    indicator=True,
                )
                hist_kept = anti.loc[anti["_merge"] == "left_only"]
                if len(hist_kept) > 0:
                    hist_work = hist_kept[[*group_list, "__t_int__"]].copy().reset_index(drop=True)
                    hist_work["__target__"] = hist_kept["__hist_target__"].to_numpy(
                        dtype=np.float64
                    )
                    hist_work["__orig_pos__"] = np.int64(-1)
                    frames_to_concat.append(hist_work)
        frames_to_concat.append(input_work)

        sort_cols = [*group_list, "__t_int__"]
        combined = (
            pd.concat(frames_to_concat, ignore_index=True)
            .sort_values(sort_cols, kind="mergesort")
            .reset_index(drop=True)
        )

        # Tách từng nhóm thành các cụm liên thông (gap <= history_len_). Mọi khoảng trống
        # > history_len_ không thể truyền tín hiệu lag/rolling nên cắt cụm giúp giới hạn bộ nhớ
        # O(N_gapped * history_len_), hoàn toàn độc lập với span thời gian toàn cục.
        g_id = (
            combined.groupby(group_list, sort=False, observed=True)
            .ngroup()
            .to_numpy(dtype=np.int64)
        )
        t_vals = combined["__t_int__"].to_numpy(dtype=np.int64)
        n_comb = len(combined)
        same_group = np.empty(n_comb, dtype=bool)
        same_group[0] = False
        if n_comb > 1:
            same_group[1:] = g_id[1:] == g_id[:-1]

        # Dùng hiệu uint64 trên dãy đã sắp tăng theo nhóm để tránh tràn số int64 ở biên cực trị.
        t_diff_u = np.zeros(n_comb, dtype=np.uint64)
        if n_comb > 1:
            t_diff_u[1:] = np.subtract(
                t_vals[1:].view(np.uint64),
                t_vals[:-1].view(np.uint64),
            )

        hist_len_u = np.uint64(self.history_len_)
        has_any_gap = bool(np.any(same_group & (t_diff_u != np.uint64(1))))
        if not has_any_gap:
            combined["__cluster_id__"] = g_id
        else:
            new_cluster = (~same_group) | (t_diff_u > hist_len_u)
            cluster_ids = np.cumsum(new_cluster, dtype=np.int64)
            combined["__cluster_id__"] = cluster_ids

            internal_gap_mask = (
                same_group & (t_diff_u > np.uint64(1)) & (t_diff_u <= hist_len_u)
            )
            if bool(np.any(internal_gap_mask)):
                gapped_cids = set(cluster_ids[internal_gap_mask].tolist())
                work_cols = ["__cluster_id__", "__t_int__", "__target__", "__orig_pos__"]
                is_gapped = combined["__cluster_id__"].isin(gapped_cids)
                parts: list[pd.DataFrame] = []
                if bool((~is_gapped).any()):
                    parts.append(combined.loc[~is_gapped, work_cols])
                gapped_df = combined.loc[is_gapped, work_cols]
                for cid, grp in gapped_df.groupby("__cluster_id__", sort=False):
                    t_min = int(grp["__t_int__"].iloc[0])
                    t_max = int(grp["__t_int__"].iloc[-1])
                    grid_t = np.arange(t_min, t_max + 1, dtype=np.int64)
                    full_grid = pd.DataFrame(
                        {"__cluster_id__": np.int64(cid), "__t_int__": grid_t}
                    )
                    merged_g = full_grid.merge(
                        grp[["__t_int__", "__target__", "__orig_pos__"]],
                        on="__t_int__",
                        how="left",
                    )
                    merged_g["__orig_pos__"] = merged_g["__orig_pos__"].fillna(-1).astype(np.int64)
                    parts.append(merged_g)
                combined = pd.concat(parts, ignore_index=True)

        # Nhóm theo __cluster_id__ (mỗi cụm thuộc duy nhất 1 nhóm) để chống rò rỉ chéo (L3.2).
        cluster_key = combined["__cluster_id__"]
        grouped_target = combined["__target__"].groupby(cluster_key, sort=False)

        for lag in self.lags:
            combined[f"lag_{lag}"] = grouped_target.shift(lag)

        # Dịch trước min_lag rồi mới rolling để thống kê chỉ nhìn từ t - min_lag về trước (L3.1).
        base_shifted = grouped_target.shift(self.min_lag)
        shifted_grouped = base_shifted.groupby(cluster_key, sort=False)
        for window in self.rolling_windows:
            rolled = shifted_grouped.rolling(window=window, min_periods=1)
            combined[f"roll_mean_{window}"] = rolled.mean().reset_index(level=0, drop=True)
            # Dùng ddof=0 và fillna(0.0) vì cửa sổ 1 phần tử có std không xác định.
            combined[f"roll_std_{window}"] = (
                rolled.std(ddof=0).reset_index(level=0, drop=True).fillna(0.0)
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

    def _group_keys_and_missing_mask(self, X: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
        """Tạo `Series` khóa nhóm hợp lệ (đặt `None` khi khuyết) và mặt nạ `missing_mask`.

        Phân biệt rõ giá trị thiếu (`np.nan`, `pd.NA`, `None`, hoặc khóa ghép khuyết thành phần)
        với chuỗi ký tự thật như `"nan"` hay `"<NA>"`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")

        n_rows = len(X)
        missing_mask = np.zeros(n_rows, dtype=bool)
        for col in self.group_cols:
            missing_mask |= X[col].isna().to_numpy(dtype=bool)

        if len(self.group_cols) == 1:
            col_vals = X[self.group_cols[0]].to_numpy(dtype=object)
            keys_list: list[Any] = [
                None if is_miss else str(val)
                for val, is_miss in zip(col_vals, missing_mask)
            ]
        else:
            col_arrays = [X[col].to_numpy(dtype=object) for col in self.group_cols]
            keys_list = [
                None if is_miss else tuple(str(v) for v in row_vals)
                for row_vals, is_miss in zip(zip(*col_arrays), missing_mask)
            ]
        return pd.Series(keys_list, index=X.index, dtype=object), missing_mask

    def _group_key_series(self, X: pd.DataFrame) -> pd.Series:
        """Tạo `Series` khóa nhóm dạng chuỗi đơn hoặc tuple chuỗi (`None` cho dòng khuyết khóa)."""
        keys, _ = self._group_keys_and_missing_mask(X)
        return keys

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> InFoldTargetEncoder:
        """Fit trung bình toàn cục và thống kê nhóm làm mượt chỉ trên dữ liệu huấn luyện.

        Các dòng thiếu khóa nhóm (hoặc khuyết một phần của khóa ghép) vẫn đóng góp vào
        `global_mean_` nhưng không được gom thành một danh mục chung trong `encoding_map_`.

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
        keys, missing_mask = self._group_keys_and_missing_mask(X)

        self.global_mean_: float = float(np.mean(target))
        valid_mask = ~missing_mask
        if not bool(np.any(valid_mask)):
            self.group_sums_: dict[Any, float] = {}
            self.group_counts_: dict[Any, int] = {}
            self.encoding_map_: dict[Any, float] = {}
            return self

        stats_df = pd.DataFrame(
            {"__key__": keys.to_numpy(dtype=object)[valid_mask], "__y__": target[valid_mask]}
        )
        grouped = stats_df.groupby("__key__", sort=False)["__y__"].agg(["sum", "count"])

        self.group_sums_ = grouped["sum"].to_dict()
        self.group_counts_ = grouped["count"].astype(int).to_dict()
        # Làm mượt m-estimate kéo các nhóm ít mẫu về trung bình toàn cục để giảm phương sai.
        denom = grouped["count"] + self.smoothing
        encoded = np.where(
            denom > 0,
            (grouped["sum"] + self.smoothing * self.global_mean_) / denom,
            self.global_mean_,
        )
        self.encoding_map_ = dict(zip(grouped.index, encoded))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mã hóa nhóm bằng thống kê train đã fit; nhóm mới hoặc khuyết nhận `global_mean_`.

        Tham số:
            X: Bảng dữ liệu cần mã hóa (Val/Test/Serving).

        Trả về:
            Bản sao `DataFrame` đã bổ sung cột `output_col`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
        """
        check_is_fitted(self, ["global_mean_", "encoding_map_"])
        keys, missing_mask = self._group_keys_and_missing_mask(X)
        out = X.copy()
        mapped = keys.map(self.encoding_map_).to_numpy(dtype=np.float64)
        mapped = np.where(missing_mask | (~np.isfinite(mapped)), self.global_mean_, mapped)
        out[self.output_col] = mapped.astype(float)
        return out

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Fit thống kê đầy đủ cho Val/Serving nhưng trả về đặc trưng LOO cho tập Train.

        Dòng khuyết khóa nhóm nhận `mu_minus_i` (không chứa `y[i]`, tránh rò rỉ tự thân),
        hoặc hằng số dự phòng `0.0` khi `N == 1`.

        Tham số:
            X: Bảng đặc trưng của fold huấn luyện.
            y: Nhãn doanh số tương ứng (tùy chọn nếu đã có `target_col` trong `X`).

        Trả về:
            Bản sao `DataFrame` có cột `output_col` tính theo công thức Leave-One-Out.
        """
        self.fit(X, y)
        target = self._resolve_target(X, y)
        keys, missing_mask = self._group_keys_and_missing_mask(X)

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

            # Khóa thiếu, nhóm singleton (counts <= 1), hoặc mẫu số <= 0 lùi về mu_minus_i.
            invalid_mask = (
                missing_mask
                | (~np.isfinite(counts))
                | (~np.isfinite(sums))
                | (counts <= 1.0)
                | (denom <= 0.0)
            )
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


def _validate_strict_int(value: Any, name: str, *, min_value: int) -> int:
    """Kiểm tra `value` là số nguyên không phải `bool` và `>= min_value`."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        if min_value == 0:
            raise ValueError(
                f"{name} must be a non-negative integer (>= 0, non-bool), got {value!r}"
            )
        raise ValueError(f"{name} must be a non-bool integer >= {min_value}, got {value!r}")
    iv = int(value)
    if iv < min_value:
        if min_value == 0:
            raise ValueError(
                f"{name} must be a non-negative integer (>= 0, non-bool), got {iv}"
            )
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    return iv


def build_feature_pipeline(config: dict[str, Any] | None = None) -> Pipeline:
    """Xây dựng scikit-learn `Pipeline` đặc trưng dùng chung cho huấn luyện và serving.

    Giúp ngăn chặn Training-Serving Skew bằng cách tái sử dụng cùng thứ tự biến đổi.

    Tham số:
        config: Từ điển cấu hình YAML (đọc mục `features`, `data`, và tùy chọn `cv`).
            Nếu `None` dùng mặc định. Khi `cv.horizon` được khai báo mà không bật chế độ
            đệ quy (`forecast_mode="recursive"` hoặc `recursive=True`), kiểm tra chặt
            `min_lag >= horizon + embargo_days` và `min(lags) >= horizon + embargo_days`.

    Trả về:
        Đối tượng `sklearn.pipeline.Pipeline` gồm các bước lịch/giá, lag nhân quả,
        target encoding trong fold và (tùy chọn) cờ số 0 cấu trúc.
    """
    cfg = config or {}
    feat_cfg = cfg.get("features", {})
    if feat_cfg is None:
        feat_cfg = {}
    if not isinstance(feat_cfg, Mapping):
        raise ValueError(f"config['features'] must be a mapping, got {type(feat_cfg).__name__}")
    te_cfg = feat_cfg.get("target_encoding", {})

    cv_cfg = cfg.get("cv")
    if cv_cfg is not None and not isinstance(cv_cfg, Mapping):
        raise ValueError(
            f"config['cv'] must be a mapping when provided, got {type(cv_cfg).__name__}"
        )

    validated_embargo_days = 0
    if isinstance(cv_cfg, Mapping) and "embargo_days" in cv_cfg:
        validated_embargo_days = _validate_strict_int(
            cv_cfg["embargo_days"], "cv.embargo_days", min_value=0
        )

    lags_raw = feat_cfg.get("lags", (28, 35, 42, 56))
    rolling_windows = tuple(feat_cfg.get("rolling_windows", (7, 28)))
    min_lag_raw = feat_cfg.get("min_lag", M5_FORECAST_HORIZON)

    if isinstance(cv_cfg, Mapping) and "horizon" in cv_cfg and cv_cfg["horizon"] is not None:
        is_recursive = (
            cv_cfg.get("forecast_mode") == "recursive"
            or feat_cfg.get("forecast_mode") == "recursive"
            or cv_cfg.get("recursive") is True
        )
        if not is_recursive:
            horizon = _validate_strict_int(cv_cfg["horizon"], "cv.horizon", min_value=1)
            embargo_days = validated_embargo_days
            min_lag = _validate_strict_int(min_lag_raw, "features.min_lag", min_value=1)
            if isinstance(lags_raw, (str, bytes)) or not isinstance(lags_raw, Sequence):
                raise ValueError("features.lags must be a non-empty sequence of positive integers")
            lags = tuple(_validate_strict_int(v, "features.lags", min_value=1) for v in lags_raw)
            if not lags:
                raise ValueError("features.lags must not be empty")
            required_min_lag = horizon + embargo_days
            if min_lag < required_min_lag:
                raise ValueError(
                    f"Unsafe direct-forecast min_lag={min_lag} < horizon + embargo_days="
                    f"{horizon} + {embargo_days} ({required_min_lag})"
                )
            if min(lags) < required_min_lag:
                raise ValueError(
                    f"Unsafe direct-forecast min(lags)={min(lags)} < horizon + embargo_days="
                    f"{horizon} + {embargo_days} ({required_min_lag})"
                )
            if min(lags) < min_lag:
                raise ValueError(
                    f"Causal violation: min(lags)={min(lags)} < min_lag={min_lag}"
                )
        else:
            lags = tuple(lags_raw)
            min_lag = _validate_strict_int(min_lag_raw, "features.min_lag", min_value=1)
    else:
        lags = tuple(lags_raw)
        min_lag = _validate_strict_int(min_lag_raw, "features.min_lag", min_value=1)

    group_cols = tuple(cfg.get("data", {}).get("group_cols", ("id",)))
    time_col = str(cfg.get("data", {}).get("time_col", "d_num"))
    target_col = str(cfg.get("data", {}).get("target_col", "sales"))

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
