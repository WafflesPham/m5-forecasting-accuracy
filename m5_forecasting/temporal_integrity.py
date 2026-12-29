"""Tiện ích xác minh tính toàn vẹn thời gian, ngữ cảnh cache/checkpoint và tái lập (v4).

Tách biệt các hợp đồng kỹ thuật cốt lõi khỏi `train.py` để dễ kiểm chứng độc lập:
- Dẫn xuất seed ổn định theo `(base_seed, exp_id, fold_id, phase)` (độc lập vị trí `f_pos`).
- Chuẩn hóa thứ tự fold lịch sử hợp lệ `S_f = {j | max(val_idx[j]) <= max(train_idx[f])}`.
- Tính mã băm SHA-256 tiết kiệm RAM theo khối cho mảng NumPy và cấu trúc JSON chuẩn hóa.
- Tách 3 lớp fingerprint ngữ cảnh:
  A. `fit_context_sha256` (ảnh hưởng huấn luyện & dự báo, KHÔNG chứa nhãn outer validation).
  B. `selection_context_sha256` (nhãn lịch sử `S_f` cho E10/E12/E13).
  C. `eval_context_sha256` (nhãn đánh giá & cửa sổ trọng số để phát hiện cần chấm lại).
- Kiểm tra tính hợp lệ schema metadata và mảng OOF trước khi xếp hạng hoặc dùng lại cache.
- Lưu/khôi phục trạng thái RNG thuần JSON (không pickle) cho Optuna `TPESampler`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Định danh thuật toán và phiên bản ngữ cảnh (v4.1 — gồm lịch, phân cấp và đoạn lịch sử).
CONTEXT_FINGERPRINT_VERSION: str = "ctx_sha256_v2"
STAGE4_SELECTION_PROTOCOL_VERSION: str = "fixed_prespecified_ablation_v4"

# Cột phân cấp tĩnh bắt buộc đưa vào khóa ngữ cảnh fit, selection và eval (PT02-L2-02).
HIERARCHY_FINGERPRINT_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)

# Cột lịch thực dùng để dựng đặc trưng (PT02-L2-02).
CALENDAR_FINGERPRINT_COLS: tuple[str, ...] = (
    "d",
    "date",
    "wm_yr_wk",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
)


def validate_positive_int_config(value: Any, name: str = "weight_window_days") -> int:
    """Xác thực tham số cấu hình là số nguyên dương nghiêm ngặt (chặn bool, float, str, <= 0)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer >= 1, got bool {value!r}")
    if not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be a positive integer >= 1, got {type(value).__name__} {value!r}"
        )
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be a positive integer >= 1, got {ival!r}")
    return ival


def validate_nonneg_int_config(value: Any, name: str = "min_origin") -> int:
    """Xác thực tham số cấu hình là số nguyên không âm nghiêm ngặt (chặn bool, float, str, < 0)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer >= 0, got bool {value!r}")
    if not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be a non-negative integer >= 0, got {type(value).__name__} {value!r}"
        )
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be a non-negative integer >= 0, got {ival!r}")
    return ival

# Tập ứng viên mặc định cố định cho E10 khi không chỉ định `candidate_exp_ids` (không chèn theo CV).
DEFAULT_E10_CANDIDATE_EXP_IDS: tuple[str, ...] = (
    "E09",
    "E06a",
    "E06b",
    "E05",
    "E07",
    "E08",
)


def derive_stable_fold_seed(
    base_seed: int,
    exp_id: str,
    fold_id: int,
    phase: str,
) -> int:
    """Tạo seed nguyên dương 31-bit ổn định theo định danh fold & pha, độc lập vị trí `f_pos`.

    Tuyệt đối không dùng `hash()` của Python (thay đổi theo `PYTHONHASHSEED`).
    """
    payload = f"{int(base_seed)}|{str(exp_id)}|{int(fold_id)}|{str(phase)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False) % (2**31 - 1)


def canonical_past_fold_positions(
    fold_splits: Sequence[Mapping[str, Any]],
    target_pos: int,
) -> list[int]:
    """Trả về các vị trí fold `j` thỏa `max(val_idx[j]) <= max(train_idx[target_pos])`,
    được sắp xếp tất định theo `(end_val_idx, fold_id)` để bất biến khi hoán vị danh sách fold.
    """
    end_train_f = int(np.max(fold_splits[target_pos]["train_idx"]))
    eligible = [
        (int(np.max(fold_splits[j]["val_idx"])), int(fold_splits[j]["fold"]), j)
        for j in range(len(fold_splits))
        if int(np.max(fold_splits[j]["val_idx"])) <= end_train_f
    ]
    eligible.sort(key=lambda item: (item[0], item[1]))
    return [j for _, _, j in eligible]


def canonical_all_fold_positions(
    fold_splits: Sequence[Mapping[str, Any]],
) -> list[int]:
    """Trả về tất cả vị trí fold sắp xếp tất định theo `(end_val_idx, fold_id)`."""
    ordered = [
        (int(np.max(fold_splits[j]["val_idx"])), int(fold_splits[j]["fold"]), j)
        for j in range(len(fold_splits))
    ]
    ordered.sort(key=lambda item: (item[0], item[1]))
    return [j for _, _, j in ordered]


def _normalize_for_json(obj: Any) -> Any:
    """Chuẩn hóa đệ quy cấu trúc Python/NumPy thành dạng JSON tất định."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if np.isnan(fval):
            return "__NaN__"
        if np.isposinf(fval):
            return "__+Inf__"
        if np.isneginf(fval):
            return "__-Inf__"
        return fval
    if isinstance(obj, Path):
        return obj.as_posix()
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_for_json(asdict(obj))
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray_sha256__": hash_ndarray_sha256(obj),
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if isinstance(obj, Mapping):
        return {
            str(k): _normalize_for_json(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_normalize_for_json(v) for v in obj)
    return str(obj)


def hash_canonical_json(obj: Any) -> str:
    """Tính SHA-256 của cấu trúc JSON đã chuẩn hóa khóa và kiểu."""
    normalized = _normalize_for_json(obj)
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def hash_ndarray_sha256(
    arr: np.ndarray,
    *,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> str:
    """Tính SHA-256 ổn định cho mảng NumPy theo từng khối hàng, tránh sao chép toàn mảng."""
    a = np.asarray(arr)
    hasher = hashlib.sha256()
    header = f"{a.shape}|{a.dtype.str}|".encode("ascii")
    hasher.update(header)
    if a.size == 0:
        return hasher.hexdigest()

    if a.ndim <= 1:
        hasher.update(np.ascontiguousarray(a).view(np.uint8).tobytes())
        return hasher.hexdigest()

    row_bytes = max(1, int(np.prod(a.shape[1:])) * a.dtype.itemsize)
    rows_per_chunk = max(1, int(chunk_bytes // row_bytes))
    n_rows = a.shape[0]
    for start in range(0, n_rows, rows_per_chunk):
        block = np.ascontiguousarray(a[start : min(n_rows, start + rows_per_chunk)])
        hasher.update(block.view(np.uint8))
    return hasher.hexdigest()


def _hash_2d_cols_sha256(
    mat_2d: np.ndarray,
    col_indices: np.ndarray,
    *,
    chunk_rows: int = 2048,
) -> str:
    """Tính SHA-256 của lát cắt `mat_2d[:, col_indices]` theo khối hàng gọn RAM."""
    cols = np.asarray(col_indices, dtype=np.int64)
    n_rows = int(mat_2d.shape[0])
    hasher = hashlib.sha256()
    hasher.update(f"{(n_rows, len(cols))}|{mat_2d.dtype.str}|".encode("ascii"))
    if n_rows == 0 or len(cols) == 0:
        return hasher.hexdigest()
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        block = np.ascontiguousarray(mat_2d[start:end][:, cols])
        hasher.update(block.view(np.uint8))
    return hasher.hexdigest()


def hash_sku_order_sha256(sales_val_df: pd.DataFrame) -> str:
    """Tính SHA-256 thứ tự định danh SKU trong `sales_val_df`."""
    hasher = hashlib.sha256()
    if "id" in sales_val_df.columns:
        ids = sales_val_df["id"].astype(str).tolist()
    elif {"item_id", "store_id"}.issubset(sales_val_df.columns):
        ids = (
            sales_val_df["item_id"].astype(str) + "_" + sales_val_df["store_id"].astype(str)
        ).tolist()
    else:
        ids = [str(i) for i in range(len(sales_val_df))]
    hasher.update(f"n={len(ids)}|".encode("ascii"))
    for item in ids:
        hasher.update(item.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def hash_hierarchy_sha256(sales_val_df: pd.DataFrame) -> str:
    """Tính SHA-256 thứ tự SKU kèm toàn bộ 5 cột phân cấp tĩnh (`item/dept/cat/store/state`)."""
    hasher = hashlib.sha256()
    n_rows = len(sales_val_df)
    present_cols = [c for c in ("id", *HIERARCHY_FINGERPRINT_COLS) if c in sales_val_df.columns]
    hasher.update(f"n={n_rows}|cols={','.join(present_cols)}|".encode("ascii"))
    if n_rows == 0 or not present_cols:
        return hasher.hexdigest()
    col_lists = [
        sales_val_df[c].astype(object).where(sales_val_df[c].notna(), "__NA__").astype(str).tolist()
        for c in present_cols
    ]
    for row_vals in zip(*col_lists):
        hasher.update("\x1f".join(row_vals).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _extract_calendar_row_strings(
    cal_df: pd.DataFrame,
    day_cols: Sequence[str] | None = None,
) -> list[str]:
    """Chuẩn hóa từng dòng lịch thành chuỗi tất định phục vụ băm theo lát ngày."""
    if day_cols is not None:
        if "d" in cal_df.columns:
            cal_indexed = cal_df.set_index(cal_df["d"].astype(str), drop=False)
            sub = cal_indexed.reindex(list(day_cols)).reset_index(drop=True)
        else:
            sub = cal_df.iloc[: len(day_cols)].reset_index(drop=True)
    else:
        sub = cal_df.reset_index(drop=True)

    n_rows = len(sub)
    if n_rows == 0:
        return []
    col_lists: list[list[str]] = []
    for col in CALENDAR_FINGERPRINT_COLS:
        if col in sub.columns:
            ser = sub[col]
            col_lists.append(
                ser.astype(object).where(ser.notna(), "__NA__").astype(str).tolist()
            )
        else:
            col_lists.append(["__MISSING__"] * n_rows)
    return ["\x1f".join(vals) for vals in zip(*col_lists)]


def _hash_string_rows(
    rows: Sequence[str],
    indices: Sequence[int] | np.ndarray | None = None,
) -> str:
    """Tính SHA-256 cho danh sách chuỗi theo thứ tự chỉ số chỉ định."""
    hasher = hashlib.sha256()
    if indices is None:
        hasher.update(f"n={len(rows)}|".encode("ascii"))
        for r in rows:
            hasher.update(r.encode("utf-8"))
            hasher.update(b"\n")
    else:
        idx_arr = np.asarray(indices, dtype=np.int64)
        hasher.update(f"n={len(idx_arr)}|".encode("ascii"))
        for i in idx_arr.tolist():
            hasher.update(rows[int(i)].encode("utf-8"))
            hasher.update(b"\n")
    return hasher.hexdigest()


class DatasetFingerprintCache:
    """Bộ đệm tính một lần các fingerprint dữ liệu theo từng fold (tách biệt nhãn outer val)."""

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        sales_mat: np.ndarray,
        price_mat: np.ndarray,
        fold_splits: Sequence[Mapping[str, Any]],
        d_nums: Sequence[int] | None = None,
        calendar_df: pd.DataFrame | None = None,
        day_cols: Sequence[str] | None = None,
    ) -> None:
        self.sku_order_sha256 = hash_sku_order_sha256(sales_val_df)
        self.hierarchy_sha256 = hash_hierarchy_sha256(sales_val_df)
        self.n_series = int(sales_mat.shape[0])
        self.n_days = int(sales_mat.shape[1])
        self.d_nums = (
            np.asarray(d_nums, dtype=np.int64)
            if d_nums is not None
            else np.arange(1, self.n_days + 1, dtype=np.int64)
        )
        self.day_cols = (
            list(day_cols)
            if day_cols is not None
            else [f"d_{int(d)}" for d in self.d_nums.tolist()]
        )
        self.fold_splits = list(fold_splits)
        self._sales_mat = sales_mat
        self._price_mat = price_mat
        self._fold_entries: list[dict[str, Any]] = []

        if calendar_df is not None:
            cal_day_rows = _extract_calendar_row_strings(calendar_df, day_cols=self.day_cols)
            full_cal_rows = _extract_calendar_row_strings(calendar_df, day_cols=None)
            self.day_cols_cal_sha256 = _hash_string_rows(cal_day_rows)
            self.full_calendar_sha256 = _hash_string_rows(full_cal_rows)
        else:
            cal_day_rows = None
            self.day_cols_cal_sha256 = None
            self.full_calendar_sha256 = None

        for f_pos, sp in enumerate(self.fold_splits):
            tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
            va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
            tr_d = self.d_nums[tr_idx]
            va_d = self.d_nums[va_idx]
            max_tr = int(np.max(tr_idx)) if len(tr_idx) else -1
            max_va = int(np.max(va_idx)) if len(va_idx) else max_tr
            hist_tr_idx = (
                np.arange(0, max_tr + 1, dtype=np.int64)
                if max_tr >= 0
                else np.empty(0, dtype=np.int64)
            )
            hist_cal_idx = (
                np.arange(0, max(max_tr, max_va) + 1, dtype=np.int64)
                if max(max_tr, max_va) >= 0
                else np.empty(0, dtype=np.int64)
            )
            self._fold_entries.append(
                {
                    "f_pos": f_pos,
                    "fold_id": int(sp["fold"]),
                    "train_d_nums_sha256": hash_ndarray_sha256(tr_d),
                    "val_d_nums_sha256": hash_ndarray_sha256(va_d),
                    "train_start_d": int(tr_d[0]) if len(tr_d) else -1,
                    "train_end_d": int(tr_d[-1]) if len(tr_d) else -1,
                    "val_start_d": int(va_d[0]) if len(va_d) else -1,
                    "val_end_d": int(va_d[-1]) if len(va_d) else -1,
                    "n_train_days": int(len(tr_idx)),
                    "n_val_days": int(len(va_idx)),
                    "train_sales_sha256": _hash_2d_cols_sha256(sales_mat, tr_idx),
                    "train_price_sha256": _hash_2d_cols_sha256(price_mat, tr_idx),
                    "hist_sales_sha256": _hash_2d_cols_sha256(sales_mat, hist_tr_idx),
                    "hist_price_sha256": _hash_2d_cols_sha256(price_mat, hist_tr_idx),
                    "val_price_sha256": _hash_2d_cols_sha256(price_mat, va_idx),
                    "val_label_sha256": _hash_2d_cols_sha256(sales_mat, va_idx),
                    "train_cal_sha256": (
                        _hash_string_rows(cal_day_rows, tr_idx)
                        if cal_day_rows is not None
                        else None
                    ),
                    "val_cal_sha256": (
                        _hash_string_rows(cal_day_rows, va_idx)
                        if cal_day_rows is not None
                        else None
                    ),
                    "hist_cal_sha256": (
                        _hash_string_rows(cal_day_rows, hist_cal_idx)
                        if cal_day_rows is not None
                        else None
                    ),
                }
            )

    def fold_entry(self, f_pos: int) -> dict[str, Any]:
        return self._fold_entries[f_pos]

    def fold_schedule_summary(self) -> list[dict[str, int]]:
        """Trả về tóm tắt lịch fold để lưu truy vết trong metadata."""
        return [
            {
                "fold": int(fe["fold_id"]),
                "train_start_d": int(fe["train_start_d"]),
                "train_end_d": int(fe["train_end_d"]),
                "val_start_d": int(fe["val_start_d"]),
                "val_end_d": int(fe["val_end_d"]),
                "n_train_days": int(fe["n_train_days"]),
                "n_val_days": int(fe["n_val_days"]),
            }
            for fe in self._fold_entries
        ]

    def fold_fit_fingerprint(
        self,
        *,
        f_pos: int,
        exp_id: str,
        model_tag: str,
        protocol_versions: Mapping[str, Any],
        feature_spec: Any = None,
        feature_config: Mapping[str, Any] | None = None,
        model_config: Mapping[str, Any] | None = None,
        seed: int = 42,
        weight_window_days: int = 28,
        embargo_days: int = 0,
        dependency_fingerprints: Mapping[str, str] | None = None,
        include_weight_window: bool = True,
    ) -> str:
        """Tính fingerprint ngữ cảnh huấn luyện cho 1 fold (KHÔNG chứa nhãn outer validation)."""
        fe = self._fold_entries[f_pos]
        payload = {
            "ctx_version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": str(exp_id),
            "model_tag": str(model_tag),
            "fold_id": fe["fold_id"],
            "sku_order_sha256": self.sku_order_sha256,
            "hierarchy_sha256": self.hierarchy_sha256,
            "n_series": self.n_series,
            "train_d_nums_sha256": fe["train_d_nums_sha256"],
            "val_d_nums_sha256": fe["val_d_nums_sha256"],
            "train_sales_sha256": fe["train_sales_sha256"],
            "train_price_sha256": fe["train_price_sha256"],
            "hist_sales_sha256": fe["hist_sales_sha256"],
            "hist_price_sha256": fe["hist_price_sha256"],
            "val_price_sha256": fe["val_price_sha256"],
            "train_cal_sha256": fe["train_cal_sha256"],
            "val_cal_sha256": fe["val_cal_sha256"],
            "hist_cal_sha256": fe["hist_cal_sha256"],
            "day_cols_cal_sha256": self.day_cols_cal_sha256,
            "full_calendar_sha256": self.full_calendar_sha256,
            "weight_window_days": int(weight_window_days) if include_weight_window else None,
            "embargo_days": int(embargo_days),
            "seed": int(seed),
            "protocol_versions": dict(protocol_versions),
            "feature_spec": feature_spec,
            "feature_config": dict(feature_config or {}),
            "model_config": dict(model_config or {}),
            "dependency_fingerprints": dict(dependency_fingerprints or {}),
        }
        return hash_canonical_json(payload)

    def experiment_context_fingerprints(
        self,
        *,
        exp_id: str,
        model_name: str,
        protocol_versions: Mapping[str, Any],
        feature_spec: Any = None,
        feature_config: Mapping[str, Any] | None = None,
        model_config: Mapping[str, Any] | None = None,
        seed: int = 42,
        weight_window_days: int = 28,
        embargo_days: int = 0,
        dependency_fingerprints: Mapping[str, str] | None = None,
        candidate_names: Sequence[str] | None = None,
        uses_past_fold_selection: bool = False,
        include_weight_window_in_fit: bool = True,
    ) -> dict[str, str]:
        """Tính 3 fingerprint tách biệt (A: fit, B: selection, C: eval) cho 1 thí nghiệm."""
        # A. Fit context: toàn bộ dữ liệu & cấu hình tạo ra dự báo (KHÔNG gồm nhãn outer val).
        folds_fit = [
            {
                "f_pos": fe["f_pos"],
                "fold_id": fe["fold_id"],
                "train_d_nums_sha256": fe["train_d_nums_sha256"],
                "val_d_nums_sha256": fe["val_d_nums_sha256"],
                "train_sales_sha256": fe["train_sales_sha256"],
                "train_price_sha256": fe["train_price_sha256"],
                "hist_sales_sha256": fe["hist_sales_sha256"],
                "hist_price_sha256": fe["hist_price_sha256"],
                "val_price_sha256": fe["val_price_sha256"],
                "train_cal_sha256": fe["train_cal_sha256"],
                "val_cal_sha256": fe["val_cal_sha256"],
                "hist_cal_sha256": fe["hist_cal_sha256"],
            }
            for fe in self._fold_entries
        ]
        fit_payload = {
            "ctx_version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": str(exp_id),
            "model_name": str(model_name),
            "sku_order_sha256": self.sku_order_sha256,
            "hierarchy_sha256": self.hierarchy_sha256,
            "n_series": self.n_series,
            "day_cols_cal_sha256": self.day_cols_cal_sha256,
            "full_calendar_sha256": self.full_calendar_sha256,
            "folds": folds_fit,
            "weight_window_days": (
                int(weight_window_days) if include_weight_window_in_fit else None
            ),
            "embargo_days": int(embargo_days),
            "seed": int(seed),
            "protocol_versions": dict(protocol_versions),
            "feature_spec": feature_spec,
            "feature_config": dict(feature_config or {}),
            "model_config": dict(model_config or {}),
            "dependency_fingerprints": dict(dependency_fingerprints or {}),
            "candidate_names": list(candidate_names) if candidate_names is not None else None,
        }
        fit_sha = hash_canonical_json(fit_payload)

        # B. Selection context: chỉ gồm nhãn outer val của các fold lịch sử `j in union_f S_f`
        # (nhãn fold `j` là lịch sử hợp lệ chọn trọng số / calibration / lambda cho fold sau).
        if uses_past_fold_selection:
            past_used: set[int] = set()
            past_map: list[dict[str, Any]] = []
            for f_pos in range(len(self.fold_splits)):
                s_f = canonical_past_fold_positions(self.fold_splits, f_pos)
                past_used.update(s_f)
                past_map.append(
                    {
                        "f_pos": f_pos,
                        "fold_id": self._fold_entries[f_pos]["fold_id"],
                        "past_fold_ids": [self._fold_entries[j]["fold_id"] for j in s_f],
                    }
                )
            past_labels = [
                {
                    "fold_id": self._fold_entries[j]["fold_id"],
                    "val_d_nums_sha256": self._fold_entries[j]["val_d_nums_sha256"],
                    "val_label_sha256": self._fold_entries[j]["val_label_sha256"],
                    "train_sales_sha256": self._fold_entries[j]["train_sales_sha256"],
                    "train_price_sha256": self._fold_entries[j]["train_price_sha256"],
                }
                for j in sorted(past_used)
            ]
            selection_sha = hash_canonical_json(
                {
                    "ctx_version": CONTEXT_FINGERPRINT_VERSION,
                    "sku_order_sha256": self.sku_order_sha256,
                    "hierarchy_sha256": self.hierarchy_sha256,
                    "weight_window_days": int(weight_window_days),
                    "past_map": past_map,
                    "past_labels": past_labels,
                }
            )
        else:
            selection_sha = hash_canonical_json(
                {
                    "ctx_version": CONTEXT_FINGERPRINT_VERSION,
                    "uses_past_fold_selection": False,
                }
            )

        # C. Eval context: toàn bộ nhãn outer val, phân cấp & thông số chấm WRMSSE của mọi fold.
        eval_folds = [
            {
                "f_pos": fe["f_pos"],
                "fold_id": fe["fold_id"],
                "train_d_nums_sha256": fe["train_d_nums_sha256"],
                "val_d_nums_sha256": fe["val_d_nums_sha256"],
                "train_sales_sha256": fe["train_sales_sha256"],
                "train_price_sha256": fe["train_price_sha256"],
                "val_label_sha256": fe["val_label_sha256"],
                "val_price_sha256": fe["val_price_sha256"],
            }
            for fe in self._fold_entries
        ]
        eval_sha = hash_canonical_json(
            {
                "ctx_version": CONTEXT_FINGERPRINT_VERSION,
                "sku_order_sha256": self.sku_order_sha256,
                "hierarchy_sha256": self.hierarchy_sha256,
                "weight_window_days": int(weight_window_days),
                "folds": eval_folds,
            }
        )

        return {
            "fit_context_sha256": fit_sha,
            "selection_context_sha256": selection_sha,
            "eval_context_sha256": eval_sha,
        }


def is_valid_finite_nonneg_number(value: Any) -> bool:
    """Kiểm tra `value` là số thực hữu hạn >= 0 và không phải kiểu `bool`."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return False
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(fval) and fval >= 0.0)


def validate_oof_array(
    oof_arr: Any,
    *,
    expected_shape: tuple[int, int, int] | None = None,
    require_non_negative: bool = True,
) -> tuple[bool, str]:
    """Kiểm tra chặt mảng OOF: 3D, số thực (không bool/complex), hữu hạn, không âm."""
    if not isinstance(oof_arr, np.ndarray):
        return False, f"OOF is not a numpy ndarray: {type(oof_arr).__name__}"
    if (
        not np.issubdtype(oof_arr.dtype, np.number)
        or np.issubdtype(oof_arr.dtype, np.bool_)
        or np.issubdtype(oof_arr.dtype, np.complexfloating)
    ):
        return False, f"OOF has invalid dtype: {oof_arr.dtype}"
    if oof_arr.ndim != 3:
        return False, f"OOF must be 3D, got ndim={oof_arr.ndim}"
    if expected_shape is not None and tuple(oof_arr.shape) != tuple(expected_shape):
        return False, f"OOF shape mismatch: got {oof_arr.shape}, expected {expected_shape}"
    if not np.isfinite(oof_arr).all():
        return False, "OOF contains non-finite values (NaN or Inf)"
    if require_non_negative and float(np.min(oof_arr)) < 0.0:
        return False, f"OOF contains negative prediction(s): min={float(np.min(oof_arr))}"
    return True, "ok"


def validate_experiment_metadata(
    data: Any,
    *,
    expected_exp_id: str | None = None,
    expected_model_name: str | None = None,
    n_folds: int | None = None,
    score_consistency_tol: float = 1e-4,
) -> tuple[bool, str]:
    """Kiểm tra tính hợp lệ của metadata thí nghiệm trước khi xếp hạng hoặc dùng lại cache."""
    if not isinstance(data, dict):
        return False, f"Metadata must be a dict, got {type(data).__name__}"

    if expected_exp_id is not None:
        stored_exp = data.get("exp_id")
        if str(stored_exp) != str(expected_exp_id):
            return (
                False,
                f"exp_id mismatch: metadata has {stored_exp!r}, expected {expected_exp_id!r}",
            )

    if expected_model_name is not None:
        stored_model = data.get("model_name")
        if str(stored_model) != str(expected_model_name):
            return (
                False,
                f"model_name mismatch: metadata has {stored_model!r}, "
                f"expected {expected_model_name!r}",
            )

    mean_raw = data.get("val_wrmsse_mean")
    if not is_valid_finite_nonneg_number(mean_raw):
        return False, f"Invalid val_wrmsse_mean: {mean_raw!r}"
    mean_val = float(mean_raw)

    if "val_wrmsse_std" in data and data.get("val_wrmsse_std") is not None:
        std_raw = data.get("val_wrmsse_std")
        if not is_valid_finite_nonneg_number(std_raw):
            return False, f"Invalid val_wrmsse_std: {std_raw!r}"

    fold_scores_raw = data.get("fold_wrmsse")
    if fold_scores_raw is not None:
        if not isinstance(fold_scores_raw, list) or len(fold_scores_raw) == 0:
            return False, f"Invalid fold_wrmsse list: {fold_scores_raw!r}"
        if n_folds is not None and len(fold_scores_raw) != int(n_folds):
            return (
                False,
                f"fold_wrmsse length mismatch: got {len(fold_scores_raw)}, expected {n_folds}",
            )
        parsed_folds: list[float] = []
        for idx, val in enumerate(fold_scores_raw):
            if not is_valid_finite_nonneg_number(val):
                return False, f"Invalid fold_wrmsse[{idx}]: {val!r}"
            parsed_folds.append(float(val))
        calc_mean = float(np.mean(parsed_folds))
        if abs(mean_val - calc_mean) > score_consistency_tol:
            return (
                False,
                f"Inconsistent val_wrmsse_mean ({mean_val:.6f}) vs mean(fold_wrmsse) "
                f"({calc_mean:.6f})",
            )
        if "val_wrmsse_std" in data and data.get("val_wrmsse_std") is not None:
            calc_std = float(np.std(parsed_folds))
            if abs(float(data["val_wrmsse_std"]) - calc_std) > score_consistency_tol:
                return (
                    False,
                    f"Inconsistent val_wrmsse_std ({float(data['val_wrmsse_std']):.6f}) "
                    f"vs std(fold_wrmsse) ({calc_std:.6f})",
                )
    elif n_folds is not None:
        return False, "Missing required fold_wrmsse list in metadata"

    if "train_time_sec" in data and data["train_time_sec"] is not None:
        if not is_valid_finite_nonneg_number(data["train_time_sec"]):
            return False, f"Invalid train_time_sec: {data['train_time_sec']!r}"

    if "peak_ram_mb" in data and data["peak_ram_mb"] is not None:
        raw_ram = data["peak_ram_mb"]
        if not is_valid_finite_nonneg_number(raw_ram) or float(raw_ram) <= 0.0:
            return False, f"Invalid peak_ram_mb: {raw_ram!r}"

    return True, "ok"


def _rs_to_json(rs: np.random.RandomState) -> dict[str, Any]:
    """Chuyển trạng thái `np.random.RandomState` sang dict thuần JSON (không pickle)."""
    algo, keys, pos, has_gauss, cached_gaussian = rs.get_state()
    return {
        "algo": str(algo),
        "keys": [int(x) for x in keys.tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _rs_from_json(rs: np.random.RandomState, payload: Mapping[str, Any]) -> bool:
    """Khôi phục trạng thái `np.random.RandomState` từ dict thuần JSON."""
    try:
        algo = str(payload["algo"])
        keys_arr = np.asarray(payload["keys"], dtype=np.uint32)
        if keys_arr.shape != (624,):
            return False
        pos = int(payload["pos"])
        has_gauss = int(payload["has_gauss"])
        cached_gaussian = float(payload["cached_gaussian"])
        rs.set_state((algo, keys_arr, pos, has_gauss, cached_gaussian))
        return True
    except Exception:
        return False


TPE_RNG_STATE_VERSION: str = "tpe_rng_json_v2"


def compute_optuna_trial_history_sha256(trials: Sequence[Any]) -> str:
    """Tính dấu vân tay SHA-256 của lịch sử trial Optuna để đồng bộ chặt với trạng thái RNG."""
    records = [
        {
            "number": int(t.number),
            "state": str(getattr(t.state, "name", t.state)),
            "params": dict(t.params) if getattr(t, "params", None) is not None else {},
            "value": float(t.value) if getattr(t, "value", None) is not None else None,
        }
        for t in sorted(trials, key=lambda x: int(x.number))
    ]
    return hash_canonical_json(records)


def serialize_tpe_sampler_state(
    sampler: Any,
    *,
    last_trial_number: int | None = None,
    completed_trial_count: int | None = None,
    trial_history_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Trích xuất trạng thái RNG thuần JSON của Optuna `TPESampler` kèm định danh lịch sử trial."""
    try:
        main_rng = sampler._rng.rng
        rand_rng = sampler._random_sampler._rng.rng
        return {
            "version": TPE_RNG_STATE_VERSION,
            "last_trial_number": int(last_trial_number) if last_trial_number is not None else None,
            "completed_trial_count": (
                int(completed_trial_count) if completed_trial_count is not None else None
            ),
            "trial_history_sha256": (
                str(trial_history_sha256) if trial_history_sha256 is not None else None
            ),
            "main_rng": _rs_to_json(main_rng),
            "random_sampler_rng": _rs_to_json(rand_rng),
        }
    except Exception:
        return None


def restore_tpe_sampler_state(
    sampler: Any,
    payload: Any,
    *,
    expected_last_trial_number: int | None = None,
    expected_completed_trial_count: int | None = None,
    expected_trial_history_sha256: str | None = None,
) -> bool:
    """Khôi phục trạng thái RNG thuần JSON vào Optuna `TPESampler` sau khi kiểm khớp lịch sử."""
    if not isinstance(payload, Mapping) or payload.get("version") != TPE_RNG_STATE_VERSION:
        return False
    if expected_last_trial_number is not None:
        raw_last = payload.get("last_trial_number")
        if (
            isinstance(raw_last, (bool, np.bool_))
            or not isinstance(raw_last, (int, np.integer))
            or int(raw_last) != int(expected_last_trial_number)
        ):
            return False
    if expected_completed_trial_count is not None:
        raw_cnt = payload.get("completed_trial_count")
        if (
            isinstance(raw_cnt, (bool, np.bool_))
            or not isinstance(raw_cnt, (int, np.integer))
            or int(raw_cnt) != int(expected_completed_trial_count)
        ):
            return False
    if (
        expected_trial_history_sha256 is not None
        and payload.get("trial_history_sha256") != str(expected_trial_history_sha256)
    ):
        return False
    try:
        ok1 = _rs_from_json(sampler._rng.rng, payload["main_rng"])
        ok2 = _rs_from_json(sampler._random_sampler._rng.rng, payload["random_sampler_rng"])
        return bool(ok1 and ok2)
    except Exception:
        return False
