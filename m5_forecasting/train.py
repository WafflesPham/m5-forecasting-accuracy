"""Mô hình nền (GĐ 3), vòng lặp thực nghiệm 1-biến (GĐ 4) và điều phối huấn luyện.

Đóng vai trò nút `train` trong DAG `data -> train -> evaluate` (GĐ 3–4, `T04` & `T05`).
Do TV2 (Modeling, Experimentation & Tuning Lead) phụ trách chính theo phân công nhóm.
Bao gồm:
- Giai đoạn 3 (`T04` — `run_training()`): Baseline 2 tầng (`E00` SeasonalNaive, `E01` LightGBM
  Tweedie), WRMSSE 12 cấp 2D vector hóa, 3 Sanity Checks & nhật ký `reports/experiments.csv`.
- Giai đoạn 4 (`T05` — `run_stage4_suite()`): Chuỗi thực nghiệm khoa học 1-biến `E02..E13`
  (lọc số 0 cấu trúc, đặc trưng trễ/trượt `lag >= 28`, LOO TE nội fold, tương tác giá/SNAP,
  so sánh hàm mất mát Tweedie/Poisson, đa dạng họ mô hình CatBoost/XGBoost, tinh chỉnh Optuna
  `TPESampler(seed=42)`, Nested LOFO OOF Blending + Category-Scale Reconciliation, `E11` xu
  hướng/nghi hết hàng, `E11-DIR` ràng buộc đơn điệu giá, `E12` LightGBM `L9` + Nested LOFO
  Reconciliation và `E13` PyTorch Residual MLP + Entity Embeddings `L9`).
- Chống rò rỉ nghiêm ngặt `L1.1`–`L3.3`: khóa cứng `data/processed/folds.csv` (`d_1..d_1913`),
  tuyệt đối không mở `sales_train_evaluation.csv`, hỗ trợ profile RAM Colab High-RAM (`51200 MB`) và
  máy cục bộ (`configs/local.yaml`, `configs/stage4.yaml`, `24576 MB`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import tracemalloc
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _deep_merge,
    _load_layered_config,
    _read_yaml_dict,
    _resolve_override_path,
    get_reproducibility_metadata,
    seed_everything,
)
from m5_forecasting.dataset import (
    STAGE2_MAX_VALID_DAY,
    _extract_sorted_day_columns,
    _validate_valid_end_day,
    load_stage2_raw_tables,
    validate_locked_folds_frame,
)
from m5_forecasting.evaluate import (
    M5_HIERARCHY_LEVEL_COLS,
    check_satisficing_metrics,
    compute_rmsse,
    compute_rmsse_denominators_2d,
    compute_wrmsse,
)
from m5_forecasting.temporal_integrity import (
    CONTEXT_FINGERPRINT_VERSION,
    DEFAULT_E10_CANDIDATE_EXP_IDS,
    STAGE4_SELECTION_PROTOCOL_VERSION,
    DatasetFingerprintCache,
    _hash_2d_cols_sha256,
    canonical_all_fold_positions,
    canonical_past_fold_positions,
    compute_optuna_trial_history_sha256,
    derive_stable_fold_seed,
    hash_canonical_json,
    hash_hierarchy_sha256,
    hash_sku_order_sha256,
    is_valid_finite_nonneg_number,
    restore_tpe_sampler_state,
    serialize_tpe_sampler_state,
    validate_experiment_metadata,
    validate_nonneg_int_config,
    validate_oof_array,
    validate_positive_int_config,
)

# Danh sách 17 đặc trưng cơ bản nhân quả đúng ranh giới E01 (IMPLEMENTATION_PLAN.md §4.3):
# Chỉ dùng định danh phân cấp tĩnh + lịch cơ bản + giá bán tuần gốc (`sell_price`).
# Tuyệt đối KHÔNG làm sớm E02 (lọc số 0 cấu trúc), E03 (lag/rolling), E04 (LOO TE)
# hay E05 (tương tác SNAP × cat_id).
E01_STATIC_CATEGORICAL_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)
E01_EVENT_CATEGORICAL_COLS: tuple[str, ...] = (
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
)
E01_FEATURE_NAMES: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "wday",
    "month",
    "year",
    "mday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "sell_price",
)
E01_CATEGORICAL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 9, 10, 11, 12)
HIERARCHY_METADATA_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)


_META_SINGLE_PATH_KEYS: tuple[str, ...] = (
    "oof_path",
    "fallback_oof_path",
    "raw_oof_path",
    "meta_path",
    "optuna_study_path",
)
_META_LIST_PATH_KEYS: tuple[str, ...] = ("model_files",)

# Phiên bản chuẩn cho công thức WRMSSE, quy tắc lọc structural zeros và phân bổ L9 -> L12.
# Metadata/checkpoint cũ không có hoặc khác phiên bản này sẽ bị nhận diện là không tương thích.
WRMSSE_METRIC_VERSION: str = "m5_guide_leading_zero_v2"
STRUCTURAL_ZERO_RULE_VERSION: str = "causal_release_price_gt0_v2"
RECONCILIATION_VERSION: str = "l9_to_l12_masked_base_v2"
TEMPORAL_CV_PROTOCOL_VERSION: str = "strict_temporal_inner_val_v4"
ENSEMBLE_SELECTION_VERSION: str = "strict_past_only_temporal_v4"
L9_WEIGHT_WINDOW_VERSION: str = "causal_inner_train_split_w_v4"
TREND_STOCKOUT_IMPL_VERSION: str = "in_window_triple_zero_v2"
LOO_TE_IMPL_VERSION: str = "strict_loo_prior_v2"
OOF_FINGERPRINT_ALGORITHM: str = "sha256"


def _feature_impl_versions_for_spec(spec: Stage4FeatureSpec | None) -> dict[str, str]:
    """Trả về phiên bản cài đặt đặc trưng Phần 03 chỉ cho các nhóm thực sự bật trong `spec`."""
    if spec is None:
        return {}
    versions: dict[str, str] = {}
    if spec.use_trend_stockout_features:
        versions["trend_stockout_impl_version"] = TREND_STOCKOUT_IMPL_VERSION
    if spec.use_loo_te:
        versions["loo_te_impl_version"] = LOO_TE_IMPL_VERSION
    return versions


def _split_outer_train_inner_val(
    tr_idx: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tách `outer train` thành `(inner_train, inner_val)` theo thời gian cho dừng sớm/tuning."""
    tr_arr = np.asarray(tr_idx, dtype=np.int64)
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if len(tr_arr) <= h:
        raise ValueError(
            f"outer train length ({len(tr_arr)}) must be strictly greater than horizon ({h}) "
            "to carve out a non-empty inner_train and inner_val split."
        )
    return tr_arr[:-h], tr_arr[-h:]


def _validate_reference_wrmsse(
    reference_wrmsse: float,
    exp_id: str,
    reference_exp_id: str | None = None,
) -> float:
    """Xác nhận điểm đối chứng là số thực hữu hạn không âm trước khi so sánh keep/discard."""
    ref_label = f" (baseline={reference_exp_id})" if reference_exp_id else ""
    if isinstance(reference_wrmsse, (bool, np.bool_)):
        raise ValueError(
            f"[{exp_id}] Invalid reference_wrmsse{ref_label}: expected finite float, "
            f"got {reference_wrmsse!r}"
        )
    try:
        val = float(reference_wrmsse)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"[{exp_id}] Invalid reference_wrmsse{ref_label}: expected finite float, "
            f"got {reference_wrmsse!r}"
        ) from exc
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(
            f"[{exp_id}] reference_wrmsse{ref_label} must be finite and >= 0.0, got {val!r}"
        )
    return val


def _eligible_past_fold_positions(
    fold_splits: Sequence[dict[str, Any]],
    target_pos: int,
) -> list[int]:
    """Trả về các vị trí fold quá khứ thỏa mãn `end_val[j] <= end_train[f]`, sắp theo ngày."""
    return canonical_past_fold_positions(fold_splits, target_pos)


def _compute_l9_group_weights(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    w_days: np.ndarray,
    *,
    fold_id: int | None = None,
    window_label: str = "weight_window",
    sku_ids: Sequence[str] | None = None,
    day_labels: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính trọng số doanh thu cấp L9: `R[g] = sum(sales*price)`, `w[g] = n_g * R[g] / sum(R)`.

    Đồng bộ quy tắc kiểm tra dữ liệu với `M5HierarchyMatrixEvaluator.compute_weights`:
    - Từ chối doanh số âm hoặc không hữu hạn.
    - Từ chối giá vô hạn hoặc âm.
    - Từ chối doanh số dương đi kèm giá thiếu (`NaN`) hoặc `<= 0` (không âm thầm quy về 0).
    - Chỉ quy giá `NaN` thành `0.0` tại các ô `sales == 0` (chính sách structural zero).
    """
    if n_groups < 1:
        raise ValueError(f"n_groups must be >= 1, got {n_groups}")
    w_arr = np.asarray(w_days, dtype=np.int64)
    if len(w_arr) == 0:
        gw = np.full(n_groups, 1.0 / float(n_groups), dtype=np.float64)
        return gw, np.ones(n_groups, dtype=np.float64)

    sales_w = np.asarray(sales_mat[:, w_arr], dtype=np.float64)
    price_w = np.asarray(price_mat[:, w_arr], dtype=np.float64)
    ctx_prefix = (
        f"[L9 {window_label}" + (f", fold={fold_id}" if fold_id is not None else "") + "] "
    )

    def _loc_str(s_idx: int, d_pos: int) -> str:
        day_idx = int(w_arr[d_pos])
        sku_part = (
            f"sku={sku_ids[s_idx]} (row={s_idx})"
            if sku_ids is not None and s_idx < len(sku_ids)
            else f"row={s_idx}"
        )
        day_part = (
            f"day={day_labels[day_idx]} (col={day_idx})"
            if day_labels is not None and day_idx < len(day_labels)
            else f"col={day_idx}"
        )
        return f"{sku_part}, {day_part}"

    bad_sales = (~np.isfinite(sales_w)) | (sales_w < 0.0)
    if np.any(bad_sales):
        s_i, d_p = np.argwhere(bad_sales)[0]
        raise ValueError(
            f"{ctx_prefix}Invalid sales value ({sales_w[s_i, d_p]!r}) at "
            f"{_loc_str(int(s_i), int(d_p))}: sales must be finite and >= 0."
        )

    bad_price = np.isinf(price_w) | (price_w < 0.0)
    if np.any(bad_price):
        s_i, d_p = np.argwhere(bad_price)[0]
        raise ValueError(
            f"{ctx_prefix}Invalid sell_price ({price_w[s_i, d_p]!r}) at "
            f"{_loc_str(int(s_i), int(d_p))}: price must be finite and >= 0."
        )

    pos_sales_bad_price = (sales_w > 0.0) & ((~np.isfinite(price_w)) | (price_w <= 0.0))
    if np.any(pos_sales_bad_price):
        s_i, d_p = np.argwhere(pos_sales_bad_price)[0]
        raise ValueError(
            f"{ctx_prefix}Positive sales ({sales_w[s_i, d_p]:.4f}) encountered with missing or "
            f"non-positive sell_price ({price_w[s_i, d_p]!r}) at {_loc_str(int(s_i), int(d_p))}. "
            "Refusing to treat missing price on positive sales as zero revenue."
        )

    safe_price_w = np.where(sales_w > 0.0, price_w, 0.0)
    rev_s = (sales_w * safe_price_w).sum(axis=1)
    rev_g = np.zeros(n_groups, dtype=np.float64)
    for g in range(n_groups):
        rev_g[g] = rev_s[group_codes == g].sum()
    rev_sum = float(rev_g.sum())
    if not np.isfinite(rev_sum) or rev_sum <= 0.0:
        gw = np.full(n_groups, 1.0 / float(n_groups), dtype=np.float64)
    else:
        gw = rev_g / rev_sum
    return gw, gw * float(n_groups)


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 ổn định theo từng khối dữ liệu để tránh tăng RAM không cần thiết."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Ghi JSON qua tệp tạm cùng thư mục rồi thay thế nguyên tử bằng `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _apply_config_paths(
    paths: M5Paths,
    cfg: dict[str, Any],
    *,
    explicit_override: dict[str, Any] | None = None,
) -> M5Paths:
    """Áp dụng cấu hình thư mục đầu ra phiên bản mới (vd. `models/v2_m5_guide_wrmsse`) nếu có.

    Chỉ ghi đè khi workspace có thư mục `configs/` riêng hoặc caller truyền tường minh `paths`
    trong `explicit_override`, tránh làm lệch thư mục tạm của unit test dùng `tmp_path`.
    """
    explicit_paths_cfg = (explicit_override or {}).get("paths") or {}
    has_explicit_paths = bool(explicit_paths_cfg)
    if not (paths.configs_dir.is_dir() or has_explicit_paths):
        return paths
    paths_cfg = cfg.get("paths") or {}
    updates: dict[str, Path] = {}
    default_models = (paths.root / "models").resolve()
    default_reports = (paths.root / "reports").resolve()
    default_figures = (paths.root / "reports" / "figures").resolve()

    if paths.models_dir.resolve() == default_models and paths_cfg.get("models_dir"):
        updates["models_dir"] = (paths.root / str(paths_cfg["models_dir"])).resolve()
    if paths.reports_dir.resolve() == default_reports and paths_cfg.get("reports_dir"):
        updates["reports_dir"] = (paths.root / str(paths_cfg["reports_dir"])).resolve()
    if paths.figures_dir.resolve() == default_figures:
        if (
            "reports_dir" in explicit_paths_cfg
            and "figures_dir" not in explicit_paths_cfg
            and "reports_dir" in updates
        ):
            updates["figures_dir"] = updates["reports_dir"] / "figures"
        elif paths_cfg.get("figures_dir"):
            updates["figures_dir"] = (paths.root / str(paths_cfg["figures_dir"])).resolve()
    return replace(paths, **updates) if updates else paths


def _exp_id_slug(exp_id: str) -> str:
    """Chuẩn hóa mã thí nghiệm sang tiền tố tệp an toàn (vd: `E11-DIR` -> `e11dir`)."""
    return str(exp_id).lower().replace("-", "").replace("_", "")


def _to_portable_artifact_path(path: Path | str, project_root: Path) -> str:
    """Chuyển đường dẫn artifact sang dạng tương đối POSIX (`models/...`) để di động đa HĐH."""
    p = Path(path)
    try:
        return p.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _prepare_portable_meta_payload(
    result: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Tạo bản sao metadata có đường dẫn tương đối chuẩn POSIX để lưu đĩa an toàn giữa các HĐH."""
    payload = dict(result)
    for key in _META_SINGLE_PATH_KEYS:
        val = payload.get(key)
        if isinstance(val, (str, Path)) and str(val).strip():
            payload[key] = _to_portable_artifact_path(val, project_root)
    for key in _META_LIST_PATH_KEYS:
        vals = payload.get(key)
        if isinstance(vals, list):
            payload[key] = [
                _to_portable_artifact_path(v, project_root)
                if isinstance(v, (str, Path)) and str(v).strip()
                else v
                for v in vals
            ]
    return payload


@dataclass(frozen=True)
class ExperimentRecord:
    """Bản ghi có cấu trúc cho từng thí nghiệm đổi đúng một biến (`E00..En`).

    Giữ lại cả các thử nghiệm `"discard"` để đảm bảo tính minh bạch và truy vết khoa học.
    """

    exp_id: str
    hypothesis: str
    model_name: str
    val_wrmsse_mean: float
    val_wrmsse_std: float
    train_time_sec: float
    peak_ram_mb: float
    decision: Literal["keep", "discard", "baseline"]
    notes: str = ""
    reference_exp_id: str | None = None
    reference_wrmsse: float | None = None
    delta_wrmsse: float | None = None


class SeasonalNaiveBaseline(BaseEstimator, RegressorMixin):
    """Mô hình nền phi-ML Tầng 1 theo quy luật mùa vụ ngây thơ (Seasonal Naive).

    Với mỗi dòng `(nhóm, t)`, tra cứu doanh số tại `t - seasonality` (hoặc quay vòng trên
    `seasonality` quan sát gần nhất của nhóm đó) và cắt ngưỡng dự báo ở `>= 0.0`.
    """

    def __init__(
        self,
        seasonality: int = 7,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo tham số chu kỳ mùa vụ và tên cột nhóm/thời gian/mục tiêu."""
        self.seasonality = seasonality
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _extract_group_keys(self, X: pd.DataFrame) -> list[Any]:
        """Tạo danh sách khóa nhóm (đơn hoặc tuple) từ `group_cols` của `X`.

        Tham số:
            X: Bảng dữ liệu đầu vào cần trích xuất khóa nhóm.

        Trả về:
            Danh sách khóa định danh cho từng dòng trong `X`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `group_cols`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].tolist()
        return list(zip(*(X[col].tolist() for col in self.group_cols)))

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> SeasonalNaiveBaseline:
        """Lưu lịch sử doanh số đã sắp xếp xác định theo từng nhóm.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa cột nhóm, thời gian (và tùy chọn `target_col`).
            y: Chuỗi nhãn doanh số; nếu `None` sẽ đọc từ `X[self.target_col]`.

        Trả về:
            Chính đối tượng đã fit (`self`).

        Ngoại lệ:
            ValueError: Nếu tham số không hợp lệ, thiếu cột, lệch độ dài hoặc dữ liệu rỗng.
        """
        if self.seasonality < 1:
            raise ValueError(f"seasonality must be >= 1, got {self.seasonality}")
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        if y is not None:
            target = np.asarray(y, dtype=np.float64)
            if len(target) != len(X):
                raise ValueError(f"y length ({len(target)}) != X length ({len(X)})")
        elif self.target_col in X.columns:
            target = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            raise ValueError(
                f"Target must be supplied via `y` or column `{self.target_col}` in X"
            )

        if len(X) == 0:
            raise ValueError("Cannot fit SeasonalNaiveBaseline on empty data")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)

        work = pd.DataFrame({"__key__": keys, "__t__": times, "__y__": target})
        # Dùng mergesort để bảo toàn thứ tự ổn định khi có bản ghi trùng khóa thời gian.
        work = work.sort_values(["__key__", "__t__"], kind="mergesort")

        self.group_history_: dict[Any, tuple[int, dict[int, float], np.ndarray]] = {}
        for key, grp in work.groupby("__key__", sort=False):
            t_arr = grp["__t__"].to_numpy(dtype=np.int64)
            # Cắt âm ở >= 0.0 vì doanh số thực tế không thể nhận giá trị âm.
            y_arr = np.clip(grp["__y__"].to_numpy(dtype=np.float64), 0.0, None)
            day_map = {int(t_val): float(y_val) for t_val, y_val in zip(t_arr, y_arr)}
            self.group_history_[key] = (int(t_arr[-1]), day_map, y_arr)

        self.global_fallback_: float = float(np.clip(np.mean(target), 0.0, None))
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Dự báo doanh số không âm bằng phép tra cứu lag mùa vụ cho từng dòng.

        Tham số:
            X: Bảng dữ liệu cần dự báo, bắt buộc có `group_cols` và `time_col`.

        Trả về:
            Mảng NumPy 1D chứa giá trị dự báo đã cắt ngưỡng `>= 0.0`.

        Ngoại lệ:
            NotFittedError: Nếu mô hình chưa được gọi `fit`.
            ValueError: Nếu thiếu cột thời gian hoặc cột nhóm bắt buộc.
        """
        check_is_fitted(self, ["group_history_", "global_fallback_"])
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)
        preds = np.empty(len(X), dtype=np.float64)

        for idx, (key, t_val) in enumerate(zip(keys, times)):
            t_int = int(t_val)
            # Ưu tiên tra cứu chính xác t - seasonality; nhóm chưa từng thấy dùng trung bình.
            if key not in self.group_history_:
                preds[idx] = self.global_fallback_
                continue

            last_day, day_map, y_arr = self.group_history_[key]
            lag_day = t_int - self.seasonality
            if lag_day in day_map:
                preds[idx] = day_map[lag_day]
            # Khi vượt quá ngày cuối lịch sử, lặp vòng trên cửa sổ `seasonality` ngày gần nhất.
            elif t_int > last_day:
                tail = y_arr[-self.seasonality :]
                pos = (t_int - last_day - 1) % len(tail)
                preds[idx] = float(tail[pos])
            else:
                preds[idx] = float(y_arr[-1])

        return np.clip(preds, 0.0, None)


def get_process_rss_mb() -> float:
    """Đo bộ nhớ RSS hiện tại của tiến trình tính bằng MB (dùng `psutil` nếu có)."""
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0**2))
    except ImportError:
        if tracemalloc.is_tracing():
            current, _ = tracemalloc.get_traced_memory()
            return float(current / (1024.0**2))
        return 0.0


def get_process_peak_wset_mb() -> float | None:
    """Trả về đỉnh RAM mức hệ điều hành (MB: Windows `peak_wset`, POSIX `ru_maxrss`)."""
    try:
        import psutil

        mem = psutil.Process(os.getpid()).memory_info()
        peak_wset = getattr(mem, "peak_wset", None)
        if peak_wset is not None:
            return float(peak_wset / (1024.0**2))
    except ImportError:
        pass
    # Dự phòng đa nền tảng (Google Colab/Linux trả KB, macOS trả byte).
    try:
        import resource

        ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if ru_maxrss > 0.0:
            divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
            return float(ru_maxrss / divisor)
    except (ImportError, AttributeError, ValueError):
        pass
    return None


class PeakRamTracker:
    """Theo dõi mức sử dụng RAM đỉnh (MB) một cách trung thực trong một phiên thí nghiệm."""

    def __init__(self, include_os_peak: bool = False) -> None:
        """Khởi tạo bộ đo RAM với tùy chọn cộng gộp `peak_wset` mức hệ điều hành."""
        self.include_os_peak = include_os_peak
        self.peak_mb: float = 0.0
        self.sample()

    def sample(self) -> float:
        """Lấy mẫu RSS hiện tại và cập nhật ngưỡng đỉnh `peak_mb`."""
        current = get_process_rss_mb()
        if current > self.peak_mb:
            self.peak_mb = current
        if self.include_os_peak:
            os_peak = get_process_peak_wset_mb()
            if os_peak is not None and os_peak > self.peak_mb:
                self.peak_mb = os_peak
        return current


class M5HierarchyMatrixEvaluator:
    """Bộ đánh giá WRMSSE 12 cấp vector hóa trên ma trận 2D `(n_series, n_days)`.

    Xây dựng sẵn ma trận tổng hợp thưa CSR `S` kích thước `(n_agg_series, n_bottom)` một lần
    duy nhất (ví dụ `42.840 × 30.490` chỉ chiếm `< 5 MB`), giúp tính chính xác WRMSSE 12 cấp
    khớp tuyệt đối `evaluate_m5_hierarchy()` (sai số `<= 1e-9`) mà không cần pivot bảng dài
    58,3 triệu dòng.
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        metadata_cols: tuple[str, ...] = HIERARCHY_METADATA_COLS,
    ) -> None:
        """Khởi tạo ma trận tổng hợp 12 cấp CSR từ các cột siêu dữ liệu cấp đáy."""
        missing = [col for col in metadata_cols if col not in metadata_df.columns]
        if missing:
            raise ValueError(f"Missing hierarchy metadata column(s): {missing}")
        if metadata_df.empty:
            raise ValueError("metadata_df must not be empty")
        if metadata_df[list(metadata_cols)].isna().any().any():
            raise ValueError("metadata_df contains null values in hierarchy metadata columns")

        self.metadata_cols = metadata_cols
        self.n_bottom = int(len(metadata_df))
        self.sku_order_sha256 = hash_sku_order_sha256(metadata_df)
        self.hierarchy_sha256 = hash_hierarchy_sha256(metadata_df)
        meta_str = pd.DataFrame(
            {col: metadata_df[col].astype(str).to_numpy() for col in metadata_cols}
        )

        row_indices: list[np.ndarray] = []
        col_indices: list[np.ndarray] = []
        level_id_parts: list[np.ndarray] = []
        series_id_parts: list[str] = []
        bottom_arange = np.arange(self.n_bottom, dtype=np.int32)
        row_offset = 0

        for level_id, group_cols in enumerate(M5_HIERARCHY_LEVEL_COLS, start=1):
            if not group_cols:
                row_indices.append(np.full(self.n_bottom, row_offset, dtype=np.int32))
                col_indices.append(bottom_arange)
                level_id_parts.append(np.array([level_id], dtype=np.int32))
                series_id_parts.append("TOTAL")
                row_offset += 1
            else:
                # Khớp thứ tự nhóm sort=True, observed=True với `aggregate_hierarchy_levels()`.
                group_by: str | list[str] = (
                    group_cols[0] if len(group_cols) == 1 else list(group_cols)
                )
                grouped = meta_str.groupby(group_by, sort=True, observed=True)
                group_codes = grouped.ngroup().to_numpy(dtype=np.int32)
                n_groups = int(group_codes.max()) + 1
                row_indices.append(group_codes + row_offset)
                col_indices.append(bottom_arange)
                level_id_parts.append(np.full(n_groups, level_id, dtype=np.int32))
                for key in grouped.groups.keys():
                    if len(group_cols) == 1:
                        series_id_parts.append(str(key))
                    else:
                        series_id_parts.append("|".join(str(part) for part in key))
                row_offset += n_groups

        all_rows = np.concatenate(row_indices)
        all_cols = np.concatenate(col_indices)
        ones = np.ones(len(all_rows), dtype=np.float64)
        self.agg_matrix = sparse.csr_matrix(
            (ones, (all_rows, all_cols)),
            shape=(row_offset, self.n_bottom),
        )
        self.level_ids = np.concatenate(level_id_parts)
        self.series_ids = series_id_parts
        self.n_agg_series = int(row_offset)
        self.n_levels = len(M5_HIERARCHY_LEVEL_COLS)
        self.level_masks: dict[int, np.ndarray] = {
            lvl: (self.level_ids == lvl) for lvl in range(1, self.n_levels + 1)
        }

    def compute_weights(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        window_days: int = M5_FORECAST_HORIZON,
    ) -> np.ndarray:
        """Tính vector trọng số 12 cấp chỉ từ `window_days` ngày cuối tập Train (`L2`).

        Tham số:
            train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
            train_prices_2d: Ma trận giá bán huấn luyện `(n_bottom, n_train)` (có thể chứa `NaN`
                ở ô chưa mở bán với `sales == 0`).
            window_days: Số ngày cuối tập Train dùng tính trọng số doanh thu đô-la.

        Trả về:
            Mảng trọng số 1D kích thước `(n_agg_series,)` có tổng bằng `1.0`.
        """
        window_days = validate_positive_int_config(window_days, "window_days")
        sales_arr = np.asarray(train_sales_2d)
        prices_arr = np.asarray(train_prices_2d)
        if sales_arr.ndim != 2 or prices_arr.ndim != 2:
            raise ValueError(
                "train_sales_2d and train_prices_2d must be 2D arrays; "
                f"got ndim={sales_arr.ndim} and {prices_arr.ndim}"
            )
        if sales_arr.shape != prices_arr.shape:
            raise ValueError(
                "train_sales_2d and train_prices_2d must have identical shape; "
                f"got {sales_arr.shape} vs {prices_arr.shape}"
            )
        if sales_arr.shape[0] != self.n_bottom or sales_arr.shape[1] < 1:
            raise ValueError(
                f"Expected shape ({self.n_bottom}, >=1), got {sales_arr.shape}"
            )

        w_days = min(int(window_days), int(sales_arr.shape[1]))
        sales_win = np.asarray(sales_arr[:, -w_days:], dtype=np.float64)
        prices_win = np.asarray(prices_arr[:, -w_days:], dtype=np.float64)

        if not np.isfinite(sales_win).all():
            raise ValueError("Train sales must be finite")
        if np.any(sales_win < 0.0):
            raise ValueError("Train sales must be non-negative")
        nan_price_mask = np.isnan(prices_win)
        if np.any(nan_price_mask & (sales_win > 0.0)):
            raise ValueError(
                "Positive train sales encountered with NaN sell_price in weight window"
            )
        if np.any(
            (~nan_price_mask)
            & (sales_win > 0.0)
            & ((~np.isfinite(prices_win)) | (prices_win <= 0.0))
        ):
            raise ValueError(
                "Positive train sales encountered with non-positive or non-finite sell_price "
                "in weight window"
            )
        safe_prices = np.where(nan_price_mask, 0.0, prices_win)
        if np.any(safe_prices < 0.0) or not np.isfinite(safe_prices).all():
            raise ValueError("Train prices must be finite and non-negative")

        bottom_dollars = np.sum(sales_win * safe_prices, axis=1, dtype=np.float64)
        agg_dollars = np.asarray(self.agg_matrix @ bottom_dollars, dtype=np.float64)

        level_target = 1.0 / float(self.n_levels)
        weights = np.empty(self.n_agg_series, dtype=np.float64)
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            lvl_dollars = agg_dollars[mask]
            total_dollar = float(np.sum(lvl_dollars))
            if total_dollar > 0.0:
                weights[mask] = (lvl_dollars / total_dollar) * level_target
            else:
                weights[mask] = level_target / float(len(lvl_dollars))
        return weights

    def compute_rmsse_denominators(
        self,
        train_sales_2d: np.ndarray,
        diff_chunk_size: int = 256,
    ) -> np.ndarray:
        """Tính mẫu số RMSSE chuẩn M5 cho toàn bộ `n_agg_series` theo khối cột ngày.

        Mỗi chuỗi sau cộng gộp chỉ bắt đầu tính sai phân bậc 1 kể từ ngày đầu tiên
        có doanh số dương `s` (`t = s + 1 .. T - 1`), giữ nguyên các số 0 sau `s`.
        Trả về `0.0` nếu chuỗi toàn số 0 hoặc không đủ sai phân sau `s`.
        """
        tr_sales = np.asarray(train_sales_2d, dtype=np.float64)
        if tr_sales.ndim != 2 or tr_sales.shape[0] != self.n_bottom or tr_sales.shape[1] < 2:
            raise ValueError(
                f"train_sales_2d must have shape ({self.n_bottom}, >=2); got {tr_sales.shape}"
            )
        if not np.isfinite(tr_sales).all():
            raise ValueError("train_sales_2d must be finite")
        if np.any(tr_sales < 0.0):
            raise ValueError("train_sales_2d must be non-negative")

        n_train = tr_sales.shape[1]
        first_nz = np.full(self.n_agg_series, n_train, dtype=np.int64)
        sum_sq_diff = np.zeros(self.n_agg_series, dtype=np.float64)
        step = max(1, int(diff_chunk_size))
        prev_col: np.ndarray | None = None

        for start in range(0, n_train, step):
            end = min(start + step, n_train)
            agg_chunk = np.asarray(self.agg_matrix @ tr_sales[:, start:end], dtype=np.float64)

            unresolved = first_nz == n_train
            if np.any(unresolved):
                nz_chunk = agg_chunk[unresolved] > 0.0
                has_nz = nz_chunk.any(axis=1)
                if np.any(has_nz):
                    unresolved_idx = np.flatnonzero(unresolved)
                    found_idx = unresolved_idx[has_nz]
                    first_nz[found_idx] = start + np.argmax(nz_chunk[has_nz], axis=1)

            if prev_col is None:
                if agg_chunk.shape[1] > 1:
                    agg_diff = agg_chunk[:, 1:] - agg_chunk[:, :-1]
                    t_indices = np.arange(1, end, dtype=np.int64)
                    active_mask = t_indices[None, :] > first_nz[:, None]
                    sum_sq_diff += np.sum(
                        np.where(active_mask, agg_diff * agg_diff, 0.0), axis=1
                    )
            else:
                agg_diff = np.empty_like(agg_chunk)
                agg_diff[:, 0] = agg_chunk[:, 0] - prev_col
                if agg_chunk.shape[1] > 1:
                    agg_diff[:, 1:] = agg_chunk[:, 1:] - agg_chunk[:, :-1]
                t_indices = np.arange(start, end, dtype=np.int64)
                active_mask = t_indices[None, :] > first_nz[:, None]
                sum_sq_diff += np.sum(
                    np.where(active_mask, agg_diff * agg_diff, 0.0), axis=1
                )

            prev_col = agg_chunk[:, -1].copy()

        active_diffs = np.maximum(0, (n_train - 1) - first_nz)
        return np.where(active_diffs > 0, sum_sq_diff / np.maximum(active_diffs, 1), 0.0)

    def evaluate_fold(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        val_true_2d: np.ndarray,
        val_pred_2d: np.ndarray,
        weight_window_days: int = M5_FORECAST_HORIZON,
        diff_chunk_size: int = 256,
    ) -> dict[str, Any]:
        """Đánh giá WRMSSE 12 cấp vector hóa cho 1 fold với mức RAM tối thiểu.

        Khớp công thức toán học của `evaluate_m5_hierarchy()` (sai số `<= 1e-9`), tính mẫu số
        RMSSE từ ngày bán dương đầu tiên của từng chuỗi sau cộng gộp và chia khối theo cột
        thời gian để tránh cấp phát ma trận `(42.840 × 1.885)` dày đặc trong RAM.

        Tham số:
            train_sales_2d: Ma trận doanh số Train `(n_bottom, n_train)` (`n_train >= 2`).
            train_prices_2d: Ma trận giá Train `(n_bottom, n_train)`.
            val_true_2d: Ma trận doanh số thực tế Val `(n_bottom, horizon)`.
            val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
            weight_window_days: Số ngày cuối Train dùng tính trọng số doanh thu (`L2`).
            diff_chunk_size: Kích thước khối cột ngày khi tính mẫu số sai phân RMSSE.

        Trả về:
            Từ điển gồm `wrmsse`, `level_wrmsse` (`1..12`), `n_series`, `rmsse_mean`.
        """
        tr_sales = np.asarray(train_sales_2d, dtype=np.float64)
        va_true = np.asarray(val_true_2d, dtype=np.float64)
        va_pred = np.asarray(val_pred_2d, dtype=np.float64)

        if tr_sales.ndim != 2 or tr_sales.shape[0] != self.n_bottom or tr_sales.shape[1] < 2:
            raise ValueError(
                f"train_sales_2d must have shape ({self.n_bottom}, >=2); got {tr_sales.shape}"
            )
        if va_true.ndim != 2 or va_pred.ndim != 2 or va_true.shape != va_pred.shape:
            raise ValueError("val_true_2d and val_pred_2d must be 2D arrays of identical shape")
        if va_true.shape[0] != self.n_bottom or va_true.shape[1] < 1:
            raise ValueError(
                f"val_true_2d must have shape ({self.n_bottom}, >=1); got {va_true.shape}"
            )
        if not (
            np.isfinite(tr_sales).all()
            and np.isfinite(va_true).all()
            and np.isfinite(va_pred).all()
        ):
            raise ValueError("Inputs to evaluate_fold must be finite")
        if np.any(tr_sales < 0.0) or np.any(va_true < 0.0):
            raise ValueError("train_sales_2d and val_true_2d must be non-negative")

        weights = self.compute_weights(
            train_sales_2d=tr_sales,
            train_prices_2d=train_prices_2d,
            window_days=weight_window_days,
        )

        # Tính mẫu số RMSSE chuẩn M5 theo khối cột ngày (giữ đỉnh RAM < 200 MB).
        denom = self.compute_rmsse_denominators(tr_sales, diff_chunk_size=diff_chunk_size)

        agg_true = np.asarray(self.agg_matrix @ va_true, dtype=np.float64)
        agg_pred = np.asarray(self.agg_matrix @ va_pred, dtype=np.float64)
        numer = np.mean((agg_true - agg_pred) ** 2, axis=1)

        # Áp dụng chính xác quy tắc mẫu số 0 giống `compute_rmsse()` trong `evaluate.py`.
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        rmsse_vals = np.where(
            (denom == 0.0) & (numer == 0.0),
            0.0,
            np.sqrt(numer / safe_denom),
        )

        total_wrmsse = compute_wrmsse(rmsse_vals, weights)
        level_wrmsse: dict[int, float] = {}
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            level_wrmsse[lvl] = float(np.sum(rmsse_vals[mask] * weights[mask]) * self.n_levels)

        return {
            "wrmsse": float(total_wrmsse),
            "level_wrmsse": level_wrmsse,
            "n_series": self.n_agg_series,
            "rmsse_mean": float(np.mean(rmsse_vals)),
        }


def evaluate_m5_hierarchy_matrix(
    metadata_df: pd.DataFrame,
    train_sales_2d: np.ndarray,
    train_prices_2d: np.ndarray,
    val_true_2d: np.ndarray,
    val_pred_2d: np.ndarray,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Hàm tiện ích đánh giá WRMSSE 12 cấp vector hóa trực tiếp từ ma trận 2D.

    Tham số:
        metadata_df: Bảng chứa 5 cột định danh phân cấp (`item_id..state_id`) khớp hàng ma trận.
        train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
        train_prices_2d: Ma trận giá huấn luyện `(n_bottom, n_train)`.
        val_true_2d: Ma trận giá trị thực tế Val `(n_bottom, horizon)`.
        val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
        weight_window_days: Số ngày cuối tập Train dùng tính trọng số (`L2`).

    Trả về:
        Từ điển kết quả gồm `wrmsse`, `level_wrmsse`, `n_series`, `rmsse_mean`.
    """
    evaluator = M5HierarchyMatrixEvaluator(metadata_df)
    return evaluator.evaluate_fold(
        train_sales_2d=train_sales_2d,
        train_prices_2d=train_prices_2d,
        val_true_2d=val_true_2d,
        val_pred_2d=val_pred_2d,
        weight_window_days=weight_window_days,
    )


def predict_seasonal_naive_matrix(
    train_sales_2d: np.ndarray,
    train_days: Sequence[int],
    val_days: Sequence[int],
    seasonality: int = 7,
    clip_min: float = 0.0,
) -> np.ndarray:
    """Dự báo Seasonal Naive vector hóa trên ma trận 2D `(n_series, n_train)`.

    Khớp hoàn toàn logic tra cứu `t - seasonality` và quay vòng cửa sổ cuối của
    `SeasonalNaiveBaseline` nhưng không dùng vòng lặp Python trên từng chuỗi SKU.

    Tham số:
        train_sales_2d: Ma trận doanh số Train `(n_series, n_train)` theo thứ tự `train_days`.
        train_days: Dãy chỉ số ngày `d_num` tăng dần tương ứng các cột của `train_sales_2d`.
        val_days: Dãy chỉ số ngày `d_num` cần dự báo.
        seasonality: Chu kỳ mùa vụ (mặc định `7`, hoặc `28` để tham chiếu).
        clip_min: Cận dưới cắt dự báo không âm (mặc định `0.0`).

    Trả về:
        Ma trận dự báo `float64` có shape `(n_series, len(val_days))`.
    """
    if seasonality < 1:
        raise ValueError(f"seasonality must be >= 1, got {seasonality}")
    sales_arr = np.asarray(train_sales_2d, dtype=np.float64)
    if sales_arr.ndim != 2 or sales_arr.shape[1] == 0:
        raise ValueError("train_sales_2d must be a non-empty 2D array")
    if not np.isfinite(sales_arr).all():
        raise ValueError("train_sales_2d must contain only finite values")

    tr_days = np.asarray(list(train_days), dtype=np.int64)
    va_days = np.asarray(list(val_days), dtype=np.int64)
    if len(tr_days) != sales_arr.shape[1]:
        raise ValueError(
            f"train_days length ({len(tr_days)}) != train_sales_2d columns ({sales_arr.shape[1]})"
        )
    if len(np.unique(tr_days)) != len(tr_days):
        raise ValueError("train_days must not contain duplicate day indices")
    if len(va_days) == 0:
        raise ValueError("val_days must not be empty")

    # Đảm bảo thứ tự thời gian ổn định bằng mergesort khi tính tra cứu ngày.
    order = np.argsort(tr_days, kind="mergesort")
    sorted_days = tr_days[order]
    sorted_sales = np.clip(sales_arr[:, order], clip_min, None)

    last_day = int(sorted_days[-1])
    day_to_col = {int(d): idx for idx, d in enumerate(sorted_days)}
    tail = sorted_sales[:, -seasonality:]
    tail_len = tail.shape[1]

    preds = np.empty((sorted_sales.shape[0], len(va_days)), dtype=np.float64)
    for col_out, t_val in enumerate(va_days):
        t_int = int(t_val)
        lag_day = t_int - seasonality
        if lag_day in day_to_col:
            preds[:, col_out] = sorted_sales[:, day_to_col[lag_day]]
        elif t_int > last_day:
            pos = (t_int - last_day - 1) % tail_len
            preds[:, col_out] = tail[:, pos]
        else:
            preds[:, col_out] = sorted_sales[:, -1]

    return np.clip(preds, clip_min, None)


def build_price_matrix(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    day_cols: Sequence[str],
) -> np.ndarray:
    """Dựng ma trận giá bán 2D `float32` kích thước `(n_series, n_days)` theo `(store, item, wk)`.

    Các ô trước tuần mở bán đầu tiên (chưa xuất hiện trong `sell_prices.csv`) giữ nguyên `NaN`
    để LightGBM xử lý tự nhiên mà không rò rỉ tương lai.

    Tham số:
        sales_val_df: Bảng doanh số rộng chứa `store_id` và `item_id`.
        calendar_df: Bảng lịch ánh xạ `d -> wm_yr_wk`.
        prices_df: Bảng giá bán lẻ đã cắt tại `valid_end_day <= 1913`.
        day_cols: Danh sách tên cột ngày `d_1..d_end` đã sắp tăng dần.

    Trả về:
        Ma trận `np.ndarray` kiểu `float32` có shape `(len(sales_val_df), len(day_cols))`.
    """
    n_series = len(sales_val_df)
    n_days = len(day_cols)
    if n_series == 0 or n_days == 0:
        raise ValueError("sales_val_df and day_cols must not be empty")

    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    missing_days = [col for col in day_cols if col not in cal_indexed.index]
    if missing_days:
        raise ValueError(f"Day column(s) missing from calendar_df['d']: {missing_days[:5]}")

    day_weeks = cal_indexed.loc[list(day_cols), "wm_yr_wk"].to_numpy(dtype=np.int32)
    uniq_weeks, week_inv = np.unique(day_weeks, return_inverse=True)

    wk_price = np.full((n_series, len(uniq_weeks)), np.nan, dtype=np.float32)
    if not prices_df.empty:
        # Sắp xếp tất định bằng mergesort trước khi điền ma trận tuần × chuỗi.
        prices_sorted = prices_df.sort_values(
            ["store_id", "item_id", "wm_yr_wk"],
            kind="mergesort",
        )
        key_index = pd.MultiIndex.from_arrays(
            [sales_val_df["store_id"].astype(str), sales_val_df["item_id"].astype(str)]
        )
        key_to_row = pd.Series(np.arange(n_series, dtype=np.int32), index=key_index)
        wk_to_col = pd.Series(np.arange(len(uniq_weeks), dtype=np.int32), index=uniq_weeks)

        p_keys = pd.MultiIndex.from_arrays(
            [prices_sorted["store_id"].astype(str), prices_sorted["item_id"].astype(str)]
        )
        p_rows = key_to_row.reindex(p_keys).to_numpy()
        p_cols = wk_to_col.reindex(prices_sorted["wm_yr_wk"].to_numpy(dtype=np.int32)).to_numpy()
        valid_mask = pd.notna(p_rows) & pd.notna(p_cols)
        if valid_mask.any():
            wk_price[
                p_rows[valid_mask].astype(np.int32),
                p_cols[valid_mask].astype(np.int32),
            ] = prices_sorted["sell_price"].to_numpy(dtype=np.float32)[valid_mask]

    return wk_price[:, week_inv]


class E01FeatureBuilder:
    """Bộ dựng ma trận đặc trưng `float32` gọn nhẹ cho Baseline Tầng 2 (`E01`).

    Tuân thủ nghiêm ngặt ranh giới `E01` của `docs/IMPLEMENTATION_PLAN.md` §4.3:
    chỉ gồm 5 định danh phân cấp tĩnh + 11 biến lịch cơ bản + 1 giá tuần gốc `sell_price`.
    Từ điển mã hóa chuỗi sự kiện (`event_*`) được `fit` nội bộ trên `train_days` của từng fold
    để chặn hoàn toàn rò rỉ `L1.2`.
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
    ) -> None:
        """Chuẩn bị trước các vector tĩnh và vector lịch đã căn khớp `day_cols`."""
        self.sales_val_df = sales_val_df
        self.calendar_df = calendar_df
        self.day_cols = list(day_cols)
        self.n_series = int(len(sales_val_df))
        self.n_days = int(len(day_cols))
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != "
                f"expected ({self.n_series}, {self.n_days})"
            )
        missing_static = [c for c in E01_STATIC_CATEGORICAL_COLS if c not in sales_val_df.columns]
        if missing_static:
            raise ValueError(f"Missing static categorical column(s): {missing_static}")
        if sales_val_df[list(E01_STATIC_CATEGORICAL_COLS)].isna().any().any():
            raise ValueError("sales_val_df contains null values in static categorical columns")

        # Mã hóa danh mục tĩnh theo thứ tự từ điển tăng dần để tất định tuyệt đối.
        self.static_codes: list[np.ndarray] = []
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.float32)
            self.static_codes.append(codes)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        missing_cal_days = [col for col in day_cols if col not in cal_indexed.index]
        if missing_cal_days:
            raise ValueError(
                f"Day column(s) missing from calendar_df['d']: {missing_cal_days[:5]}"
            )
        cal_sub = cal_indexed.loc[list(day_cols)]
        parsed_dates = pd.to_datetime(cal_sub["date"])
        self.wday = cal_sub["wday"].to_numpy(dtype=np.float32)
        self.month = cal_sub["month"].to_numpy(dtype=np.float32)
        self.year = cal_sub["year"].to_numpy(dtype=np.float32)
        self.mday = parsed_dates.dt.day.to_numpy(dtype=np.float32)
        self.snap_ca = cal_sub["snap_CA"].to_numpy(dtype=np.float32)
        self.snap_tx = cal_sub["snap_TX"].to_numpy(dtype=np.float32)
        self.snap_wi = cal_sub["snap_WI"].to_numpy(dtype=np.float32)

        self.raw_events: dict[str, np.ndarray] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            if ev_col in cal_sub.columns:
                raw_series = cal_sub[ev_col]
                filled_events = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled_events.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        self.event_vocabs_: dict[str, dict[str, float]] = {}

    def fit_fold_vocab(self, train_col_indices: np.ndarray) -> E01FeatureBuilder:
        """Học từ điển mã hóa cột sự kiện chỉ trên các ngày huấn luyện của fold (`L1.2`)."""
        self.event_vocabs_ = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            train_vals = self.raw_events[ev_col][train_col_indices]
            unique_events = sorted(set(train_vals.tolist()) | {"NONE"})
            # Quy ước "NONE" luôn mang mã 0.0; sự kiện chưa từng gặp ở Val cũng về 0.0.
            ordered = ["NONE"] + [v for v in unique_events if v != "NONE"]
            self.event_vocabs_[ev_col] = {val: float(idx) for idx, val in enumerate(ordered)}
        return self

    def _encode_event_col(self, ev_col: str, col_indices: np.ndarray) -> np.ndarray:
        """Ánh xạ chuỗi sự kiện trên `col_indices` sang mã số `float32` từ từ điển đã fit."""
        vocab = self.event_vocabs_[ev_col]
        vals = self.raw_events[ev_col][col_indices]
        return np.array([vocab.get(str(v), 0.0) for v in vals], dtype=np.float32)

    def build_matrix(
        self,
        day_col_indices: np.ndarray,
        series_indices: np.ndarray | None = None,
        zero_features: bool = False,
    ) -> np.ndarray:
        """Tạo ma trận đặc trưng 2D `float32` theo thứ tự ngày-ngoài / chuỗi-trong.

        Tham số:
            day_col_indices: Chỉ số cột ngày (0-based tương ứng `day_cols`).
            series_indices: Chỉ số hàng chuỗi tùy chọn (mặc định dùng toàn bộ chuỗi).
            zero_features: Nếu `True`, trả về ma trận toàn `0.0` cho Sanity Check #2.

        Trả về:
            Ma trận `float32` shape `(len(day_col_indices) * n_sel_series, 17)`.
        """
        day_idx = np.asarray(day_col_indices, dtype=np.int64)
        sel_series = (
            np.arange(self.n_series, dtype=np.int64)
            if series_indices is None
            else np.asarray(series_indices, dtype=np.int64)
        )
        n_d = len(day_idx)
        n_s = len(sel_series)
        n_features = len(E01_FEATURE_NAMES)

        if zero_features:
            return np.zeros((n_d * n_s, n_features), dtype=np.float32)

        if not self.event_vocabs_:
            raise RuntimeError("Call fit_fold_vocab() on train days before build_matrix()")

        X = np.empty((n_d * n_s, n_features), dtype=np.float32)
        for j, static_arr in enumerate(self.static_codes):
            X[:, j] = np.tile(static_arr[sel_series], n_d)

        cal_arrays = (
            self.wday[day_idx],
            self.month[day_idx],
            self.year[day_idx],
            self.mday[day_idx],
            self._encode_event_col("event_name_1", day_idx),
            self._encode_event_col("event_type_1", day_idx),
            self._encode_event_col("event_name_2", day_idx),
            self._encode_event_col("event_type_2", day_idx),
            self.snap_ca[day_idx],
            self.snap_tx[day_idx],
            self.snap_wi[day_idx],
        )
        for j, cal_arr in enumerate(cal_arrays, start=5):
            X[:, j] = np.repeat(cal_arr, n_s)

        # Lấy lát giá 2D rồi chuyển vị sang thứ tự ngày-ngoài / chuỗi-trong khớp với nhãn y.
        price_slice = self.price_mat[np.ix_(sel_series, day_idx)]
        X[:, 16] = price_slice.T.reshape(-1)
        return X


def log_experiment(
    record: ExperimentRecord,
    log_csv_path: Path,
    use_mlflow: bool = False,
    replace_existing: bool = False,
) -> Path:
    """Ghi một `ExperimentRecord` vào file CSV (nối thêm hoặc cập nhật theo `exp_id`).

    Tham số:
        record: Bản ghi kết quả thí nghiệm cần lưu.
        log_csv_path: Đường dẫn file nhật ký CSV (ví dụ `reports/experiments.csv`).
        use_mlflow: Nếu `True`, gửi thêm tham số và chỉ số đánh giá lên MLflow.
        replace_existing: Nếu `True`, thay thế bản ghi có cùng `exp_id` tại chỗ để đảm bảo
            tính lũy đẳng (idempotent) khi chạy lại pipeline mà vẫn giữ nguyên thứ tự các
            thí nghiệm khác. Mặc định `False` để tương thích ngược chế độ ghi nối.

    Trả về:
        Đường dẫn `Path` tới file CSV đã ghi.

    Ngoại lệ:
        ImportError: Khi `use_mlflow=True` nhưng môi trường chưa cài `mlflow`.
    """
    csv_path = Path(log_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([asdict(record)])
    if replace_existing and csv_path.is_file() and csv_path.stat().st_size > 0:
        existing_df = pd.read_csv(csv_path)
        if "exp_id" in existing_df.columns:
            match_mask = existing_df["exp_id"].astype(str) == str(record.exp_id)
            if match_mask.any():
                # Thay thế tại vị trí xuất hiện đầu tiên và loại bỏ mọi dòng trùng `exp_id`.
                first_pos = int(np.flatnonzero(match_mask.to_numpy())[0])
                kept_before = existing_df.iloc[:first_pos]
                kept_after = existing_df.iloc[first_pos + 1 :]
                kept_after = kept_after.loc[
                    kept_after["exp_id"].astype(str) != str(record.exp_id)
                ]
                combined = pd.concat([kept_before, row_df, kept_after], ignore_index=True)
            else:
                combined = pd.concat([existing_df, row_df], ignore_index=True)
        else:
            combined = pd.concat([existing_df, row_df], ignore_index=True)
        combined.to_csv(csv_path, index=False)
    else:
        # Chỉ ghi dòng tiêu đề khi file CSV chưa tồn tại hoặc rỗng 0 byte để tránh mất header.
        write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
        row_df.to_csv(csv_path, mode="a", header=write_header, index=False)

    if use_mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "mlflow is required when use_mlflow=True; install mlflow or pass use_mlflow=False."
            ) from exc

        with mlflow.start_run(run_name=record.exp_id):
            mlflow.log_params(
                {
                    "exp_id": record.exp_id,
                    "model_name": record.model_name,
                    "hypothesis": record.hypothesis,
                    "decision": record.decision,
                }
            )
            mlflow.log_metrics(
                {
                    "val_wrmsse_mean": record.val_wrmsse_mean,
                    "val_wrmsse_std": record.val_wrmsse_std,
                    "train_time_sec": record.train_time_sec,
                    "peak_ram_mb": record.peak_ram_mb,
                }
            )
    return csv_path


def _resolve_stage3_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình nền `base` + `cv_temporal` + `baseline` rồi ghi đè `config` truyền vào."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml"),
        override=config,
    )


def _resolve_lgb_bagging_params(lgb_cfg: Mapping[str, Any]) -> tuple[float, int]:
    """Chuẩn hóa cặp `(subsample, subsample_freq)` và kiểm tra mâu thuẫn alias LightGBM."""
    has_sub = "subsample" in lgb_cfg and lgb_cfg["subsample"] is not None
    has_bf = "bagging_fraction" in lgb_cfg and lgb_cfg["bagging_fraction"] is not None
    if has_sub and has_bf:
        sub_v = float(lgb_cfg["subsample"])
        bf_v = float(lgb_cfg["bagging_fraction"])
        if abs(sub_v - bf_v) > 1e-12:
            raise ValueError(
                f"Conflicting LightGBM row-subsampling aliases: "
                f"subsample={sub_v} vs bagging_fraction={bf_v}"
            )
        subsample = sub_v
    elif has_sub:
        subsample = float(lgb_cfg["subsample"])
    elif has_bf:
        subsample = float(lgb_cfg["bagging_fraction"])
    else:
        subsample = 0.8

    has_sf = "subsample_freq" in lgb_cfg and lgb_cfg["subsample_freq"] is not None
    has_freq = "bagging_freq" in lgb_cfg and lgb_cfg["bagging_freq"] is not None
    if has_sf and has_freq:
        sf_v = int(lgb_cfg["subsample_freq"])
        freq_v = int(lgb_cfg["bagging_freq"])
        if sf_v != freq_v:
            raise ValueError(
                f"Conflicting LightGBM bagging-frequency aliases: "
                f"subsample_freq={sf_v} vs bagging_freq={freq_v}"
            )
        subsample_freq = sf_v
    elif has_sf:
        subsample_freq = int(lgb_cfg["subsample_freq"])
    elif has_freq:
        subsample_freq = int(lgb_cfg["bagging_freq"])
    else:
        # Mặc định kích hoạt bagging mỗi vòng khi subsample < 1.0, tắt khi subsample >= 1.0.
        subsample_freq = 1 if subsample < 1.0 else 0

    # Trong LightGBM, khi subsample >= 1.0 (100% số hàng) việc lấy mẫu hàng không hoạt động;
    # chuẩn hóa subsample_freq = 0 để ghi đè `subsample: 1.0` trên baseline.yaml đồng nhất ngữ cảnh.
    if subsample >= 1.0:
        subsample_freq = 0

    return subsample, subsample_freq


def _build_lgb_train_params(lgb_cfg: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
    """Chuẩn hóa từ điển tham số LightGBM tất định từ `configs/baseline.yaml`."""
    n_estimators = int(lgb_cfg.get("n_estimators", 1000))
    early_stopping_rounds = int(lgb_cfg.get("early_stopping_rounds", 50))
    subsample, subsample_freq = _resolve_lgb_bagging_params(lgb_cfg)
    params: dict[str, Any] = {
        "objective": str(lgb_cfg.get("objective", "tweedie")),
        "tweedie_variance_power": float(lgb_cfg.get("tweedie_variance_power", 1.1)),
        "metric": str(lgb_cfg.get("metric", "rmse")),
        "learning_rate": float(lgb_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_cfg.get("num_leaves", 63)),
        "min_child_samples": int(lgb_cfg.get("min_child_samples", 50)),
        "subsample": subsample,
        "subsample_freq": subsample_freq,
        "colsample_bytree": float(lgb_cfg.get("colsample_bytree", 0.8)),
        "random_state": int(lgb_cfg.get("random_state", DEFAULT_SEED)),
        "data_random_seed": int(lgb_cfg.get("data_random_seed", DEFAULT_SEED)),
        "feature_fraction_seed": int(lgb_cfg.get("feature_fraction_seed", DEFAULT_SEED)),
        "bagging_seed": int(lgb_cfg.get("bagging_seed", DEFAULT_SEED)),
        "deterministic": bool(lgb_cfg.get("deterministic", True)),
        "force_col_wise": bool(lgb_cfg.get("force_col_wise", True)),
        "n_jobs": int(lgb_cfg.get("n_jobs", -1)),
        "verbose": -1,
    }
    return params, n_estimators, early_stopping_rounds


def _extract_fold_splits(
    folds_df: pd.DataFrame,
    day_to_col_idx: dict[int, int],
) -> list[dict[str, Any]]:
    """Tách danh sách chỉ số ngày train/val đã sắp xếp tăng dần cho từng fold."""
    splits: list[dict[str, Any]] = []
    for fold_id, sub in folds_df.groupby("fold", sort=True):
        train_days = np.sort(
            sub.loc[sub["split"] == "train", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        val_days = np.sort(
            sub.loc[sub["split"] == "val", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        missing_days = [
            int(d)
            for d in np.concatenate([train_days, val_days])
            if int(d) not in day_to_col_idx
        ]
        if missing_days:
            raise ValueError(
                f"Fold {int(fold_id)} references day index(es) missing from sales table: "
                f"{missing_days[:5]}"
            )
        tr_idx = np.array([day_to_col_idx[int(d)] for d in train_days], dtype=np.int64)
        va_idx = np.array([day_to_col_idx[int(d)] for d in val_days], dtype=np.int64)
        splits.append(
            {
                "fold": int(fold_id),
                "train_days": train_days,
                "val_days": val_days,
                "train_idx": tr_idx,
                "val_idx": va_idx,
            }
        )
    return splits


def _compute_e00_context_fingerprints(
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    *,
    seasonality: int,
    clip_min: float,
    weight_window_days: int,
) -> dict[str, Any]:
    """PT02-L3-01: Tính dấu vân tay ngữ cảnh fit/eval cho E00 (fit KHÔNG chứa nhãn outer val)."""
    fold_schedule: list[dict[str, Any]] = []
    fit_folds: list[dict[str, Any]] = []
    eval_folds: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        tr_days = [int(d) for d in sp.get("train_days", tr_idx + 1)]
        va_days = [int(d) for d in sp.get("val_days", va_idx + 1)]
        sched = {
            "fold": int(sp["fold"]),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "train_start_idx": int(tr_idx[0]),
            "train_end_idx": int(tr_idx[-1]),
            "val_start_idx": int(va_idx[0]),
            "val_end_idx": int(va_idx[-1]),
            "train_start_day": int(tr_days[0]),
            "train_end_day": int(tr_days[-1]),
            "val_start_day": int(va_days[0]),
            "val_end_day": int(va_days[-1]),
        }
        fold_schedule.append(sched)
        tr_sales_sha = _hash_2d_cols_sha256(sales_mat, tr_idx)
        fit_folds.append(
            {
                "schedule": sched,
                "train_sales_sha256": tr_sales_sha,
            }
        )
        eval_folds.append(
            {
                "schedule": sched,
                "train_sales_sha256": tr_sales_sha,
                "train_price_sha256": _hash_2d_cols_sha256(price_mat, tr_idx),
                "val_sales_sha256": _hash_2d_cols_sha256(sales_mat, va_idx),
            }
        )
    fit_sha = hash_canonical_json(
        {
            "version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": "E00",
            "seasonality": int(seasonality),
            "clip_min": float(clip_min),
            "sku_order_sha256": evaluator.sku_order_sha256,
            "hierarchy_sha256": evaluator.hierarchy_sha256,
            "folds": fit_folds,
        }
    )
    eval_sha = hash_canonical_json(
        {
            "version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": "E00",
            "metric_version": WRMSSE_METRIC_VERSION,
            "weight_window_days": int(weight_window_days),
            "sku_order_sha256": evaluator.sku_order_sha256,
            "hierarchy_sha256": evaluator.hierarchy_sha256,
            "folds": eval_folds,
        }
    )
    return {
        "fold_schedule": fold_schedule,
        "fit_context_sha256": fit_sha,
        "eval_context_sha256": eval_sha,
    }


def _format_e01_notes(
    params: Mapping[str, Any],
    *,
    n_estimators: Any,
    fold_best_iterations: Any,
    fold_wrmsse: Sequence[float],
    runtime_profile: str | None = None,
    max_ram_mb_cfg: float | None = None,
    ref_exp_id: str | None = None,
    ref_wrmsse: float | None = None,
    delta_wrmsse: float | None = None,
) -> str:
    """Định dạng chuỗi ghi chú E01 phản ánh đúng `objective` thực tế và đối chứng E00 hiện hành."""
    obj = str(params.get("objective", "tweedie"))
    if obj == "tweedie":
        loss_tag = f"Tweedie p={params.get('tweedie_variance_power', 1.1)}"
    else:
        loss_tag = f"objective={obj}"
    parts = [
        f"Tier-2 End-to-End Baseline ({loss_tag}",
        "17 static+cal+price features",
        f"n_est={n_estimators}",
        f"best_iters={fold_best_iterations}",
    ]
    if runtime_profile is not None:
        parts.append(f"profile={runtime_profile}")
    if max_ram_mb_cfg is not None:
        parts.append(f"max_ram_cfg={max_ram_mb_cfg:.0f}MB")
    if (
        ref_exp_id is not None
        and ref_wrmsse is not None
        and delta_wrmsse is not None
        and np.isfinite(float(ref_wrmsse))
        and np.isfinite(float(delta_wrmsse))
    ):
        parts.append(f"ref={ref_exp_id}({float(ref_wrmsse):.6f})")
        parts.append(f"delta={float(delta_wrmsse):+.6f}")
    else:
        parts.append("ref=none (baseline)")
    parts.append(f"folds={[round(float(v), 4) for v in fold_wrmsse]})")
    return ", ".join(parts)


def run_e00_seasonal_naive(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 1 (`E00` — `SeasonalNaiveBaseline`) trên đủ 5 folds.

    Chạy phiên bản chính `seasonality=7` và phiên bản tham chiếu `fallback_seasonality=28`,
    lưu mảng dự đoán OOF + metadata vào `models/` và ghi log `E00` (`decision="baseline"`).
    """
    t1_cfg = cfg.get("baseline", {}).get("tier1_seasonal_naive", {})
    seasonality = int(t1_cfg.get("seasonality", 7))
    fallback_seasonality = int(t1_cfg.get("fallback_seasonality", 28))
    clip_min = float(t1_cfg.get("clip_min", 0.0))
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_primary = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_train_means: list[float] = []

    for f_pos, split in enumerate(fold_splits):
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        tr_sales = sales_mat[:, tr_idx]
        tr_prices = price_mat[:, tr_idx]
        va_true = sales_mat[:, va_idx]

        pred_mat = predict_seasonal_naive_matrix(
            train_sales_2d=tr_sales,
            train_days=split["train_days"],
            val_days=split["val_days"],
            seasonality=seasonality,
            clip_min=clip_min,
        )
        oof_primary[f_pos] = pred_mat.astype(np.float32)
        eval_res = evaluator.evaluate_fold(
            train_sales_2d=tr_sales,
            train_prices_2d=tr_prices,
            val_true_2d=va_true,
            val_pred_2d=pred_mat,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(eval_res["wrmsse"]))
        fold_level_wrmsse[int(split["fold"])] = eval_res["level_wrmsse"]
        fold_train_means.append(float(np.mean(tr_sales)))
        ram_tracker.sample()

    train_time_sec = float(time.perf_counter() - t_start)

    # Chạy thêm tham chiếu seasonality=28 (không tính vào thời gian chạy chính của s=7).
    oof_fallback = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fallback_fold_wrmsse: list[float] = []
    for f_pos, split in enumerate(fold_splits):
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        pred_fb = predict_seasonal_naive_matrix(
            train_sales_2d=sales_mat[:, tr_idx],
            train_days=split["train_days"],
            val_days=split["val_days"],
            seasonality=fallback_seasonality,
            clip_min=clip_min,
        )
        oof_fallback[f_pos] = pred_fb.astype(np.float32)
        fb_eval = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_fb,
            weight_window_days=weight_window_days,
        )
        fallback_fold_wrmsse.append(float(fb_eval["wrmsse"]))
        ram_tracker.sample()

    if not fold_wrmsse:
        raise ValueError("[E00] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[E00] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    fb_mean = float(np.mean(fallback_fold_wrmsse))
    fb_std = float(np.std(fallback_fold_wrmsse))
    min_pred = float(np.min(oof_primary))
    oof_mean = float(np.mean(oof_primary))

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{seasonality}.npy"
    fb_oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{fallback_seasonality}.npy"
    meta_path = paths.models_dir / "e00_seasonal_naive_meta.json"
    np.save(oof_path, oof_primary)
    np.save(fb_oof_path, oof_fallback)
    oof_sha256 = compute_file_sha256(oof_path)
    fb_oof_sha256 = compute_file_sha256(fb_oof_path)

    e00_ctx = _compute_e00_context_fingerprints(
        evaluator,
        sales_mat,
        price_mat,
        fold_splits,
        seasonality=seasonality,
        clip_min=clip_min,
        weight_window_days=weight_window_days,
    )

    result: dict[str, Any] = {
        "exp_id": "E00",
        "model_name": f"seasonal_naive_{seasonality}",
        "seasonality": seasonality,
        "fallback_seasonality": fallback_seasonality,
        "clip_min": float(clip_min),
        "weight_window_days": int(weight_window_days),
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fallback_val_wrmsse_mean": fb_mean,
        "fallback_val_wrmsse_std": fb_std,
        "fallback_fold_wrmsse": fallback_fold_wrmsse,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": float(ram_tracker.peak_mb),
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": bool(np.isfinite(oof_primary).all()),
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "fold_schedule": e00_ctx["fold_schedule"],
        "sku_order_sha256": evaluator.sku_order_sha256,
        "hierarchy_sha256": evaluator.hierarchy_sha256,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "fit_context_sha256": e00_ctx["fit_context_sha256"],
        "eval_context_sha256": e00_ctx["eval_context_sha256"],
        "oof_path": str(oof_path),
        "oof_sha256": oof_sha256,
        "fallback_oof_path": str(fb_oof_path),
        "fallback_oof_sha256": fb_oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": "disabled",
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "meta_path": str(meta_path),
    }

    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv:
        notes = (
            f"Tier-1 Non-ML Proxy (s={seasonality}); ref s={fallback_seasonality} "
            f"WRMSSE={fb_mean:.6f}+/-{fb_std:.6f}; folds={[round(v, 4) for v in fold_wrmsse]}"
        )
        record = ExperimentRecord(
            exp_id="E00",
            hypothesis=(
                f"San toi thieu Tier-1: lap chu ky {seasonality} ngay gan nhat "
                "(SeasonalNaiveBaseline tren 5 folds co dinh)"
            ),
            model_name=f"seasonal_naive_{seasonality}",
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=train_time_sec,
            peak_ram_mb=float(ram_tracker.peak_mb),
            decision="baseline",
            notes=notes,
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )

    return result


def run_e01_lightgbm_baseline(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    e00_val_wrmsse_mean: float | None = None,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 2 (`E01` — Global `LightGBM Tweedie`) trên 5 folds cố định.

    Dùng đúng tham số tất định từ `configs/baseline.yaml` (có thể ghi đè qua `configs/local.yaml`),
    chỉ dùng 17 đặc trưng cơ bản tĩnh + lịch + giá bán gốc (`IMPLEMENTATION_PLAN.md` §4.3),
    cắt dự báo `>= 0.0`, lưu OOF + mô hình từng fold + metadata vào `models/` và ghi log `E01`.
    """
    if e00_val_wrmsse_mean is not None:
        e00_val_wrmsse_mean = _validate_reference_wrmsse(
            e00_val_wrmsse_mean, "E01", "E00"
        )
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    model_name = str(lgb_cfg.get("model_name", "lightgbm_tweedie"))
    runtime_profile = str(cfg.get("runtime", {}).get("profile", "colab_default"))
    max_ram_mb_cfg = float(cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 51200.0))

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=True)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iterations: list[int] = []
    fold_val_rmse: list[float] = []
    fold_times_sec: list[float] = []
    fold_train_means: list[float] = []
    fold0_init_pred_mean: float = 0.0
    fold0_train_mean: float = 0.0
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    cat_indices = list(E01_CATEGORICAL_INDICES)

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        # Giao thức kiểm định v3: dừng sớm CHỈ trên inner_val nằm trong outer train,
        # sau đó refit trên toàn bộ outer train với số cây đã chọn và dự báo outer val 1 lần.
        in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, horizon=n_va)

        # Bước 1: Dừng sớm nội bộ trên (inner_train -> inner_val).
        feature_builder.fit_fold_vocab(in_tr_idx)
        X_in_tr = feature_builder.build_matrix(in_tr_idx)
        y_in_tr = sales_mat[:, in_tr_idx].T.reshape(-1)
        d_in_tr = lgb.Dataset(
            X_in_tr,
            label=y_in_tr,
            params=params,
            feature_name=list(E01_FEATURE_NAMES),
            categorical_feature=cat_indices,
            free_raw_data=True,
        ).construct()
        del X_in_tr, y_in_tr
        gc.collect()
        ram_tracker.sample()

        X_in_va = feature_builder.build_matrix(in_va_idx)
        y_in_va = sales_mat[:, in_va_idx].T.reshape(-1)
        d_in_va = lgb.Dataset(
            X_in_va,
            label=y_in_va,
            reference=d_in_tr,
            params=params,
            feature_name=list(E01_FEATURE_NAMES),
            categorical_feature=cat_indices,
            free_raw_data=False,
        ).construct()
        ram_tracker.sample()

        callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        es_booster = lgb.train(
            params=params,
            train_set=d_in_tr,
            num_boost_round=n_estimators,
            valid_sets=[d_in_va],
            valid_names=["inner_val"],
            callbacks=callbacks,
        )
        best_iter = (
            int(es_booster.best_iteration) if es_booster.best_iteration > 0 else n_estimators
        )
        fold_best_iterations.append(best_iter)
        val_metric_dict = es_booster.best_score.get("inner_val", {})
        metric_name = str(params["metric"])
        fold_val_rmse.append(float(val_metric_dict.get(metric_name, np.nan)))
        del d_in_tr, d_in_va, X_in_va, y_in_va, es_booster
        gc.collect()
        ram_tracker.sample()

        # Bước 2: Fit từ điển và huấn luyện lại trên toàn bộ outer train với đúng `best_iter` cây.
        feature_builder.fit_fold_vocab(tr_idx)
        X_tr = feature_builder.build_matrix(tr_idx)
        y_tr = sales_mat[:, tr_idx].T.reshape(-1)
        fold_train_mean = float(np.mean(y_tr))
        fold_train_means.append(fold_train_mean)
        ram_tracker.sample()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            params=params,
            feature_name=list(E01_FEATURE_NAMES),
            categorical_feature=cat_indices,
            free_raw_data=True,
        ).construct()
        # Giải phóng ngay mảng raw float32 sau khi LightGBM hoàn tất binning để giảm đỉnh RAM.
        del X_tr, y_tr
        gc.collect()
        ram_tracker.sample()

        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=best_iter,
        )
        ram_tracker.sample()

        # Bước 3: Chỉ tạo đặc trưng X_va (tuyệt đối không truyền nhãn y_va vào mô hình).
        X_va = feature_builder.build_matrix(va_idx)
        if f_pos == 0:
            # Lưu trung bình dự đoán vòng cây đầu tiên để kiểm định Sanity Check #1.
            init_pred = np.clip(booster.predict(X_va, num_iteration=1), 0.0, None)
            fold0_init_pred_mean = float(np.mean(init_pred))
            fold0_train_mean = fold_train_mean

        raw_pred = booster.predict(X_va, num_iteration=best_iter)
        clipped_pred = np.clip(raw_pred, 0.0, None)
        pred_2d = clipped_pred.reshape(n_va, n_series).T
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        eval_res = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(eval_res["wrmsse"]))
        fold_level_wrmsse[fold_id] = eval_res["level_wrmsse"]

        model_file = paths.models_dir / f"e01_lgbm_fold_{fold_id}.txt"
        booster.save_model(str(model_file), num_iteration=best_iter)
        model_files.append(str(model_file))

        fold_times_sec.append(float(time.perf_counter() - t_fold))
        del dtrain, X_va, booster
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(time.perf_counter() - t_start)
    if not fold_wrmsse:
        raise ValueError("[E01] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[E01] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    min_pred = float(np.min(oof_preds))
    oof_mean = float(np.mean(oof_preds))

    oof_path = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    meta_path = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    np.save(oof_path, oof_preds)
    oof_sha256 = compute_file_sha256(oof_path)

    if e00_val_wrmsse_mean is None:
        decision: Literal["baseline", "keep", "discard"] = "baseline"
    else:
        decision = "keep" if (val_mean - e00_val_wrmsse_mean) < 0.0 else "discard"
    e01_ref_exp_id: str | None = "E00" if e00_val_wrmsse_mean is not None else None
    e01_delta: float | None = (
        float(val_mean - e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None
    )

    e01_d_nums = [int(str(c).split("_", 1)[1]) for c in feature_builder.day_cols]
    e01_seed = int(params.get("random_state", cfg.get("project", {}).get("seed", DEFAULT_SEED)))
    e01_embargo = int(cfg.get("cv", {}).get("embargo_days", 0))
    e01_fp_cache = DatasetFingerprintCache(
        sales_val_df=feature_builder.sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        d_nums=e01_d_nums,
        calendar_df=feature_builder.calendar_df,
        day_cols=feature_builder.day_cols,
    )
    e01_ctx_fps = e01_fp_cache.experiment_context_fingerprints(
        exp_id="E01",
        model_name=model_name,
        protocol_versions={
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": "disabled",
        },
        feature_config={"feature_names": list(E01_FEATURE_NAMES)},
        model_config={
            "lgb_params": params,
            "n_estimators": n_estimators,
            "early_stopping_rounds": early_stopping_rounds,
        },
        seed=e01_seed,
        weight_window_days=weight_window_days,
        embargo_days=e01_embargo,
        uses_past_fold_selection=False,
        include_weight_window_in_fit=False,
    )

    result: dict[str, Any] = {
        "exp_id": "E01",
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fold_best_iterations": fold_best_iterations,
        "fold_val_rmse": fold_val_rmse,
        "fold_times_sec": fold_times_sec,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": float(ram_tracker.peak_mb),
        "runtime_profile": runtime_profile,
        "configured_max_ram_mb": max_ram_mb_cfg,
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": bool(np.isfinite(oof_preds).all()),
        "fold0_init_pred_mean": fold0_init_pred_mean,
        "fold0_train_mean": fold0_train_mean,
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "feature_names": list(E01_FEATURE_NAMES),
        "n_estimators_budget": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "lgb_params": params,
        "weight_window_days": int(weight_window_days),
        "fold_schedule": e01_fp_cache.fold_schedule_summary(),
        "sku_order_sha256": e01_fp_cache.sku_order_sha256,
        "hierarchy_sha256": e01_fp_cache.hierarchy_sha256,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "fit_context_sha256": e01_ctx_fps["fit_context_sha256"],
        "selection_context_sha256": e01_ctx_fps["selection_context_sha256"],
        "eval_context_sha256": e01_ctx_fps["eval_context_sha256"],
        "reference_exp_id": e01_ref_exp_id,
        "reference_wrmsse": float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None,
        "delta_wrmsse": e01_delta,
        "decision": decision,
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": "disabled",
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "early_stopping_source": "inner_val",
        "oof_path": str(oof_path),
        "oof_sha256": oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
        "model_files": model_files,
        "meta_path": str(meta_path),
    }

    notes = _format_e01_notes(
        params,
        n_estimators=n_estimators,
        fold_best_iterations=fold_best_iterations,
        fold_wrmsse=fold_wrmsse,
        runtime_profile=runtime_profile,
        max_ram_mb_cfg=max_ram_mb_cfg,
        ref_exp_id=e01_ref_exp_id,
        ref_wrmsse=float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None,
        delta_wrmsse=e01_delta,
    )
    result["notes"] = notes

    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv:
        record = ExperimentRecord(
            exp_id="E01",
            hypothesis=(
                "Baseline ML Tier-2 dau tien (LightGBM Tweedie p=1.1, dac trung tinh + lich + "
                "gia co ban nhan qua tren 5 folds co dinh)"
            ),
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=train_time_sec,
            peak_ram_mb=float(ram_tracker.peak_mb),
            decision=decision,
            notes=notes,
            reference_exp_id=e01_ref_exp_id,
            reference_wrmsse=(
                float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None
            ),
            delta_wrmsse=e01_delta,
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )

    return result


def run_stage3_sanity_checks(
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    e00_result: dict[str, Any],
    e01_result: dict[str, Any],
    cfg: dict[str, Any],
    paths: M5Paths,
) -> dict[str, Any]:
    """Thực thi đủ 3 bài kiểm tra chẩn đoán Karpathy-adapted (điều kiện bắt buộc qua Gate 3).

    1. **Check #1 — Initial Loss & Metric Sanity:** Kiểm tra bậc độ lớn trung bình dự đoán
       khởi tạo/OOF so với trung bình Train, WRMSSE hữu hạn trên mọi fold và `min(pred) >= 0`.
    2. **Check #2 — Zero-Input (Input-Independent) Baseline:** Thay toàn bộ `X` bằng `0` và
       huấn luyện LightGBM trên cùng thiết lập 5 folds để chứng minh `E01` thật thắng rõ rệt.
    3. **Check #3 — Single-Subset Overfit Check:** Lấy lát cắt cố định (ưu tiên cửa hàng `CA_1`,
       tối đa `100` SKU hoạt động × `90` ngày), tắt regularization (`min_child_samples=1`,
       `reg_alpha=0`, `reg_lambda=0`, `num_leaves=127`) và chứng minh Train RMSSE giảm sâu về ~`0`.
    """
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    base_params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)

    # ------------------------------------------------------------------
    # Sanity Check #1: Initial Loss & Metric Sanity
    # ------------------------------------------------------------------
    e00_folds = np.asarray(e00_result["fold_wrmsse"], dtype=np.float64)
    e01_folds = np.asarray(e01_result["fold_wrmsse"], dtype=np.float64)
    wrmsse_finite_ok = bool(
        np.isfinite(e00_folds).all()
        and np.isfinite(e01_folds).all()
        and (e00_folds >= 0.0).all()
        and (e01_folds >= 0.0).all()
    )
    non_negative_ok = bool(
        e00_result["all_preds_finite"]
        and e01_result["all_preds_finite"]
        and float(e00_result["min_pred"]) >= 0.0
        and float(e01_result["min_pred"]) >= 0.0
    )

    f0_train_mean = float(e01_result["fold0_train_mean"])
    f0_init_mean = float(e01_result["fold0_init_pred_mean"])
    train_mean_5f = float(e01_result["train_mean_5fold"])
    e01_oof_mean = float(e01_result["oof_mean"])
    e00_oof_mean = float(e00_result["oof_mean"])

    def _safe_ratio(num: float, den: float) -> float:
        if den <= 0.0:
            return 1.0 if num == 0.0 else float("inf")
        return float(num / den)

    init_to_train_ratio = _safe_ratio(f0_init_mean, f0_train_mean)
    e01_oof_to_train_ratio = _safe_ratio(e01_oof_mean, train_mean_5f)
    e00_oof_to_train_ratio = _safe_ratio(e00_oof_mean, train_mean_5f)

    scale_ok = bool(
        (0.25 <= init_to_train_ratio <= 4.0)
        and (0.25 <= e01_oof_to_train_ratio <= 4.0)
        and (0.25 <= e00_oof_to_train_ratio <= 4.0)
    )
    check1_passed = bool(wrmsse_finite_ok and non_negative_ok and scale_ok)
    check1 = {
        "name": "Check #1 — Initial Loss & Metric Sanity",
        "passed": check1_passed,
        "wrmsse_finite_ok": wrmsse_finite_ok,
        "non_negative_ok": non_negative_ok,
        "scale_order_of_magnitude_ok": scale_ok,
        "e00_min_pred": float(e00_result["min_pred"]),
        "e01_min_pred": float(e01_result["min_pred"]),
        "fold0_train_mean": f0_train_mean,
        "fold0_init_pred_mean": f0_init_mean,
        "init_to_train_ratio": init_to_train_ratio,
        "train_mean_5fold": train_mean_5f,
        "e00_oof_mean": e00_oof_mean,
        "e01_oof_mean": e01_oof_mean,
        "e00_oof_to_train_ratio": e00_oof_to_train_ratio,
        "e01_oof_to_train_ratio": e01_oof_to_train_ratio,
        "e00_val_wrmsse_mean": float(e00_result["val_wrmsse_mean"]),
        "e01_val_wrmsse_mean": float(e01_result["val_wrmsse_mean"]),
    }

    # ------------------------------------------------------------------
    # Sanity Check #2: Input-Independent (Zero-Input) Baseline
    # ------------------------------------------------------------------
    t_c2 = time.perf_counter()
    n_series = int(sales_mat.shape[0])
    zero_fold_wrmsse: list[float] = []
    zero_pred_means: list[float] = []
    # Với X toàn 0, mọi phép chia đều vô ích nên chỉ cần số vòng nhỏ + early stopping.
    zero_rounds = min(n_estimators, max(early_stopping_rounds + 5, 60))

    for split in fold_splits:
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        X_tr_zero = feature_builder.build_matrix(tr_idx, zero_features=True)
        y_tr = sales_mat[:, tr_idx].T.reshape(-1)
        # Toàn bộ cột X đều là hằng 0 nên bỏ qua `categorical_feature` để LightGBM nhận
        # diện cột hằng tức thì trên 55M dòng (tương đương toán học tuyệt đối, sai số 0.0).
        dtrain_z = lgb.Dataset(
            X_tr_zero,
            label=y_tr,
            params=base_params,
            feature_name=list(E01_FEATURE_NAMES),
            free_raw_data=True,
        ).construct()
        del X_tr_zero, y_tr
        gc.collect()

        X_va_zero = feature_builder.build_matrix(va_idx, zero_features=True)
        # Tuyệt đối không truyền nhãn outer validation `y_va` vào `lgb.train`.
        bst_z = lgb.train(
            params=base_params,
            train_set=dtrain_z,
            num_boost_round=zero_rounds,
        )
        pred_z = np.clip(bst_z.predict(X_va_zero, num_iteration=zero_rounds), 0.0, None)
        zero_pred_means.append(float(np.mean(pred_z)))
        pred_z_2d = pred_z.reshape(n_va, n_series).T

        z_eval = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_z_2d,
            weight_window_days=weight_window_days,
        )
        zero_fold_wrmsse.append(float(z_eval["wrmsse"]))
        del dtrain_z, X_va_zero, bst_z
        gc.collect()

    zero_mean = float(np.mean(zero_fold_wrmsse))
    zero_std = float(np.std(zero_fold_wrmsse))
    e01_mean = float(e01_result["val_wrmsse_mean"])
    improvement_abs = float(zero_mean - e01_mean)
    improvement_pct = float((improvement_abs / zero_mean) * 100.0) if zero_mean > 0.0 else 0.0
    folds_won = int(sum(e1 < z for e1, z in zip(e01_result["fold_wrmsse"], zero_fold_wrmsse)))
    check2_passed = bool(
        np.isfinite(zero_mean)
        and (e01_mean < zero_mean)
        and (folds_won == len(fold_splits))
    )
    check2 = {
        "name": "Check #2 — Input-Independent (Zero-Input) Baseline",
        "passed": check2_passed,
        "e01_val_wrmsse_mean": e01_mean,
        "zero_input_val_wrmsse_mean": zero_mean,
        "zero_input_val_wrmsse_std": zero_std,
        "zero_input_fold_wrmsse": zero_fold_wrmsse,
        "e01_fold_wrmsse": [float(v) for v in e01_result["fold_wrmsse"]],
        "wrmsse_improvement_abs": improvement_abs,
        "wrmsse_improvement_pct": improvement_pct,
        "folds_won": folds_won,
        "n_folds": len(fold_splits),
        "zero_input_pred_mean": float(np.mean(zero_pred_means)),
        "runtime_sec": float(time.perf_counter() - t_c2),
    }

    # ------------------------------------------------------------------
    # Sanity Check #3: Single-Subset Overfit Check
    # ------------------------------------------------------------------
    t_c3 = time.perf_counter()
    stores_available = sorted(sales_val_df["store_id"].astype(str).unique().tolist())
    target_store = "CA_1" if "CA_1" in stores_available else stores_available[0]
    store_mask = sales_val_df["store_id"].astype(str).to_numpy() == target_store
    store_indices = np.flatnonzero(store_mask)

    f0_train_idx = fold_splits[0]["train_idx"]
    n_overfit_days = min(90, len(f0_train_idx))
    overfit_day_idx = f0_train_idx[-n_overfit_days:]

    # Chọn tối đa 100 SKU có biến thiên doanh số dương trong lát cắt (sắp theo id xác định).
    store_sales_slice = sales_mat[np.ix_(store_indices, overfit_day_idx)].astype(np.float64)
    has_variation = np.mean(np.diff(store_sales_slice, axis=1) ** 2, axis=1) > 0.0
    active_store_indices = store_indices[has_variation] if has_variation.any() else store_indices
    if "id" in sales_val_df.columns:
        id_order = np.argsort(
            sales_val_df["id"].astype(str).to_numpy()[active_store_indices],
            kind="mergesort",
        )
        active_store_indices = active_store_indices[id_order]
    sel_series_idx = active_store_indices[: min(100, len(active_store_indices))]

    feature_builder.fit_fold_vocab(overfit_day_idx)
    X_sub = feature_builder.build_matrix(overfit_day_idx, series_indices=sel_series_idx)
    y_sub_2d = sales_mat[np.ix_(sel_series_idx, overfit_day_idx)].astype(np.float64)
    y_sub = y_sub_2d.T.reshape(-1)

    # Tắt regularization đúng yêu cầu Check #3 để kiểm chứng khả năng ghi nhớ lát cắt nhỏ.
    overfit_params: dict[str, Any] = {
        "objective": str(base_params["objective"]),
        "tweedie_variance_power": float(base_params["tweedie_variance_power"]),
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-6,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": int(base_params["n_jobs"]),
        "verbose": -1,
    }
    overfit_rounds = int(cfg.get("sanity_checks", {}).get("overfit_rounds", 800))

    d_overfit = lgb.Dataset(
        X_sub,
        label=y_sub,
        params=overfit_params,
        feature_name=list(E01_FEATURE_NAMES),
        categorical_feature=list(E01_CATEGORICAL_INDICES),
        free_raw_data=False,
    ).construct()
    bst_overfit = lgb.train(
        params=overfit_params,
        train_set=d_overfit,
        num_boost_round=overfit_rounds,
    )
    pred_sub = np.clip(bst_overfit.predict(X_sub), 0.0, None)
    pred_sub_2d = pred_sub.reshape(n_overfit_days, len(sel_series_idx)).T

    const_mean_pred_2d = np.full_like(y_sub_2d, float(np.mean(y_sub_2d)))
    initial_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], const_mean_pred_2d[i])
        for i in range(len(sel_series_idx))
    ]
    final_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], pred_sub_2d[i])
        for i in range(len(sel_series_idx))
    ]
    initial_train_rmsse = float(np.mean(initial_rmsse_list))
    final_train_rmsse = float(np.mean(final_rmsse_list))
    initial_train_rmse = float(np.sqrt(np.mean((y_sub - float(np.mean(y_sub))) ** 2)))
    final_train_rmse = float(np.sqrt(np.mean((y_sub - pred_sub) ** 2)))
    rmsse_reduction_pct = (
        float(((initial_train_rmsse - final_train_rmsse) / initial_train_rmsse) * 100.0)
        if initial_train_rmsse > 0.0
        else 0.0
    )

    check3_passed = bool(
        np.isfinite(final_train_rmsse)
        and (final_train_rmsse < 0.20)
        and (initial_train_rmsse == 0.0 or final_train_rmsse < 0.25 * initial_train_rmsse)
    )
    check3 = {
        "name": "Check #3 — Single-Subset Overfit Check",
        "passed": check3_passed,
        "subset_store_id": target_store,
        "n_subset_skus": int(len(sel_series_idx)),
        "n_subset_days": int(n_overfit_days),
        "n_subset_rows": int(len(y_sub)),
        "overfit_rounds": overfit_rounds,
        "overfit_hyperparams": {
            "min_child_samples": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "num_leaves": 127,
            "learning_rate": 0.1,
        },
        "initial_train_rmsse_mean": initial_train_rmsse,
        "final_train_rmsse_mean": final_train_rmsse,
        "rmsse_reduction_pct": rmsse_reduction_pct,
        "initial_train_rmse": initial_train_rmse,
        "final_train_rmse": final_train_rmse,
        "runtime_sec": float(time.perf_counter() - t_c3),
    }

    report: dict[str, Any] = {
        "stage": "Stage 3 (T04 — Quality Gate 3)",
        "all_passed": bool(check1_passed and check2_passed and check3_passed),
        "checks": {
            "check_1_initial_loss_and_metric": check1,
            "check_2_zero_input_baseline": check2,
            "check_3_single_subset_overfit": check3,
        },
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "configured_max_ram_mb": float(
            cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 51200.0)
        ),
        "reproducibility": get_reproducibility_metadata(seed),
    }

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = paths.reports_dir / "stage3_sanity_checks.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    report["report_path"] = str(report_path)
    return report


def run_training(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> dict[str, Any]:
    """Điểm vào điều phối huấn luyện Giai đoạn 3 (`T04`: `E00`, `E01` & 3 Sanity Checks).

    Nạp dữ liệu hợp lệ qua `load_stage2_raw_tables(..., valid_end_day <= 1913)`, khóa cứng
    `data/processed/folds.csv` (không ghi đè, không đọc `sales_train_evaluation.csv`), chạy
    Baseline Tầng 1 (`E00`), Baseline Tầng 2 (`E01`), 3 Sanity Checks và kiểm tra 3 chỉ số
    Satisficing theo ngưỡng cấu hình (hỗ trợ profile Colab High-RAM `51200 MB` và local `24576 MB`).

    Tham số:
        config: Từ điển cấu hình ghi đè tùy chọn (được gộp sâu lên `base`+`cv`+`baseline`).
        paths: Bộ đường dẫn dự án `M5Paths` tùy chọn.

    Trả về:
        Từ điển tổng hợp kết quả `e00`, `e01`, `sanity_checks`, `satisficing_e00`,
        `satisficing_e01`, `runtime_profile` và `thresholds`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage3_config(config, resolved_paths)
    resolved_paths = _apply_config_paths(resolved_paths, cfg, explicit_override=config)

    seed = int((cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    valid_end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=resolved_paths.raw_data_dir,
        valid_end_day=valid_end_day,
    )

    folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
    folds_path = resolved_paths.processed_data_dir / folds_filename
    if not folds_path.is_file():
        raise FileNotFoundError(
            f"Locked folds file not found at {folds_path}. "
            "Run `python -m m5_forecasting --stage data` first to prepare folds.csv."
        )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    folds_df = validate_locked_folds_frame(
        pd.read_csv(folds_path),
        valid_end_day=valid_end_day,
        embargo_days=embargo_days,
    )

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
    day_to_col_idx = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col_idx)

    # Trích ma trận 2D `float32` gọn nhẹ để tránh mở rộng 58,3 triệu dòng khi không cần thiết.
    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df)
    feature_builder = E01FeatureBuilder(sales_val_df, calendar_df, price_mat, day_cols)

    e00_result = run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        log_to_csv=True,
    )

    e01_result = run_e01_lightgbm_baseline(
        sales_mat=sales_mat,
        price_mat=price_mat,
        feature_builder=feature_builder,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        e00_val_wrmsse_mean=float(e00_result["val_wrmsse_mean"]),
        log_to_csv=True,
    )

    sanity_report = run_stage3_sanity_checks(
        sales_val_df=sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        feature_builder=feature_builder,
        evaluator=evaluator,
        fold_splits=fold_splits,
        e00_result=e00_result,
        e01_result=e01_result,
        cfg=cfg,
        paths=resolved_paths,
    )

    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    sat_e00 = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(e00_result["train_time_sec"]),
            "peak_ram_mb": float(e00_result["peak_ram_mb"]),
            "min_pred": float(e00_result["min_pred"]),
        },
        thresholds=thresholds,
    )
    sat_e01 = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(e01_result["train_time_sec"]),
            "peak_ram_mb": float(e01_result["peak_ram_mb"]),
            "min_pred": float(e01_result["min_pred"]),
        },
        thresholds=thresholds,
    )

    return {
        "e00": e00_result,
        "e01": e01_result,
        "sanity_checks": sanity_report,
        "satisficing_e00": sat_e00,
        "satisficing_e01": sat_e01,
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "thresholds": thresholds,
    }


# ==============================================================================
# Giai đoạn 4 (T05 — Quality Gate 4): Vòng lặp thực nghiệm khoa học 1-biến E02..E13
# ==============================================================================


DEFAULT_LAGS: tuple[int, ...] = (28, 35, 42, 56)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28, 56)
DEFAULT_ROLLING_STD_WINDOWS: tuple[int, ...] = (7, 28)


def build_e03_lag_rolling_names(
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: Sequence[int] = DEFAULT_ROLLING_STD_WINDOWS,
) -> tuple[str, ...]:
    """Sinh danh sách tên đặc trưng `E03` nhất quán theo cấu hình `lags` và `rolling_windows`."""
    std_set = {int(w) for w in rolling_std_windows}
    names: list[str] = [f"lag_{int(lag)}" for lag in lags]
    for window in rolling_windows:
        w_int = int(window)
        names.append(f"roll_mean_{w_int}")
        if w_int in std_set:
            names.append(f"roll_std_{w_int}")
    names.extend(("roll_max_28", "zero_rate_28", "days_since_last_sale"))
    return tuple(names)


# Danh sách tên đặc trưng mở rộng cho từng đòn bẩy Giai đoạn 4 (E03, E04, E05).
E03_LAG_ROLLING_NAMES: tuple[str, ...] = build_e03_lag_rolling_names()

E04_LOO_TE_NAMES: tuple[str, ...] = (
    "te_item_store",
    "te_dept_store_wday",
    "te_item_wday",
    "te_item_event",
)

E05_PRICE_SNAP_NAMES: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
    "snap_active",
    "snap_x_foods",
    "days_to_next_event",
)

E11_TREND_STOCKOUT_NAMES: tuple[str, ...] = (
    "trend_ratio_7_56",
    "trend_ratio_14_56",
    "suspected_stockout_28",
    "nonzero_roll_mean_28",
)

SELECTIVE_MONO_COLS: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
)

L9_CATEGORICAL_COLS: tuple[str, ...] = (
    "l9_group_id",
    "store_id",
    "dept_id",
    "cat_id",
    "state_id",
    "wday",
    "month",
    "event_name_1",
    "event_type_1",
)

L9_CONTINUOUS_COLS: tuple[str, ...] = (
    "origin_roll_mean_7",
    "origin_roll_mean_14",
    "origin_roll_mean_28",
    "origin_roll_mean_56",
    "origin_roll_std_28",
    "origin_trend_7_56",
    "origin_trend_14_56",
    "origin_same_wday_mean_4w",
    "origin_same_wday_ratio",
    "origin_yoy_lag_364",
    "h",
    "wday_sin",
    "wday_cos",
    "month_sin",
    "month_cos",
    "mday",
    "is_weekend",
    "snap_active",
    "snap_foods",
    "days_to_next_event",
    "days_since_prev_event",
    "active_skus",
    "mean_price_ratio_vs_origin",
)

L9_FEATURE_COLS: tuple[str, ...] = L9_CATEGORICAL_COLS + L9_CONTINUOUS_COLS


@dataclass(frozen=True)
class Stage4FeatureSpec:
    """Cấu hình bật/tắt từng nhóm đặc trưng 1-biến cho các thí nghiệm `E02..E11-DIR`."""

    filter_structural_zeros: bool = False
    use_lag_rolling: bool = False
    use_loo_te: bool = False
    use_price_snap_interactions: bool = False
    use_full_calendar_events: bool = False
    use_trend_stockout_features: bool = False

    def feature_names(
        self,
        lags: Sequence[int] = DEFAULT_LAGS,
        rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    ) -> list[str]:
        """Trả về danh sách tên đặc trưng đầy đủ theo thứ tự cố định."""
        names = list(E01_FEATURE_NAMES)
        if self.use_lag_rolling:
            names.extend(build_e03_lag_rolling_names(lags=lags, rolling_windows=rolling_windows))
        if self.use_loo_te:
            names.extend(E04_LOO_TE_NAMES)
        if self.use_price_snap_interactions:
            names.extend(E05_PRICE_SNAP_NAMES)
        if self.use_trend_stockout_features:
            names.extend(E11_TREND_STOCKOUT_NAMES)
        return names

    def categorical_indices(self) -> list[int]:
        """Chỉ số các cột danh mục (giữ nhất quán tuyệt đối với `E01_CATEGORICAL_INDICES`)."""
        return list(E01_CATEGORICAL_INDICES)


E11_SPEC = Stage4FeatureSpec(
    filter_structural_zeros=True,
    use_lag_rolling=True,
    use_loo_te=False,
    use_price_snap_interactions=True,
    use_full_calendar_events=True,
    use_trend_stockout_features=True,
)


def apply_causal_release_zero_mask(
    pred_2d: np.ndarray,
    val_prices_2d: np.ndarray,
) -> np.ndarray:
    """Áp ràng buộc nhân quả `L2`: SKU chưa mở bán (`sell_price` không hữu hạn hoặc `<=0`) về `0.0`.

    Không đọc `sales`, chỉ dùng giá bán niêm yết đã biết tại thời điểm suy luận.
    """
    clipped = np.clip(np.asarray(pred_2d, dtype=np.float64), 0.0, None)
    prices = np.asarray(val_prices_2d, dtype=np.float64)
    unreleased = (~np.isfinite(prices)) | (prices <= 0.0)
    return np.where(unreleased, 0.0, clipped)


def audit_oof_release_zero_compliance(
    oof_preds: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Kiểm tra tính tuân thủ quy tắc đặt `0.0` cho SKU chưa mở bán trên mảng OOF 3D.

    Trả về từ điển gồm `compliant`, `n_unreleased_cells`, `n_unreleased_positive`,
    `max_unreleased_pred` và `per_fold_positive`.
    """
    oof_arr = np.asarray(oof_preds, dtype=np.float64)
    if oof_arr.ndim != 3:
        raise ValueError(f"oof_preds must be 3D (n_folds, n_series, horizon), got {oof_arr.shape}")
    if not np.isfinite(oof_arr).all():
        raise ValueError("oof_preds must contain only finite values")
    if oof_arr.shape[0] != len(fold_splits):
        raise ValueError(
            f"oof_preds fold count ({oof_arr.shape[0]}) != len(fold_splits) ({len(fold_splits)})"
        )

    total_unrel = 0
    total_pos = 0
    total_nonzero = 0
    max_unrel = 0.0
    per_fold_pos: list[int] = []
    for f_pos, sp in enumerate(fold_splits):
        va_prices = np.asarray(price_mat[:, sp["val_idx"]], dtype=np.float64)
        pred_f = oof_arr[f_pos]
        if pred_f.shape != va_prices.shape:
            raise ValueError(
                f"Fold {f_pos} shape mismatch: pred {pred_f.shape} vs prices {va_prices.shape}"
            )
        unrel = (~np.isfinite(va_prices)) | (va_prices <= 0.0)
        unrel_preds = pred_f[unrel]
        n_pos = int(np.sum(unrel_preds > 0.0))
        n_nonzero = int(np.sum(unrel_preds != 0.0))
        total_unrel += int(np.sum(unrel))
        total_pos += n_pos
        total_nonzero += n_nonzero
        per_fold_pos.append(n_pos)
        if unrel_preds.size > 0:
            max_unrel = max(max_unrel, float(np.max(unrel_preds)))

    return {
        "compliant": total_nonzero == 0,
        "n_unreleased_cells": total_unrel,
        "n_unreleased_positive": total_pos,
        "n_unreleased_nonzero": total_nonzero,
        "max_unreleased_pred": max_unrel,
        "per_fold_positive": per_fold_pos,
    }


def compute_train_release_mask(
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    train_col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mặt nạ hoạt động nhân quả `tr_active_2d` chỉ từ giá bán của Train fold (`L1.2`/`L2`).

    Khớp hoàn toàn định nghĩa của `StructuralZeroTransformer`: một ô `(series, day)` thuộc tập
    Train được giữ lại khi và chỉ khi `wm_yr_wk[day] >= first_wm_yr_wk_in_train[series]`.
    Bất biến với thứ tự chỉ số trong `train_col_indices`.

    Tham số:
        price_mat: Ma trận giá `(n_series, n_days)` (`NaN` ở tuần chưa mở bán).
        day_wm_yr_wk: Vector tuần `wm_yr_wk` độ dài `n_days`.
        train_col_indices: Mảng chỉ số cột ngày thuộc Train fold.

    Trả về:
        Bộ `(tr_active_2d, first_wk_train)` với `tr_active_2d` có shape `(n_series, len(tr_idx))`
        và `first_wk_train` shape `(n_series,)` (`-1` nếu SKU chưa từng có giá trong Train fold).
    """
    tr_idx = np.asarray(train_col_indices, dtype=np.int64)
    if tr_idx.size == 0:
        raise ValueError("train_col_indices must not be empty")

    tr_prices = price_mat[:, tr_idx]
    tr_has_price = (~np.isnan(tr_prices)) & (tr_prices > 0.0)
    any_priced = tr_has_price.any(axis=1)

    tr_weeks = np.asarray(day_wm_yr_wk[tr_idx], dtype=np.int64)
    sentinel = np.iinfo(np.int64).max
    min_wk = np.where(tr_has_price, tr_weeks[None, :], sentinel).min(axis=1)
    first_wk_train = np.where(any_priced, min_wk, -1)
    tr_active_2d = (first_wk_train[:, None] >= 0) & (tr_weeks[None, :] >= first_wk_train[:, None])
    return tr_active_2d, first_wk_train


def _shift_2d_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    """Dịch ma trận 2D `(n_series, n_days)` sang phải đúng `lag` ngày theo từng chuỗi."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if lag < arr.shape[1]:
        out[:, lag:] = arr[:, :-lag]
    return out


def _causal_rolling_mean_std(
    shifted_2d: np.ndarray,
    window: int,
    compute_std: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Tính `roll_mean` (và tùy chọn `roll_std` với `ddof=0`) nhân quả trên ma trận đã dịch.

    Khớp hoàn toàn `CausalLagRollingTransformer`: `min_periods=1`, `ddof=0`, và `roll_std` điền
    `0.0` tại các ô chỉ có 0–1 điểm hợp lệ (giống `.std(ddof=0).fillna(0.0)`).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    _, n_days = shifted_2d.shape
    valid = (~np.isnan(shifted_2d)).astype(np.float64)
    zeroed = np.where(np.isnan(shifted_2d), 0.0, shifted_2d).astype(np.float64)

    cs_sum = np.cumsum(zeroed, axis=1)
    cs_cnt = np.cumsum(valid, axis=1)
    if window < n_days:
        w_sum = cs_sum.copy()
        w_sum[:, window:] -= cs_sum[:, :-window]
        w_cnt = cs_cnt.copy()
        w_cnt[:, window:] -= cs_cnt[:, :-window]
    else:
        w_sum = cs_sum
        w_cnt = cs_cnt

    safe_cnt = np.where(w_cnt > 0.0, w_cnt, 1.0)
    mean_f64 = np.where(w_cnt > 0.0, w_sum / safe_cnt, np.nan)
    mean_f32 = mean_f64.astype(np.float32)

    if not compute_std:
        return mean_f32, None

    cs_sq = np.cumsum(zeroed * zeroed, axis=1)
    if window < n_days:
        w_sq = cs_sq.copy()
        w_sq[:, window:] -= cs_sq[:, :-window]
    else:
        w_sq = cs_sq

    # Dùng ddof=0 và kẹp phương sai >= 0.0 tránh nhiễu làm tròn âm nhỏ (~ -1e-12).
    var_f64 = np.where(w_cnt > 0.0, np.maximum(w_sq / safe_cnt - mean_f64 * mean_f64, 0.0), 0.0)
    std_f32 = np.sqrt(var_f64).astype(np.float32)
    return mean_f32, std_f32


def _causal_rolling_max(shifted_2d: np.ndarray, window: int, chunk_days: int = 256) -> np.ndarray:
    """Tính `roll_max` nhân quả theo từng chuỗi trên ma trận đã dịch mà không tốn nhiều RAM."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    n_series, n_days = shifted_2d.shape
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    if n_days == 0:
        return out

    padded = np.full((n_series, n_days + window - 1), -np.inf, dtype=np.float32)
    padded[:, window - 1 :] = np.where(np.isnan(shifted_2d), -np.inf, shifted_2d)

    step = max(1, int(chunk_days))
    for start in range(0, n_days, step):
        end = min(start + step, n_days)
        # Cửa sổ trượt độ dài `window` cho đoạn ngày `[start, end)`.
        seg = padded[:, start : end + window - 1]
        win_view = sliding_window_view(seg, window_shape=window, axis=1)
        seg_max = np.max(win_view, axis=-1)
        out[:, start:end] = np.where(np.isneginf(seg_max), np.nan, seg_max)
    return out


def compute_causal_lag_rolling_2d(
    sales_mat: np.ndarray,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    min_lag: int = M5_FORECAST_HORIZON,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: tuple[int, ...] = DEFAULT_ROLLING_STD_WINDOWS,
) -> dict[str, np.ndarray]:
    """Tính các đặc trưng trễ, thống kê trượt và gián đoạn nhân quả 2D (`L3.1` & `L3.2`).

    Cưỡng chế `min_lag >= 1`, `min(lags) >= min_lag` (mặc định `28` cho dự báo trực tiếp M5) và
    `rolling_windows` dương. Mọi phép dịch đều thực hiện độc lập trên từng hàng chuỗi `axis=1`,
    bảo đảm không rò rỉ giữa các SKU (`L3.2`) và không nhìn dữ liệu sau `t - min_lag` (`L3.1`).
    """
    if min_lag < 1:
        raise ValueError(f"min_lag must be >= 1, got {min_lag}")
    if not lags or min(lags) < min_lag:
        raise ValueError(
            f"Causal violation (L3.1): lags={lags} must be non-empty with min(lags) >= {min_lag}"
        )
    if any(int(w) < 1 for w in rolling_windows):
        raise ValueError(f"All rolling_windows must be >= 1, got {rolling_windows}")

    sales_f32 = np.asarray(sales_mat, dtype=np.float32)
    if sales_f32.ndim != 2 or sales_f32.shape[0] == 0 or sales_f32.shape[1] == 0:
        raise ValueError(f"sales_mat must be a non-empty 2D array; got {sales_f32.shape}")

    _, n_days = sales_f32.shape
    base_shifted = _shift_2d_causal(sales_f32, min_lag)

    feats: dict[str, np.ndarray] = {}
    for lag in lags:
        lag_i = int(lag)
        feats[f"lag_{lag_i}"] = (
            base_shifted if lag_i == min_lag else _shift_2d_causal(sales_f32, lag_i)
        )

    std_set = {int(w) for w in rolling_std_windows}
    for window in rolling_windows:
        w_int = int(window)
        need_std = w_int in std_set
        rm, rs = _causal_rolling_mean_std(base_shifted, window=w_int, compute_std=need_std)
        feats[f"roll_mean_{w_int}"] = rm
        if need_std:
            feats[f"roll_std_{w_int}"] = rs if rs is not None else np.zeros_like(rm)

    feats["roll_max_28"] = _causal_rolling_max(base_shifted, window=28)

    # Tỷ lệ ngày bán bằng 0 trong cửa sổ 28 ngày đã dịch `min_lag` (đặc trưng độ thưa/stockout).
    is_zero_shifted = np.where(
        np.isnan(base_shifted),
        np.nan,
        (base_shifted == 0.0).astype(np.float32),
    ).astype(np.float32)
    zero_rate_28, _ = _causal_rolling_mean_std(is_zero_shifted, window=28, compute_std=False)
    feats["zero_rate_28"] = zero_rate_28

    # Số ngày kể từ lần bán dương gần nhất tính tại mốc nhân quả `t - min_lag`.
    day_grid = np.arange(n_days, dtype=np.int32)[None, :]
    pos_day = np.where(sales_f32 > 0.0, day_grid, -1)
    last_pos = np.maximum.accumulate(pos_day, axis=1)
    gap_days = np.where(last_pos >= 0, day_grid - last_pos, np.nan).astype(np.float32)
    feats["days_since_last_sale"] = _shift_2d_causal(gap_days, min_lag)
    return feats


def compute_causal_trend_stockout_2d(
    sales_mat: np.ndarray,
    lag_cache: dict[str, np.ndarray],
    min_lag: int = M5_FORECAST_HORIZON,
) -> dict[str, np.ndarray]:
    """Tính 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`lag >= min_lag`, sạch `L3.1`/`L3.2`)."""
    if int(min_lag) < M5_FORECAST_HORIZON:
        raise ValueError(f"min_lag must be >= {M5_FORECAST_HORIZON}, got {min_lag}")

    sales_f32 = np.asarray(sales_mat, dtype=np.float32)
    base_shifted = _shift_2d_causal(sales_f32, min_lag)
    n_series, n_days = base_shifted.shape

    def _get_rm(window: int) -> np.ndarray:
        key = f"roll_mean_{window}"
        if key in lag_cache:
            return lag_cache[key]
        rm, _ = _causal_rolling_mean_std(base_shifted, window=window, compute_std=False)
        return rm

    rm7 = _get_rm(7)
    rm14 = _get_rm(14)
    rm56 = _get_rm(56)

    trend_ratio_7_56 = np.where(
        np.isfinite(rm7) & np.isfinite(rm56),
        np.clip((rm7 + 0.1) / (rm56 + 0.1), 0.0, 5.0),
        np.nan,
    ).astype(np.float32)
    trend_ratio_14_56 = np.where(
        np.isfinite(rm14) & np.isfinite(rm56),
        np.clip((rm14 + 0.1) / (rm56 + 0.1), 0.0, 5.0),
        np.nan,
    ).astype(np.float32)

    # Kiểm tra chuỗi 3 ngày 0 liên tiếp nằm HOÀN TOÀN trong cửa sổ 28 ngày [t-27..t] (TV2-P03-06).
    # Chuỗi 3 ngày kết thúc tại u nằm trọn trong [t-27..t] khi và chỉ khi u in [t-25..t] (26 ô).
    # Lưu ý: NaN == 0.0 là False nên NaN không bị coi là doanh số 0 và luôn ngắt chuỗi.
    is_zero_bool = base_shifted == 0.0
    triple_zero = np.zeros((n_series, n_days), dtype=np.uint8)
    if n_days >= 3:
        triple_zero[:, 2:] = (
            is_zero_bool[:, :-2] & is_zero_bool[:, 1:-1] & is_zero_bool[:, 2:]
        )
    del is_zero_bool

    w_end = 26  # 28 - 3 + 1 vị trí kết thúc hợp lệ trong cửa sổ 28 ngày.
    cs_triple = np.cumsum(triple_zero, axis=1, dtype=np.int32)
    del triple_zero
    has_triple_zero_28 = cs_triple > 0
    if w_end < n_days:
        has_triple_zero_28[:, w_end:] = (cs_triple[:, w_end:] - cs_triple[:, :-w_end]) > 0
    del cs_triple

    is_zero_shifted = np.where(
        np.isnan(base_shifted),
        np.nan,
        (base_shifted == 0.0).astype(np.float32),
    ).astype(np.float32)
    zero_rate_56, _ = _causal_rolling_mean_std(is_zero_shifted, window=56, compute_std=False)
    del is_zero_shifted
    suspected_stockout_28 = np.where(
        np.isfinite(rm56)
        & has_triple_zero_28
        & ((rm56 >= 3.0) | ((rm56 >= 1.0) & (zero_rate_56 <= 0.3))),
        1.0,
        0.0,
    ).astype(np.float32)
    del has_triple_zero_28, zero_rate_56

    # Trung bình doanh số chỉ tính trên các ngày bán > 0 trong cửa sổ 28 ngày nhân quả.
    pos_mask = (~np.isnan(base_shifted)) & (base_shifted > 0.0)
    fin_mask = ~np.isnan(base_shifted)
    pos_vals = np.where(pos_mask, base_shifted, 0.0).astype(np.float64)
    cs_sum = np.cumsum(pos_vals, axis=1)
    cs_pos = np.cumsum(pos_mask.astype(np.float64), axis=1)
    cs_fin = np.cumsum(fin_mask.astype(np.float64), axis=1)
    w = 28
    if w < n_days:
        w_sum = cs_sum.copy()
        w_sum[:, w:] -= cs_sum[:, :-w]
        w_pos = cs_pos.copy()
        w_pos[:, w:] -= cs_pos[:, :-w]
        w_fin = cs_fin.copy()
        w_fin[:, w:] -= cs_fin[:, :-w]
    else:
        w_sum, w_pos, w_fin = cs_sum, cs_pos, cs_fin
    safe_pos = np.where(w_pos > 0.0, w_pos, 1.0)
    nonzero_roll_mean_28 = np.where(
        w_fin == 0.0,
        np.nan,
        np.where(w_pos > 0.0, w_sum / safe_pos, 0.0),
    ).astype(np.float32)

    return {
        "trend_ratio_7_56": trend_ratio_7_56,
        "trend_ratio_14_56": trend_ratio_14_56,
        "suspected_stockout_28": suspected_stockout_28,
        "nonzero_roll_mean_28": nonzero_roll_mean_28,
    }


def compute_price_calendar_snap_2d(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    event_dist_cap: float = 30.0,
    include_daily_momentum: bool = True,
    use_full_calendar_events: bool = False,
) -> dict[str, Any]:
    """Tính các đặc trưng lịch chu kỳ, động lượng giá nhân quả và tương tác `SNAP × cat_id` (`L2`).

    Tuyệt đối không sử dụng cột `sales`: mọi thống kê giá (`price_rel_to_hist`, `price_rel_to_max`,
    `price_momentum*`, `price_rel_to_dept`) đều chỉ nhìn giá từ `d_1` đến đúng ngày hiện tại `t`.
    Khi `use_full_calendar_events=True`, khoảng cách tới/từ sự kiện được tính trên toàn bộ lịch
    `calendar_df` (`d_1..d_1969`, thông tin biết trước công khai) để tránh cắt biên tại `d_1913`.
    """
    n_series, n_days = price_mat.shape
    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    cal_sub = cal_indexed.loc[list(day_cols)]

    wday = cal_sub["wday"].to_numpy(dtype=np.float64)
    month = cal_sub["month"].to_numpy(dtype=np.float64)
    wday_angle = 2.0 * np.pi * (wday - 1.0) / 7.0
    month_angle = 2.0 * np.pi * (month - 1.0) / 12.0

    # Trong lịch M5, wday=1 là Thứ Bảy và wday=2 là Chủ Nhật (đã xác nhận ở EDA GĐ 2).
    is_weekend = np.isin(wday.astype(np.int32), (1, 2)).astype(np.float32)

    cap = float(event_dist_cap)
    if use_full_calendar_events:
        # Lịch sự kiện là thông tin biết trước (deterministic calendar), không dùng sales.
        d_nums = calendar_df["d"].astype(str).str.slice(2).astype(np.int32).to_numpy()
        order = np.argsort(d_nums, kind="mergesort")
        cal_full = calendar_df.iloc[order]
        full_days = cal_full["d"].astype(str).to_numpy()
        n_full = len(full_days)
        if "event_name_1" in cal_full.columns:
            has_ev_full = cal_full["event_name_1"].notna().to_numpy(dtype=bool)
        else:
            has_ev_full = np.zeros(n_full, dtype=bool)
        f_idx = np.arange(n_full, dtype=np.int32)
        prev_full = np.maximum.accumulate(np.where(has_ev_full, f_idx, -1))
        d_prev_full = np.where(prev_full >= 0, np.minimum(f_idx - prev_full, cap), cap).astype(
            np.float32
        )
        next_full_rev = np.minimum.accumulate(
            np.where(has_ev_full[::-1], f_idx[::-1], n_full + int(cap))
        )
        next_full = next_full_rev[::-1]
        d_next_full = np.where(next_full < n_full, np.minimum(next_full - f_idx, cap), cap).astype(
            np.float32
        )
        pos_map = {d_str: i for i, d_str in enumerate(full_days)}
        sel = np.array([pos_map[str(d)] for d in day_cols], dtype=np.int32)
        days_since_prev = d_prev_full[sel]
        days_to_next = d_next_full[sel]
    else:
        # Khoảng cách xác định trong phạm vi `day_cols` (giữ bit-identical cho E05..E09).
        if "event_name_1" in cal_sub.columns:
            has_event = cal_sub["event_name_1"].notna().to_numpy(dtype=bool)
        else:
            has_event = np.zeros(n_days, dtype=bool)
        day_idx = np.arange(n_days, dtype=np.int32)
        prev_ev = np.maximum.accumulate(np.where(has_event, day_idx, -1))
        days_since_prev = np.where(prev_ev >= 0, np.minimum(day_idx - prev_ev, cap), cap).astype(
            np.float32
        )
        next_ev_rev = np.minimum.accumulate(
            np.where(has_event[::-1], day_idx[::-1], n_days + int(cap))
        )
        next_ev = next_ev_rev[::-1]
        days_to_next = np.where(next_ev < n_days, np.minimum(next_ev - day_idx, cap), cap).astype(
            np.float32
        )

    # Động lượng & chuẩn hóa giá nhân quả 2D trên `price_mat` (chỉ nhìn <= t, không dùng sales).
    p_f64 = np.asarray(price_mat, dtype=np.float64)
    valid_p = (~np.isnan(p_f64)) & (p_f64 > 0.0)
    safe_p = np.where(valid_p, p_f64, 0.0)
    cum_sum = np.cumsum(safe_p, axis=1)
    cum_cnt = np.cumsum(valid_p.astype(np.float64), axis=1)
    exp_mean = np.where(cum_cnt > 0.0, cum_sum / np.where(cum_cnt > 0.0, cum_cnt, 1.0), np.nan)
    price_rel_to_hist = np.where(
        valid_p & (exp_mean > 0.0),
        (p_f64 / np.where(exp_mean > 0.0, exp_mean, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Giá đỉnh tích lũy nhân quả: < 0 khi đang giảm giá / khuyến mãi (promo proxy).
    exp_max = np.maximum.accumulate(np.where(valid_p, p_f64, 0.0), axis=1)
    price_rel_to_max = np.where(
        valid_p & (exp_max > 0.0),
        (p_f64 / np.where(exp_max > 0.0, exp_max, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Động lượng giá theo ngày (`shift(1)`, tùy chọn tiết kiệm RAM) và tuần (`shift(7)`).
    price_momentum: np.ndarray | None = None
    if include_daily_momentum:
        prev_1d = np.full_like(p_f64, np.nan)
        if n_days > 1:
            prev_1d[:, 1:] = p_f64[:, :-1]
        valid_p1 = valid_p & (~np.isnan(prev_1d)) & (prev_1d > 0.0)
        price_momentum = np.where(
            valid_p1,
            (p_f64 - prev_1d) / np.where(valid_p1, prev_1d, 1.0),
            0.0,
        ).astype(np.float32)

    prev_7d = np.full_like(p_f64, np.nan)
    if n_days > 7:
        prev_7d[:, 7:] = p_f64[:, :-7]
    valid_p7 = valid_p & (~np.isnan(prev_7d)) & (prev_7d > 0.0)
    price_momentum_7d = np.where(
        valid_p7,
        (p_f64 - prev_7d) / np.where(valid_p7, prev_7d, 1.0),
        0.0,
    ).astype(np.float32)

    # Tỷ số giá tương đối so với trung bình cùng `dept_id` tại đúng ngày `t` (không dùng `sales`).
    dept_vals = sales_val_df["dept_id"].astype(str).to_numpy()
    dept_cats = sorted(set(dept_vals.tolist()))
    dept_codes = pd.Categorical(dept_vals, categories=dept_cats).codes
    price_rel_to_dept = np.zeros((n_series, n_days), dtype=np.float32)
    for d_code in range(len(dept_cats)):
        d_mask = dept_codes == d_code
        if not d_mask.any():
            continue
        sub_p = p_f64[d_mask]
        sub_v = valid_p[d_mask]
        cnt_t = np.sum(sub_v, axis=0)
        sum_t = np.sum(np.where(sub_v, sub_p, 0.0), axis=0)
        mean_t = np.where(cnt_t > 0, sum_t / np.where(cnt_t > 0, cnt_t, 1.0), np.nan)
        ok = sub_v & (mean_t[None, :] > 0.0)
        rel = np.where(ok, (sub_p / np.where(ok, mean_t[None, :], 1.0)) - 1.0, 0.0)
        price_rel_to_dept[d_mask] = rel.astype(np.float32)

    # Mảng tĩnh phục vụ tính nhanh `snap_active` và `snap × cat_id` theo bang & ngành hàng của SKU.
    state_arr = sales_val_df["state_id"].astype(str).to_numpy()
    cat_arr = sales_val_df["cat_id"].astype(str).to_numpy()
    state_idx = np.where(state_arr == "CA", 0, np.where(state_arr == "TX", 1, 2)).astype(np.int8)
    # Bảo vệ trường hợp bảng tổng hợp có tên bang khác ngoài CA/TX/WI: quy về CA=0.
    state_known = np.isin(state_arr, ("CA", "TX", "WI"))
    state_idx = np.where(state_known, state_idx, -1).astype(np.int8)

    snap_by_state = np.vstack(
        [
            cal_sub["snap_CA"].to_numpy(dtype=np.float32),
            cal_sub["snap_TX"].to_numpy(dtype=np.float32),
            cal_sub["snap_WI"].to_numpy(dtype=np.float32),
        ]
    )  # shape (3, n_days)

    mat_2d: dict[str, np.ndarray] = {
        "price_rel_to_hist": price_rel_to_hist,
        "price_momentum_7d": price_momentum_7d,
        "price_rel_to_max": price_rel_to_max,
        "price_rel_to_dept": price_rel_to_dept,
    }
    if price_momentum is not None:
        mat_2d["price_momentum"] = price_momentum

    return {
        "day_1d": {
            "wday_sin": np.sin(wday_angle).astype(np.float32),
            "wday_cos": np.cos(wday_angle).astype(np.float32),
            "month_sin": np.sin(month_angle).astype(np.float32),
            "month_cos": np.cos(month_angle).astype(np.float32),
            "is_weekend": is_weekend,
            "days_since_prev_event": days_since_prev,
            "days_to_next_event": days_to_next,
        },
        "mat_2d": mat_2d,
        "snap_by_state": snap_by_state,
        "state_snap_idx": state_idx,
        "is_foods": (cat_arr == "FOODS").astype(np.float32),
        "is_hobbies": (cat_arr == "HOBBIES").astype(np.float32),
        "is_household": (cat_arr == "HOUSEHOLD").astype(np.float32),
    }


def compute_in_fold_loo_te(
    train_groups: np.ndarray,
    train_y: np.ndarray,
    val_groups: np.ndarray,
    n_groups: int,
    smoothing: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mã hóa mục tiêu Leave-One-Out (`L1.2`) vector hóa bằng `np.bincount`.

    Khớp công thức toán học của `InFoldTargetEncoder.fit_transform()` trên Train và
    `InFoldTargetEncoder.transform()` trên Val (nhóm chưa thấy hoặc `g < 0` về `global_mean`).

    Tham số:
        train_groups: Mảng chỉ số nhóm nguyên `0..n_groups-1` của tập Train fold.
        train_y: Mảng nhãn doanh số `y` tương ứng của tập Train fold.
        val_groups: Mảng chỉ số nhóm nguyên của tập Val fold (`-1` nếu khóa chưa thấy ở Train).
        n_groups: Tổng số mã nhóm hợp lệ ở Train fold.
        smoothing: Hệ số làm mượt m-estimate (`>= 0.0`).

    Trả về:
        Bộ `(te_train_f32, te_val_f32)` kiểu `float32`.
    """
    if smoothing < 0.0:
        raise ValueError(f"smoothing must be >= 0.0, got {smoothing}")
    if len(train_groups) == 0 or len(train_groups) != len(train_y):
        raise ValueError("train_groups and train_y must be non-empty and of equal length")

    g_tr = np.asarray(train_groups, dtype=np.int64)
    if int(g_tr.min()) < 0:
        raise ValueError(f"train_groups must be non-negative; got min={int(g_tr.min())}")
    y_tr = np.asarray(train_y, dtype=np.float64)
    g_va = np.asarray(val_groups, dtype=np.int64)
    n_g = max(int(n_groups), int(g_tr.max()) + 1)

    global_mean = float(np.mean(y_tr))
    g_sums = np.bincount(g_tr, weights=y_tr, minlength=n_g).astype(np.float64)
    g_cnts = np.bincount(g_tr, minlength=n_g).astype(np.float64)

    # Train: LOO trừ đúng y_i khỏi cả thống kê nhóm lẫn prior toàn cục mu[-i] (TV2-P03-08).
    n_rows = len(y_tr)
    if n_rows <= 1:
        # Với N = 1 không còn dòng nào khác nên dùng hằng số dự phòng 0.0 độc lập với y[0].
        te_tr = np.zeros(n_rows, dtype=np.float32)
    else:
        total_sum = float(np.sum(y_tr))
        mu_minus_i = (total_sum - y_tr) / float(n_rows - 1)
        row_sums = g_sums[g_tr]
        row_cnts = g_cnts[g_tr]
        loo_denom = (row_cnts - 1.0) + smoothing
        invalid_mask = (row_cnts <= 1.0) | (loo_denom <= 0.0)
        safe_loo_denom = np.where(invalid_mask, 1.0, loo_denom)
        te_tr = np.where(
            invalid_mask,
            mu_minus_i,
            ((row_sums - y_tr) + smoothing * mu_minus_i) / safe_loo_denom,
        ).astype(np.float32)

    # Val: dùng thống kê đầy đủ của Train fold; nhóm chưa thấy (cnt==0 hoặc g<0) -> global_mean.
    val_denom = g_cnts + smoothing
    safe_val_denom = np.where(val_denom > 0.0, val_denom, 1.0)
    val_lookup = np.where(
        (g_cnts > 0.0) & (val_denom > 0.0),
        (g_sums + smoothing * global_mean) / safe_val_denom,
        global_mean,
    )
    in_bounds = (g_va >= 0) & (g_va < n_g)
    safe_g_va = np.where(in_bounds, g_va, 0)
    te_va = np.where(in_bounds, val_lookup[safe_g_va], global_mean).astype(np.float32)
    return te_tr, te_va


class Stage4FeatureStore:
    """Kho dựng đặc trưng Giai đoạn 4 tiết kiệm RAM, không rò rỉ (`L1.1`–`L3.2`).

    Mở rộng trực tiếp nền 17 đặc trưng tĩnh + lịch + giá của `E01FeatureBuilder` với 4 công tắc
    độc lập phục vụ chuỗi thí nghiệm 1-biến `E02..E09`:
    - `filter_structural_zeros` (`E02`)
    - `use_lag_rolling` (`E03`)
    - `use_loo_te` (`E04`)
    - `use_price_snap_interactions` (`E05`)
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        sales_mat: np.ndarray,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
        lags: tuple[int, ...] = DEFAULT_LAGS,
        min_lag: int = M5_FORECAST_HORIZON,
        rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
        te_smoothing: float = 10.0,
        event_dist_cap: float = 30.0,
    ) -> None:
        """Khởi tạo bộ mã hóa tĩnh, vector lịch và cache lười cho các đặc trưng 2D."""
        self.sales_val_df = sales_val_df
        self.calendar_df = calendar_df
        self.sales_mat = np.asarray(sales_mat, dtype=np.float32)
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        self.day_cols = list(day_cols)
        self.n_series, self.n_days = self.sales_mat.shape
        self.lags = tuple(int(v) for v in lags)
        self.min_lag = int(min_lag)
        self.rolling_windows = tuple(int(w) for w in rolling_windows)
        self.e03_feature_names = build_e03_lag_rolling_names(
            lags=self.lags,
            rolling_windows=self.rolling_windows,
        )
        self.te_smoothing = float(te_smoothing)
        self.event_dist_cap = float(event_dist_cap)

        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != sales_mat shape {self.sales_mat.shape}"
            )

        # Mã hóa 5 cột danh mục tĩnh theo thứ tự từ điển tăng dần khớp tuyệt đối E01FeatureBuilder.
        self.static_codes_f32: list[np.ndarray] = []
        self.static_codes_i32: dict[str, np.ndarray] = {}
        self.static_cardinalities: dict[str, int] = {}
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.int32)
            self.static_codes_i32[col] = codes
            self.static_codes_f32.append(codes.astype(np.float32))
            self.static_cardinalities[col] = len(cats)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        cal_sub = cal_indexed.loc[self.day_cols]
        parsed_dates = pd.to_datetime(cal_sub["date"])

        self.day_wm_yr_wk = cal_sub["wm_yr_wk"].to_numpy(dtype=np.int32)
        self.wday_i32 = cal_sub["wday"].to_numpy(dtype=np.int32)
        self.wday = self.wday_i32.astype(np.float32)
        self.month = cal_sub["month"].to_numpy(dtype=np.float32)
        self.year = cal_sub["year"].to_numpy(dtype=np.float32)
        self.mday = parsed_dates.dt.day.to_numpy(dtype=np.float32)
        self.snap_ca = cal_sub["snap_CA"].to_numpy(dtype=np.float32)
        self.snap_tx = cal_sub["snap_TX"].to_numpy(dtype=np.float32)
        self.snap_wi = cal_sub["snap_WI"].to_numpy(dtype=np.float32)

        self.raw_events: dict[str, np.ndarray] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            if ev_col in cal_sub.columns:
                raw_series = cal_sub[ev_col]
                filled = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        # Cache lười để chỉ cấp phát RAM cho E03/E05/E11 khi thí nghiệm thực sự bật nhóm đó.
        self._lag_rolling_cache: dict[str, np.ndarray] | None = None
        self._price_snap_cache: dict[str, Any] | None = None
        self._price_snap_full_cal_cache: dict[str, Any] | None = None
        self._trend_stockout_cache: dict[str, np.ndarray] | None = None

    def feature_names_for_spec(self, spec: Stage4FeatureSpec) -> list[str]:
        """Trả về danh sách tên đặc trưng tương ứng `spec` và cấu hình `lags`/`rolling_windows`."""
        return spec.feature_names(lags=self.lags, rolling_windows=self.rolling_windows)

    def _ensure_lag_rolling_cache(self) -> dict[str, np.ndarray]:
        """Khởi tạo lười các ma trận đặc trưng trễ/trượt nhân quả 2D (`E03`)."""
        if self._lag_rolling_cache is None:
            self._lag_rolling_cache = compute_causal_lag_rolling_2d(
                self.sales_mat,
                lags=self.lags,
                min_lag=self.min_lag,
                rolling_windows=self.rolling_windows,
            )
        return self._lag_rolling_cache

    def _ensure_trend_stockout_cache(self) -> dict[str, np.ndarray]:
        """Khởi tạo lười 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`E11`)."""
        if self._trend_stockout_cache is None:
            lag_cache = self._ensure_lag_rolling_cache()
            self._trend_stockout_cache = compute_causal_trend_stockout_2d(
                self.sales_mat,
                lag_cache=lag_cache,
                min_lag=self.min_lag,
            )
        return self._trend_stockout_cache

    def _ensure_price_snap_cache(self, use_full_calendar_events: bool = False) -> dict[str, Any]:
        """Khởi tạo lười nhóm đặc trưng giá, lịch chu kỳ và SNAP × `cat_id` (`E05`/`E11`)."""
        if use_full_calendar_events:
            if self._price_snap_full_cal_cache is None:
                self._price_snap_full_cal_cache = compute_price_calendar_snap_2d(
                    sales_val_df=self.sales_val_df,
                    calendar_df=self.calendar_df,
                    price_mat=self.price_mat,
                    day_cols=self.day_cols,
                    event_dist_cap=self.event_dist_cap,
                    include_daily_momentum=False,
                    use_full_calendar_events=True,
                )
            return self._price_snap_full_cal_cache
        if self._price_snap_cache is None:
            self._price_snap_cache = compute_price_calendar_snap_2d(
                sales_val_df=self.sales_val_df,
                calendar_df=self.calendar_df,
                price_mat=self.price_mat,
                day_cols=self.day_cols,
                event_dist_cap=self.event_dist_cap,
                include_daily_momentum=False,
                use_full_calendar_events=False,
            )
        return self._price_snap_cache

    def _fit_event_vocabs(self, train_col_indices: np.ndarray) -> dict[str, dict[str, int]]:
        """Học từ điển mã hóa sự kiện chỉ trên tập Train của fold hiện tại (`L1.2`)."""
        vocabs: dict[str, dict[str, int]] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            tr_vals = self.raw_events[ev_col][train_col_indices]
            uniq = sorted(set(tr_vals.tolist()) | {"NONE"})
            ordered = ["NONE"] + [v for v in uniq if v != "NONE"]
            vocabs[ev_col] = {val: idx for idx, val in enumerate(ordered)}
        return vocabs

    def build_fold_matrices(
        self,
        train_col_indices: np.ndarray,
        val_col_indices: np.ndarray,
        spec: Stage4FeatureSpec,
    ) -> dict[str, Any]:
        """Dựng trực tiếp `(X_tr, y_tr, X_va, y_va)` gọn RAM cho 1 fold theo `spec`.

        Bố cục thứ tự dòng khớp hoàn toàn `E01FeatureBuilder`: ngày-ngoài / chuỗi-trong.
        """
        tr_idx = np.asarray(train_col_indices, dtype=np.int64)
        va_idx = np.asarray(val_col_indices, dtype=np.int64)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            raise ValueError(
                f"train_col_indices (len={len(tr_idx)}) and val_col_indices (len={len(va_idx)}) "
                "must both be non-empty."
            )
        # PT02-L1-03: Kiểm tra trực tiếp từng ngày dự báo với mọi đặc trưng phụ thuộc doanh số:
        # bắt buộc `t - lag <= max(train_idx)` với mọi `t in val_idx`
        # (tức `min_lag >= max(va_idx) - max(tr_idx)`).
        if spec.use_lag_rolling or spec.use_trend_stockout_features:
            max_tr = int(np.max(tr_idx))
            max_va = int(np.max(va_idx))
            required_min_lag = max_va - max_tr
            if required_min_lag < 1:
                raise ValueError(
                    f"Causal split violation: max(val_idx)={max_va} must be > "
                    f"max(train_idx)={max_tr}."
                )
            eff_min_lag = min([int(self.min_lag), *(int(x) for x in self.lags)])
            if int(self.min_lag) < required_min_lag or eff_min_lag < required_min_lag:
                raise ValueError(
                    f"Causal lag leakage violation (PT02-L1-03): direct forecast requires "
                    f"t - lag <= max(train_idx)={max_tr} for all val days up to "
                    f"max(val_idx)={max_va} (required min_lag >= {required_min_lag}), "
                    f"but got min_lag={self.min_lag}, lags={self.lags}."
                )
        n_s = self.n_series
        n_tr_days = len(tr_idx)
        n_va_days = len(va_idx)

        feature_names = self.feature_names_for_spec(spec)
        n_features = len(feature_names)
        vocabs = self._fit_event_vocabs(tr_idx)

        # 1. Xác định các cặp (vị trí ngày trong tr_idx, chỉ số chuỗi) được giữ lại ở Train.
        if spec.filter_structural_zeros:
            tr_active_2d, _ = compute_train_release_mask(
                self.price_mat,
                self.day_wm_yr_wk,
                tr_idx,
            )
            tr_active_T = np.ascontiguousarray(tr_active_2d.T)
            act_d_pos, act_s_pos = np.nonzero(tr_active_T)
            act_d_pos = act_d_pos.astype(np.int32)
            act_s_pos = act_s_pos.astype(np.int32)
            n_tr_rows = int(len(act_d_pos))
            y_tr = self.sales_mat[:, tr_idx].T[tr_active_T].astype(np.float32, copy=False)
        else:
            tr_active_T = None
            n_tr_rows = n_tr_days * n_s
            act_d_pos = np.repeat(np.arange(n_tr_days, dtype=np.int32), n_s)
            act_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_tr_days)
            y_tr = self.sales_mat[:, tr_idx].T.reshape(-1).astype(np.float32, copy=False)

        n_va_rows = n_va_days * n_s
        va_d_pos = np.repeat(np.arange(n_va_days, dtype=np.int32), n_s)
        va_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_va_days)
        y_va = self.sales_mat[:, va_idx].T.reshape(-1).astype(np.float32, copy=False)

        X_tr = np.empty((n_tr_rows, n_features), dtype=np.float32)
        X_va = np.empty((n_va_rows, n_features), dtype=np.float32)

        # 2. Điền 17 đặc trưng nền E01 (cột 0..16).
        for j, static_arr in enumerate(self.static_codes_f32):
            X_tr[:, j] = static_arr[act_s_pos]
            X_va[:, j] = static_arr[va_s_pos]

        def _encode_ev(ev_col: str, col_idx: np.ndarray, unknown_val: int = 0) -> np.ndarray:
            vmap = vocabs[ev_col]
            vals = self.raw_events[ev_col][col_idx]
            return np.array([vmap.get(str(v), unknown_val) for v in vals], dtype=np.int32)

        ev1_tr_codes = _encode_ev("event_name_1", tr_idx, unknown_val=0)
        ev1_va_codes_feat = _encode_ev("event_name_1", va_idx, unknown_val=0)
        # Dùng -1 cho sự kiện Val chưa từng xuất hiện ở Train khi tính LOO TE `te_item_event`.
        ev1_va_codes_te = _encode_ev("event_name_1", va_idx, unknown_val=-1)

        cal_tr_list = (
            self.wday[tr_idx],
            self.month[tr_idx],
            self.year[tr_idx],
            self.mday[tr_idx],
            ev1_tr_codes.astype(np.float32),
            _encode_ev("event_type_1", tr_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", tr_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", tr_idx, 0).astype(np.float32),
            self.snap_ca[tr_idx],
            self.snap_tx[tr_idx],
            self.snap_wi[tr_idx],
        )
        cal_va_list = (
            self.wday[va_idx],
            self.month[va_idx],
            self.year[va_idx],
            self.mday[va_idx],
            ev1_va_codes_feat.astype(np.float32),
            _encode_ev("event_type_1", va_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", va_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", va_idx, 0).astype(np.float32),
            self.snap_ca[va_idx],
            self.snap_tx[va_idx],
            self.snap_wi[va_idx],
        )
        for j, (c_tr, c_va) in enumerate(zip(cal_tr_list, cal_va_list), start=5):
            X_tr[:, j] = c_tr[act_d_pos]
            X_va[:, j] = c_va[va_d_pos]

        def _extract_2d(mat_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tr_slice = mat_2d[:, tr_idx].T
            tr_vec = tr_slice[tr_active_T] if tr_active_T is not None else tr_slice.reshape(-1)
            va_vec = mat_2d[:, va_idx].T.reshape(-1)
            return tr_vec, va_vec

        X_tr[:, 16], X_va[:, 16] = _extract_2d(self.price_mat)
        col_ptr = 17

        # 3. Nhóm E03: các đặc trưng trễ & trượt nhân quả (lag >= min_lag).
        if spec.use_lag_rolling:
            lag_cache = self._ensure_lag_rolling_cache()
            for fname in self.e03_feature_names:
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(lag_cache[fname])
                col_ptr += 1

        # 4. Nhóm E04: 4 đặc trưng mã hóa mục tiêu LOO nội fold (L1.2).
        if spec.use_loo_te:
            item_codes = self.static_codes_i32["item_id"]
            dept_codes = self.static_codes_i32["dept_id"]
            store_codes = self.static_codes_i32["store_id"]
            n_items = self.static_cardinalities["item_id"]
            n_depts = self.static_cardinalities["dept_id"]
            n_stores = self.static_cardinalities["store_id"]

            wday_tr_0 = self.wday_i32[tr_idx] - 1
            wday_va_0 = self.wday_i32[va_idx] - 1

            # (a) te_item_store: mỗi hàng trong sales_mat là một cặp (item_id, store_id) duy nhất.
            te_tr_0, te_va_0 = compute_in_fold_loo_te(
                train_groups=act_s_pos,
                train_y=y_tr,
                val_groups=va_s_pos,
                n_groups=n_s,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_0
            X_va[:, col_ptr] = te_va_0
            col_ptr += 1

            # (b) te_dept_store_wday: (dept_id, store_id, wday).
            ds_codes = dept_codes * n_stores + store_codes
            g_dsw_tr = ds_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_dsw_va = ds_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_1, te_va_1 = compute_in_fold_loo_te(
                train_groups=g_dsw_tr,
                train_y=y_tr,
                val_groups=g_dsw_va,
                n_groups=n_depts * n_stores * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_1
            X_va[:, col_ptr] = te_va_1
            col_ptr += 1

            # (c) te_item_wday: (item_id, wday).
            g_iw_tr = item_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_iw_va = item_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_2, te_va_2 = compute_in_fold_loo_te(
                train_groups=g_iw_tr,
                train_y=y_tr,
                val_groups=g_iw_va,
                n_groups=n_items * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_2
            X_va[:, col_ptr] = te_va_2
            col_ptr += 1

            # (d) te_item_event: (item_id, event_name_1) với sự kiện lạ ở Val -> -1 (global_mean).
            n_ev1 = len(vocabs["event_name_1"])
            g_ie_tr = item_codes[act_s_pos] * n_ev1 + ev1_tr_codes[act_d_pos]
            ev1_va_expanded = ev1_va_codes_te[va_d_pos]
            g_ie_va = np.where(
                ev1_va_expanded >= 0,
                item_codes[va_s_pos] * n_ev1 + ev1_va_expanded,
                -1,
            )
            te_tr_3, te_va_3 = compute_in_fold_loo_te(
                train_groups=g_ie_tr,
                train_y=y_tr,
                val_groups=g_ie_va,
                n_groups=n_items * n_ev1,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_3
            X_va[:, col_ptr] = te_va_3
            col_ptr += 1

        # 5. Nhóm E05: 7 đặc trưng giá nhân quả, SNAP × cat_id & khoảng cách sự kiện (L2 sạch).
        if spec.use_price_snap_interactions:
            ps_cache = self._ensure_price_snap_cache(
                use_full_calendar_events=spec.use_full_calendar_events
            )
            day_1d = ps_cache["day_1d"]
            mat_2d = ps_cache["mat_2d"]

            for name_2d in (
                "price_rel_to_hist",
                "price_momentum_7d",
                "price_rel_to_max",
                "price_rel_to_dept",
            ):
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(mat_2d[name_2d])
                col_ptr += 1

            # Tương tác SNAP theo đúng bang của chuỗi và ngành hàng chính `FOODS`.
            snap_by_state = ps_cache["snap_by_state"]  # (3, n_days)
            st_idx = ps_cache["state_snap_idx"]  # (n_series,)
            snap_tr_s = snap_by_state[:, tr_idx]
            snap_va_s = snap_by_state[:, va_idx]

            tr_st = st_idx[act_s_pos]
            va_st = st_idx[va_s_pos]
            snap_act_tr = np.where(
                tr_st >= 0,
                snap_tr_s[np.maximum(tr_st, 0), act_d_pos],
                0.0,
            ).astype(np.float32)
            snap_act_va = np.where(
                va_st >= 0,
                snap_va_s[np.maximum(va_st, 0), va_d_pos],
                0.0,
            ).astype(np.float32)

            X_tr[:, col_ptr] = snap_act_tr
            X_va[:, col_ptr] = snap_act_va
            col_ptr += 1

            foods_vec = ps_cache["is_foods"]
            X_tr[:, col_ptr] = snap_act_tr * foods_vec[act_s_pos]
            X_va[:, col_ptr] = snap_act_va * foods_vec[va_s_pos]
            col_ptr += 1

            ev_dist_arr = day_1d["days_to_next_event"]
            X_tr[:, col_ptr] = ev_dist_arr[tr_idx][act_d_pos]
            X_va[:, col_ptr] = ev_dist_arr[va_idx][va_d_pos]
            col_ptr += 1

        # 6. Nhóm E11: 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`lag >= min_lag`).
        if spec.use_trend_stockout_features:
            ts_cache = self._ensure_trend_stockout_cache()
            for fname in E11_TREND_STOCKOUT_NAMES:
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(ts_cache[fname])
                col_ptr += 1

        if col_ptr != n_features:
            raise RuntimeError(f"Feature column pointer mismatch: filled {col_ptr} != {n_features}")

        return {
            "X_tr": X_tr,
            "y_tr": y_tr,
            "X_va": X_va,
            "y_va": y_va,
            "feature_names": feature_names,
            "categorical_indices": spec.categorical_indices(),
            "n_train_rows": n_tr_rows,
            "n_val_rows": n_va_rows,
        }


def _resolve_stage4_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình `base` + `cv_temporal` + `baseline` + `local` + `stage4` + `config`."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml", "local.yaml", "stage4.yaml"),
        override=config,
    )


def _save_experiment_artifacts(
    exp_id: str,
    model_name: str,
    hypothesis: str,
    oof_preds: np.ndarray,
    fold_wrmsse: list[float],
    fold_level_wrmsse: dict[int, dict[int, float]],
    train_time_sec: float,
    peak_ram_mb: float,
    decision: Literal["keep", "discard", "baseline"],
    notes: str,
    extra_meta: dict[str, Any],
    paths: M5Paths,
    thresholds: dict[str, Any],
    log_to_csv: bool = True,
    oof_filename: str | None = None,
    meta_filename: str | None = None,
    price_mat: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    require_release_zero_compliance: bool = False,
    reconciliation_version: str | None = None,
    ensemble_selection_version: str | None = None,
    l9_weight_window_version: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Lưu mảng OOF `.npy`, metadata `.json`, kiểm tra tuân thủ OOF & Satisficing và ghi CSV."""
    oof_arr = np.asarray(oof_preds, dtype=np.float64)
    oof_ok, oof_reason = validate_oof_array(oof_arr, require_non_negative=True)
    if not oof_ok:
        raise ValueError(f"[{exp_id}] Invalid OOF predictions before saving: {oof_reason}")

    oof_audit: dict[str, Any] | None = None
    if price_mat is not None and fold_splits is not None:
        oof_audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
        if require_release_zero_compliance and not oof_audit["compliant"]:
            raise ValueError(
                f"[{exp_id}] OOF failed causal structural-zero compliance before saving: "
                f"n_unreleased_nonzero={oof_audit['n_unreleased_nonzero']}, "
                f"per_fold_positive={oof_audit['per_fold_positive']}"
            )
    elif require_release_zero_compliance:
        raise ValueError(
            f"[{exp_id}] price_mat and fold_splits are required when "
            "require_release_zero_compliance=True"
        )

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    oof_path = paths.models_dir / (oof_filename or f"oof_{slug}_{model_name}.npy")
    meta_path = paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
    np.save(oof_path, oof_preds.astype(np.float32))
    oof_sha256 = compute_file_sha256(oof_path)

    if not fold_wrmsse:
        raise ValueError(f"[{exp_id}] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[{exp_id}] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    min_pred = float(np.min(oof_preds))
    sat = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(train_time_sec),
            "peak_ram_mb": float(peak_ram_mb),
            "min_pred": min_pred,
        },
        thresholds=thresholds,
    )

    version_meta: dict[str, Any] = {
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if require_release_zero_compliance else "disabled"
        ),
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "oof_sha256": oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
    }
    if context_fingerprints:
        for ctx_k in (
            "fit_context_sha256",
            "selection_context_sha256",
            "eval_context_sha256",
        ):
            if ctx_k in context_fingerprints and context_fingerprints[ctx_k]:
                version_meta[ctx_k] = str(context_fingerprints[ctx_k])
    raw_oof_val = extra_meta.get("raw_oof_path")
    if isinstance(raw_oof_val, (str, Path)) and Path(raw_oof_val).is_file():
        version_meta["raw_oof_sha256"] = compute_file_sha256(raw_oof_val)
    if reconciliation_version is not None:
        version_meta["reconciliation_version"] = reconciliation_version
    if ensemble_selection_version is not None:
        version_meta["ensemble_selection_version"] = ensemble_selection_version
    if l9_weight_window_version is not None:
        version_meta["l9_weight_window_version"] = l9_weight_window_version
    if oof_audit is not None:
        version_meta["oof_release_zero_audit"] = oof_audit

    result: dict[str, Any] = {
        "exp_id": exp_id,
        "hypothesis": hypothesis,
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": [float(v) for v in fold_wrmsse],
        "fold_level_wrmsse": fold_level_wrmsse,
        "train_time_sec": float(train_time_sec),
        "peak_ram_mb": float(peak_ram_mb),
        "min_pred": min_pred,
        "oof_mean": float(np.mean(oof_preds)),
        "all_preds_finite": bool(np.isfinite(oof_preds).all()),
        "decision": decision,
        "notes": notes,
        "satisficing": sat,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
        **version_meta,
        **extra_meta,
    }
    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv:
        raw_ref_id = extra_meta.get("reference_exp_id")
        raw_ref_w = extra_meta.get("reference_wrmsse")
        raw_delta_w = extra_meta.get("delta_wrmsse")
        record = ExperimentRecord(
            exp_id=exp_id,
            hypothesis=hypothesis,
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=float(train_time_sec),
            peak_ram_mb=float(peak_ram_mb),
            decision=decision,
            notes=notes,
            reference_exp_id=str(raw_ref_id) if raw_ref_id is not None else None,
            reference_wrmsse=(
                float(raw_ref_w) if is_valid_finite_nonneg_number(raw_ref_w) else None
            ),
            delta_wrmsse=(
                float(raw_delta_w)
                if raw_delta_w is not None
                and not isinstance(raw_delta_w, (bool, np.bool_))
                and np.isfinite(float(raw_delta_w))
                else None
            ),
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )
    return result


def _fold_checkpoint_dir(paths: M5Paths, exp_id: str, model_tag: str) -> Path:
    """Trả về thư mục checkpoint theo từng fold để phục hồi an toàn nếu tiến trình bị gián đoạn."""
    return paths.models_dir / ".checkpoints" / f"{_exp_id_slug(exp_id)}_{model_tag}"


def _load_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    expected_shape: tuple[int, int],
    *,
    expected_metric_version: str = WRMSSE_METRIC_VERSION,
    expected_cv_protocol_version: str = TEMPORAL_CV_PROTOCOL_VERSION,
    val_prices_2d: np.ndarray | None = None,
    require_release_zero_compliance: bool = False,
    expected_context_fingerprint: str | None = None,
) -> tuple[dict[str, Any], np.ndarray] | None:
    """Đọc lại kết quả 1 fold nếu metadata, phiên bản, ngữ cảnh fit & SHA dự báo tương thích."""
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    if not (meta_p.is_file() and pred_p.is_file()):
        return None
    try:
        with meta_p.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not isinstance(meta, dict):
            return None
        if meta.get("metric_version") != expected_metric_version:
            return None
        if meta.get("cv_protocol_version") != expected_cv_protocol_version:
            return None
        if (
            require_release_zero_compliance
            and meta.get("structural_zero_version") != STRUCTURAL_ZERO_RULE_VERSION
        ):
            return None
        if expected_context_fingerprint is not None:
            if meta.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
                return None
            if meta.get("context_fingerprint") != expected_context_fingerprint:
                return None
        stored_pred_sha = meta.get("pred_sha256")
        if stored_pred_sha is not None:
            if not _is_valid_sha256_hex(stored_pred_sha):
                return None
            if compute_file_sha256(pred_p) != stored_pred_sha:
                return None
        elif expected_context_fingerprint is not None:
            return None
        pred = np.load(pred_p, allow_pickle=False)
        if (
            not isinstance(pred, np.ndarray)
            or not np.issubdtype(pred.dtype, np.number)
            or np.issubdtype(pred.dtype, np.bool_)
            or np.issubdtype(pred.dtype, np.complexfloating)
            or tuple(pred.shape) != expected_shape
            or not np.isfinite(pred).all()
            or float(np.min(pred)) < 0.0
        ):
            return None
        if require_release_zero_compliance and val_prices_2d is not None:
            prices = np.asarray(val_prices_2d, dtype=np.float64)
            if prices.shape != tuple(pred.shape):
                return None
            unrel = (~np.isfinite(prices)) | (prices <= 0.0)
            if np.any(pred[unrel] != 0.0):
                return None
        return meta, pred.astype(np.float32, copy=False)
    except Exception:
        return None


def _save_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    meta: dict[str, Any],
    pred_2d: np.ndarray,
    *,
    filter_structural_zeros: bool = False,
    enforce_release_zero_mask: bool | None = None,
    context_fingerprint: str | None = None,
    val_label_sha256: str | None = None,
) -> None:
    """Lưu checkpoint nguyên tử cho 1 fold kèm SHA-256 mảng dự báo và fingerprint ngữ cảnh."""
    if "wrmsse" in meta and not is_valid_finite_nonneg_number(meta.get("wrmsse")):
        raise ValueError(
            f"[Fold {fold_id}] Invalid checkpoint wrmsse={meta.get('wrmsse')!r}; "
            "refusing to save fold checkpoint."
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    tmp_pred_p = ckpt_dir / f"fold_{fold_id}_pred.tmp.{os.getpid()}.npy"
    try:
        with tmp_pred_p.open("wb") as fh:
            np.save(fh, np.asarray(pred_2d, dtype=np.float32))
        os.replace(tmp_pred_p, pred_p)
    except Exception:
        if tmp_pred_p.exists():
            try:
                tmp_pred_p.unlink()
            except OSError:
                pass
        raise
    pred_sha256 = compute_file_sha256(pred_p)
    mask_enforced = (
        bool(enforce_release_zero_mask)
        if enforce_release_zero_mask is not None
        else bool(filter_structural_zeros)
    )
    stamped_meta: dict[str, Any] = {
        **meta,
        "metric_version": WRMSSE_METRIC_VERSION,
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if mask_enforced else "disabled"
        ),
        "pred_sha256": pred_sha256,
    }
    if context_fingerprint is not None:
        stamped_meta["context_fingerprint_version"] = CONTEXT_FINGERPRINT_VERSION
        stamped_meta["context_fingerprint"] = str(context_fingerprint)
    if val_label_sha256 is not None:
        stamped_meta["val_label_sha256"] = str(val_label_sha256)
    _atomic_write_json(meta_p, stamped_meta)


def _compute_runner_fold_fingerprints(
    *,
    store: Stage4FeatureStore,
    fold_splits: Sequence[dict[str, Any]],
    exp_id: str,
    model_tag: str,
    spec: Stage4FeatureSpec,
    model_config: dict[str, Any],
    seed: int,
    weight_window_days: int,
    embargo_days: int,
    enforce_release_zero_mask: bool,
) -> tuple[list[str], list[str]]:
    """Tính `(fold_ctx_fingerprints, fold_val_label_fingerprints)` cho 1 runner trực tiếp."""
    d_nums = [int(str(c).split("_", 1)[1]) for c in store.day_cols]
    fp_cache = DatasetFingerprintCache(
        sales_val_df=store.sales_val_df,
        sales_mat=store.sales_mat,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        d_nums=d_nums,
        calendar_df=store.calendar_df,
        day_cols=store.day_cols,
    )
    protocol_versions = {
        "metric_version": WRMSSE_METRIC_VERSION,
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if enforce_release_zero_mask else "disabled"
        ),
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
        **_feature_impl_versions_for_spec(spec),
    }
    feat_cfg = {
        "lags": list(store.lags),
        "min_lag": int(store.min_lag),
        "rolling_windows": list(store.rolling_windows),
        "te_smoothing": float(store.te_smoothing),
        "event_dist_cap": float(store.event_dist_cap),
    }
    ctx_fps: list[str] = []
    val_lbl_fps: list[str] = []
    for f_pos in range(len(fold_splits)):
        ctx_fps.append(
            fp_cache.fold_fit_fingerprint(
                f_pos=f_pos,
                exp_id=exp_id,
                model_tag=model_tag,
                protocol_versions=protocol_versions,
                feature_spec=spec,
                feature_config=feat_cfg,
                model_config=model_config,
                seed=seed,
                weight_window_days=weight_window_days,
                embargo_days=embargo_days,
            )
        )
        val_lbl_fps.append(str(fp_cache.fold_entry(f_pos)["val_label_sha256"]))
    return ctx_fps, val_lbl_fps


def _cleanup_checkpoint_dir(ckpt_dir: Path) -> None:
    """Dọn thư mục checkpoint sau khi thí nghiệm đã ghi xong OOF và metadata đầy đủ."""
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)


def run_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    model_name: str,
    spec: Stage4FeatureSpec,
    lgb_params: dict[str, Any],
    n_estimators: int,
    early_stopping_rounds: int,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    extra_note: str = "",
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy 1 thí nghiệm LightGBM 5-fold CV đầy đủ với kiểm soát RAM và tính tất định."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    params = dict(lgb_params)
    if any(
        k in params for k in ("subsample", "bagging_fraction", "subsample_freq", "bagging_freq")
    ):
        res_sub, res_sf = _resolve_lgb_bagging_params(params)
        params.pop("bagging_fraction", None)
        params.pop("bagging_freq", None)
        params["subsample"] = res_sub
        params["subsample_freq"] = res_sf
    params.setdefault("metric", "rmse")
    params.setdefault("random_state", seed)
    params.setdefault("data_random_seed", seed)
    params.setdefault("feature_fraction_seed", seed)
    params.setdefault("bagging_seed", seed)
    params.setdefault("deterministic", True)
    params.setdefault("force_col_wise", True)
    params.setdefault("n_jobs", -1)
    params["verbose"] = -1
    if params.get("objective") != "tweedie":
        params.pop("tweedie_variance_power", None)

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    fold_train_rows: list[int] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, model_name)
    resumed_any = False
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag=model_name,
        spec=spec,
        model_config={
            "lgb_params": params,
            "n_estimators": int(n_estimators),
            "early_stopping_rounds": int(early_stopping_rounds),
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(
            ckpt_dir,
            fold_id,
            (n_series, n_va),
            val_prices_2d=store.price_mat[:, va_idx],
            require_release_zero_compliance=enforce_release_zero_mask,
            expected_context_fingerprint=fold_ctx_fps[f_pos],
        )
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            # PT02-L2-04: Luôn chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
            # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
            ev_ck = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=ck_pred.astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev_ck["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            fold_train_rows.append(int(ck_meta["n_train_rows"]))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} (resumed): WRMSSE={fold_wrmsse[-1]:.4f}, "
                f"best_iter={fold_best_iters[-1]}, dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
        in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
        in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
        X_in_tr = in_mats["X_tr"]
        y_in_tr = in_mats["y_tr"]
        X_in_va = in_mats["X_va"]
        y_in_va = in_mats["y_va"]
        in_fnames = in_mats["feature_names"]
        in_cats = in_mats["categorical_indices"]
        ram_tracker.sample()

        d_in_tr = lgb.Dataset(
            X_in_tr,
            label=y_in_tr,
            params=params,
            feature_name=in_fnames,
            categorical_feature=in_cats,
            free_raw_data=True,
        ).construct()
        del X_in_tr, y_in_tr
        in_mats["X_tr"] = None
        in_mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        d_in_va = lgb.Dataset(
            X_in_va,
            label=y_in_va,
            reference=d_in_tr,
            params=params,
            feature_name=in_fnames,
            categorical_feature=in_cats,
            free_raw_data=False,
        ).construct()
        ram_tracker.sample()

        es_booster = lgb.train(
            params=params,
            train_set=d_in_tr,
            num_boost_round=int(n_estimators),
            valid_sets=[d_in_va],
            valid_names=["inner_val"],
            callbacks=[lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
        )
        best_iter = (
            int(es_booster.best_iteration) if es_booster.best_iteration > 0 else int(n_estimators)
        )
        fold_best_iters.append(best_iter)
        del d_in_tr, d_in_va, X_in_va, y_in_va, es_booster, in_mats
        gc.collect()
        ram_tracker.sample()

        # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG truyền `y_va`).
        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        fnames = mats["feature_names"]
        cats = mats["categorical_indices"]
        fold_train_rows.append(int(mats["n_train_rows"]))
        ram_tracker.sample()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            params=params,
            feature_name=fnames,
            categorical_feature=cats,
            free_raw_data=True,
        ).construct()
        del X_tr, y_tr
        mats["X_tr"] = None
        mats["y_tr"] = None
        mats["y_va"] = None
        gc.collect()
        ram_tracker.sample()

        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=best_iter,
        )
        ram_tracker.sample()

        raw_pred = booster.predict(X_va, num_iteration=best_iter)
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if enforce_release_zero_mask:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_lgbm_fold_{fold_id}.txt"
            booster.save_model(str(mf), num_iteration=best_iter)
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "n_train_rows": int(fold_train_rows[-1]),
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
            filter_structural_zeros=bool(spec.filter_structural_zeros),
            enforce_release_zero_mask=enforce_release_zero_mask,
            context_fingerprint=fold_ctx_fps[f_pos],
            val_label_sha256=fold_val_lbl_fps[f_pos],
        )
        print(
            f"[{exp_id}] Fold {fold_id}: WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, rows={fold_train_rows[-1]:,}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del dtrain, X_va, booster, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    note_parts = [
        f"obj={params['objective']}",
        f"p={params.get('tweedie_variance_power', 'N/A')}",
        f"n_feats={len(spec_fnames)}",
        f"n_est={n_estimators}",
        f"best_iters={fold_best_iters}",
        f"delta_vs_ref={delta:+.4f}",
        f"folds={[round(v, 4) for v in fold_wrmsse]}",
    ]
    if extra_note:
        note_parts.append(extra_note)

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name=model_name,
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes="; ".join(note_parts),
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "lgb_params": params,
            "n_estimators_budget": int(n_estimators),
            "early_stopping_rounds": int(early_stopping_rounds),
            "fold_best_iterations": fold_best_iters,
            "fold_times_sec": fold_times,
            "fold_train_rows": fold_train_rows,
            "reference_wrmsse": float(reference_wrmsse),
            "reference_exp_id": reference_exp_id,
            "delta_wrmsse": float(delta),
            "early_stopping_source": "inner_val",
            "model_files": model_files,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_catboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy thí nghiệm `E07` với họ mô hình CatBoost (Oblivious Trees, ưu tiên GPU / CPU)."""
    import catboost as cb

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    cb_cfg = cfg.get("stage4", {}).get("catboost", {})

    iterations = int(cb_cfg.get("iterations", 600))
    early_stopping = int(cb_cfg.get("early_stopping_rounds", 50))
    learning_rate = float(cb_cfg.get("learning_rate", 0.06))
    depth = int(cb_cfg.get("depth", 6))
    l2_leaf_reg = float(cb_cfg.get("l2_leaf_reg", 5.0))
    border_count = int(cb_cfg.get("border_count", 128))
    gpu_ram_part = float(cb_cfg.get("gpu_ram_part", 0.80))
    prefer_gpu = bool(cb_cfg.get("prefer_gpu", True))

    explicit_loss = cb_cfg.get("loss_function")
    if explicit_loss:
        loss_fn = str(explicit_loss)
    elif objective_name == "poisson":
        loss_fn = "Poisson"
    else:
        p_val = float(tweedie_power if tweedie_power is not None else 1.1)
        loss_fn = f"Tweedie:variance_power={p_val}"

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []
    used_task_type = "GPU" if prefer_gpu else "CPU"

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "catboost")
    resumed_any = False
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag="catboost",
        spec=spec,
        model_config={
            "loss_function": loss_fn,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "border_count": border_count,
            "prefer_gpu": prefer_gpu,
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(
            ckpt_dir,
            fold_id,
            (n_series, n_va),
            val_prices_2d=store.price_mat[:, va_idx],
            require_release_zero_compliance=enforce_release_zero_mask,
            expected_context_fingerprint=fold_ctx_fps[f_pos],
        )
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            # PT02-L2-04: Luôn chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
            # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
            ev_ck = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=ck_pred.astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev_ck["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            used_task_type = str(ck_meta.get("task_type", used_task_type))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} ({used_task_type}, resumed): "
                f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                f"dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        def _fit_cb_es(
            task_type: str,
            b_cnt: int,
            x_train: np.ndarray,
            y_train: np.ndarray,
            x_val: np.ndarray,
            y_val: np.ndarray,
        ) -> cb.CatBoostRegressor:
            cb_kwargs: dict[str, Any] = {
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "loss_function": loss_fn,
                # Dùng chính hàm mất mát Tweedie/Poisson làm eval_metric vì CatBoost đánh giá
                # RMSE trên không gian log-margin thô (chưa qua exp()), làm dừng sớm ở cây 0.
                "eval_metric": loss_fn,
                "border_count": b_cnt,
                "random_seed": seed,
                "task_type": task_type,
                "early_stopping_rounds": early_stopping,
                "allow_writing_files": False,
                "verbose": 0,
            }
            if task_type == "GPU":
                cb_kwargs["gpu_ram_part"] = gpu_ram_part
            else:
                cb_kwargs["thread_count"] = -1
            model_obj = cb.CatBoostRegressor(**cb_kwargs)
            model_obj.fit(x_train, y_train, eval_set=(x_val, y_val), use_best_model=True)
            return model_obj

        def _fit_cb_refit(
            task_type: str,
            b_cnt: int,
            n_iters: int,
            x_train: np.ndarray,
            y_train: np.ndarray,
        ) -> cb.CatBoostRegressor:
            cb_kwargs: dict[str, Any] = {
                "iterations": max(1, int(n_iters)),
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "loss_function": loss_fn,
                "border_count": b_cnt,
                "random_seed": seed,
                "task_type": task_type,
                "allow_writing_files": False,
                "verbose": 0,
            }
            if task_type == "GPU":
                cb_kwargs["gpu_ram_part"] = gpu_ram_part
            else:
                cb_kwargs["thread_count"] = -1
            model_obj = cb.CatBoostRegressor(**cb_kwargs)
            model_obj.fit(x_train, y_train)
            return model_obj

        # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
        in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
        in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
        ram_tracker.sample()
        try:
            es_model = _fit_cb_es(
                used_task_type,
                border_count,
                in_mats["X_tr"],
                in_mats["y_tr"],
                in_mats["X_va"],
                in_mats["y_va"],
            )
        except Exception:
            if used_task_type == "GPU":
                used_task_type = "CPU"
                es_model = _fit_cb_es(
                    "CPU",
                    min(border_count, 128),
                    in_mats["X_tr"],
                    in_mats["y_tr"],
                    in_mats["X_va"],
                    in_mats["y_va"],
                )
            else:
                raise
        raw_best = es_model.get_best_iteration()
        best_iter = (
            max(1, int(raw_best) + 1)
            if raw_best is not None and raw_best >= 0
            else max(1, int(es_model.tree_count_))
        )
        fold_best_iters.append(best_iter)
        del es_model, in_mats
        gc.collect()
        ram_tracker.sample()

        # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG dùng `y_va`).
        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        mats["y_va"] = None
        ram_tracker.sample()

        try:
            model = _fit_cb_refit(used_task_type, border_count, best_iter, X_tr, y_tr)
        except Exception:
            if used_task_type == "GPU":
                used_task_type = "CPU"
                model = _fit_cb_refit("CPU", min(border_count, 128), best_iter, X_tr, y_tr)
            else:
                raise
        ram_tracker.sample()

        raw_pred = model.predict(X_va)
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if enforce_release_zero_mask:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_catboost_fold_{fold_id}.cbm"
            model.save_model(str(mf))
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "task_type": used_task_type,
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
            filter_structural_zeros=bool(spec.filter_structural_zeros),
            enforce_release_zero_mask=enforce_release_zero_mask,
            context_fingerprint=fold_ctx_fps[f_pos],
            val_label_sha256=fold_val_lbl_fps[f_pos],
        )
        print(
            f"[{exp_id}] Fold {fold_id} ({used_task_type}): WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del X_tr, y_tr, X_va, model, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"CatBoost {used_task_type} ({loss_fn}, depth={depth}, lr={learning_rate}, "
        f"iters={iterations}, best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
        f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="catboost",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "catboost_params": {
                "loss_function": loss_fn,
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "border_count": border_count,
                "task_type": used_task_type,
            },
            "fold_best_iterations": fold_best_iters,
            "fold_times_sec": fold_times,
            "reference_wrmsse": float(reference_wrmsse),
            "reference_exp_id": reference_exp_id,
            "delta_wrmsse": float(delta),
            "early_stopping_source": "inner_val",
            "model_files": model_files,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_xgboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    model_name: str = "xgboost",
    baseline_oof: np.ndarray | None = None,
    dir_diagnostics: dict[str, Any] | None = None,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy XGBoost (`E08`, `E11`, `E11-DIR` — `QuantileDMatrix`, CUDA + CPU dự phòng)."""
    import xgboost as xgb

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)

    class _ChunkArrayIter(xgb.DataIter):
        """Bộ lặp cấp dữ liệu theo khối cho `QuantileDMatrix` nhằm hạn chế đỉnh VRAM."""

        def __init__(self, X_arr: np.ndarray, y_arr: np.ndarray, chunk_size: int) -> None:
            super().__init__()
            self._X = X_arr
            self._y = y_arr
            self._chunk = max(1, int(chunk_size))
            self._pos = 0

        def next(self, input_data: Any) -> int:
            if self._pos >= len(self._X):
                return 0
            end = min(self._pos + self._chunk, len(self._X))
            input_data(data=self._X[self._pos : end], label=self._y[self._pos : end])
            self._pos = end
            return 1

        def reset(self) -> None:
            self._pos = 0

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    xgb_cfg = cfg.get("stage4", {}).get("xgboost", {})

    n_estimators = int(xgb_cfg.get("n_estimators", 500))
    early_stopping = int(xgb_cfg.get("early_stopping_rounds", 50))
    max_bin = int(xgb_cfg.get("max_bin", 256))
    chunk_rows = int(xgb_cfg.get("chunk_rows", 5_000_000))
    prefer_gpu = bool(xgb_cfg.get("prefer_gpu", True))
    device = "cuda" if prefer_gpu else "cpu"

    xgb_obj = "count:poisson" if objective_name == "poisson" else "reg:tweedie"
    params: dict[str, Any] = {
        "objective": xgb_obj,
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": device,
        "learning_rate": float(xgb_cfg.get("learning_rate", 0.05)),
        "max_depth": int(xgb_cfg.get("max_depth", 8)),
        "min_child_weight": float(xgb_cfg.get("min_child_weight", 50.0)),
        "subsample": float(xgb_cfg.get("subsample", 0.8)),
        "colsample_bytree": float(xgb_cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(xgb_cfg.get("reg_alpha", 0.1)),
        "reg_lambda": float(xgb_cfg.get("reg_lambda", 1.0)),
        "max_bin": max_bin,
        "seed": seed,
    }
    if xgb_obj == "reg:tweedie":
        params["tweedie_variance_power"] = float(
            tweedie_power if tweedie_power is not None else 1.1
        )
    if xgb_cfg.get("monotone_constraints") is not None:
        params["monotone_constraints"] = tuple(int(v) for v in xgb_cfg["monotone_constraints"])

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, model_name)
    resumed_any = False
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag=model_name,
        spec=spec,
        model_config={
            "xgboost_params": params,
            "n_estimators": n_estimators,
            "early_stopping_rounds": early_stopping,
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(
            ckpt_dir,
            fold_id,
            (n_series, n_va),
            val_prices_2d=store.price_mat[:, va_idx],
            require_release_zero_compliance=enforce_release_zero_mask,
            expected_context_fingerprint=fold_ctx_fps[f_pos],
        )
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            # PT02-L2-04: Luôn chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
            # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
            ev_ck = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=ck_pred.astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev_ck["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            params["device"] = str(ck_meta.get("device", params["device"]))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} ({params['device']}, resumed): "
                f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                f"dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
        in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
        in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
        X_in_tr = in_mats["X_tr"]
        y_in_tr = in_mats["y_tr"]
        X_in_va = in_mats["X_va"]
        y_in_va = in_mats["y_va"]
        ram_tracker.sample()

        d_in_tr = xgb.QuantileDMatrix(
            _ChunkArrayIter(X_in_tr, y_in_tr, chunk_rows), max_bin=max_bin
        )
        del X_in_tr, y_in_tr
        in_mats["X_tr"] = None
        in_mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        d_in_va = xgb.QuantileDMatrix(X_in_va, label=y_in_va, ref=d_in_tr, max_bin=max_bin)
        try:
            es_bst = xgb.train(
                params=params,
                dtrain=d_in_tr,
                num_boost_round=n_estimators,
                evals=[(d_in_va, "inner_val")],
                early_stopping_rounds=early_stopping,
                verbose_eval=False,
            )
        except Exception:
            if params["device"] == "cuda":
                params["device"] = "cpu"
                es_bst = xgb.train(
                    params=params,
                    dtrain=d_in_tr,
                    num_boost_round=n_estimators,
                    evals=[(d_in_va, "inner_val")],
                    early_stopping_rounds=early_stopping,
                    verbose_eval=False,
                )
            else:
                raise
        best_iter = max(1, int(getattr(es_bst, "best_iteration", n_estimators - 1)) + 1)
        fold_best_iters.append(best_iter)
        del d_in_tr, d_in_va, X_in_va, y_in_va, es_bst, in_mats
        gc.collect()
        ram_tracker.sample()

        # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG truyền `y_va`).
        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        mats["y_va"] = None
        ram_tracker.sample()

        dtrain = xgb.QuantileDMatrix(_ChunkArrayIter(X_tr, y_tr, chunk_rows), max_bin=max_bin)
        del X_tr, y_tr
        mats["X_tr"] = None
        mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        try:
            bst = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=best_iter,
                verbose_eval=False,
            )
        except Exception:
            if params["device"] == "cuda":
                params["device"] = "cpu"
                bst = xgb.train(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=best_iter,
                    verbose_eval=False,
                )
            else:
                raise
        ram_tracker.sample()

        dval = xgb.DMatrix(X_va)
        raw_pred = bst.predict(dval, iteration_range=(0, best_iter))
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if enforce_release_zero_mask:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_xgboost_fold_{fold_id}.ubj"
            # Cắt đúng `best_iter` cây trước khi lưu để chặn Training-Serving Skew ở GĐ 5–6.
            trimmed_bst = bst[:best_iter]
            trimmed_bst.set_attr(best_iteration=str(best_iter - 1))
            trimmed_bst.save_model(str(mf))
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "device": params["device"],
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
            filter_structural_zeros=bool(spec.filter_structural_zeros),
            enforce_release_zero_mask=enforce_release_zero_mask,
            context_fingerprint=fold_ctx_fps[f_pos],
            val_label_sha256=fold_val_lbl_fps[f_pos],
        )
        print(
            f"[{exp_id}] Fold {fold_id} ({params['device']}): WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del dtrain, dval, X_va, bst, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    cold_start_diag: dict[str, Any] | None = None
    if baseline_oof is not None and store.day_wm_yr_wk is not None:
        cold_start_diag = evaluate_cold_start_bound(
            oof_preds=oof_preds,
            baseline_oof=baseline_oof,
            sales_mat=store.sales_mat,
            price_mat=store.price_mat,
            day_wm_yr_wk=store.day_wm_yr_wk,
            fold_splits=fold_splits,
        )

    spec_fnames = store.feature_names_for_spec(spec)
    cs_note = ""
    if cold_start_diag is not None:
        max_rec = cold_start_diag.get("max_cold_recent_ratio")
        max_uns = cold_start_diag.get("max_unseen_in_train_ratio")
        cs_status = "PASS<=1.25x" if cold_start_diag.get("cold_start_ok") else "FAIL>1.25x"
        max_rec_s = f"{float(max_rec):.4f}" if max_rec is not None else "N/A"
        max_uns_s = f"{float(max_uns):.4f}" if max_uns is not None else "N/A"
        cs_note = f"cold_start_max_ratio={max_rec_s}/{max_uns_s} ({cs_status}), "

    tweedie_p_str = params.get("tweedie_variance_power", "N/A")
    if params.get("monotone_constraints") is not None:
        dir_note = ""
        if dir_diagnostics is not None:
            p_rate = dir_diagnostics.get("dir_all5_pass_rate")
            r5 = dir_diagnostics.get("dir_all5_total_ratio")
            r3 = dir_diagnostics.get("dir_sel3_total_ratio")
            if p_rate is not None and r5 is not None and r3 is not None:
                dir_note = (
                    f"DIR_pass={float(p_rate) * 100.0:.2f}%, "
                    f"ratio_5col={float(r5):.4f}, ratio_3col={float(r3):.4f}, "
                )
        notes = (
            f"XGBoost {params['device']} monotone (-1 on 3 rel price cols, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"{dir_note}delta_vs_ref={delta:+.4f}, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )
    elif exp_id.startswith("E11"):
        notes = (
            f"XGBoost {params['device']} ({xgb_obj}, p={tweedie_p_str}, "
            f"depth={params['max_depth']}, lr={params['learning_rate']}, n_est={n_estimators}, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"delta_vs_ref={delta:+.4f}, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )
    else:
        notes = (
            f"XGBoost {params['device']} ({xgb_obj}, p={tweedie_p_str}, "
            f"depth={params['max_depth']}, lr={params['learning_rate']}, n_est={n_estimators}, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )

    extra_meta: dict[str, Any] = {
        "feature_spec": asdict(spec),
        "feature_names": spec_fnames,
        "xgboost_params": params,
        "n_estimators_budget": n_estimators,
        "fold_best_iterations": fold_best_iters,
        "fold_times_sec": fold_times,
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "early_stopping_source": "inner_val",
        "model_files": model_files,
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if dir_diagnostics is not None:
        extra_meta["dir_diagnostics"] = dict(dir_diagnostics)
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name=model_name,
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_optuna_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    base_lgb_params: dict[str, Any],
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
    force_fresh_study: bool = False,
) -> dict[str, Any]:
    """Chạy `E09`: tinh chỉnh LightGBM lồng nhau theo từng fold trên `(inner_train, inner_val)`.

    Tuyệt đối không dùng nhãn `outer val` của fold hiện tại hoặc bất kỳ fold tương lai nào
    cho Optuna hay early stopping; mỗi fold `f` tối ưu riêng trong `train_idx[f]`, chọn
    `best_iter` trong `train_idx[f]`, refit trên toàn bộ `train_idx[f]` và dự báo `val_idx[f]`
    đúng một lần.
    """
    import optuna

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    opt_cfg = cfg.get("stage4", {}).get("optuna", {})
    n_trials = int(opt_cfg.get("n_trials", 10))
    search_n_est = int(opt_cfg.get("search_n_estimators", 120))
    search_es = int(opt_cfg.get("search_early_stopping_rounds", 30))
    final_n_est = int(opt_cfg.get("final_n_estimators", 280))
    final_es = int(opt_cfg.get("final_early_stopping_rounds", 50))
    space = opt_cfg.get("space", {})

    def _bounds(key: str, default: tuple[float, float]) -> tuple[float, float]:
        vals = space.get(key, default)
        return float(vals[0]), float(vals[1])

    lr_lo, lr_hi = _bounds("learning_rate", (0.04, 0.12))
    nl_lo, nl_hi = _bounds("num_leaves", (31, 127))
    mcs_lo, mcs_hi = _bounds("min_child_samples", (40, 250))
    cs_lo, cs_hi = _bounds("colsample_bytree", (0.6, 0.95))
    ss_lo, ss_hi = _bounds("subsample", (0.65, 0.95))
    ra_lo, ra_hi = _bounds("reg_alpha", (1e-3, 10.0))
    rl_lo, rl_hi = _bounds("reg_lambda", (1e-3, 20.0))
    sf_choices = [int(v) for v in space.get("subsample_freq", [0, 1])]

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])
    expected_sz_version = (
        STRUCTURAL_ZERO_RULE_VERSION if enforce_release_zero_mask else "disabled"
    )

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = paths.models_dir / ".checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "lightgbm_tuned")
    optuna_model_cfg = {
        "base_lgb_params": dict(base_lgb_params),
        "n_trials": n_trials,
        "search_n_estimators": search_n_est,
        "search_early_stopping_rounds": search_es,
        "final_n_estimators": final_n_est,
        "final_early_stopping_rounds": final_es,
        "space": {
            "learning_rate": [lr_lo, lr_hi],
            "num_leaves": [nl_lo, nl_hi],
            "min_child_samples": [mcs_lo, mcs_hi],
            "colsample_bytree": [cs_lo, cs_hi],
            "subsample": [ss_lo, ss_hi],
            "subsample_freq": list(sf_choices),
            "reg_alpha": [ra_lo, ra_hi],
            "reg_lambda": [rl_lo, rl_hi],
        },
    }
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag="lightgbm_tuned",
        spec=spec,
        model_config=optuna_model_cfg,
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    fold_train_rows: list[int] = []
    fold_best_params: list[dict[str, Any]] = []
    fold_studies_summary: list[dict[str, Any]] = []
    model_files: list[str] = []
    total_search_time_sec = 0.0
    resumed_any = False

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)
        fold_ctx_fp = fold_ctx_fps[f_pos]

        loaded = (
            None
            if force_fresh_study
            else _load_fold_checkpoint(
                ckpt_dir,
                fold_id,
                (n_series, n_va),
                val_prices_2d=store.price_mat[:, va_idx],
                require_release_zero_compliance=enforce_release_zero_mask,
                expected_context_fingerprint=fold_ctx_fp,
            )
        )
        if loaded is not None and isinstance(loaded[0].get("best_params"), dict):
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            # PT02-L2-04: Luôn chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
            # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
            ev_ck = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=ck_pred.astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev_ck["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            fold_train_rows.append(int(ck_meta["n_train_rows"]))
            fold_best_params.append(dict(ck_meta["best_params"]))
            fold_studies_summary.append(dict(ck_meta.get("study_summary", {"fold": fold_id})))
            total_search_time_sec += float(ck_meta.get("search_time_sec", 0.0))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            continue

        # Bước 1: Tách `(inner_train, inner_val)` hoàn toàn nằm trong `tr_idx` của riêng fold này.
        in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
        n_in_va = len(in_va_idx)
        in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
        X_in_tr = in_mats["X_tr"]
        y_in_tr = in_mats["y_tr"]
        X_in_va = in_mats["X_va"]
        y_in_va = in_mats["y_va"]
        in_fnames = in_mats["feature_names"]
        in_cats = in_mats["categorical_indices"]
        ram_tracker.sample()

        ctx_tag = fold_ctx_fp[:16]
        db_path = ckpt_root / f"{slug}_optuna_fold_{fold_id}_{ctx_tag}.db"
        study_name = f"{slug}_fold_{fold_id}_{ctx_tag}_study"
        fold_seed = seed + fold_id
        if force_fresh_study and db_path.exists():
            try:
                db_path.unlink()
            except OSError:
                # Trên Windows nếu tệp SQLite đang bị giữ khóa, cấp namespace DB mới
                # thay vì âm thầm tái sử dụng study cũ.
                nonce = time.time_ns()
                db_path = ckpt_root / f"{slug}_optuna_fold_{fold_id}_{ctx_tag}_{nonce}.db"
                study_name = f"{slug}_fold_{fold_id}_{ctx_tag}_{nonce}_study"
        storage_url = f"sqlite:///{db_path.resolve().as_posix()}"
        sampler = optuna.samplers.TPESampler(seed=fold_seed)
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            direction="minimize",
            sampler=sampler,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0),
            load_if_exists=not force_fresh_study,
        )
        done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        incomplete_states = (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.FAIL)
        need_recreate = False
        if len(study.trials) > 0:
            has_incomplete = any(t.state in incomplete_states for t in study.trials)
            if (
                has_incomplete
                or study.user_attrs.get("metric_version") != WRMSSE_METRIC_VERSION
                or study.user_attrs.get("structural_zero_version") != expected_sz_version
                or study.user_attrs.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION
                or study.user_attrs.get("context_fingerprint_version")
                != CONTEXT_FINGERPRINT_VERSION
                or study.user_attrs.get("context_fingerprint") != fold_ctx_fp
            ):
                need_recreate = True
            else:
                done_list = [t for t in study.trials if t.state in done_states]
                done_now = len(done_list)
                if 0 < done_now < n_trials:
                    # PT02-L2-06: Xác minh trạng thái RNG khớp chính xác trial cuối và
                    # toàn bộ lịch sử trial đã hoàn tất; nếu lệch (ngắt trước callback
                    # lưu RNG hoặc study dở) thì tạo lại study từ đầu theo đúng `fold_seed`.
                    saved_rng = study.user_attrs.get("tpe_sampler_state")
                    last_done_num = max(int(t.number) for t in done_list)
                    hist_sha = compute_optuna_trial_history_sha256(study.trials)
                    if not restore_tpe_sampler_state(
                        sampler,
                        saved_rng,
                        expected_last_trial_number=last_done_num,
                        expected_completed_trial_count=done_now,
                        expected_trial_history_sha256=hist_sha,
                    ):
                        need_recreate = True
        if need_recreate:
            _dispose_optuna_study_storage(study)
            try:
                optuna.delete_study(study_name=study_name, storage=storage_url)
            except Exception:
                nonce = time.time_ns()
                db_path = ckpt_root / f"{slug}_optuna_fold_{fold_id}_{ctx_tag}_{nonce}.db"
                study_name = f"{slug}_fold_{fold_id}_{ctx_tag}_{nonce}_study"
                storage_url = f"sqlite:///{db_path.resolve().as_posix()}"
            sampler = optuna.samplers.TPESampler(seed=fold_seed)
            study = optuna.create_study(
                study_name=study_name,
                storage=storage_url,
                direction="minimize",
                sampler=sampler,
                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0),
                load_if_exists=False,
            )
        study.set_user_attr("metric_version", WRMSSE_METRIC_VERSION)
        study.set_user_attr("structural_zero_version", expected_sz_version)
        study.set_user_attr("cv_protocol_version", TEMPORAL_CV_PROTOCOL_VERSION)
        study.set_user_attr("context_fingerprint_version", CONTEXT_FINGERPRINT_VERSION)
        study.set_user_attr("context_fingerprint", fold_ctx_fp)

        if len(study.trials) == 0:
            study.enqueue_trial(
                {
                    "learning_rate": float(
                        np.clip(base_lgb_params.get("learning_rate", 0.05), lr_lo, lr_hi)
                    ),
                    "num_leaves": int(np.clip(base_lgb_params.get("num_leaves", 63), nl_lo, nl_hi)),
                    "min_child_samples": int(
                        np.clip(base_lgb_params.get("min_child_samples", 50), mcs_lo, mcs_hi)
                    ),
                    "colsample_bytree": float(
                        np.clip(base_lgb_params.get("colsample_bytree", 0.8), cs_lo, cs_hi)
                    ),
                    "subsample": float(
                        np.clip(base_lgb_params.get("subsample", 0.8), ss_lo, ss_hi)
                    ),
                    "subsample_freq": int(sf_choices[0]),
                    "reg_alpha": float(np.clip(1e-3, ra_lo, ra_hi)),
                    "reg_lambda": float(np.clip(1e-3, rl_lo, rl_hi)),
                }
            )

        def _objective(
            trial: optuna.Trial,
            _x_tr: np.ndarray = X_in_tr,
            _y_tr: np.ndarray = y_in_tr,
            _x_va: np.ndarray = X_in_va,
            _y_va: np.ndarray = y_in_va,
        ) -> float:
            t_trial = time.perf_counter()
            trial_params = dict(base_lgb_params)
            trial_params.update(
                {
                    "learning_rate": trial.suggest_float("learning_rate", lr_lo, lr_hi, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", int(nl_lo), int(nl_hi)),
                    "min_child_samples": trial.suggest_int(
                        "min_child_samples", int(mcs_lo), int(mcs_hi)
                    ),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", cs_lo, cs_hi),
                    "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                    "subsample_freq": trial.suggest_categorical("subsample_freq", sf_choices),
                    "reg_alpha": trial.suggest_float("reg_alpha", ra_lo, ra_hi, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", rl_lo, rl_hi, log=True),
                    "metric": trial_params.get("metric", "rmse"),
                    "random_state": seed,
                    "data_random_seed": seed,
                    "feature_fraction_seed": seed,
                    "bagging_seed": seed,
                    "deterministic": True,
                    "force_col_wise": True,
                    "verbose": -1,
                }
            )
            if trial_params.get("objective") != "tweedie":
                trial_params.pop("tweedie_variance_power", None)

            d_tr = lgb.Dataset(
                _x_tr,
                label=_y_tr,
                params=trial_params,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=False,
            ).construct()
            d_iv = lgb.Dataset(
                _x_va,
                label=_y_va,
                reference=d_tr,
                params=trial_params,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=False,
            ).construct()
            bst = lgb.train(
                params=trial_params,
                train_set=d_tr,
                num_boost_round=search_n_est,
                valid_sets=[d_iv],
                valid_names=["inner_val"],
                callbacks=[lgb.early_stopping(search_es, verbose=False)],
            )
            best_it = int(bst.best_iteration) if bst.best_iteration > 0 else search_n_est
            pred_2d = np.clip(bst.predict(_x_va, num_iteration=best_it), 0.0, None).reshape(
                n_in_va, n_series
            ).T
            if enforce_release_zero_mask:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, in_va_idx])
            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, in_tr_idx],
                train_prices_2d=store.price_mat[:, in_tr_idx],
                val_true_2d=store.sales_mat[:, in_va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=min(weight_window_days, len(in_tr_idx)),
            )
            score = float(ev["wrmsse"])
            trial.set_user_attr("time_sec", float(time.perf_counter() - t_trial))
            del d_tr, d_iv, bst
            return score

        def _persist_sampler_state_cb(
            _study: optuna.Study, _trial: optuna.trial.FrozenTrial
        ) -> None:
            done_now_list = [t for t in _study.trials if t.state in done_states]
            hist_sha = compute_optuna_trial_history_sha256(_study.trials)
            st_payload = serialize_tpe_sampler_state(
                sampler,
                last_trial_number=int(_trial.number),
                completed_trial_count=len(done_now_list),
                trial_history_sha256=hist_sha,
            )
            if st_payload is not None:
                _study.set_user_attr("tpe_sampler_state", st_payload)

        try:
            done_trials = sum(1 for t in study.trials if t.state in done_states)
            remaining_trials = max(0, n_trials - done_trials)
            if remaining_trials > 0:
                study.optimize(
                    _objective,
                    n_trials=remaining_trials,
                    show_progress_bar=False,
                    callbacks=[_persist_sampler_state_cb],
                )

            fold_search_sec = 0.0
            trial_logs: list[dict[str, Any]] = []
            for t in study.trials:
                if t.state not in done_states:
                    continue
                t_sec = float(t.user_attrs.get("time_sec", 0.0))
                fold_search_sec += t_sec
                status_str = (
                    "complete" if t.state == optuna.trial.TrialState.COMPLETE else "pruned"
                )
                trial_logs.append(
                    {
                        "trial": int(t.number),
                        "status": status_str,
                        "wrmsse": float(t.value) if t.value is not None else None,
                        "params": dict(t.params),
                        "time_sec": t_sec,
                    }
                )
            total_search_time_sec += fold_search_sec

            complete_trials = [
                t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
            ]
            if complete_trials:
                best_trial_params_f = dict(study.best_params)
                best_trial_num_f = int(study.best_trial.number)
                best_search_val_f = float(study.best_value)
            else:
                best_trial_params_f = {}
                best_trial_num_f = -1
                best_search_val_f = float("nan")
        finally:
            _dispose_optuna_study_storage(study)
        fold_best_params.append(best_trial_params_f)
        study_summary_f = {
            "fold": fold_id,
            "best_trial_number": best_trial_num_f,
            "best_inner_val_wrmsse": best_search_val_f,
            "best_params": best_trial_params_f,
            "search_time_sec": fold_search_sec,
            "trials": trial_logs,
        }
        fold_studies_summary.append(study_summary_f)

        # Bước 2: Tìm `best_iter` với ngân sách `final_n_est` CHỈ trên `(inner_train, inner_val)`.
        tuned_params_f = dict(base_lgb_params)
        tuned_params_f.update(best_trial_params_f)
        tuned_params_f.setdefault("metric", "rmse")
        tuned_params_f.setdefault("random_state", seed)
        tuned_params_f.setdefault("data_random_seed", seed)
        tuned_params_f.setdefault("feature_fraction_seed", seed)
        tuned_params_f.setdefault("bagging_seed", seed)
        tuned_params_f.setdefault("deterministic", True)
        tuned_params_f.setdefault("force_col_wise", True)
        tuned_params_f.setdefault("n_jobs", -1)
        tuned_params_f["verbose"] = -1
        if tuned_params_f.get("objective") != "tweedie":
            tuned_params_f.pop("tweedie_variance_power", None)

        d_es_tr = lgb.Dataset(
            X_in_tr,
            label=y_in_tr,
            params=tuned_params_f,
            feature_name=in_fnames,
            categorical_feature=in_cats,
            free_raw_data=True,
        ).construct()
        d_es_iv = lgb.Dataset(
            X_in_va,
            label=y_in_va,
            reference=d_es_tr,
            params=tuned_params_f,
            feature_name=in_fnames,
            categorical_feature=in_cats,
            free_raw_data=False,
        ).construct()
        es_bst = lgb.train(
            params=tuned_params_f,
            train_set=d_es_tr,
            num_boost_round=final_n_est,
            valid_sets=[d_es_iv],
            valid_names=["inner_val"],
            callbacks=[lgb.early_stopping(final_es, verbose=False)],
        )
        best_iter_f = int(es_bst.best_iteration) if es_bst.best_iteration > 0 else final_n_est
        fold_best_iters.append(best_iter_f)
        del d_es_tr, d_es_iv, es_bst, X_in_tr, y_in_tr, X_in_va, y_in_va, in_mats
        gc.collect()
        ram_tracker.sample()

        # Bước 3: Refit trên toàn bộ outer train của fold `f` với `(tuned_params_f, best_iter_f)`
        # và dự báo `va_idx` đúng một lần (KHÔNG chạm `y_va`).
        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        fnames = mats["feature_names"]
        cats = mats["categorical_indices"]
        fold_train_rows.append(int(mats["n_train_rows"]))
        mats["y_va"] = None
        ram_tracker.sample()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            params=tuned_params_f,
            feature_name=fnames,
            categorical_feature=cats,
            free_raw_data=True,
        ).construct()
        del X_tr, y_tr
        mats["X_tr"] = None
        mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        booster = lgb.train(
            params=tuned_params_f,
            train_set=dtrain,
            num_boost_round=best_iter_f,
        )
        raw_pred = booster.predict(X_va, num_iteration=best_iter_f)
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if enforce_release_zero_mask:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_lgbm_fold_{fold_id}.txt"
            booster.save_model(str(mf), num_iteration=best_iter_f)
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter_f,
                "fold_dt": fold_dt,
                "n_train_rows": int(fold_train_rows[-1]),
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
                "best_params": best_trial_params_f,
                "study_summary": study_summary_f,
                "search_time_sec": fold_search_sec,
            },
            pred_2d,
            filter_structural_zeros=bool(spec.filter_structural_zeros),
            enforce_release_zero_mask=enforce_release_zero_mask,
            context_fingerprint=fold_ctx_fp,
            val_label_sha256=fold_val_lbl_fps[f_pos],
        )
        _dispose_optuna_study_storage(study)
        if db_path.exists():
            try:
                db_path.unlink()
            except OSError:
                pass
        del dtrain, X_va, booster, mats
        gc.collect()
        ram_tracker.sample()

    # PT02-L2-08: Chọn fold triển khai theo ngày cuối train thực gần nhất, phá hòa theo fold_id.
    deployment_selection_policy = "latest_train_end_day_then_max_fold_id"
    if fold_best_params and fold_splits:
        def _split_train_end_day(sp: dict[str, Any]) -> int:
            if "train_days" in sp and len(sp["train_days"]) > 0:
                return int(np.max(sp["train_days"]))
            return int(np.max(sp["train_idx"]))

        best_deploy_pos = max(
            range(len(fold_splits)),
            key=lambda pos: (_split_train_end_day(fold_splits[pos]), int(fold_splits[pos]["fold"])),
        )
        deployment_best_params = dict(fold_best_params[best_deploy_pos])
        deployment_source_fold = int(fold_splits[best_deploy_pos]["fold"])
        deployment_source_train_end_day = _split_train_end_day(fold_splits[best_deploy_pos])
    else:
        deployment_best_params = {}
        deployment_source_fold = -1
        deployment_source_train_end_day = -1

    study_path = paths.models_dir / f"{slug}_optuna_study.json"
    with study_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "exp_id": exp_id,
                "tuning_protocol": "nested_per_fold_inner_val",
                "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
                "sampler": f"TPESampler(seed={seed}+fold_id)",
                "search_n_estimators": search_n_est,
                "n_trials": n_trials,
                "search_time_sec": total_search_time_sec,
                "fold_best_params": fold_best_params,
                "fold_studies": fold_studies_summary,
                "best_params": deployment_best_params,
                "deployment_source_fold": deployment_source_fold,
                "deployment_source_train_end_day": deployment_source_train_end_day,
                "deployment_selection_policy": deployment_selection_policy,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"Nested per-fold Optuna TPESampler(trials={n_trials}, inner_val ES, "
        f"search_sec={total_search_time_sec:.1f}, best_iters={fold_best_iters}, "
        f"n_feats={len(spec_fnames)}, delta_vs_ref={delta:+.4f}, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="lightgbm_tuned",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "tuning_protocol": "nested_per_fold_inner_val",
            "early_stopping_source": "inner_val",
            "n_estimators_budget": int(final_n_est),
            "early_stopping_rounds": int(final_es),
            "fold_best_iterations": fold_best_iters,
            "fold_best_params": fold_best_params,
            "fold_times_sec": fold_times,
            "fold_train_rows": fold_train_rows,
            "reference_wrmsse": float(reference_wrmsse),
            "reference_exp_id": reference_exp_id,
            "delta_wrmsse": float(delta),
            "model_files": model_files,
            "optuna_study_path": str(study_path),
            "optuna_search_time_sec": total_search_time_sec,
            "optuna_best_params": deployment_best_params,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res

def _precompute_fold_wrmsse_context(
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: list[dict[str, Any]],
    weight_window_days: int,
) -> list[dict[str, Any]]:
    """Tính sẵn mẫu số RMSSE, trọng số `L2` và `agg_true` từng fold để tối ưu blend siêu nhanh."""
    contexts: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        tr_sales = np.asarray(sales_mat[:, tr_idx], dtype=np.float64)
        tr_prices = np.asarray(price_mat[:, tr_idx], dtype=np.float64)
        va_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)

        weights = evaluator.compute_weights(tr_sales, tr_prices, window_days=weight_window_days)
        denom = evaluator.compute_rmsse_denominators(tr_sales)
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        agg_true = np.asarray(evaluator.agg_matrix @ va_true, dtype=np.float64)

        contexts.append(
            {
                "fold": int(sp["fold"]),
                "weights": weights,
                "denom": denom,
                "safe_denom": safe_denom,
                "agg_true": agg_true,
            }
        )
    return contexts


def _eval_agg_pred_wrmsse(agg_pred: np.ndarray, ctx: dict[str, Any]) -> float:
    """Đánh giá nhanh WRMSSE từ ma trận dự báo đã cộng gộp 12 cấp `(n_agg_series, horizon)`."""
    numer = np.mean((ctx["agg_true"] - agg_pred) ** 2, axis=1)
    rmsse = np.where(
        (ctx["denom"] == 0.0) & (numer == 0.0),
        0.0,
        np.sqrt(numer / ctx["safe_denom"]),
    )
    return float(np.sum(rmsse * ctx["weights"]))


def optimize_wrmsse_blend_weights(
    agg_candidates_per_fold: list[list[np.ndarray]],
    fold_contexts: list[dict[str, Any]],
    train_fold_positions: Sequence[int],
    seed: int = DEFAULT_SEED,
    n_random_starts: int = 40,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Tối ưu trọng số simplex (`w >= 0, sum(w) == 1`) giảm thiểu WRMSSE trên tập fold chọn.

    Khai thác tính tuyến tính tổng hợp phân cấp: `S @ (sum_k w_k * P_k) == sum_k w_k * (S @ P_k)`.
    """
    n_models = len(agg_candidates_per_fold[0])
    if n_models == 1:
        w = np.array([1.0], dtype=np.float64)
        score = float(
            np.mean(
                [
                    _eval_agg_pred_wrmsse(agg_candidates_per_fold[fp][0], fold_contexts[fp])
                    for fp in train_fold_positions
                ]
            )
        )
        return w, score

    def _loss_from_weights(w: np.ndarray) -> float:
        total = 0.0
        for fp in train_fold_positions:
            blend_agg = np.zeros_like(agg_candidates_per_fold[fp][0])
            for k in range(n_models):
                if w[k] != 0.0:
                    blend_agg += w[k] * agg_candidates_per_fold[fp][k]
            total += _eval_agg_pred_wrmsse(blend_agg, fold_contexts[fp])
        return total / float(len(train_fold_positions))

    # Khởi tạo có hệ thống: từng mô hình đơn, trung bình đều và điểm Dirichlet cố định seed.
    rng = np.random.default_rng(seed)
    init_points: list[np.ndarray] = [np.full(n_models, 1.0 / n_models, dtype=np.float64)]
    for k in range(n_models):
        ek = np.zeros(n_models, dtype=np.float64)
        ek[k] = 1.0
        init_points.append(ek)
    for _ in range(int(n_random_starts)):
        init_points.append(rng.dirichlet(np.ones(n_models, dtype=np.float64)))

    best_w = init_points[0]
    best_val = float("inf")
    for w0 in init_points:
        val = _loss_from_weights(w0)
        if val < best_val:
            best_val = val
            best_w = w0.copy()

    # Tinh chỉnh trên miền simplex bằng SLSQP từ điểm khởi đầu tốt nhất và trung bình đều.
    bounds = [(0.0, 1.0)] * n_models
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    for start_w in (best_w, np.full(n_models, 1.0 / n_models, dtype=np.float64)):
        res = minimize(
            _loss_from_weights,
            start_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": int(max_iter), "ftol": 1e-9},
        )
        cand_w = np.clip(res.x, 0.0, 1.0)
        s = float(np.sum(cand_w))
        if s > 0.0:
            cand_w /= s
            cand_val = _loss_from_weights(cand_w)
            if cand_val < best_val:
                best_val = cand_val
                best_w = cand_w

    return best_w, float(best_val)


def evaluate_cold_start_bound(
    oof_preds: np.ndarray,
    baseline_oof: np.ndarray,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    fold_splits: list[dict[str, Any]],
    recent_weeks: int = 8,
    max_ratio: float = 1.25,
) -> dict[str, Any]:
    """Kiểm định Cold-Start (Satisficing #4: RMSE SKU mới <= `max_ratio` × Seasonal Naive).

    Ánh xạ `wm_yr_wk` sang chỉ số tuần liên tục (tránh lỗi bước nhảy năm `11552 -> 11601`).
    """
    wk_arr = np.asarray(day_wm_yr_wk, dtype=np.int64)
    uniq_wks = np.unique(wk_arr)
    day_wk_ord = np.searchsorted(uniq_wks, wk_arr).astype(np.int64)

    recent_ratios: dict[int, float] = {}
    unseen_ratios: dict[int, float] = {}
    for f_pos, sp in enumerate(fold_splits):
        fold_id = int(sp["fold"])
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        _, first_wk = compute_train_release_mask(price_mat, wk_arr, tr_idx)
        tr_max_ord = int(np.max(day_wk_ord[tr_idx]))
        unseen_mask = first_wk < 0
        first_wk_ord = np.where(
            unseen_mask,
            -1,
            np.searchsorted(uniq_wks, np.maximum(first_wk, int(uniq_wks[0]))),
        )
        cold_mask = unseen_mask | ((tr_max_ord - first_wk_ord) <= int(recent_weeks))

        y_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)
        p_mod = np.asarray(oof_preds[f_pos], dtype=np.float64)
        p_ref = np.asarray(baseline_oof[f_pos], dtype=np.float64)

        if cold_mask.any():
            rmse_m = float(np.sqrt(np.mean((y_true[cold_mask] - p_mod[cold_mask]) ** 2)))
            rmse_r = float(np.sqrt(np.mean((y_true[cold_mask] - p_ref[cold_mask]) ** 2)))
            recent_ratios[fold_id] = 0.0 if rmse_r == 0.0 and rmse_m == 0.0 else rmse_m / max(
                rmse_r, 1e-12
            )
        if unseen_mask.any():
            rmse_mu = float(np.sqrt(np.mean((y_true[unseen_mask] - p_mod[unseen_mask]) ** 2)))
            rmse_ru = float(np.sqrt(np.mean((y_true[unseen_mask] - p_ref[unseen_mask]) ** 2)))
            unseen_ratios[fold_id] = (
                0.0 if rmse_ru == 0.0 and rmse_mu == 0.0 else rmse_mu / max(rmse_ru, 1e-12)
            )

    max_recent = max(recent_ratios.values()) if recent_ratios else 0.0
    max_unseen = max(unseen_ratios.values()) if unseen_ratios else 0.0
    passed = (max_recent <= float(max_ratio)) and (max_unseen <= float(max_ratio))
    return {
        "recent_weeks_threshold": int(recent_weeks),
        "max_allowed_ratio": float(max_ratio),
        "cold_recent_ratio_per_fold": recent_ratios,
        "unseen_in_train_ratio_per_fold": unseen_ratios,
        "max_cold_recent_ratio": float(max_recent),
        "max_unseen_in_train_ratio": float(max_unseen),
        "cold_start_ok": bool(passed),
    }


def run_e10_oof_blend_and_reconciliation(
    candidate_oofs: dict[str, np.ndarray],
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    best_single_wrmsse: float,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    candidate_oof_fingerprints: dict[str, str] | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy `E10`: OOF Blending theo thời gian nghiêm ngặt (`end_val[j] <= end_train[f]`).

    Đánh giá hoàn toàn trung thực trên OOF không rò rỉ ngược thời gian:
    - Với mỗi fold `f`, trọng số blend `w_f`, hệ số hiệu chỉnh theo ngành hàng `scales_f` VÀ
      quyết định áp dụng hiệu chỉnh chỉ dùng `eligible_folds(f) = {j | end_val[j] <= end_train[f]}`.
    - Khi `eligible_folds(f)` rỗng (fold đầu tiên hoặc chỉ có 1 fold), dùng tham số chốt trước
      (trọng số đều `1/M`, không áp hiệu chỉnh `scales=1.0`), tuyệt đối không chạm nhãn fold `f`.
    - Áp mặt nạ nhân quả `sell_price is NaN / <= 0 -> pred = 0.0` (`L2`) trước khi tổng hợp.
    """
    best_single_wrmsse = _validate_reference_wrmsse(best_single_wrmsse, "E10", reference_exp_id)
    if not candidate_oofs:
        raise ValueError("candidate_oofs must contain at least one candidate OOF array")

    for cand_name, cand_arr in candidate_oofs.items():
        cand_audit = audit_oof_release_zero_compliance(cand_arr, price_mat, fold_splits)
        if not cand_audit["compliant"]:
            raise ValueError(
                f"[E10] Candidate OOF '{cand_name}' failed causal structural-zero compliance "
                f"(n_unreleased_nonzero={cand_audit['n_unreleased_nonzero']}); "
                "refusing to mix unfiltered/legacy OOF into ensemble."
            )

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    ens_cfg = cfg.get("stage4", {}).get("ensemble", {})
    n_random_starts = int(ens_cfg.get("n_random_starts", 40))
    max_opt_iter = int(ens_cfg.get("max_opt_iter", 200))
    check_rec = bool(ens_cfg.get("check_reconciliation", True))
    cal_lo, cal_hi = (
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[0]),
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[1]),
    )

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    cand_names = list(candidate_oofs.keys())
    n_models = len(cand_names)
    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = len(fold_splits[0]["val_days"])

    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator, sales_mat, price_mat, fold_splits, weight_window_days
    )

    # Chuẩn hóa từng ứng viên (không âm + mặt nạ SKU chưa mở bán theo `sell_price` nhân quả)
    # và cộng gộp sẵn lên 12 cấp cho mỗi fold để tối ưu nhanh và chính xác.
    masked_cands_per_fold: list[list[np.ndarray]] = []
    agg_cands_per_fold: list[list[np.ndarray]] = []
    for f_pos, sp in enumerate(fold_splits):
        va_prices = price_mat[:, sp["val_idx"]]
        fold_masked: list[np.ndarray] = []
        fold_aggs: list[np.ndarray] = []
        for name in cand_names:
            pred_2d = apply_causal_release_zero_mask(candidate_oofs[name][f_pos], va_prices)
            fold_masked.append(pred_2d)
            fold_aggs.append(np.asarray(evaluator.agg_matrix @ pred_2d, dtype=np.float64))
        masked_cands_per_fold.append(fold_masked)
        agg_cands_per_fold.append(fold_aggs)
    ram_tracker.sample()

    # 1. OOF Blending theo thời gian nghiêm ngặt (chỉ dùng `eligible_folds(f)` trong quá khứ).
    oof_blend_bu = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    lofo_weights: list[list[float]] = []
    eligible_past_folds_per_fold: list[list[int]] = []
    bu_fold_wrmsse: list[float] = []
    bu_level_wrmsse: dict[int, dict[int, float]] = {}

    for f_pos, sp in enumerate(fold_splits):
        eligible_folds = _eligible_past_fold_positions(fold_splits, f_pos)
        eligible_past_folds_per_fold.append(list(eligible_folds))
        if not eligible_folds:
            w_fold = np.full(n_models, 1.0 / float(n_models), dtype=np.float64)
        else:
            w_fold, _ = optimize_wrmsse_blend_weights(
                agg_cands_per_fold,
                fold_contexts,
                train_fold_positions=eligible_folds,
                seed=derive_stable_fold_seed(seed, "E10", int(sp["fold"]), "blend"),
                n_random_starts=n_random_starts,
                max_iter=max_opt_iter,
            )
        lofo_weights.append([float(v) for v in w_fold])

        pred_2d = np.zeros((n_series, horizon), dtype=np.float64)
        for k in range(n_models):
            if w_fold[k] != 0.0:
                pred_2d += w_fold[k] * masked_cands_per_fold[f_pos][k]
        pred_2d = apply_causal_release_zero_mask(pred_2d, price_mat[:, sp["val_idx"]])
        oof_blend_bu[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        bu_fold_wrmsse.append(float(ev["wrmsse"]))
        bu_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    bu_mean = float(np.mean(bu_fold_wrmsse))
    bu_std = float(np.std(bu_fold_wrmsse))

    # 2. Trọng số đồng thuận trên toàn bộ 5 OOF folds (lưu phục vụ suy luận GĐ 5).
    canonical_all_pos = canonical_all_fold_positions(fold_splits)
    consensus_w, in_sample_blend_wrmsse = optimize_wrmsse_blend_weights(
        agg_cands_per_fold,
        fold_contexts,
        train_fold_positions=canonical_all_pos,
        seed=derive_stable_fold_seed(seed, "E10", -1, "consensus"),
        n_random_starts=n_random_starts,
        max_iter=max_opt_iter,
    )

    # 3. Kiểm chứng Reconciliation theo thời gian nghiêm ngặt theo từng fold:
    # cả hệ số ngành hàng `scales_f` VÀ quyết định có áp dụng hiệu chỉnh cho fold `f` đều
    # chỉ dựa trên `eligible_folds(f)` (không dùng trung bình toàn cục gồm fold tương lai).
    rec_used = False
    rec_mean = bu_mean
    rec_fold_wrmsse = list(bu_fold_wrmsse)
    rec_level_wrmsse = dict(bu_level_wrmsse)
    oof_final = oof_blend_bu.copy()
    final_fold_wrmsse = list(bu_fold_wrmsse)
    final_level_wrmsse = dict(bu_level_wrmsse)
    cat_labels = sorted(sales_val_df["cat_id"].astype(str).unique().tolist())
    cat_masks = [(sales_val_df["cat_id"].astype(str).to_numpy() == c) for c in cat_labels]
    consensus_cat_scales = {c: 1.0 for c in cat_labels}
    lofo_cat_scales_per_fold: list[dict[str, float]] = [
        {c: 1.0 for c in cat_labels} for _ in range(n_folds)
    ]
    reconciliation_applied_per_fold: list[bool] = [False] * n_folds

    if check_rec and len(cat_labels) >= 1:
        # Tính tuyến tính: S @ (mask_c * sum_k w_k P_k) == sum_k w_k * (S @ (mask_c * P_k)).
        cand_cat_agg: list[list[list[np.ndarray]]] = []
        for f_pos in range(n_folds):
            fold_cands: list[list[np.ndarray]] = []
            for k in range(n_models):
                p_k = masked_cands_per_fold[f_pos][k]
                c_parts = [
                    np.asarray(
                        evaluator.agg_matrix @ np.where(cmask[:, None], p_k, 0.0),
                        dtype=np.float64,
                    )
                    for cmask in cat_masks
                ]
                fold_cands.append(c_parts)
            cand_cat_agg.append(fold_cands)

        def _fit_cat_scales_for_weights(
            weights_vec: Sequence[float] | np.ndarray,
            train_fps: Sequence[int],
        ) -> tuple[np.ndarray, float, float]:
            blended_parts: dict[int, list[np.ndarray]] = {}
            for fp in train_fps:
                parts_fp: list[np.ndarray] = []
                for c_i in range(len(cat_labels)):
                    acc = np.zeros_like(cand_cat_agg[fp][0][c_i])
                    for k in range(n_models):
                        wk = float(weights_vec[k])
                        if wk != 0.0:
                            acc += wk * cand_cat_agg[fp][k][c_i]
                    parts_fp.append(acc)
                blended_parts[fp] = parts_fp

            def _obj(scales: np.ndarray) -> float:
                tot = 0.0
                for fp in train_fps:
                    agg_s = np.zeros_like(blended_parts[fp][0])
                    for c_i in range(len(cat_labels)):
                        agg_s += scales[c_i] * blended_parts[fp][c_i]
                    tot += _eval_agg_pred_wrmsse(agg_s, fold_contexts[fp])
                return tot / float(len(train_fps))

            ones = np.ones(len(cat_labels), dtype=np.float64)
            bu_past_score = float(_obj(ones))
            res = minimize(
                _obj,
                ones,
                method="L-BFGS-B",
                bounds=[(cal_lo, cal_hi)] * len(cat_labels),
            )
            best_scales = np.clip(res.x, cal_lo, cal_hi)
            rec_past_score = float(_obj(best_scales))
            return best_scales, bu_past_score, rec_past_score

        oof_rec = oof_blend_bu.copy()
        rec_fold_wrmsse = []
        rec_level_wrmsse = {}
        final_fold_wrmsse = []
        final_level_wrmsse = {}
        lofo_cat_scales_per_fold = []
        reconciliation_applied_per_fold = []
        for f_pos, sp in enumerate(fold_splits):
            eligible_folds = eligible_past_folds_per_fold[f_pos]
            if not eligible_folds:
                scales_f = np.ones(len(cat_labels), dtype=np.float64)
                apply_rec_f = False
            else:
                scales_f, bu_past_sc, rec_past_sc = _fit_cat_scales_for_weights(
                    lofo_weights[f_pos], eligible_folds
                )
                apply_rec_f = bool(rec_past_sc < bu_past_sc - 1e-12)
            lofo_cat_scales_per_fold.append(
                {c: float(scales_f[i]) for i, c in enumerate(cat_labels)}
            )
            reconciliation_applied_per_fold.append(apply_rec_f)

            pred_rec = oof_blend_bu[f_pos].astype(np.float64).copy()
            for c_i, cmask in enumerate(cat_masks):
                pred_rec[cmask, :] *= scales_f[c_i]
            pred_rec = apply_causal_release_zero_mask(pred_rec, price_mat[:, sp["val_idx"]])
            oof_rec[f_pos] = pred_rec.astype(np.float32)

            ev_rec = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=pred_rec,
                weight_window_days=weight_window_days,
            )
            rec_fold_wrmsse.append(float(ev_rec["wrmsse"]))
            rec_level_wrmsse[int(sp["fold"])] = ev_rec["level_wrmsse"]

            if apply_rec_f:
                oof_final[f_pos] = oof_rec[f_pos]
                final_fold_wrmsse.append(float(ev_rec["wrmsse"]))
                final_level_wrmsse[int(sp["fold"])] = ev_rec["level_wrmsse"]
            else:
                oof_final[f_pos] = oof_blend_bu[f_pos]
                final_fold_wrmsse.append(float(bu_fold_wrmsse[f_pos]))
                final_level_wrmsse[int(sp["fold"])] = bu_level_wrmsse[int(sp["fold"])]

        rec_mean = float(np.mean(rec_fold_wrmsse))
        rec_used = any(reconciliation_applied_per_fold)
        # Fit hệ số đồng thuận khớp trực tiếp với `consensus_w` (CHỈ phục vụ triển khai sau CV).
        full_scales, _, _ = _fit_cat_scales_for_weights(consensus_w, canonical_all_pos)
        consensus_cat_scales = {c: float(full_scales[i]) for i, c in enumerate(cat_labels)}

    # 4. Kiểm định Cold-Start Bound (Satisficing #4) khi có `day_wm_yr_wk` và OOF E00.
    cold_start_diag: dict[str, Any] | None = None
    if day_wm_yr_wk is not None:
        ref_oof = baseline_oof
        if ref_oof is None:
            e00_p = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
            if e00_p.is_file():
                loaded_e00 = np.load(e00_p)
                if loaded_e00.shape == oof_final.shape:
                    ref_oof = loaded_e00
        if ref_oof is not None and ref_oof.shape == oof_final.shape:
            cold_start_diag = evaluate_cold_start_bound(
                oof_preds=oof_final,
                baseline_oof=ref_oof,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_wm_yr_wk=day_wm_yr_wk,
                fold_splits=fold_splits,
            )

    train_time_sec = float(time.perf_counter() - t_start)
    final_mean = float(np.mean(final_fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if final_mean < best_single_wrmsse else "discard"
    delta = final_mean - best_single_wrmsse

    weights_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(cand_names, consensus_w))
    rec_tag = (
        f"Cat-Scale Reconciliation KEPT (strict LOFO {bu_mean:.4f}->{rec_mean:.4f})"
        if rec_used
        else f"Pure Bottom-Up KEPT (strict Cat-Scale Rec LOFO {rec_mean:.4f} vs BU {bu_mean:.4f})"
    )
    cs_tag = (
        f"; cold_start_max_ratio={cold_start_diag['max_cold_recent_ratio']:.4f}/"
        f"{cold_start_diag['max_unseen_in_train_ratio']:.4f} "
        f"({'PASS' if cold_start_diag['cold_start_ok'] else 'FAIL'}<=1.25x)"
        if cold_start_diag is not None
        else ""
    )
    notes = (
        f"Strict Temporal OOF Blend (n_candidates={n_models}; {weights_str}); {rec_tag}{cs_tag}; "
        f"in_sample_wrmsse={in_sample_blend_wrmsse:.4f}; delta_vs_best_single={delta:+.4f}; "
        f"folds={[round(v, 4) for v in final_fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "n_candidates": int(n_models),
        "candidate_names": cand_names,
        "consensus_weights": {n: float(w) for n, w in zip(cand_names, consensus_w)},
        "lofo_weights_per_fold": lofo_weights,
        "eligible_past_folds_per_fold": eligible_past_folds_per_fold,
        "in_sample_blend_wrmsse": float(in_sample_blend_wrmsse),
        "bottom_up_lofo_wrmsse_mean": bu_mean,
        "bottom_up_lofo_wrmsse_std": bu_std,
        "bottom_up_fold_wrmsse": bu_fold_wrmsse,
        "reconciliation_applied": rec_used,
        "reconciliation_applied_per_fold": reconciliation_applied_per_fold,
        "reconciliation_lofo_wrmsse_mean": float(rec_mean),
        "reconciliation_fold_wrmsse": rec_fold_wrmsse,
        "lofo_cat_scales_per_fold": lofo_cat_scales_per_fold,
        "consensus_cat_scales": consensus_cat_scales,
        "causal_unreleased_zero_mask": True,
        "best_single_wrmsse": float(best_single_wrmsse),
        "reference_wrmsse": float(best_single_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if candidate_oof_fingerprints is not None:
        extra_meta["input_oof_fingerprints"] = {
            str(k): str(v) for k, v in candidate_oof_fingerprints.items()
        }
    e10_eval_dep_sha = _compute_eval_dependent_sha256("E10", extra_meta)
    if e10_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e10_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E10",
        model_name="oof_ensemble",
        hypothesis=(
            "OOF Blending da ho mo hinh (LGBM + CatBoost + XGBoost) bang Nested LOFO "
            "toi uu truc tiep WRMSSE 12 cap + kiem dinh Reconciliation"
        ),
        oof_preds=oof_final,
        fold_wrmsse=final_fold_wrmsse,
        fold_level_wrmsse=final_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        context_fingerprints=context_fingerprints,
    )


def _build_l9_metadata(sales_val_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Xác định các nhóm `L9` (`store_id × dept_id`, 70 nhóm trên M5) theo thứ tự tất định."""
    keys = sales_val_df[["store_id", "dept_id", "cat_id", "state_id"]].astype(str)
    combo = keys["store_id"] + "|" + keys["dept_id"]
    uniq = sorted(combo.unique().tolist())
    code_map = {k: i for i, k in enumerate(uniq)}
    group_codes = combo.map(code_map).to_numpy(dtype=np.int32)

    store_cats = sorted(keys["store_id"].unique().tolist())
    dept_cats = sorted(keys["dept_id"].unique().tolist())
    cat_cats = sorted(keys["cat_id"].unique().tolist())
    state_cats = sorted(keys["state_id"].unique().tolist())
    s_map = {k: i for i, k in enumerate(store_cats)}
    d_map = {k: i for i, k in enumerate(dept_cats)}
    c_map = {k: i for i, k in enumerate(cat_cats)}
    st_map = {k: i for i, k in enumerate(state_cats)}

    first_idx_by_combo: dict[str, int] = {}
    combo_arr = combo.to_numpy()
    cat_arr = keys["cat_id"].to_numpy()
    state_arr = keys["state_id"].to_numpy()
    for row_idx, key_val in enumerate(combo_arr):
        if key_val not in first_idx_by_combo:
            first_idx_by_combo[key_val] = row_idx

    rows = []
    for gid, k in enumerate(uniq):
        st_id, dp_id = k.split("|", 1)
        f_idx = first_idx_by_combo[k]
        ct_id = str(cat_arr[f_idx])
        state_id = str(state_arr[f_idx])
        rows.append(
            {
                "l9_group_id": gid,
                "store_name": st_id,
                "dept_name": dp_id,
                "cat_name": ct_id,
                "state_name": state_id,
                "store_id": s_map[st_id],
                "dept_id": d_map[dp_id],
                "cat_id": c_map[ct_id],
                "state_id": st_map[state_id],
            }
        )
    return pd.DataFrame(rows), group_codes


def _compute_full_calendar_arrays(
    calendar_df: pd.DataFrame,
    day_cols: Sequence[str],
    event_dist_cap: float = 30.0,
) -> dict[str, np.ndarray]:
    """Tính vector lịch đầy đủ `d_1..d_1969` (public calendar, không dùng sales)."""
    d_nums = calendar_df["d"].astype(str).str.slice(2).astype(np.int32).to_numpy()
    cal_full = calendar_df.iloc[np.argsort(d_nums, kind="mergesort")].reset_index(drop=True)
    full_days = cal_full["d"].astype(str).to_numpy()
    n_full = len(full_days)
    cap = float(event_dist_cap)
    has_ev = (
        cal_full["event_name_1"].notna().to_numpy(dtype=bool)
        if "event_name_1" in cal_full.columns
        else np.zeros(n_full, dtype=bool)
    )
    idx = np.arange(n_full, dtype=np.int32)
    prev_ev = np.maximum.accumulate(np.where(has_ev, idx, -1))
    d_prev = np.where(prev_ev >= 0, np.minimum(idx - prev_ev, cap), cap).astype(np.float32)
    next_rev = np.minimum.accumulate(np.where(has_ev[::-1], idx[::-1], n_full + int(cap)))
    d_next = np.where(next_rev[::-1] < n_full, np.minimum(next_rev[::-1] - idx, cap), cap).astype(
        np.float32
    )
    pos = {d: i for i, d in enumerate(full_days)}
    sel = np.array([pos[str(d)] for d in day_cols], dtype=np.int32)
    sub = cal_full.iloc[sel].reset_index(drop=True)
    wday = sub["wday"].to_numpy(dtype=np.int32)
    month = sub["month"].to_numpy(dtype=np.int32)
    mday = pd.to_datetime(sub["date"]).dt.day.to_numpy(dtype=np.float32)
    ev1 = sub["event_name_1"].astype(object).where(sub["event_name_1"].notna(), "NONE").astype(str)
    et1 = sub["event_type_1"].astype(object).where(sub["event_type_1"].notna(), "NONE").astype(str)
    return {
        "wday": wday,
        "wday_sin": np.sin(2.0 * np.pi * (wday - 1.0) / 7.0).astype(np.float32),
        "wday_cos": np.cos(2.0 * np.pi * (wday - 1.0) / 7.0).astype(np.float32),
        "month": month,
        "month_sin": np.sin(2.0 * np.pi * (month - 1.0) / 12.0).astype(np.float32),
        "month_cos": np.cos(2.0 * np.pi * (month - 1.0) / 12.0).astype(np.float32),
        "mday": mday,
        "is_weekend": np.isin(wday, (1, 2)).astype(np.float32),
        "snap_CA": sub["snap_CA"].to_numpy(dtype=np.float32),
        "snap_TX": sub["snap_TX"].to_numpy(dtype=np.float32),
        "snap_WI": sub["snap_WI"].to_numpy(dtype=np.float32),
        "days_to_next_event": d_next[sel],
        "days_since_prev_event": d_prev[sel],
        "event_name_1": ev1.to_numpy(),
        "event_type_1": et1.to_numpy(),
    }


def _aggregate_l9_matrices(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tổng hợp `sales_l9`, `active_skus_l9`, `mean_price_l9` cho các nhóm `L9`."""
    n_g = int(n_groups) if n_groups is not None else int(np.max(group_codes)) + 1
    _, n_days = sales_mat.shape
    sales_l9 = np.zeros((n_g, n_days), dtype=np.float64)
    active_l9 = np.zeros((n_g, n_days), dtype=np.float64)
    price_sum = np.zeros((n_g, n_days), dtype=np.float64)
    valid = np.isfinite(price_mat) & (price_mat > 0.0)
    safe_p = np.where(valid, price_mat, 0.0)
    for g in range(n_g):
        m = group_codes == g
        sales_l9[g] = sales_mat[m].sum(axis=0, dtype=np.float64)
        active_l9[g] = valid[m].sum(axis=0, dtype=np.float64)
        price_sum[g] = safe_p[m].sum(axis=0, dtype=np.float64)
    mean_price_l9 = np.where(active_l9 > 0, price_sum / np.maximum(active_l9, 1.0), np.nan)
    return sales_l9, active_l9, mean_price_l9


def _compute_l9_origin_block(
    origins: np.ndarray,
    horizons: np.ndarray,
    sales_l9: np.ndarray,
    active_l9: np.ndarray,
    mean_price_l9: np.ndarray,
    l9_meta: pd.DataFrame,
    cal: dict[str, np.ndarray],
    ev1_map: dict[str, int],
    et1_map: dict[str, int],
    group_weights: np.ndarray,
    *,
    window_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng khối `(X_cat, X_num, y, w)` nhân quả tuyệt đối tại gốc `origin`."""
    n_g = len(l9_meta)
    n_o = len(origins)
    n_h = len(horizons)
    n_rows = n_o * n_h * n_g
    win_start = max(0, int(window_start))

    # Ma trận đặc trưng chỉ đọc `sales_l9[:, win_start:o+1]` cho từng `origin` `o`.
    o_grid = np.repeat(origins, n_h)
    h_grid = np.tile(horizons, n_o)
    t_grid = o_grid + h_grid

    if win_start > 0:
        sales_eff = sales_l9.copy()
        sales_eff[:, :win_start] = 0.0
    else:
        sales_eff = sales_l9

    cs = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_eff, axis=1)], axis=1)
    cs_sq = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_eff**2, axis=1)], axis=1)

    def _win_mean(o_idx: np.ndarray, w: int) -> np.ndarray:
        end = o_idx + 1
        start = np.maximum(win_start, end - w)
        return (cs[:, end] - cs[:, start]) / np.maximum(end - start, 1)

    rm7 = _win_mean(origins, 7)
    rm14 = _win_mean(origins, 14)
    rm28 = _win_mean(origins, 28)
    rm56 = _win_mean(origins, 56)
    end_o = origins + 1
    st28 = np.maximum(win_start, end_o - 28)
    m2 = (cs_sq[:, end_o] - cs_sq[:, st28]) / np.maximum(end_o - st28, 1)
    rstd28 = np.sqrt(np.maximum(m2 - rm28**2, 0.0))
    tr7_56 = np.clip((rm7 + 0.1) / (rm56 + 0.1), 0.0, 5.0)
    tr14_56 = np.clip((rm14 + 0.1) / (rm56 + 0.1), 0.0, 5.0)

    oh_o = np.repeat(np.arange(n_o), n_h * n_g)
    g_rep = np.tile(np.arange(n_g), n_o * n_h)
    o_rep = np.repeat(o_grid, n_g)
    h_rep = np.repeat(h_grid, n_g)
    t_rep = np.repeat(t_grid, n_g)

    # Trung bình 4 lần cùng thứ trong tuần gần nhất trong `[win_start, origin]`.
    step_k = (h_rep + 6) // 7
    d0 = t_rep - 7 * step_k
    same_sum = np.zeros(n_rows, dtype=np.float64)
    same_cnt = np.zeros(n_rows, dtype=np.float64)
    for k in range(4):
        dk = d0 - 7 * k
        ok = (dk >= win_start) & (dk <= o_rep)
        safe_dk = np.where(ok, dk, 0)
        same_sum += np.where(ok, sales_eff[g_rep, safe_dk], 0.0)
        same_cnt += ok.astype(np.float64)
    same_wday_4w = same_sum / np.maximum(same_cnt, 1.0)
    rm28_flat = rm28.T[oh_o, g_rep]
    same_wday_ratio = np.clip((same_wday_4w + 0.1) / (rm28_flat + 0.1), 0.2, 4.0)

    # YoY lag 364 từ ngày mục tiêu t (nghiêm ngặt trong `[win_start, origin]`).
    yoy_day = t_rep - 364
    yoy_ok = (yoy_day >= win_start) & (yoy_day <= o_rep)
    yoy_val = np.where(yoy_ok, sales_eff[g_rep, np.where(yoy_ok, yoy_day, 0)], rm28_flat)

    # Tỷ số giá tại t so với origin o (giá niêm yết công khai, không dùng sales).
    p_o = mean_price_l9[g_rep, o_rep]
    p_t = mean_price_l9[g_rep, t_rep]
    p_ok = np.isfinite(p_o) & np.isfinite(p_t) & (p_o > 0.0)
    p_ratio = np.where(p_ok, np.clip(p_t / np.where(p_ok, p_o, 1.0), 0.5, 2.0), 1.0)
    act_skus = active_l9[g_rep, t_rep]

    state_names = l9_meta["state_name"].to_numpy()
    is_foods = (l9_meta["cat_name"].to_numpy() == "FOODS").astype(np.float32)
    snap_mat = np.vstack([cal["snap_CA"], cal["snap_TX"], cal["snap_WI"]])
    st_idx_g = np.where(state_names == "CA", 0, np.where(state_names == "TX", 1, 2))
    snap_act = snap_mat[st_idx_g[g_rep], t_rep]
    snap_foods = snap_act * is_foods[g_rep]

    ev1_codes = np.array([ev1_map.get(str(v), 0) for v in cal["event_name_1"]], dtype=np.int32)
    et1_codes = np.array([et1_map.get(str(v), 0) for v in cal["event_type_1"]], dtype=np.int32)

    X_cat = np.column_stack(
        [
            l9_meta["l9_group_id"].to_numpy(np.int32)[g_rep],
            l9_meta["store_id"].to_numpy(np.int32)[g_rep],
            l9_meta["dept_id"].to_numpy(np.int32)[g_rep],
            l9_meta["cat_id"].to_numpy(np.int32)[g_rep],
            l9_meta["state_id"].to_numpy(np.int32)[g_rep],
            (cal["wday"][t_rep] - 1).astype(np.int32),
            (cal["month"][t_rep] - 1).astype(np.int32),
            ev1_codes[t_rep],
            et1_codes[t_rep],
        ]
    ).astype(np.int32)

    X_num = np.column_stack(
        [
            rm7.T[oh_o, g_rep],
            rm14.T[oh_o, g_rep],
            rm28_flat,
            rm56.T[oh_o, g_rep],
            rstd28.T[oh_o, g_rep],
            tr7_56.T[oh_o, g_rep],
            tr14_56.T[oh_o, g_rep],
            same_wday_4w,
            same_wday_ratio,
            yoy_val,
            h_rep,
            cal["wday_sin"][t_rep],
            cal["wday_cos"][t_rep],
            cal["month_sin"][t_rep],
            cal["month_cos"][t_rep],
            cal["mday"][t_rep],
            cal["is_weekend"][t_rep],
            snap_act,
            snap_foods,
            cal["days_to_next_event"][t_rep],
            cal["days_since_prev_event"][t_rep],
            act_skus,
            p_ratio,
        ]
    ).astype(np.float32)

    y = sales_l9[g_rep, t_rep].astype(np.float32)
    w = group_weights[g_rep].astype(np.float32)
    return X_cat, X_num, y, w


def build_l9_origin_dataset(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    fold_splits: list[dict[str, Any]],
    stride: int = 3,
    min_origin: int = 365,
    event_dist_cap: float = 30.0,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Xây bộ dữ liệu gốc `origin -> h` sạch rò rỉ dùng chung cho `E12` và `E13`.

    Hỗ trợ đầy đủ expanding window, rolling window (`t_start > 0`), `embargo >= 0`, và
    cửa sổ trọng số doanh thu `W = weight_window_days` độc lập với chân trời `H = horizon`.
    Từ chối sớm bằng `ValueError` khi lịch sử huấn luyện quá ngắn không thể tách rời hoàn toàn
    `inner_train`, `inner_val` và `outer_val`.
    """
    w_days = validate_positive_int_config(weight_window_days, "weight_window_days")
    stride_i = validate_positive_int_config(stride, "stride")
    min_origin_i = validate_nonneg_int_config(min_origin, "min_origin")
    if not fold_splits:
        raise ValueError("fold_splits must be non-empty")

    l9_meta, group_codes = _build_l9_metadata(sales_val_df)
    n_g = len(l9_meta)
    sales_l9, active_l9, mean_price_l9 = _aggregate_l9_matrices(
        sales_mat, price_mat, group_codes, n_groups=n_g
    )
    sku_ids = (
        sales_val_df["id"].astype(str).tolist()
        if "id" in sales_val_df.columns
        else [f"sku_{i}" for i in range(len(sales_val_df))]
    )
    cal = _compute_full_calendar_arrays(calendar_df, day_cols, event_dist_cap=event_dist_cap)
    horizon = len(fold_splits[0]["val_idx"])
    if horizon < 1:
        raise ValueError(f"Validation horizon must be >= 1, got {horizon}")
    folds_data: list[dict[str, Any]] = []

    for split in fold_splits:
        fold_id = int(split["fold"])
        tr_idx_arr = np.asarray(split["train_idx"], dtype=np.int64)
        va_idx_arr = np.asarray(split["val_idx"], dtype=np.int64)
        if len(tr_idx_arr) == 0 or len(va_idx_arr) == 0:
            raise ValueError(f"[Fold {fold_id}] train_idx and val_idx must be non-empty.")
        if len(va_idx_arr) != horizon:
            raise ValueError(
                f"[Fold {fold_id}] Inconsistent val horizon {len(va_idx_arr)} != {horizon}."
            )
        if (len(tr_idx_arr) > 1 and not np.all(np.diff(tr_idx_arr) == 1)) or (
            len(va_idx_arr) > 1 and not np.all(np.diff(va_idx_arr) == 1)
        ):
            raise ValueError(
                f"[Fold {fold_id}] L9 origin dataset requires contiguous 1-day train_idx and "
                "val_idx slices."
            )

        t_start = int(tr_idx_arr[0])
        t_end = int(tr_idx_arr[-1])
        v_start = int(va_idx_arr[0])
        embargo = v_start - t_end - 1
        if embargo < 0:
            raise ValueError(
                f"[Fold {fold_id}] Overlapping train/val split: train_end={t_end}, "
                f"val_start={v_start}."
            )

        eff_h = horizon + embargo
        horizons = np.arange(1, horizon + 1, dtype=np.int32) + int(embargo)
        val_origin = np.array([t_end], dtype=np.int32)

        in_val_origin_day = t_end - eff_h
        in_tr_max_origin = t_end - 2 * eff_h
        min_required_train_days = 2 * eff_h + 1
        if in_tr_max_origin < t_start or len(tr_idx_arr) < min_required_train_days:
            raise ValueError(
                f"[Fold {fold_id}] Insufficient L9 training history: train_len={len(tr_idx_arr)} "
                f"(train_idx=[{t_start}..{t_end}]), horizon={horizon}, embargo={embargo}. "
                f"Requires at least 2*(horizon+embargo)+1 = {min_required_train_days} contiguous "
                "training days so inner_train, inner_val, and outer_val targets are disjoint."
            )

        in_val_origin = np.array([in_val_origin_day], dtype=np.int32)
        rel_min_origin = t_start + min_origin_i
        eff_min_origin = (
            rel_min_origin
            if in_tr_max_origin >= rel_min_origin
            else max(t_start, min(t_start + horizon, in_tr_max_origin))
        )
        in_tr_origins = np.arange(eff_min_origin, in_tr_max_origin + 1, stride_i, dtype=np.int32)
        full_tr_origins = np.arange(
            eff_min_origin, in_val_origin_day + 1, stride_i, dtype=np.int32
        )
        if len(in_tr_origins) == 0 or len(full_tr_origins) == 0:
            raise ValueError(
                f"[Fold {fold_id}] Empty L9 origin grid (eff_min_origin={eff_min_origin}, "
                f"in_tr_max_origin={in_tr_max_origin}, in_val_origin={in_val_origin_day}, "
                f"stride={stride_i})."
            )

        ev1_uniq = sorted(set(cal["event_name_1"][tr_idx_arr].tolist()) | {"NONE"})
        ev1_ord = ["NONE"] + [v for v in ev1_uniq if v != "NONE"]
        ev1_map = {v: i for i, v in enumerate(ev1_ord)}
        et1_uniq = sorted(set(cal["event_type_1"][tr_idx_arr].tolist()) | {"NONE"})
        et1_ord = ["NONE"] + [v for v in et1_uniq if v != "NONE"]
        et1_map = {v: i for i, v in enumerate(et1_ord)}

        # PT02-L1-05: Cửa sổ trọng số doanh thu W = `weight_window_days` độc lập với H.
        full_w_days = tr_idx_arr[-min(w_days, len(tr_idx_arr)) :]
        inner_tr_len = in_val_origin_day - t_start + 1
        inner_tr_days = tr_idx_arr[:inner_tr_len]
        inner_w_days = inner_tr_days[-min(w_days, len(inner_tr_days)) :]

        inner_group_weights, inner_group_weights_norm = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            inner_w_days,
            fold_id=fold_id,
            window_label="inner_train_weights",
            sku_ids=sku_ids,
            day_labels=day_cols,
        )
        group_weights, group_weights_norm = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            full_w_days,
            fold_id=fold_id,
            window_label="full_train_weights",
            sku_ids=sku_ids,
            day_labels=day_cols,
        )

        scales_g = compute_rmsse_denominators_2d(sales_l9[:, tr_idx_arr])

        tr_cat, tr_num, tr_y, tr_w = _compute_l9_origin_block(
            in_tr_origins,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            inner_group_weights_norm,
            window_start=t_start,
        )
        iv_cat, iv_num, iv_y, iv_w = _compute_l9_origin_block(
            in_val_origin,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            inner_group_weights_norm,
            window_start=t_start,
        )
        ft_cat, ft_num, ft_y, ft_w = _compute_l9_origin_block(
            full_tr_origins,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            group_weights_norm,
            window_start=t_start,
        )
        va_cat, va_num, va_y, va_w = _compute_l9_origin_block(
            val_origin,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            group_weights_norm,
            window_start=t_start,
        )
        folds_data.append(
            {
                "fold": fold_id,
                "train": (tr_cat, tr_num, tr_y, tr_w),
                "inner_val": (iv_cat, iv_num, iv_y, iv_w),
                "full_train": (ft_cat, ft_num, ft_y, ft_w),
                "val": (va_cat, va_num, va_y, va_w),
                "ev1_vocab_size": len(ev1_ord),
                "et1_vocab_size": len(et1_ord),
                "inner_group_weights": inner_group_weights,
                "group_weights": group_weights,
                "inner_weight_days": inner_w_days,
                "full_weight_days": full_w_days,
                "weight_window_days": w_days,
                "embargo_days": embargo,
                "train_start_idx": t_start,
                "group_scales": scales_g,
            }
        )

    return {
        "l9_meta": l9_meta,
        "group_codes": group_codes,
        "sales_l9": sales_l9,
        "folds": folds_data,
        "val_indices": [sp["val_idx"] for sp in fold_splits],
        "horizon": horizon,
        "weight_window_days": w_days,
        "cat_cols": list(L9_CATEGORICAL_COLS),
        "num_cols": list(L9_CONTINUOUS_COLS),
        "feature_cols": list(L9_FEATURE_COLS),
    }


def _validate_group_codes(group_codes: Any, n_series: int, n_groups: int) -> np.ndarray:
    """Kiểm tra chặt `group_codes` trước khi NumPy tự ép kiểu.

    Từ chối boolean (kể cả danh sách trộn bool và int như `[0, True]`), số phức (kể cả phần ảo
    bằng 0 như `0+0j`), NaN/Inf, số thập phân không nguyên, số âm, ngoài phạm vi và sai shape.
    Cho phép float có giá trị nguyên (vd. `0.0, 1.0`) sau khi đã xác nhận không phải bool/complex.
    Lưu ý giới hạn: nếu caller đã ép `[0, True]` thành `np.ndarray(dtype=int64)` trước khi truyền
    vào hàm thì thông tin kiểu gốc đã bị NumPy làm mất và không thể khôi phục.
    """
    if isinstance(group_codes, (str, bytes)):
        raise ValueError("group_codes must be a 1D sequence of integer codes")

    if isinstance(group_codes, np.ndarray):
        raw = group_codes
        if np.issubdtype(raw.dtype, np.bool_):
            raise ValueError("group_codes must be integer codes, not booleans")
        if np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError("group_codes must not contain complex numbers")
        if raw.dtype.kind in ("U", "S"):
            raise ValueError("group_codes must be numeric integer codes, not strings or bytes")
        if raw.dtype == object:
            for val in raw.flat:
                if isinstance(val, (bool, np.bool_)):
                    raise ValueError("group_codes must be integer codes, not booleans")
                if isinstance(val, (complex, np.complexfloating)):
                    raise ValueError("group_codes must not contain complex numbers")
                if isinstance(val, (str, bytes)):
                    raise ValueError(
                        "group_codes must be numeric integer codes, not strings or bytes"
                    )
    else:
        if hasattr(group_codes, "dtype"):
            try:
                src_dtype = np.dtype(group_codes.dtype)
            except TypeError:
                src_dtype = None
            if src_dtype is not None:
                if np.issubdtype(src_dtype, np.bool_):
                    raise ValueError("group_codes must be integer codes, not booleans")
                if np.issubdtype(src_dtype, np.complexfloating):
                    raise ValueError("group_codes must not contain complex numbers")
                if src_dtype.kind in ("U", "S"):
                    raise ValueError(
                        "group_codes must be numeric integer codes, not strings or bytes"
                    )
        try:
            items = list(group_codes)
        except TypeError as exc:
            raise ValueError(
                f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
            ) from exc
        for val in items:
            if isinstance(val, (bool, np.bool_)):
                raise ValueError("group_codes must be integer codes, not booleans")
            if isinstance(val, (complex, np.complexfloating)):
                raise ValueError("group_codes must not contain complex numbers")
            if isinstance(val, (str, bytes)):
                raise ValueError(
                    "group_codes must be numeric integer codes, not strings or bytes"
                )
        raw = np.asarray(items)

    if raw.ndim != 1 or raw.shape[0] != n_series:
        raise ValueError(
            f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
        )
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("group_codes must be integer codes, not booleans")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError("group_codes must not contain complex numbers")
    if raw.dtype.kind in ("U", "S"):
        raise ValueError("group_codes must be numeric integer codes, not strings or bytes")
    if np.issubdtype(raw.dtype, np.integer):
        gc = raw.astype(np.int64, copy=False)
    else:
        try:
            raw_f = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("group_codes must contain integer values") from exc
        if not np.isfinite(raw_f).all():
            raise ValueError("group_codes must contain only finite integer values")
        if not np.all(np.floor(raw_f) == raw_f):
            raise ValueError("group_codes must not contain fractional values")
        gc = raw_f.astype(np.int64)
    if n_groups < 1 or np.any((gc < 0) | (gc >= n_groups)):
        raise ValueError(
            f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
        )
    return gc


def reconcile_l9_to_l12(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    lam: float,
    price_val_masks: Sequence[np.ndarray] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
) -> np.ndarray:
    """Phân bổ tỷ lệ có giảm chấn `L9 -> L12`, lọc SKU chưa mở bán trước khi tổng hợp nền."""
    base_arr = np.asarray(base_oof, dtype=np.float64)
    l9_arr = np.asarray(l9_pred, dtype=np.float64)
    if base_arr.ndim != 3 or l9_arr.ndim != 3:
        raise ValueError(
            f"base_oof and l9_pred must be 3D arrays; got {base_arr.shape} and {l9_arr.shape}"
        )
    if base_arr.shape[0] != l9_arr.shape[0] or base_arr.shape[2] != l9_arr.shape[2]:
        raise ValueError(
            f"base_oof {base_arr.shape} and l9_pred {l9_arr.shape} must match on folds and horizon"
        )
    if not np.isfinite(base_arr).all():
        raise ValueError("base_oof must contain only finite values")
    if not np.isfinite(l9_arr).all():
        raise ValueError("l9_pred must contain only finite values")

    lam_val = float(lam)
    if not np.isfinite(lam_val) or not (0.0 <= lam_val <= 1.0):
        raise ValueError(f"lam must be finite and in [0, 1], got {lam}")
    lo, hi = float(clip_bounds[0]), float(clip_bounds[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo < 0.0 or lo > hi:
        raise ValueError(f"clip_bounds must satisfy 0 <= lo <= hi, got {clip_bounds}")

    n_folds, n_series, horizon = base_arr.shape
    n_g = l9_arr.shape[1]
    gc = _validate_group_codes(group_codes, n_series=n_series, n_groups=n_g)
    if price_val_masks is not None and len(price_val_masks) != n_folds:
        raise ValueError(
            f"price_val_masks length ({len(price_val_masks)}) != n_folds ({n_folds})"
        )

    out = np.empty_like(base_arr, dtype=np.float64)
    for f in range(n_folds):
        base_f = np.maximum(base_arr[f], 0.0)
        if price_val_masks is not None:
            mask_f = np.asarray(price_val_masks[f], dtype=np.float64)
            if mask_f.shape != base_f.shape:
                raise ValueError(
                    f"Fold {f} price mask shape {mask_f.shape} != base shape {base_f.shape}"
                )
            base_f = apply_causal_release_zero_mask(base_f, mask_f)
        b_l9 = np.zeros((n_g, horizon), dtype=np.float64)
        for g in range(n_g):
            b_l9[g] = base_f[gc == g].sum(axis=0)
        target_l9 = (1.0 - lam_val) * b_l9 + lam_val * np.maximum(l9_arr[f], 0.0)
        raw_ratios = np.divide(
            target_l9,
            b_l9,
            out=np.ones_like(b_l9, dtype=np.float64),
            where=b_l9 > 0.0,
        )
        ratios = np.where(b_l9 > 0.0, np.clip(raw_ratios, lo, hi), 1.0)
        rec = base_f * ratios[gc]
        if price_val_masks is not None:
            rec = apply_causal_release_zero_mask(rec, price_val_masks[f])
        out[f] = np.maximum(rec, 0.0)
    return out


def score_l9_wrmsse(l9_pred: np.ndarray, sales_l9: np.ndarray, ds: dict[str, Any]) -> np.ndarray:
    """Tính WRMSSE cấp `L9` cho từng fold (`(n_folds,)`)."""
    folds = ds["folds"]
    val_indices = ds.get("val_indices") or ds["ctx_val_idx"]
    scores = np.empty(len(folds), dtype=np.float64)
    for f_pos, fd in enumerate(folds):
        y_true = np.asarray(sales_l9[:, val_indices[f_pos]], dtype=np.float64)
        y_pred = np.asarray(l9_pred[f_pos], dtype=np.float64)
        if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
            raise ValueError("sales_l9 and l9_pred must contain only finite values")
        mse = np.mean((y_true - y_pred) ** 2, axis=1)
        denom = np.asarray(fd["group_scales"], dtype=np.float64)
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        rmsse = np.where(
            (denom == 0.0) & (mse == 0.0),
            0.0,
            np.sqrt(mse / safe_denom),
        )
        scores[f_pos] = float(np.sum(rmsse * fd["group_weights"]))
    return scores


def nested_lofo_l9_reconcile(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    lam_grid: Sequence[float] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
    weight_window_days: int = M5_FORECAST_HORIZON,
    default_lambda: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    """Chọn hệ số `lambda` nghiêm ngặt theo thời gian: chỉ dùng `end_val[j] <= end_train[f]`."""
    grid = list(lam_grid) if lam_grid is not None else [round(i * 0.05, 2) for i in range(21)]
    if not grid:
        raise ValueError("lam_grid must be non-empty")
    price_masks = [price_mat[:, sp["val_idx"]] for sp in fold_splits]
    n_folds = len(fold_splits)
    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator, sales_mat, price_mat, fold_splits, weight_window_days
    )

    score_mat = np.empty((len(grid), n_folds), dtype=np.float64)
    for k, lam in enumerate(grid):
        rec = reconcile_l9_to_l12(base_oof, l9_pred, group_codes, lam, price_masks, clip_bounds)
        for f_pos in range(n_folds):
            agg_pred = np.asarray(evaluator.agg_matrix @ rec[f_pos], dtype=np.float64)
            score_mat[k, f_pos] = _eval_agg_pred_wrmsse(agg_pred, fold_contexts[f_pos])

    out = np.empty_like(base_oof, dtype=np.float64)
    chosen_lams: list[float] = []
    for f in range(n_folds):
        eligible = _eligible_past_fold_positions(fold_splits, f)
        if not eligible:
            lam_f = float(default_lambda)
        else:
            best_k = int(np.argmin(score_mat[:, eligible].mean(axis=1)))
            lam_f = float(grid[best_k])
        chosen_lams.append(lam_f)
        rec_f = reconcile_l9_to_l12(
            base_oof[f : f + 1],
            l9_pred[f : f + 1],
            group_codes,
            lam_f,
            [price_masks[f]],
            clip_bounds,
        )
        out[f] = rec_f[0]
    return out, chosen_lams


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Biến đổi `sign(x) * log1p(|x|)` ổn định cho đầu vào MLP cấp `L9`."""
    return np.sign(arr) * np.log1p(np.abs(arr))


def fit_l9_fold_scaler(x_num_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation + `StandardScaler` trên `signed_log1p` CHỈ từ tập Train của fold."""
    medians = np.nanmedian(x_num_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(x_num_train), x_num_train, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    mean = trans.mean(axis=0)
    std = trans.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return medians.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def apply_l9_fold_scaler(
    x_num: np.ndarray,
    medians: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Áp dụng median imputation + chuẩn hóa `signed_log1p` đã fit trên Train fold."""
    filled = np.where(np.isfinite(x_num), x_num, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    return ((trans - mean[None, :]) / std[None, :]).astype(np.float32)


def run_e12_l9_reconciliation(
    base_oof: np.ndarray,
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = False,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    base_oof_fingerprint: str | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy `E12`: LightGBM Tweedie neo gốc `origin` cấp `L9` + Reconciliation theo thời gian."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, "E12", reference_exp_id)
    base_f64 = np.asarray(base_oof, dtype=np.float64)
    base_audit = audit_oof_release_zero_compliance(base_f64, price_mat, fold_splits)
    if not base_audit["compliant"]:
        raise ValueError(
            "[E12] Base E08 OOF failed causal structural-zero compliance "
            f"(n_unreleased_nonzero={base_audit['n_unreleased_nonzero']}); "
            "refusing to mix unfiltered E08 into L9 benchmark and reconciliation."
        )

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    e11_e13_cfg = cfg.get("stage4", {}).get("e11_e13", {})
    l9_ds_cfg = dict(e11_e13_cfg.get("l9_dataset", {}))
    l9_lgb_cfg = dict(e11_e13_cfg.get("l9_lgbm", {}))
    event_dist_cap = float(cfg.get("stage4", {}).get("features", {}).get("event_dist_cap", 30.0))

    stride = int(l9_ds_cfg.get("stride", 3))
    min_origin = int(l9_ds_cfg.get("min_origin", 365))
    cb_raw = l9_ds_cfg.get("clip_bounds", [0.75, 1.25])
    clip_bounds = (float(cb_raw[0]), float(cb_raw[1]))

    ram = PeakRamTracker(include_os_peak=False)
    t0 = time.perf_counter()

    ds = build_l9_origin_dataset(
        sales_val_df=sales_val_df,
        calendar_df=calendar_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        fold_splits=fold_splits,
        stride=stride,
        min_origin=min_origin,
        event_dist_cap=event_dist_cap,
        weight_window_days=weight_window_days,
    )
    n_folds = len(ds["folds"])
    n_g = len(ds["l9_meta"])
    horizon = int(ds["horizon"])
    cat_indices = list(range(len(ds["cat_cols"])))

    params: dict[str, Any] = {
        "objective": str(l9_lgb_cfg.get("objective", "tweedie")),
        "tweedie_variance_power": float(l9_lgb_cfg.get("tweedie_variance_power", 1.1)),
        "metric": str(l9_lgb_cfg.get("metric", "rmse")),
        "learning_rate": float(l9_lgb_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(l9_lgb_cfg.get("num_leaves", 31)),
        "min_child_samples": int(l9_lgb_cfg.get("min_child_samples", 40)),
        "subsample": float(l9_lgb_cfg.get("subsample", 0.8)),
        "subsample_freq": int(l9_lgb_cfg.get("subsample_freq", 1)),
        "colsample_bytree": float(l9_lgb_cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(l9_lgb_cfg.get("reg_alpha", 0.1)),
        "reg_lambda": float(l9_lgb_cfg.get("reg_lambda", 2.0)),
        "deterministic": bool(l9_lgb_cfg.get("deterministic", True)),
        "force_col_wise": bool(l9_lgb_cfg.get("force_col_wise", True)),
        "seed": seed,
        "verbose": -1,
        "n_jobs": int(l9_lgb_cfg.get("n_jobs", -1)),
    }
    n_estimators = int(l9_lgb_cfg.get("n_estimators", 600))
    es_rounds = int(l9_lgb_cfg.get("early_stopping_rounds", 50))
    min_iter = min(20, n_estimators)

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    raw_l9 = np.empty((n_folds, n_g, horizon), dtype=np.float32)
    best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []
    ram.sample()

    for f_pos, fd in enumerate(ds["folds"]):
        tf = time.perf_counter()
        tr_cat, tr_num, tr_y, tr_w = fd["train"]
        iv_cat, iv_num, iv_y, iv_w = fd["inner_val"]
        ft_cat, ft_num, ft_y, ft_w = fd["full_train"]
        va_cat, va_num, _, _ = fd["val"]

        X_tr = np.hstack([tr_cat.astype(np.float32), tr_num])
        X_iv = np.hstack([iv_cat.astype(np.float32), iv_num])
        X_ft = np.hstack([ft_cat.astype(np.float32), ft_num])
        X_va = np.hstack([va_cat.astype(np.float32), va_num])

        dtr = lgb.Dataset(X_tr, label=tr_y, weight=tr_w, categorical_feature=cat_indices)
        div = lgb.Dataset(
            X_iv, label=iv_y, weight=iv_w, categorical_feature=cat_indices, reference=dtr
        )
        m_es = lgb.train(
            params,
            dtr,
            num_boost_round=n_estimators,
            valid_sets=[div],
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        raw_bi = int(m_es.best_iteration) if m_es.best_iteration > 0 else n_estimators
        bi = max(min_iter, raw_bi)
        best_iters.append(bi)

        dft = lgb.Dataset(X_ft, label=ft_y, weight=ft_w, categorical_feature=cat_indices)
        model = lgb.train(params, dft, num_boost_round=bi)
        pred = np.clip(model.predict(X_va), 0.0, None).reshape(horizon, n_g).T
        raw_l9[f_pos] = pred.astype(np.float32)

        if save_models:
            mf = paths.models_dir / f"e12_l9_lgbm_fold_{fd['fold']}.txt"
            model.save_model(str(mf), num_iteration=bi)
            mf.write_bytes(mf.read_bytes().replace(b"\r\n", b"\n"))
            model_files.append(str(mf))

        fold_times.append(round(time.perf_counter() - tf, 2))
        ram.sample()

    raw_oof_path = paths.models_dir / "oof_e12_l9_raw.npy"
    np.save(raw_oof_path, raw_l9)

    base_l9 = np.stack(
        [
            np.vstack([base_f64[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
            for f in range(n_folds)
        ]
    )
    e08_l9_scores = score_l9_wrmsse(base_l9, ds["sales_l9"], ds)
    e12_l9_scores = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

    rec_oof, lams = nested_lofo_l9_reconcile(
        base_f64,
        raw_l9.astype(np.float64),
        ds["group_codes"],
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        clip_bounds=clip_bounds,
        weight_window_days=weight_window_days,
    )

    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    for f_pos, sp in enumerate(fold_splits):
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=rec_oof[f_pos],
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    cold_start_diag: dict[str, Any] | None = None
    if day_wm_yr_wk is not None:
        ref_oof = baseline_oof
        if ref_oof is None:
            e00_p = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
            if e00_p.is_file():
                loaded_e00 = np.load(e00_p)
                if loaded_e00.shape == rec_oof.shape:
                    ref_oof = loaded_e00
        if ref_oof is not None and ref_oof.shape == rec_oof.shape:
            cold_start_diag = evaluate_cold_start_bound(
                oof_preds=rec_oof,
                baseline_oof=ref_oof,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_wm_yr_wk=day_wm_yr_wk,
                fold_splits=fold_splits,
            )

    train_time_sec = float(time.perf_counter() - t0)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    cs_tag = (
        f"; cold_start_max_ratio={cold_start_diag['max_cold_recent_ratio']:.4f}/"
        f"{cold_start_diag['max_unseen_in_train_ratio']:.4f} "
        f"({'PASS' if cold_start_diag['cold_start_ok'] else 'FAIL'}<=1.25x)"
        if cold_start_diag is not None
        else ""
    )
    notes = (
        f"L9 LightGBM Tweedie (raw L9 WRMSSE={e12_l9_scores.mean():.4f} vs "
        f"E08-sum={e08_l9_scores.mean():.4f}); Nested LOFO lambdas={lams}; "
        f"clip={list(clip_bounds)}; delta_vs_ref={delta:+.4f}{cs_tag}; "
        f"folds={[round(v, 4) for v in fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "raw_oof_path": str(raw_oof_path),
        "model_files": model_files,
        "l9_wrmsse_e08_sum": round(float(e08_l9_scores.mean()), 6),
        "l9_wrmsse_e12_raw": round(float(e12_l9_scores.mean()), 6),
        "l9_fold_wrmsse_e12_raw": [round(float(v), 6) for v in e12_l9_scores],
        "nested_lofo_lambdas_e08": lams,
        "clip_bounds": list(clip_bounds),
        "weight_window_days": int(weight_window_days),
        "best_iterations": best_iters,
        "fold_times_sec": fold_times,
        "feature_cols": ds["feature_cols"],
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if base_oof_fingerprint is not None:
        extra_meta["input_oof_fingerprints"] = {"base_e08": str(base_oof_fingerprint)}
    e12_eval_dep_sha = _compute_eval_dependent_sha256("E12", extra_meta)
    if e12_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e12_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E12",
        model_name="l9_lightgbm_reconciled",
        hypothesis=(
            "LightGBM Tweedie neo goc origin o cap L9 (Store x Dept) + "
            "Damped Proportional Reconciliation L9->L12 qua Nested LOFO"
        ),
        oof_preds=rec_oof,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        oof_filename="oof_e12_l9_reconciled.npy",
        meta_filename="e12_l9_reconciled_meta.json",
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        l9_weight_window_version=L9_WEIGHT_WINDOW_VERSION,
        context_fingerprints=context_fingerprints,
    )


def run_e13_mlp_l9_reconciliation(
    base_oof: np.ndarray,
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    base_oof_fingerprint: str | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy `E13`: PyTorch Residual MLP + Entity Embeddings `L9` + Reconciliation theo thời gian."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, "E13", reference_exp_id)
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch ('torch') is required to train E13 (M5L9EntityEmbeddingMLP). "
            'Install optional deep learning dependencies with: pip install -e ".[dl]"'
        ) from exc

    import random

    base_f64 = np.asarray(base_oof, dtype=np.float64)
    base_audit = audit_oof_release_zero_compliance(base_f64, price_mat, fold_splits)
    if not base_audit["compliant"]:
        raise ValueError(
            "[E13] Base E08 OOF failed causal structural-zero compliance "
            f"(n_unreleased_nonzero={base_audit['n_unreleased_nonzero']}); "
            "refusing to mix unfiltered E08 into L9 benchmark and reconciliation."
        )

    anchor_col_idx = L9_CONTINUOUS_COLS.index("origin_roll_mean_28")

    def _seed_torch(s: int) -> None:
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _tweedie_log_loss(
        log_mu: torch.Tensor,
        y_true: torch.Tensor,
        weights: torch.Tensor,
        p: float = 1.1,
    ) -> torch.Tensor:
        lm = log_mu.float().clamp(-10.0, 12.0)
        y = y_true.float().clamp(min=0.0)
        w = weights.float()
        loss_i = torch.exp((2.0 - p) * lm) / (2.0 - p) - y * torch.exp((1.0 - p) * lm) / (1.0 - p)
        return torch.sum(w * loss_i) / torch.clamp(torch.sum(w), min=1e-9)

    class _ResidualMLPBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    class _M5L9EntityEmbeddingMLP(nn.Module):
        def __init__(
            self,
            emb_specs: list[tuple[int, int]],
            n_num_features: int,
            hidden_dim: int = 128,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in emb_specs])
            in_dim = sum(d for _, d in emb_specs) + int(n_num_features)
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.block1 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
            self.block2 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward_log_mu(
            self,
            x_cat: torch.Tensor,
            x_num: torch.Tensor,
            log_anchor: torch.Tensor,
        ) -> torch.Tensor:
            emb_list = [
                emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1))
                for i, emb in enumerate(self.embeddings)
            ]
            x = torch.cat(emb_list + [x_num], dim=1)
            h = self.input_proj(x)
            h = self.block1(h)
            h = self.block2(h)
            delta = self.head(h).squeeze(-1)
            return (log_anchor + delta).clamp(-10.0, 12.0)

        def forward(
            self,
            x_cat: torch.Tensor,
            x_num: torch.Tensor,
            log_anchor: torch.Tensor,
        ) -> torch.Tensor:
            return torch.exp(self.forward_log_mu(x_cat, x_num, log_anchor))

    def _make_tensors(
        cat_arr: np.ndarray,
        num_raw: np.ndarray,
        y_arr: np.ndarray,
        w_arr: np.ndarray,
        scaler: tuple[np.ndarray, np.ndarray, np.ndarray],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor = np.log(np.maximum(num_raw[:, anchor_col_idx].astype(np.float32), 0.0) + 1e-3)
        num_sc = apply_l9_fold_scaler(num_raw, *scaler)
        return (
            torch.from_numpy(cat_arr.astype(np.int64)).to(device),
            torch.from_numpy(num_sc).to(device),
            torch.from_numpy(anchor.astype(np.float32)).to(device),
            torch.from_numpy(y_arr.astype(np.float32)).to(device),
            torch.from_numpy(w_arr.astype(np.float32)).to(device),
        )

    def _train_single_run(
        model: _M5L9EntityEmbeddingMLP,
        train_tensors: tuple[torch.Tensor, ...],
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        device: torch.device,
        val_tensors: tuple[torch.Tensor, ...] | None = None,
        patience: int = 8,
        p: float = 1.1,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        tr_cat, tr_num, tr_anc, tr_y, tr_w = train_tensors
        n = tr_cat.shape[0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        use_amp = device.type == "cuda"

        best_loss = float("inf")
        best_epoch = epochs
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    log_mu = model.forward_log_mu(tr_cat[idx], tr_num[idx], tr_anc[idx])
                loss = _tweedie_log_loss(log_mu, tr_y[idx], tr_w[idx], p=p)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            if val_tensors is not None:
                model.eval()
                va_cat, va_num, va_anc, va_y, va_w = val_tensors
                with torch.no_grad():
                    va_lm = model.forward_log_mu(va_cat, va_num, va_anc)
                    va_loss = float(_tweedie_log_loss(va_lm, va_y, va_w, p=p).item())
                if va_loss < best_loss - 1e-5:
                    best_loss = va_loss
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            else:
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        return best_epoch, best_state

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    _seed_torch(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    e11_e13_cfg = cfg.get("stage4", {}).get("e11_e13", {})
    l9_ds_cfg = dict(e11_e13_cfg.get("l9_dataset", {}))
    mlp_cfg = dict(e11_e13_cfg.get("e13_mlp", {}))
    event_dist_cap = float(cfg.get("stage4", {}).get("features", {}).get("event_dist_cap", 30.0))

    stride = int(l9_ds_cfg.get("stride", 3))
    min_origin = int(l9_ds_cfg.get("min_origin", 365))
    cb_raw = l9_ds_cfg.get("clip_bounds", [0.75, 1.25])
    clip_bounds = (float(cb_raw[0]), float(cb_raw[1]))

    hidden_dim = int(mlp_cfg.get("hidden_dim", 128))
    dropout = float(mlp_cfg.get("dropout", 0.1))
    max_epochs = int(mlp_cfg.get("max_epochs", 35))
    batch_size = int(mlp_cfg.get("batch_size", 4096))
    lr = float(mlp_cfg.get("lr", 1e-3))
    weight_decay = float(mlp_cfg.get("weight_decay", 1e-4))
    patience = int(mlp_cfg.get("patience", 8))
    tweedie_p = float(mlp_cfg.get("tweedie_variance_power", 1.1))
    prefer_gpu = bool(mlp_cfg.get("prefer_gpu", True))

    device = torch.device("cuda" if (prefer_gpu and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ram = PeakRamTracker(include_os_peak=False)
    t0 = time.perf_counter()

    ds = build_l9_origin_dataset(
        sales_val_df=sales_val_df,
        calendar_df=calendar_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        fold_splits=fold_splits,
        stride=stride,
        min_origin=min_origin,
        event_dist_cap=event_dist_cap,
        weight_window_days=weight_window_days,
    )
    l9_meta = ds["l9_meta"]
    n_folds = len(ds["folds"])
    n_g = len(l9_meta)
    n_num = len(ds["num_cols"])
    horizon = int(ds["horizon"])

    def _build_emb_specs(ev1_vocab_size: int, et1_vocab_size: int) -> list[tuple[int, int]]:
        return [
            (max(2, int(n_g)), 8),
            (max(2, int(l9_meta["store_id"].nunique())), 4),
            (max(2, int(l9_meta["dept_id"].nunique())), 4),
            (max(2, int(l9_meta["cat_id"].nunique())), 2),
            (max(2, int(l9_meta["state_id"].nunique())), 2),
            (7, 3),
            (12, 4),
            (max(2, int(ev1_vocab_size)), 6),
            (max(2, int(et1_vocab_size)), 3),
        ]

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    raw_l9 = np.empty((n_folds, n_g, horizon), dtype=np.float32)
    best_epochs: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []
    param_count = 0
    ram.sample()

    for f_pos, fd in enumerate(ds["folds"]):
        tf = time.perf_counter()
        fold_id = int(fd["fold"])
        _seed_torch(derive_stable_fold_seed(seed, "E13", fold_id, "inner_es"))
        tr_cat, tr_num, tr_y, tr_w = fd["train"]
        iv_cat, iv_num, iv_y, iv_w = fd["inner_val"]
        ft_cat, ft_num, ft_y, ft_w = fd["full_train"]
        va_cat, va_num, va_y, va_w = fd["val"]
        emb_specs = _build_emb_specs(fd["ev1_vocab_size"], fd["et1_vocab_size"])

        in_scaler = fit_l9_fold_scaler(tr_num)
        tr_t = _make_tensors(tr_cat, tr_num, tr_y, tr_w, in_scaler, device)
        iv_t = _make_tensors(iv_cat, iv_num, iv_y, iv_w, in_scaler, device)
        model_es = _M5L9EntityEmbeddingMLP(
            emb_specs=emb_specs,
            n_num_features=n_num,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        if param_count == 0:
            param_count = int(sum(p.numel() for p in model_es.parameters()))
        be, _ = _train_single_run(
            model_es,
            tr_t,
            max_epochs,
            batch_size,
            lr,
            weight_decay,
            device,
            val_tensors=iv_t,
            patience=patience,
            p=tweedie_p,
        )
        best_epochs.append(be)

        _seed_torch(derive_stable_fold_seed(seed, "E13", fold_id, "full_refit"))
        ft_scaler = fit_l9_fold_scaler(ft_num)
        ft_t = _make_tensors(ft_cat, ft_num, ft_y, ft_w, ft_scaler, device)
        va_t = _make_tensors(va_cat, va_num, va_y, va_w, ft_scaler, device)
        model = _M5L9EntityEmbeddingMLP(
            emb_specs=emb_specs,
            n_num_features=n_num,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        _, state = _train_single_run(
            model,
            ft_t,
            be,
            batch_size,
            lr,
            weight_decay,
            device,
            val_tensors=None,
            patience=patience,
            p=tweedie_p,
        )
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        model.eval()
        with torch.no_grad():
            pred_flat = model(va_t[0], va_t[1], va_t[2]).detach().cpu().numpy()
        raw_l9[f_pos] = np.clip(pred_flat, 0.0, None).reshape(horizon, n_g).T.astype(np.float32)

        if save_models:
            mf = paths.models_dir / f"e13_mlp_l9_fold_{fd['fold']}.pt"
            torch.save(
                {
                    "state_dict": state,
                    "emb_specs": emb_specs,
                    "ev1_vocab_size": fd["ev1_vocab_size"],
                    "et1_vocab_size": fd["et1_vocab_size"],
                    "n_num_features": n_num,
                    "scaler_medians": ft_scaler[0],
                    "scaler_mean": ft_scaler[1],
                    "scaler_std": ft_scaler[2],
                    "best_epoch": be,
                },
                mf,
            )
            model_files.append(str(mf))

        fold_times.append(round(time.perf_counter() - tf, 2))
        ram.sample()

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    raw_oof_path = paths.models_dir / "oof_e13_mlp_l9_raw.npy"
    np.save(raw_oof_path, raw_l9)

    base_l9 = np.stack(
        [
            np.vstack([base_f64[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
            for f in range(n_folds)
        ]
    )
    e08_l9_scores = score_l9_wrmsse(base_l9, ds["sales_l9"], ds)
    e13_l9_scores = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

    rec_oof, lams = nested_lofo_l9_reconcile(
        base_f64,
        raw_l9.astype(np.float64),
        ds["group_codes"],
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        clip_bounds=clip_bounds,
        weight_window_days=weight_window_days,
    )

    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    for f_pos, sp in enumerate(fold_splits):
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=rec_oof[f_pos],
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    cold_start_diag: dict[str, Any] | None = None
    if day_wm_yr_wk is not None:
        ref_oof = baseline_oof
        if ref_oof is None:
            e00_p = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
            if e00_p.is_file():
                loaded_e00 = np.load(e00_p)
                if loaded_e00.shape == rec_oof.shape:
                    ref_oof = loaded_e00
        if ref_oof is not None and ref_oof.shape == rec_oof.shape:
            cold_start_diag = evaluate_cold_start_bound(
                oof_preds=rec_oof,
                baseline_oof=ref_oof,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_wm_yr_wk=day_wm_yr_wk,
                fold_splits=fold_splits,
            )

    train_time_sec = float(time.perf_counter() - t0)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    cs_tag = (
        f"; cold_start_max_ratio={cold_start_diag['max_cold_recent_ratio']:.4f}/"
        f"{cold_start_diag['max_unseen_in_train_ratio']:.4f} "
        f"({'PASS' if cold_start_diag['cold_start_ok'] else 'FAIL'}<=1.25x)"
        if cold_start_diag is not None
        else ""
    )
    notes = (
        f"PyTorch MLP+EntityEmb L9 ({gpu_name}, params={param_count}, "
        f"vram={peak_vram_mb:.1f}MB, raw L9 WRMSSE={e13_l9_scores.mean():.4f} vs "
        f"E08-sum={e08_l9_scores.mean():.4f}); Nested LOFO lambdas={lams}; "
        f"clip={list(clip_bounds)}; delta_vs_ref={delta:+.4f}{cs_tag}; "
        f"folds={[round(v, 4) for v in fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "raw_oof_path": str(raw_oof_path),
        "model_files": model_files,
        "device": str(device),
        "gpu_name": gpu_name,
        "param_count": param_count,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "best_epochs": best_epochs,
        "fold_times_sec": fold_times,
        "l9_wrmsse_e08_sum": round(float(e08_l9_scores.mean()), 6),
        "l9_wrmsse_e13_raw": round(float(e13_l9_scores.mean()), 6),
        "l9_fold_wrmsse_e13_raw": [round(float(v), 6) for v in e13_l9_scores],
        "nested_lofo_lambdas_e08": lams,
        "clip_bounds": list(clip_bounds),
        "weight_window_days": int(weight_window_days),
        "feature_cols": ds["feature_cols"],
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if base_oof_fingerprint is not None:
        extra_meta["input_oof_fingerprints"] = {"base_e08": str(base_oof_fingerprint)}
    e13_eval_dep_sha = _compute_eval_dependent_sha256("E13", extra_meta)
    if e13_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e13_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E13",
        model_name="mlp_l9_entity_embeddings",
        hypothesis=(
            "PyTorch Residual MLP + Entity Embeddings neo goc origin o cap L9 (Store x Dept) + "
            "Damped Proportional Reconciliation L9->L12 qua Nested LOFO"
        ),
        oof_preds=rec_oof,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        oof_filename="oof_e13_mlp_l9_reconciled.npy",
        meta_filename="e13_mlp_l9_meta.json",
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        l9_weight_window_version=L9_WEIGHT_WINDOW_VERSION,
        context_fingerprints=context_fingerprints,
    )


def _extract_portable_basename(stored_path: str | Path) -> str:
    """Trích tên tệp cuối bất kể chuỗi dùng dấu phân tách Windows (`\\`) hay POSIX (`/`)."""
    normalized = str(stored_path).strip().replace("\\", "/")
    if not normalized or normalized.endswith("/"):
        return ""
    return PurePosixPath(normalized).name


def _resolve_artifact_path(stored_path: str | Path | None, fallback_dir: Path) -> Path | None:
    """Tìm tệp artifact từ đường dẫn tương đối/tuyệt đối hoặc dự phòng trong `fallback_dir`.

    Hỗ trợ xuyên nền tảng Windows <-> Linux/macOS/Colab ngay cả khi tệp JSON cũ lưu đường dẫn
    tuyệt đối Windows (`D:\\...\\file.npy`) hoặc đường dẫn tương đối POSIX (`models/file.npy`).
    Với đường dẫn tương đối, ưu tiên phân giải theo thư mục gốc của `fallback_dir` trước CWD
    để tránh nạp nhầm tệp từ thư mục làm việc hiện hành.
    """
    if not stored_path:
        return None
    raw_str = str(stored_path).strip()
    if not raw_str:
        return None

    norm_str = raw_str.replace("\\", "/")
    is_win_abs = len(norm_str) >= 2 and norm_str[1] == ":"
    is_posix_abs = PurePosixPath(norm_str).is_absolute()
    is_any_abs = is_win_abs or is_posix_abs

    if is_any_abs:
        raw_p = Path(raw_str)
        if raw_p.is_file():
            return raw_p
    else:
        for base_dir in (fallback_dir.parent, fallback_dir.parent.parent):
            rel_candidate = base_dir / PurePosixPath(norm_str)
            if rel_candidate.is_file():
                return rel_candidate

    basename = _extract_portable_basename(raw_str)
    if basename:
        sibling = fallback_dir / basename
        if sibling.is_file():
            return sibling

    if not is_any_abs:
        cwd_candidate = Path(raw_str)
        if cwd_candidate.is_file():
            return cwd_candidate
    return None


def _is_valid_sha256_hex(value: Any) -> bool:
    """Kiểm tra chuỗi có đúng định dạng mã băm SHA-256 64 ký tự hex hay không."""
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


_COLD_START_DIAG_EXP_IDS: frozenset[str] = frozenset({"E10", "E11", "E11-DIR", "E12", "E13"})


def _dispose_optuna_study_storage(study: Any) -> None:
    """Giải phóng kết nối SQLite backend của Optuna study (tránh WinError 32 trên Windows)."""
    if study is None:
        return
    try:
        storage_obj = getattr(study, "_storage", None)
        if storage_obj is None:
            return
        for candidate in (storage_obj, getattr(storage_obj, "_backend", None)):
            if candidate is None:
                continue
            remove_session = getattr(candidate, "remove_session", None)
            if callable(remove_session):
                try:
                    remove_session()
                except Exception:
                    pass
            engine = getattr(candidate, "engine", None)
            if engine is not None:
                try:
                    engine.dispose()
                except Exception:
                    pass
    except Exception:
        pass


def _score_value_matches(raw_val: Any, actual_val: float, tol: float = 1e-4) -> bool:
    """Kiểm tra giá trị điểm số lưu trong metadata hợp lệ (không bool/None/NaN/âm) và khớp OOF."""
    if not is_valid_finite_nonneg_number(raw_val):
        return False
    return abs(float(raw_val) - float(actual_val)) <= tol


def _compute_eval_dependent_sha256(exp_id: str, data: Mapping[str, Any]) -> str | None:
    """PT02-L3-02: Tính checksum cho các trường triển khai/phụ thuộc nhãn của E10, E12, E13.

    Lưu ý bảo mật: Đây là checksum phát hiện hỏng dữ liệu/sửa trực tiếp trường trên đĩa
    khi hash không được tính lại tương ứng; không thay thế xác thực mật mã có khóa bí mật.
    """
    if exp_id == "E10":
        return hash_canonical_json(
            {
                "exp_id": "E10",
                "candidate_names": data.get("candidate_names"),
                "consensus_weights": data.get("consensus_weights"),
                "consensus_cat_scales": data.get("consensus_cat_scales"),
                "in_sample_blend_wrmsse": data.get("in_sample_blend_wrmsse"),
                "bottom_up_lofo_wrmsse_mean": data.get("bottom_up_lofo_wrmsse_mean"),
                "bottom_up_lofo_wrmsse_std": data.get("bottom_up_lofo_wrmsse_std"),
                "bottom_up_fold_wrmsse": data.get("bottom_up_fold_wrmsse"),
                "reconciliation_lofo_wrmsse_mean": data.get("reconciliation_lofo_wrmsse_mean"),
                "reconciliation_fold_wrmsse": data.get("reconciliation_fold_wrmsse"),
            }
        )
    if exp_id in {"E12", "E13"}:
        kp = exp_id.lower()
        return hash_canonical_json(
            {
                "exp_id": exp_id,
                "l9_wrmsse_e08_sum": data.get("l9_wrmsse_e08_sum"),
                f"l9_wrmsse_{kp}_raw": data.get(f"l9_wrmsse_{kp}_raw"),
                f"l9_fold_wrmsse_{kp}_raw": data.get(f"l9_fold_wrmsse_{kp}_raw"),
            }
        )
    return None


def _eval_dependent_fields_mismatch(
    exp_id: str,
    data: Mapping[str, Any],
    n_folds: int,
) -> bool:
    """PT02-L3-02: Kiểm tra toàn vẹn cấu trúc & checksum của trường phụ thuộc nhãn (E10/E12/E13)."""
    expected_sha = _compute_eval_dependent_sha256(exp_id, data)
    if expected_sha is None:
        return False
    stored_sha = data.get("eval_dependent_sha256")
    if not _is_valid_sha256_hex(stored_sha) or stored_sha != expected_sha:
        return True

    if exp_id == "E10":
        cand_names = data.get("candidate_names")
        cw = data.get("consensus_weights")
        cs = data.get("consensus_cat_scales")
        if (
            not isinstance(cand_names, list)
            or not cand_names
            or not isinstance(cw, Mapping)
            or set(cw.keys()) != set(cand_names)
        ):
            return True
        w_vals: list[float] = []
        for k in cand_names:
            if not is_valid_finite_nonneg_number(cw.get(k)):
                return True
            w_vals.append(float(cw[k]))
        if abs(sum(w_vals) - 1.0) > 1e-4:
            return True
        if not isinstance(cs, Mapping) or not cs:
            return True
        for v in cs.values():
            if not is_valid_finite_nonneg_number(v) or float(v) <= 0.0:
                return True
        if not is_valid_finite_nonneg_number(data.get("in_sample_blend_wrmsse")):
            return True
        return False

    if exp_id in {"E12", "E13"}:
        kp = exp_id.lower()
        if not is_valid_finite_nonneg_number(data.get("l9_wrmsse_e08_sum")):
            return True
        if not is_valid_finite_nonneg_number(data.get(f"l9_wrmsse_{kp}_raw")):
            return True
        raw_folds = data.get(f"l9_fold_wrmsse_{kp}_raw")
        if (
            not isinstance(raw_folds, list)
            or len(raw_folds) != n_folds
            or not all(is_valid_finite_nonneg_number(v) for v in raw_folds)
        ):
            return True
        return False

    return False


def _level_wrmsse_mismatch(
    stored_levels: Any,
    actual_levels: Mapping[int, Mapping[int, float]],
    tol: float = 1e-4,
) -> bool:
    """Kiểm tra `fold_level_wrmsse` lưu trong metadata có khớp 12 cấp tính từ OOF thật không."""
    if not isinstance(stored_levels, Mapping) or len(stored_levels) != len(actual_levels):
        return True
    for fold_id, actual_lv in actual_levels.items():
        stored_lv = stored_levels.get(fold_id)
        if stored_lv is None:
            stored_lv = stored_levels.get(str(fold_id))
        if not isinstance(stored_lv, Mapping) or len(stored_lv) != len(actual_lv):
            return True
        for lv_id, act_val in actual_lv.items():
            raw_v = stored_lv.get(lv_id)
            if raw_v is None:
                raw_v = stored_lv.get(str(lv_id))
            if not is_valid_finite_nonneg_number(raw_v):
                return True
            if abs(float(raw_v) - float(act_val)) > tol:
                return True
    return False


def _rescore_cold_start_if_available(
    exp_id: str,
    data: dict[str, Any],
    oof_arr: np.ndarray,
    *,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    day_wm_yr_wk: np.ndarray | None,
    models_dir: Path | None,
) -> None:
    """Tính lại `cold_start_diagnostics` phụ thuộc nhãn cho các mã có chẩn đoán cold-start.

    - Không gắn `cold_start_diagnostics` thừa cho E02..E09 (khớp chạy sạch).
    - Nếu thiếu OOF E00 khi chấm lại, xóa trường cũ để không giữ số đo cũ sau khi đổi nhãn.
    """
    if exp_id not in _COLD_START_DIAG_EXP_IDS:
        data.pop("cold_start_diagnostics", None)
        return
    if day_wm_yr_wk is None or models_dir is None:
        data.pop("cold_start_diagnostics", None)
        return
    e00_p = models_dir / "oof_e00_seasonal_naive_7.npy"
    if not e00_p.is_file():
        data.pop("cold_start_diagnostics", None)
        return
    try:
        ref_oof = np.load(e00_p, allow_pickle=False)
    except Exception:
        data.pop("cold_start_diagnostics", None)
        return
    if ref_oof.shape != oof_arr.shape:
        data.pop("cold_start_diagnostics", None)
        return
    data["cold_start_diagnostics"] = evaluate_cold_start_bound(
        oof_preds=oof_arr,
        baseline_oof=ref_oof,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_wm_yr_wk=day_wm_yr_wk,
        fold_splits=fold_splits,
    )


def _rescore_e10_eval_dependent_fields(
    data: dict[str, Any],
    *,
    oof_arr: np.ndarray,
    candidate_oof_paths: dict[str, Path] | None,
    sales_val_df: pd.DataFrame | None,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    cfg: dict[str, Any] | None,
) -> bool:
    """PT02-L2-03: Tính lại toàn bộ tham số triển khai & điểm thành phần E10 khi đổi nhãn chấm.

    KHÔNG đưa tham số triển khai (`consensus_weights`, `consensus_cat_scales`) ngược vào OOF
    từng fold — chỉ cập nhật tham số triển khai toàn CV, điểm bottom-up/reconciled và chẩn đoán.
    Trả về `False` nếu thiếu bất kỳ đầu vào bắt buộc nào để vô hiệu hóa cache an toàn.
    """
    if candidate_oof_paths is None or sales_val_df is None or cfg is None:
        return False
    cand_names = data.get("candidate_names")
    lofo_weights = data.get("lofo_weights_per_fold")
    if (
        not isinstance(cand_names, list)
        or not cand_names
        or not isinstance(lofo_weights, list)
        or len(lofo_weights) != len(fold_splits)
    ):
        return False
    if list(candidate_oof_paths.keys()) != list(cand_names):
        return False

    n_folds = len(fold_splits)
    n_series, _ = sales_mat.shape
    horizon = len(fold_splits[0]["val_idx"])
    n_models = len(cand_names)

    candidate_oofs: dict[str, np.ndarray] = {}
    for name in cand_names:
        p = candidate_oof_paths[name]
        if not p.is_file():
            return False
        try:
            arr = np.load(p, allow_pickle=False)
        except Exception:
            return False
        if arr.shape != (n_folds, n_series, horizon):
            return False
        candidate_oofs[name] = arr

    ens_cfg = cfg.get("stage4", {}).get("ensemble", {})
    n_random_starts = int(ens_cfg.get("n_random_starts", 40))
    max_opt_iter = int(ens_cfg.get("max_opt_iter", 200))
    check_rec = bool(ens_cfg.get("check_reconciliation", True))
    cal_lo, cal_hi = (float(x) for x in ens_cfg.get("calibration_bounds", [0.90, 1.10]))
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))

    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator,
        sales_mat,
        price_mat,
        list(fold_splits),
        weight_window_days=weight_window_days,
    )
    agg_cands_per_fold: list[list[np.ndarray]] = []
    masked_cands_per_fold: list[list[np.ndarray]] = []
    for f_pos, sp in enumerate(fold_splits):
        val_prices = price_mat[:, sp["val_idx"]]
        fold_masked: list[np.ndarray] = []
        fold_aggs: list[np.ndarray] = []
        for name in cand_names:
            pred_2d = apply_causal_release_zero_mask(
                candidate_oofs[name][f_pos].astype(np.float64),
                val_prices,
            )
            fold_masked.append(pred_2d)
            fold_aggs.append(np.asarray(evaluator.agg_matrix @ pred_2d, dtype=np.float64))
        masked_cands_per_fold.append(fold_masked)
        agg_cands_per_fold.append(fold_aggs)

    # 1. Tính lại điểm thành phần bottom-up trên từng fold từ đúng `lofo_weights_per_fold` quá khứ.
    bu_fold_wrmsse: list[float] = []
    bu_level_wrmsse: dict[int, dict[int, float]] = {}
    oof_blend_bu = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    for f_pos, sp in enumerate(fold_splits):
        w_fold = np.asarray(lofo_weights[f_pos], dtype=np.float64)
        if w_fold.shape != (n_models,):
            return False
        pred_2d = np.zeros((n_series, horizon), dtype=np.float64)
        for k in range(n_models):
            if w_fold[k] != 0.0:
                pred_2d += w_fold[k] * masked_cands_per_fold[f_pos][k]
        pred_2d = apply_causal_release_zero_mask(pred_2d, price_mat[:, sp["val_idx"]])
        oof_blend_bu[f_pos] = pred_2d.astype(np.float32)
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        bu_fold_wrmsse.append(float(ev["wrmsse"]))
        bu_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    # 2. Tối ưu lại trọng số đồng thuận toàn CV (CHỈ cho triển khai sau CV).
    canonical_all_pos = canonical_all_fold_positions(fold_splits)
    consensus_w, in_sample_blend_wrmsse = optimize_wrmsse_blend_weights(
        agg_cands_per_fold,
        fold_contexts,
        train_fold_positions=canonical_all_pos,
        seed=derive_stable_fold_seed(seed, "E10", -1, "consensus"),
        n_random_starts=n_random_starts,
        max_iter=max_opt_iter,
    )

    cat_labels = sorted(sales_val_df["cat_id"].astype(str).unique().tolist())
    cat_masks = [(sales_val_df["cat_id"].astype(str).to_numpy() == c) for c in cat_labels]
    consensus_cat_scales = {c: 1.0 for c in cat_labels}
    rec_fold_wrmsse = list(bu_fold_wrmsse)

    if check_rec and len(cat_labels) >= 1:
        lofo_cat_scales = data.get("lofo_cat_scales_per_fold")
        if not isinstance(lofo_cat_scales, list) or len(lofo_cat_scales) != n_folds:
            return False
        rec_fold_wrmsse = []
        for f_pos, sp in enumerate(fold_splits):
            sc_map = lofo_cat_scales[f_pos]
            if not isinstance(sc_map, dict):
                return False
            pred_rec = oof_blend_bu[f_pos].astype(np.float64).copy()
            for c_label, cmask in zip(cat_labels, cat_masks):
                pred_rec[cmask, :] *= float(sc_map.get(c_label, 1.0))
            pred_rec = apply_causal_release_zero_mask(pred_rec, price_mat[:, sp["val_idx"]])
            ev_rec = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=pred_rec,
                weight_window_days=weight_window_days,
            )
            rec_fold_wrmsse.append(float(ev_rec["wrmsse"]))

        # Tối ưu lại hệ số ngành hàng đồng thuận khớp trực tiếp `consensus_w` (chỉ triển khai).
        blended_parts: dict[int, list[np.ndarray]] = {}
        for fp in canonical_all_pos:
            parts_fp: list[np.ndarray] = []
            for cmask in cat_masks:
                acc = np.zeros_like(agg_cands_per_fold[fp][0])
                for k in range(n_models):
                    wk = float(consensus_w[k])
                    if wk != 0.0:
                        acc += wk * np.asarray(
                            evaluator.agg_matrix
                            @ np.where(cmask[:, None], masked_cands_per_fold[fp][k], 0.0),
                            dtype=np.float64,
                        )
                parts_fp.append(acc)
            blended_parts[fp] = parts_fp

        def _obj_cons(scales: np.ndarray) -> float:
            tot = 0.0
            for fp in canonical_all_pos:
                agg_s = np.zeros_like(blended_parts[fp][0])
                for c_i in range(len(cat_labels)):
                    agg_s += scales[c_i] * blended_parts[fp][c_i]
                tot += _eval_agg_pred_wrmsse(agg_s, fold_contexts[fp])
            return tot / float(len(canonical_all_pos))

        ones = np.ones(len(cat_labels), dtype=np.float64)
        res_opt = minimize(
            _obj_cons,
            ones,
            method="L-BFGS-B",
            bounds=[(cal_lo, cal_hi)] * len(cat_labels),
        )
        full_scales = np.clip(res_opt.x, cal_lo, cal_hi)
        consensus_cat_scales = {c: float(full_scales[i]) for i, c in enumerate(cat_labels)}

    data["consensus_weights"] = {n: float(w) for n, w in zip(cand_names, consensus_w)}
    data["consensus_cat_scales"] = consensus_cat_scales
    data["in_sample_blend_wrmsse"] = float(in_sample_blend_wrmsse)
    data["bottom_up_lofo_wrmsse_mean"] = float(np.mean(bu_fold_wrmsse))
    data["bottom_up_lofo_wrmsse_std"] = float(np.std(bu_fold_wrmsse))
    data["bottom_up_fold_wrmsse"] = [float(v) for v in bu_fold_wrmsse]
    data["reconciliation_lofo_wrmsse_mean"] = float(np.mean(rec_fold_wrmsse))
    data["reconciliation_fold_wrmsse"] = [float(v) for v in rec_fold_wrmsse]
    e10_dep_sha = _compute_eval_dependent_sha256("E10", data)
    if e10_dep_sha is not None:
        data["eval_dependent_sha256"] = e10_dep_sha
    return True


def _rescore_l9_eval_dependent_fields(
    exp_id: str,
    data: dict[str, Any],
    *,
    meta_path: Path,
    base_e08_oof_path: Path | None,
    sales_val_df: pd.DataFrame | None,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
) -> bool:
    """PT02-L2-03: Tính lại điểm L9 thô (`l9_wrmsse_e12_raw`/`e13_raw`, `e08_sum`) khi đổi nhãn."""
    if base_e08_oof_path is None or not base_e08_oof_path.is_file() or sales_val_df is None:
        return False
    raw_p = _resolve_artifact_path(data.get("raw_oof_path"), meta_path.parent)
    if raw_p is None or not raw_p.is_file():
        return False
    try:
        raw_l9 = np.load(raw_p, allow_pickle=False).astype(np.float64)
        base_f64 = np.load(base_e08_oof_path, allow_pickle=False).astype(np.float64)
    except Exception:
        return False

    l9_meta, group_codes = _build_l9_metadata(sales_val_df)
    n_g = len(l9_meta)
    n_folds = len(fold_splits)
    horizon = len(fold_splits[0]["val_idx"])
    if raw_l9.shape != (n_folds, n_g, horizon) or base_f64.shape != (
        n_folds,
        sales_mat.shape[0],
        horizon,
    ):
        return False

    sales_l9, _, _ = _aggregate_l9_matrices(sales_mat, price_mat, group_codes, n_groups=n_g)
    sku_ids = (
        sales_val_df["id"].astype(str).tolist()
        if "id" in sales_val_df.columns
        else [f"sku_{i}" for i in range(len(sales_val_df))]
    )
    folds_l9_ctx: list[dict[str, Any]] = []
    val_indices: list[np.ndarray] = []
    for sp in fold_splits:
        tr_idx_arr = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx_arr = np.asarray(sp["val_idx"], dtype=np.int64)
        full_w_days = tr_idx_arr[-min(weight_window_days, len(tr_idx_arr)) :]
        group_weights, _ = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            full_w_days,
            fold_id=int(sp["fold"]),
            window_label="full_train_weights",
            sku_ids=sku_ids,
        )
        scales_g = compute_rmsse_denominators_2d(sales_l9[:, tr_idx_arr])
        val_indices.append(va_idx_arr)
        folds_l9_ctx.append(
            {
                "group_scales": scales_g,
                "group_weights": group_weights,
            }
        )
    ds_eval = {"folds": folds_l9_ctx, "val_indices": val_indices}

    base_l9 = np.stack(
        [
            np.vstack([base_f64[f, group_codes == g].sum(axis=0) for g in range(n_g)])
            for f in range(n_folds)
        ]
    )
    e08_l9_scores = score_l9_wrmsse(base_l9, sales_l9, ds_eval)
    raw_l9_scores = score_l9_wrmsse(raw_l9, sales_l9, ds_eval)

    data["l9_wrmsse_e08_sum"] = round(float(e08_l9_scores.mean()), 6)
    key_prefix = exp_id.lower()
    data[f"l9_wrmsse_{key_prefix}_raw"] = round(float(raw_l9_scores.mean()), 6)
    data[f"l9_fold_wrmsse_{key_prefix}_raw"] = [round(float(v), 6) for v in raw_l9_scores]
    l9_dep_sha = _compute_eval_dependent_sha256(exp_id, data)
    if l9_dep_sha is not None:
        data["eval_dependent_sha256"] = l9_dep_sha
    return True


def _rebuild_rescored_notes(exp_id: str, data: dict[str, Any]) -> str:
    """Tạo lại chuỗi `notes` sạch theo đúng điểm số mới sau khi chấm lại (tránh lưu số cũ)."""
    folds_fmt = [round(float(v), 4) for v in data.get("fold_wrmsse", [])]
    delta_val = data.get("delta_wrmsse")
    delta_str = f"{float(delta_val):+.4f}" if delta_val is not None else "n/a"
    cs_diag = data.get("cold_start_diagnostics")
    cs_tag = (
        f"; cold_start_max_ratio={cs_diag['max_cold_recent_ratio']:.4f}/"
        f"{cs_diag['max_unseen_in_train_ratio']:.4f} "
        f"({'PASS' if cs_diag['cold_start_ok'] else 'FAIL'}<=1.25x)"
        if isinstance(cs_diag, dict)
        and "max_cold_recent_ratio" in cs_diag
        and "max_unseen_in_train_ratio" in cs_diag
        and "cold_start_ok" in cs_diag
        else ""
    )

    if exp_id == "E10":
        cand_names = data.get("candidate_names", [])
        cons_w = data.get("consensus_weights", {})
        if isinstance(cons_w, dict):
            weights_str = ", ".join(
                f"{n}={float(cons_w.get(n, 0.0)):.3f}" for n in cand_names
            )
        else:
            weights_str = ", ".join(f"{n}={float(w):.3f}" for n, w in zip(cand_names, cons_w))
        rec_used = bool(data.get("reconciliation_applied", False))
        bu_mean = float(
            data.get("bottom_up_lofo_wrmsse_mean", data.get("val_wrmsse_mean", 0.0))
        )
        rec_mean = float(data.get("reconciliation_lofo_wrmsse_mean", bu_mean))
        in_sample = float(data.get("in_sample_blend_wrmsse", data.get("val_wrmsse_mean", 0.0)))
        rec_tag = (
            f"Cat-Scale Reconciliation KEPT (strict LOFO {bu_mean:.4f}->{rec_mean:.4f})"
            if rec_used
            else (
                f"Pure Bottom-Up KEPT (strict Cat-Scale Rec LOFO {rec_mean:.4f} "
                f"vs BU {bu_mean:.4f})"
            )
        )
        return (
            f"Strict Temporal OOF Blend (n_candidates={len(cand_names)}; {weights_str}); "
            f"{rec_tag}{cs_tag}; in_sample_wrmsse={in_sample:.4f}; "
            f"delta_vs_best_single={delta_str}; folds={folds_fmt}"
        )

    if exp_id == "E12":
        raw_s = float(data.get("l9_wrmsse_e12_raw", 0.0))
        e08_s = float(data.get("l9_wrmsse_e08_sum", 0.0))
        lams = data.get("nested_lofo_lambdas_e08", [])
        clip_b = data.get("clip_bounds", [])
        return (
            f"L9 LightGBM Tweedie (raw L9 WRMSSE={raw_s:.4f} vs E08-sum={e08_s:.4f}); "
            f"Nested LOFO lambdas={lams}; clip={clip_b}; "
            f"delta_vs_ref={delta_str}{cs_tag}; folds={folds_fmt}"
        )

    if exp_id == "E13":
        raw_s = float(data.get("l9_wrmsse_e13_raw", 0.0))
        e08_s = float(data.get("l9_wrmsse_e08_sum", 0.0))
        gpu_name = data.get("gpu_name", "cpu")
        param_count = data.get("param_count", 0)
        peak_vram = float(data.get("peak_vram_mb", 0.0))
        lams = data.get("nested_lofo_lambdas_e08", [])
        clip_b = data.get("clip_bounds", [])
        return (
            f"PyTorch MLP+EntityEmb L9 ({gpu_name}, params={param_count}, "
            f"vram={peak_vram:.1f}MB, raw L9 WRMSSE={raw_s:.4f} vs E08-sum={e08_s:.4f}); "
            f"Nested LOFO lambdas={lams}; clip={clip_b}; "
            f"delta_vs_ref={delta_str}{cs_tag}; folds={folds_fmt}"
        )

    # Với các mô hình đơn (E01..E09, E11, E11-DIR): cập nhật `folds=[...]`, `delta_vs_ref=...`
    # và `cold_start_max_ratio=...` (nếu có) khớp định dạng chạy sạch.
    old_notes = str(data.get("notes", ""))
    if " | refreshed: " in old_notes:
        old_notes = old_notes.split(" | refreshed: ", 1)[0]
    import re

    old_notes = re.sub(r"folds=\[[^\]]*\]", f"folds={folds_fmt}", old_notes)
    if delta_val is not None:
        old_notes = re.sub(
            r"delta_vs_ref=[+-]?\d+(?:\.\d+)?", f"delta_vs_ref={delta_str}", old_notes
        )
    if exp_id in {"E11", "E11-DIR"}:
        if isinstance(cs_diag, dict):
            max_rec = cs_diag.get("max_cold_recent_ratio")
            max_uns = cs_diag.get("max_unseen_in_train_ratio")
            cs_status = "PASS<=1.25x" if cs_diag.get("cold_start_ok") else "FAIL>1.25x"
            max_rec_s = f"{float(max_rec):.4f}" if max_rec is not None else "N/A"
            max_uns_s = f"{float(max_uns):.4f}" if max_uns is not None else "N/A"
            cs_note_new = f"cold_start_max_ratio={max_rec_s}/{max_uns_s} ({cs_status}), "
            if re.search(r"cold_start_max_ratio=[^,]*,\s*", old_notes):
                old_notes = re.sub(
                    r"cold_start_max_ratio=[^,]*,\s*", cs_note_new, old_notes
                )
            elif "folds=" in old_notes:
                old_notes = old_notes.replace("folds=", f"{cs_note_new}folds=", 1)
        else:
            old_notes = re.sub(r"cold_start_max_ratio=[^,]*,\s*", "", old_notes)
    if not old_notes:
        old_notes = f"delta_vs_ref={delta_str}; folds={folds_fmt}"
    return old_notes


def _try_load_cached_meta(
    meta_path: Path,
    *,
    expected_metric_version: str = WRMSSE_METRIC_VERSION,
    expected_cv_protocol_version: str = TEMPORAL_CV_PROTOCOL_VERSION,
    price_mat: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    require_release_zero_compliance: bool = False,
    require_reconciliation_version: bool = False,
    require_cv_protocol_version: bool = False,
    require_ensemble_selection_version: bool = False,
    require_l9_weight_window_version: bool = False,
    require_oof_fingerprint: bool = False,
    expected_input_fingerprints: dict[str, str] | None = None,
    expected_candidate_names: Sequence[str] | None = None,
    require_raw_oof_fingerprint: bool = False,
    expected_exp_id: str | None = None,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_selection_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    evaluator: M5HierarchyMatrixEvaluator | None = None,
    sales_mat: np.ndarray | None = None,
    weight_window_days: int = M5_FORECAST_HORIZON,
    rescore_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Đọc lại kết quả thí nghiệm đã lưu nếu phiên bản, ngữ cảnh, schema & SHA-256 OOF khớp."""
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    # PT02-L1-11: Kiểm tra schema, định danh và tính hợp lệ/nhất quán điểm trước mọi thao tác.
    n_folds_expected = len(fold_splits) if fold_splits is not None else None
    meta_ok, _ = validate_experiment_metadata(
        data,
        expected_exp_id=expected_exp_id,
        expected_model_name=expected_model_name,
        n_folds=n_folds_expected,
    )
    if not meta_ok:
        return None

    # Chặn dùng lại kết quả cũ thiếu hoặc khác phiên bản công thức WRMSSE.
    if data.get("metric_version") != expected_metric_version:
        return None

    if (
        require_cv_protocol_version
        and data.get("cv_protocol_version") != expected_cv_protocol_version
    ):
        return None

    if (
        require_ensemble_selection_version
        and data.get("ensemble_selection_version") != ENSEMBLE_SELECTION_VERSION
    ):
        return None

    if (
        require_l9_weight_window_version
        and data.get("l9_weight_window_version") != L9_WEIGHT_WINDOW_VERSION
    ):
        return None

    # PT02-L2-02: Xác minh phiên bản khóa và fingerprint ngữ cảnh fit + selection.
    if expected_fit_context_sha256 is not None:
        if data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
            return None
        if data.get("fit_context_sha256") != expected_fit_context_sha256:
            return None
    if expected_selection_context_sha256 is not None:
        if data.get("selection_context_sha256") != expected_selection_context_sha256:
            return None

    feat_spec = data.get("feature_spec") or {}
    need_sz_check = bool(
        require_release_zero_compliance or feat_spec.get("filter_structural_zeros")
    )
    if need_sz_check and data.get("structural_zero_version") != STRUCTURAL_ZERO_RULE_VERSION:
        return None

    if (
        require_reconciliation_version
        and data.get("reconciliation_version") != RECONCILIATION_VERSION
    ):
        return None

    oof_p = _resolve_artifact_path(data.get("oof_path"), meta_path.parent)
    if oof_p is None:
        return None

    # Kiểm tra tính toàn vẹn nội dung OOF đầu ra bằng SHA-256 (theo từng khối 1 MB).
    stored_oof_sha = data.get("oof_sha256")
    if require_oof_fingerprint and not _is_valid_sha256_hex(stored_oof_sha):
        return None
    actual_oof_sha: str | None = None
    if stored_oof_sha is not None:
        if not _is_valid_sha256_hex(stored_oof_sha):
            return None
        try:
            actual_oof_sha = compute_file_sha256(oof_p)
        except OSError:
            return None
        if actual_oof_sha != stored_oof_sha:
            return None

    # Kiểm tra SHA-256 của fallback OOF (nếu metadata có khai báo).
    stored_fb_sha = data.get("fallback_oof_sha256")
    if stored_fb_sha is not None:
        if not _is_valid_sha256_hex(stored_fb_sha):
            return None
        fb_p = _resolve_artifact_path(data.get("fallback_oof_path"), meta_path.parent)
        if fb_p is None:
            return None
        try:
            if compute_file_sha256(fb_p) != stored_fb_sha:
                return None
        except OSError:
            return None

    # Kiểm tra SHA-256 và tính hợp lệ của raw L9 OOF (E12, E13).
    stored_raw_sha = data.get("raw_oof_sha256")
    if require_raw_oof_fingerprint or stored_raw_sha is not None:
        raw_p = _resolve_artifact_path(data.get("raw_oof_path"), meta_path.parent)
        if raw_p is None:
            return None
        if not _is_valid_sha256_hex(stored_raw_sha):
            return None
        try:
            if compute_file_sha256(raw_p) != stored_raw_sha:
                return None
            raw_arr = np.load(raw_p, allow_pickle=False)
        except Exception:
            return None
        raw_ok, _ = validate_oof_array(raw_arr, require_non_negative=True)
        if not raw_ok:
            return None

    # Kiểm tra fingerprint các OOF đầu vào phụ thuộc (vd. E08 -> E10/E12/E13, các ứng viên E10).
    if expected_input_fingerprints is not None:
        stored_inputs = data.get("input_oof_fingerprints")
        if not isinstance(stored_inputs, dict):
            return None
        if set(stored_inputs.keys()) != set(expected_input_fingerprints.keys()):
            return None
        for dep_key, expected_sha in expected_input_fingerprints.items():
            stored_dep_sha = stored_inputs.get(dep_key)
            if not _is_valid_sha256_hex(stored_dep_sha) or stored_dep_sha != expected_sha:
                return None

    # Kiểm tra danh sách ứng viên thực tế của ensemble (E10).
    if expected_candidate_names is not None:
        stored_cands = data.get("candidate_names")
        if not isinstance(stored_cands, list) or list(stored_cands) != list(
            expected_candidate_names
        ):
            return None

    # Kiểm tra tính toàn vẹn OOF (hữu hạn, không âm, kích thước và tuân thủ structural zeros).
    try:
        oof_arr = np.load(oof_p, allow_pickle=False)
    except Exception:
        return None
    expected_shape: tuple[int, int, int] | None = None
    if price_mat is not None and fold_splits is not None and len(fold_splits) > 0:
        expected_shape = (len(fold_splits), int(price_mat.shape[0]), len(fold_splits[0]["val_idx"]))
    oof_ok, _ = validate_oof_array(
        oof_arr,
        expected_shape=expected_shape,
        require_non_negative=True,
    )
    if not oof_ok:
        return None
    if price_mat is not None and fold_splits is not None:
        try:
            audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
        except ValueError:
            return None
        if need_sz_check and not audit["compliant"]:
            return None
        data["oof_release_zero_audit"] = audit

    # PT02-L2-03 & PT02-L2-04: Luôn xác minh điểm lưu trong metadata khớp với OOF đã xác thực.
    # Khi `eval_context_sha256` thay đổi HOẶC điểm lưu trong metadata lệch OOF thật, tính lại
    # đầy đủ điểm fold, 12 cấp, tham số triển khai E10, điểm L9 thô E12/E13, cold-start & ghi chú;
    # chỉ cập nhật `eval_context_sha256` sau khi mọi tính toán đều thành công.
    eval_rescored = False
    eval_ctx_changed = (
        expected_eval_context_sha256 is not None
        and data.get("eval_context_sha256") != expected_eval_context_sha256
    )
    if (
        evaluator is not None
        and sales_mat is not None
        and price_mat is not None
        and fold_splits is not None
    ):
        actual_fold_scores: list[float] = []
        actual_level_scores: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=oof_arr[f_pos].astype(np.float64),
                weight_window_days=weight_window_days,
            )
            actual_fold_scores.append(float(ev["wrmsse"]))
            actual_level_scores[int(sp["fold"])] = ev["level_wrmsse"]
        actual_mean = float(np.mean(actual_fold_scores))
        actual_std = float(np.std(actual_fold_scores))

        exp_key = str(expected_exp_id or data.get("exp_id", ""))
        stored_folds = data.get("fold_wrmsse")
        score_mismatch = (
            not isinstance(stored_folds, list)
            or len(stored_folds) != len(actual_fold_scores)
            or any(
                not _score_value_matches(sf, af)
                for sf, af in zip(stored_folds, actual_fold_scores)
            )
            or not _score_value_matches(data.get("val_wrmsse_mean"), actual_mean)
            or not _score_value_matches(data.get("val_wrmsse_std"), actual_std)
            or _level_wrmsse_mismatch(data.get("fold_level_wrmsse"), actual_level_scores)
            or _eval_dependent_fields_mismatch(exp_key, data, len(fold_splits))
        )
        if eval_ctx_changed or score_mismatch:
            rc = rescore_context or {}
            if exp_key == "E10":
                ok_e10 = _rescore_e10_eval_dependent_fields(
                    data,
                    oof_arr=oof_arr,
                    candidate_oof_paths=rc.get("candidate_oof_paths"),
                    sales_val_df=rc.get("sales_val_df"),
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    evaluator=evaluator,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                    cfg=rc.get("cfg"),
                )
                if not ok_e10:
                    return None
            elif exp_key in {"E12", "E13"}:
                ok_l9 = _rescore_l9_eval_dependent_fields(
                    exp_key,
                    data,
                    meta_path=meta_path,
                    base_e08_oof_path=rc.get("base_e08_oof_path"),
                    sales_val_df=rc.get("sales_val_df"),
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                )
                if not ok_l9:
                    return None

            _rescore_cold_start_if_available(
                exp_key,
                data,
                oof_arr,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                day_wm_yr_wk=rc.get("day_wm_yr_wk"),
                models_dir=rc.get("models_dir", meta_path.parent),
            )
            data["fold_wrmsse"] = actual_fold_scores
            data["fold_level_wrmsse"] = actual_level_scores
            data["val_wrmsse_mean"] = actual_mean
            data["val_wrmsse_std"] = actual_std
            data["notes"] = _rebuild_rescored_notes(exp_key, data)
            if expected_eval_context_sha256 is not None:
                data["eval_context_sha256"] = expected_eval_context_sha256
            eval_rescored = True
    else:
        if eval_ctx_changed:
            return None
        # PT02-L3-02: Khi không có evaluator để chấm lại từ OOF, tuyệt đối không âm thầm
        # chấp nhận metadata thiếu/None std, thiếu/None fold_level_wrmsse hoặc lệch checksum.
        exp_key = str(expected_exp_id or data.get("exp_id", ""))
        if ("val_wrmsse_std" in data and data.get("val_wrmsse_std") is None) or (
            "fold_level_wrmsse" in data and data.get("fold_level_wrmsse") is None
        ):
            return None
        strict_eval_meta = (
            data.get("context_fingerprint_version") == CONTEXT_FINGERPRINT_VERSION
            or expected_eval_context_sha256 is not None
            or require_cv_protocol_version
        )
        if strict_eval_meta:
            if not is_valid_finite_nonneg_number(data.get("val_wrmsse_std")):
                return None
            stored_levels = data.get("fold_level_wrmsse")
            if not isinstance(stored_levels, Mapping) or len(stored_levels) == 0:
                return None
            exp_fold_cnt = (
                len(fold_splits)
                if fold_splits is not None
                else (
                    len(data["fold_wrmsse"])
                    if isinstance(data.get("fold_wrmsse"), list)
                    else None
                )
            )
            if exp_fold_cnt is not None and len(stored_levels) != exp_fold_cnt:
                return None
            for lv_map in stored_levels.values():
                if not isinstance(lv_map, Mapping) or len(lv_map) != len(M5_HIERARCHY_LEVEL_COLS):
                    return None
                for lv_id in range(1, len(M5_HIERARCHY_LEVEL_COLS) + 1):
                    raw_v = lv_map.get(lv_id)
                    if raw_v is None:
                        raw_v = lv_map.get(str(lv_id))
                    if not is_valid_finite_nonneg_number(raw_v):
                        return None
        if strict_eval_meta or "eval_dependent_sha256" in data:
            n_folds_chk = (
                len(fold_splits)
                if fold_splits is not None
                else (
                    len(data["fold_wrmsse"])
                    if isinstance(data.get("fold_wrmsse"), list)
                    else int(oof_arr.shape[0])
                )
            )
            if _eval_dependent_fields_mismatch(exp_key, data, n_folds_chk):
                return None

    data["_eval_rescored"] = eval_rescored
    data["oof_path"] = str(oof_p)
    data["meta_path"] = str(meta_path)
    if actual_oof_sha is not None:
        data["oof_sha256"] = actual_oof_sha
    for opt_key in ("fallback_oof_path", "optuna_study_path", "raw_oof_path"):
        if opt_key in data and data[opt_key]:
            resolved_opt = _resolve_artifact_path(data[opt_key], meta_path.parent)
            if resolved_opt is not None:
                data[opt_key] = str(resolved_opt)
    if isinstance(data.get("model_files"), list):
        resolved_models: list[str] = []
        for mf in data["model_files"]:
            resolved_mf = _resolve_artifact_path(mf, meta_path.parent)
            resolved_models.append(str(resolved_mf) if resolved_mf is not None else str(mf))
        data["model_files"] = resolved_models
    return data


def _validate_and_load_e01_oof(
    oof_p: Path,
    sales_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Nạp và kiểm tra tính hợp lệ của mảng OOF E01 (3D, hữu hạn, khớp fold/SKU/horizon)."""
    try:
        oof_arr = np.load(oof_p, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"Failed to load E01 OOF array at {oof_p}: {exc}") from exc
    if (
        not isinstance(oof_arr, np.ndarray)
        or not np.issubdtype(oof_arr.dtype, np.number)
        or np.issubdtype(oof_arr.dtype, np.complexfloating)
        or oof_arr.ndim != 3
        or oof_arr.shape[0] != len(fold_splits)
        or oof_arr.shape[1] != sales_mat.shape[0]
        or not all(oof_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
        or not np.isfinite(oof_arr).all()
        or bool(np.any(oof_arr < 0.0))
    ):
        raise ValueError(
            f"Invalid E01 OOF array at {oof_p}: "
            f"shape={getattr(oof_arr, 'shape', None)}, dtype={getattr(oof_arr, 'dtype', None)}"
        )
    return oof_arr


def _parse_valid_e01_wrmsse_score(raw_val: Any, meta_path: Path) -> float:
    """Xác nhận giá trị `val_wrmsse_mean` của E01 là số thực hữu hạn không âm."""
    if raw_val is None or isinstance(raw_val, bool):
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}")
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}") from exc
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}")
    return val


def _rescore_e01_details_from_oof(
    oof_arr: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    meta_path: Path,
) -> tuple[float, float, list[float], dict[int, dict[int, float]]]:
    """Chấm lại đầy đủ điểm từng fold, 12 cấp, mean & std cho E01 từ OOF đã xác minh."""
    rescored: list[float] = []
    level_scores: dict[int, dict[int, float]] = {}
    for f_pos, sp in enumerate(fold_splits):
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=oof_arr[f_pos].astype(np.float64),
            weight_window_days=weight_window_days,
        )
        rescored.append(float(ev["wrmsse"]))
        level_scores[int(sp["fold"])] = ev["level_wrmsse"]
    mean_val = _parse_valid_e01_wrmsse_score(float(np.mean(rescored)), meta_path)
    std_val = _parse_valid_e01_wrmsse_score(float(np.std(rescored)), meta_path)
    return mean_val, std_val, rescored, level_scores


def _rescore_e01_from_oof(
    oof_arr: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    meta_path: Path,
) -> float:
    """Chấm lại WRMSSE v2 cho E01 từ OOF hợp lệ (không áp structural-zero mask)."""
    mean_val, _, _, _ = _rescore_e01_details_from_oof(
        oof_arr=oof_arr,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        meta_path=meta_path,
    )
    return mean_val


def _resolve_verified_e00_reference(
    models_dir: Path,
    *,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    paths: M5Paths | None = None,
    update_e00_artifacts: bool = False,
) -> dict[str, Any] | None:
    """PT02-L3-01: Xác minh provenance/OOF của E00 và chấm lại theo nhãn hiện hành nếu hợp lệ.

    Trả về dict chứa điểm E00 đã xác minh trong ngữ cảnh hiện hành, hoặc `None` nếu E00 thiếu,
    hỏng, thiếu bằng chứng provenance, lệch ngữ cảnh/lịch fold/SKU hoặc OOF không hợp lệ.
    """
    e00_meta_path = models_dir / "e00_seasonal_naive_meta.json"
    if not e00_meta_path.is_file():
        return None
    try:
        with e00_meta_path.open("r", encoding="utf-8") as fh:
            e00_data = json.load(fh)
    except Exception:
        return None
    if not isinstance(e00_data, dict):
        return None
    if str(e00_data.get("exp_id")) != "E00":
        return None
    if e00_data.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION:
        return None
    if e00_data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
        return None
    if e00_data.get("sku_order_sha256") != evaluator.sku_order_sha256:
        return None
    if e00_data.get("hierarchy_sha256") != evaluator.hierarchy_sha256:
        return None

    try:
        seasonality = validate_positive_int_config(e00_data.get("seasonality"), "seasonality")
    except ValueError:
        return None
    clip_min_raw = e00_data.get("clip_min", 0.0)
    if isinstance(clip_min_raw, (bool, np.bool_)):
        return None
    try:
        clip_min = float(clip_min_raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(clip_min):
        return None

    expected_ctx = _compute_e00_context_fingerprints(
        evaluator,
        sales_mat,
        price_mat,
        fold_splits,
        seasonality=seasonality,
        clip_min=clip_min,
        weight_window_days=weight_window_days,
    )
    if e00_data.get("fit_context_sha256") != expected_ctx["fit_context_sha256"]:
        return None

    e00_oof_p = _resolve_artifact_path(e00_data.get("oof_path"), e00_meta_path.parent)
    stored_sha = e00_data.get("oof_sha256")
    if (
        e00_oof_p is None
        or not _is_valid_sha256_hex(stored_sha)
        or compute_file_sha256(e00_oof_p) != stored_sha
    ):
        return None

    try:
        e00_oof_arr = _validate_and_load_e01_oof(e00_oof_p, sales_mat, fold_splits)
        e00_mean, e00_std, e00_folds, e00_levels = _rescore_e01_details_from_oof(
            oof_arr=e00_oof_arr,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            weight_window_days=weight_window_days,
            meta_path=e00_meta_path,
        )
    except ValueError:
        return None

    e00_needs_update = (
        e00_data.get("eval_context_sha256") != expected_ctx["eval_context_sha256"]
        or not _score_value_matches(e00_data.get("val_wrmsse_mean"), e00_mean)
        or not _score_value_matches(e00_data.get("val_wrmsse_std"), e00_std)
        or not isinstance(e00_data.get("fold_wrmsse"), list)
        or len(e00_data["fold_wrmsse"]) != len(e00_folds)
        or any(
            not _score_value_matches(sf, af)
            for sf, af in zip(e00_data["fold_wrmsse"], e00_folds)
        )
        or _level_wrmsse_mismatch(e00_data.get("fold_level_wrmsse"), e00_levels)
    )
    if e00_needs_update:
        e00_data["val_wrmsse_mean"] = e00_mean
        e00_data["val_wrmsse_std"] = e00_std
        e00_data["fold_wrmsse"] = e00_folds
        e00_data["fold_level_wrmsse"] = e00_levels
        e00_data["weight_window_days"] = int(weight_window_days)
        e00_data["eval_context_sha256"] = expected_ctx["eval_context_sha256"]
        # Đồng bộ điểm fallback (s=28) nếu có OOF fallback hợp lệ; tránh giữ điểm cũ.
        fb_rescored_tag = ""
        fb_oof_p = _resolve_artifact_path(e00_data.get("fallback_oof_path"), e00_meta_path.parent)
        fb_stored_sha = e00_data.get("fallback_oof_sha256")
        if (
            fb_oof_p is not None
            and _is_valid_sha256_hex(fb_stored_sha)
            and compute_file_sha256(fb_oof_p) == fb_stored_sha
        ):
            try:
                fb_oof_arr = _validate_and_load_e01_oof(fb_oof_p, sales_mat, fold_splits)
                fb_mean, fb_std, fb_folds, _ = _rescore_e01_details_from_oof(
                    oof_arr=fb_oof_arr,
                    evaluator=evaluator,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                    meta_path=e00_meta_path,
                )
                e00_data["fallback_val_wrmsse_mean"] = fb_mean
                e00_data["fallback_val_wrmsse_std"] = fb_std
                e00_data["fallback_fold_wrmsse"] = fb_folds
                fb_rescored_tag = f" WRMSSE={fb_mean:.6f}+/-{fb_std:.6f}"
            except ValueError:
                e00_data.pop("fallback_val_wrmsse_mean", None)
                e00_data.pop("fallback_val_wrmsse_std", None)
                e00_data.pop("fallback_fold_wrmsse", None)
        else:
            e00_data.pop("fallback_val_wrmsse_mean", None)
            e00_data.pop("fallback_val_wrmsse_std", None)
            e00_data.pop("fallback_fold_wrmsse", None)
        if update_e00_artifacts and paths is not None:
            try:
                e00_meta_path.resolve().relative_to(paths.models_dir.resolve())
                _atomic_write_json(
                    e00_meta_path, _prepare_portable_meta_payload(e00_data, paths.root)
                )
            except ValueError:
                pass
            fb_s = e00_data.get("fallback_seasonality", 28)
            e00_notes = (
                f"Tier-1 Non-ML Proxy (s={seasonality}); ref s={fb_s}{fb_rescored_tag}; "
                f"folds={[round(v, 4) for v in e00_folds]}"
            )
            e00_rec = ExperimentRecord(
                exp_id="E00",
                hypothesis=(
                    f"San toi thieu Tier-1: lap chu ky {seasonality} ngay gan nhat "
                    "(SeasonalNaiveBaseline tren 5 folds co dinh)"
                ),
                model_name=str(e00_data.get("model_name", f"seasonal_naive_{seasonality}")),
                val_wrmsse_mean=e00_mean,
                val_wrmsse_std=e00_std,
                train_time_sec=float(e00_data.get("train_time_sec", 0.0)),
                peak_ram_mb=float(e00_data.get("peak_ram_mb", 0.0)),
                decision="baseline",
                notes=e00_notes,
            )
            csv_path = paths.reports_dir / "experiments.csv"
            if csv_path.is_file():
                log_experiment(
                    e00_rec,
                    csv_path,
                    use_mlflow=False,
                    replace_existing=True,
                )

    return {
        "exp_id": "E00",
        "val_wrmsse_mean": e00_mean,
        "val_wrmsse_std": e00_std,
        "fold_wrmsse": e00_folds,
        "eval_context_sha256": expected_ctx["eval_context_sha256"],
    }


def _resolve_baseline_e01_meta(
    meta_path: Path,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int = M5_FORECAST_HORIZON,
    *,
    require_cv_protocol_version: bool = False,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    paths: M5Paths | None = None,
    update_artifacts_on_rescore: bool = False,
) -> dict[str, Any]:
    """Xác minh toàn vẹn & ngữ cảnh E01, chấm lại nếu chỉ đổi nhãn và trả về metadata đầy đủ.

    - PT02-L2-01: Bắt buộc xác minh `fit_context_sha256` & `context_fingerprint_version` khi
      Stage 4 truyền `expected_fit_context_sha256`; nếu thiếu hoặc lệch (đổi lịch, thứ tự SKU,
      phân cấp, dữ liệu train hoặc cấu hình E01) thì từ chối rõ ràng bằng `ValueError`.
    - Khi chỉ đổi nhãn đánh giá hoặc cửa sổ W (`eval_context_sha256` đổi nhưng `fit_context_sha256`
      khớp): giữ OOF hợp lệ, chấm lại từng fold, 12 cấp, mean/std, cập nhật metadata & CSV.
    - PT02-L2-04: Bắt buộc `exp_id == 'E01'`, đúng `model_name`, có `fold_wrmsse` đủ số fold,
      nhất quán với `val_wrmsse_mean` và khớp điểm thật từ OOF đã xác minh.
    """
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Required E01 baseline metadata not found at {meta_path}. "
            "Run E01 baseline first before Stage 4 comparisons."
        )
    with meta_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: expected JSON object, got {type(data).__name__}"
        )
    if str(data.get("exp_id")) != "E01":
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: missing or invalid exp_id={data.get('exp_id')!r}"
            " (expected 'E01')."
        )
    if expected_model_name is not None and str(data.get("model_name")) != str(expected_model_name):
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: model_name={data.get('model_name')!r} != "
            f"{expected_model_name!r}."
        )
    if (
        require_cv_protocol_version
        and data.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION
    ):
        raise ValueError(
            f"Incompatible E01 baseline at {meta_path}: "
            f"cv_protocol_version={data.get('cv_protocol_version')!r} != "
            f"{TEMPORAL_CV_PROTOCOL_VERSION!r}. Refusing to mix legacy E01 baseline into "
            f"{TEMPORAL_CV_PROTOCOL_VERSION}."
        )

    oof_p = _resolve_artifact_path(data.get("oof_path"), meta_path.parent)

    # PT02-L1-10: Xác minh SHA-256 độc lập với `metric_version` trước khi quyết định chấm lại.
    has_stored_sha = "oof_sha256" in data and data.get("oof_sha256") is not None
    if has_stored_sha:
        stored_sha = data.get("oof_sha256")
        if (
            oof_p is None
            or not _is_valid_sha256_hex(stored_sha)
            or compute_file_sha256(oof_p) != stored_sha
        ):
            raise ValueError(
                f"E01 OOF integrity check failed for {meta_path}: "
                "stored oof_sha256 is invalid or does not match the OOF file on disk."
            )

    # PT02-L2-01: Xác minh nguồn gốc dự báo E01 xuyên suốt Stage 3 -> Stage 4.
    if expected_fit_context_sha256 is not None:
        if data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
            raise ValueError(
                f"E01 provenance check failed at {meta_path}: "
                f"context_fingerprint_version={data.get('context_fingerprint_version')!r} != "
                f"{CONTEXT_FINGERPRINT_VERSION!r}. Regenerate E01 on the current dataset/schedule."
            )
        if data.get("fit_context_sha256") != expected_fit_context_sha256:
            raise ValueError(
                f"E01 provenance check failed at {meta_path}: fit_context_sha256 does not match "
                "the current fold schedule, SKU order, hierarchy, training data, or E01 config. "
                "Regenerate E01 before running Stage 4."
            )

    if data.get("metric_version") == WRMSSE_METRIC_VERSION:
        if has_stored_sha:
            assert oof_p is not None
            oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
            mean_val = _parse_valid_e01_wrmsse_score(data.get("val_wrmsse_mean"), meta_path)
            fold_scores_raw = data.get("fold_wrmsse")
            if fold_scores_raw is None:
                raise ValueError(
                    f"Invalid E01 metadata at {meta_path}: missing required fold_wrmsse list."
                )
            if not isinstance(fold_scores_raw, list) or len(fold_scores_raw) != len(fold_splits):
                raise ValueError(
                    f"Invalid E01 fold_wrmsse in {meta_path}: expected list of len "
                    f"{len(fold_splits)}, got {fold_scores_raw!r}"
                )
            parsed_f = [_parse_valid_e01_wrmsse_score(v, meta_path) for v in fold_scores_raw]
            calc_mean = float(np.mean(parsed_f))
            if abs(mean_val - calc_mean) > 1e-4:
                raise ValueError(
                    f"Inconsistent E01 metadata at {meta_path}: "
                    f"val_wrmsse_mean={mean_val:.6f} != mean(fold_wrmsse)={calc_mean:.6f}."
                )
            std_val: float | None = None
            if "val_wrmsse_std" in data and data.get("val_wrmsse_std") is not None:
                std_val = _parse_valid_e01_wrmsse_score(data.get("val_wrmsse_std"), meta_path)
                calc_std = float(np.std(parsed_f))
                if abs(std_val - calc_std) > 1e-4:
                    raise ValueError(
                        f"Inconsistent E01 metadata at {meta_path}: "
                        f"val_wrmsse_std={std_val:.6f} != std(fold_wrmsse)={calc_std:.6f}."
                    )

            actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
                oof_arr=oof_arr,
                evaluator=evaluator,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                weight_window_days=weight_window_days,
                meta_path=meta_path,
            )
            eval_ctx_changed = (
                expected_eval_context_sha256 is not None
                and data.get("eval_context_sha256") != expected_eval_context_sha256
            )
            score_mismatch = (
                any(abs(pf - af) > 1e-4 for pf, af in zip(parsed_f, actual_folds))
                or abs(mean_val - actual_mean) > 1e-4
                or std_val is None
                or abs(std_val - actual_std) > 1e-4
                or _level_wrmsse_mismatch(data.get("fold_level_wrmsse"), actual_levels)
            )
            # PT02-L3-01: Chỉ cho phép E01 so sánh với E00 đã xác minh hợp lệ trong đúng
            # ngữ cảnh đánh giá hiện tại; nếu thiếu/hỏng/lệch ngữ cảnh E00 -> None & "baseline".
            verified_e00 = _resolve_verified_e00_reference(
                meta_path.parent,
                evaluator=evaluator,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                weight_window_days=weight_window_days,
                paths=paths,
                update_e00_artifacts=update_artifacts_on_rescore,
            )
            if verified_e00 is not None:
                desired_ref_exp_id: str | None = "E00"
                desired_ref_wrmsse: float | None = float(verified_e00["val_wrmsse_mean"])
                desired_delta: float | None = float(actual_mean - desired_ref_wrmsse)
                desired_decision: Literal["baseline", "keep", "discard"] = (
                    "keep" if desired_delta < 0.0 else "discard"
                )
            else:
                desired_ref_exp_id = None
                desired_ref_wrmsse = None
                desired_delta = None
                desired_decision = "baseline"

            old_ref_id = data.get("reference_exp_id")
            old_ref_w = data.get("reference_wrmsse")
            old_delta = data.get("delta_wrmsse")
            old_dec = data.get("decision")
            ref_w_changed = (
                (old_ref_w is None) != (desired_ref_wrmsse is None)
                or (
                    desired_ref_wrmsse is not None
                    and (
                        not is_valid_finite_nonneg_number(old_ref_w)
                        or abs(float(old_ref_w) - desired_ref_wrmsse) > 1e-6
                    )
                )
            )
            delta_changed = (
                (old_delta is None) != (desired_delta is None)
                or (
                    desired_delta is not None
                    and (
                        isinstance(old_delta, (bool, np.bool_))
                        or not isinstance(old_delta, (int, float, np.number))
                        or not np.isfinite(float(old_delta))
                        or abs(float(old_delta) - desired_delta) > 1e-6
                    )
                )
            )
            ref_mismatch = (
                old_ref_id != desired_ref_exp_id
                or ref_w_changed
                or delta_changed
                or old_dec != desired_decision
            )

            if eval_ctx_changed or score_mismatch or ref_mismatch:
                data["fold_wrmsse"] = actual_folds
                data["fold_level_wrmsse"] = actual_levels
                data["val_wrmsse_mean"] = actual_mean
                data["val_wrmsse_std"] = actual_std
                data["weight_window_days"] = int(weight_window_days)
                if expected_eval_context_sha256 is not None:
                    data["eval_context_sha256"] = expected_eval_context_sha256
                data["reference_exp_id"] = desired_ref_exp_id
                data["reference_wrmsse"] = desired_ref_wrmsse
                data["delta_wrmsse"] = desired_delta
                data["decision"] = desired_decision

                lgb_p = data.get("lgb_params") or {}
                e01_notes = _format_e01_notes(
                    lgb_p,
                    n_estimators=data.get("n_estimators_budget"),
                    fold_best_iterations=data.get("fold_best_iterations"),
                    fold_wrmsse=actual_folds,
                    runtime_profile=data.get("runtime_profile"),
                    max_ram_mb_cfg=(
                        float(data["configured_max_ram_mb"])
                        if data.get("configured_max_ram_mb") is not None
                        else None
                    ),
                    ref_exp_id=desired_ref_exp_id,
                    ref_wrmsse=desired_ref_wrmsse,
                    delta_wrmsse=desired_delta,
                )
                data["notes"] = e01_notes

                if update_artifacts_on_rescore and paths is not None:
                    try:
                        meta_path.resolve().relative_to(paths.models_dir.resolve())
                        _atomic_write_json(
                            meta_path, _prepare_portable_meta_payload(data, paths.root)
                        )
                    except ValueError:
                        pass
                    e01_rec = ExperimentRecord(
                        exp_id="E01",
                        hypothesis=(
                            "Baseline ML Tier-2 dau tien (LightGBM Tweedie p=1.1, dac trung tinh + "
                            "lich + gia co ban nhan qua tren 5 folds co dinh)"
                        ),
                        model_name=str(data.get("model_name", "lightgbm_tweedie")),
                        val_wrmsse_mean=actual_mean,
                        val_wrmsse_std=actual_std,
                        train_time_sec=float(data.get("train_time_sec", 0.0)),
                        peak_ram_mb=float(data.get("peak_ram_mb", 0.0)),
                        decision=desired_decision,
                        notes=e01_notes,
                        reference_exp_id=desired_ref_exp_id,
                        reference_wrmsse=desired_ref_wrmsse,
                        delta_wrmsse=desired_delta,
                    )
                    csv_path = paths.reports_dir / "experiments.csv"
                    if eval_ctx_changed or csv_path.is_file():
                        log_experiment(
                            e01_rec,
                            csv_path,
                            use_mlflow=False,
                            replace_existing=True,
                        )
            return data

        if oof_p is None:
            raise ValueError(
                f"E01 metadata at {meta_path} is missing oof_sha256 and E01 OOF file "
                "is unavailable for verification/rescoring."
            )
        oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
        actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
            oof_arr=oof_arr,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            weight_window_days=weight_window_days,
            meta_path=meta_path,
        )
        data["val_wrmsse_mean"] = actual_mean
        data["val_wrmsse_std"] = actual_std
        data["fold_wrmsse"] = actual_folds
        data["fold_level_wrmsse"] = actual_levels
        data["weight_window_days"] = int(weight_window_days)
        if expected_eval_context_sha256 is not None:
            data["eval_context_sha256"] = expected_eval_context_sha256
        verified_e00 = _resolve_verified_e00_reference(
            meta_path.parent,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            weight_window_days=weight_window_days,
            paths=paths,
            update_e00_artifacts=update_artifacts_on_rescore,
        )
        if verified_e00 is not None:
            data["reference_exp_id"] = "E00"
            data["reference_wrmsse"] = float(verified_e00["val_wrmsse_mean"])
            data["delta_wrmsse"] = float(actual_mean - float(verified_e00["val_wrmsse_mean"]))
            data["decision"] = "keep" if data["delta_wrmsse"] < 0.0 else "discard"
        else:
            data["reference_exp_id"] = None
            data["reference_wrmsse"] = None
            data["delta_wrmsse"] = None
            data["decision"] = "baseline"
        data["notes"] = _format_e01_notes(
            data.get("lgb_params") or {},
            n_estimators=data.get("n_estimators_budget"),
            fold_best_iterations=data.get("fold_best_iterations"),
            fold_wrmsse=actual_folds,
            runtime_profile=data.get("runtime_profile"),
            max_ram_mb_cfg=(
                float(data["configured_max_ram_mb"])
                if data.get("configured_max_ram_mb") is not None
                else None
            ),
            ref_exp_id=data["reference_exp_id"],
            ref_wrmsse=data["reference_wrmsse"],
            delta_wrmsse=data["delta_wrmsse"],
        )
        print(
            f"[E01] Missing oof_sha256 in {meta_path}; "
            f"rescored E01 OOF under {WRMSSE_METRIC_VERSION}: WRMSSE={actual_mean:.6f}",
            flush=True,
        )
        return data

    if oof_p is None:
        raise ValueError(
            f"Incompatible legacy E01 metadata at {meta_path} "
            f"(metric_version={data.get('metric_version')!r} != {WRMSSE_METRIC_VERSION!r}) "
            "and E01 OOF file is unavailable for rescoring."
        )
    oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
    actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
        oof_arr=oof_arr,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        meta_path=meta_path,
    )
    data["val_wrmsse_mean"] = actual_mean
    data["val_wrmsse_std"] = actual_std
    data["fold_wrmsse"] = actual_folds
    data["fold_level_wrmsse"] = actual_levels
    data["weight_window_days"] = int(weight_window_days)
    if expected_eval_context_sha256 is not None:
        data["eval_context_sha256"] = expected_eval_context_sha256
    verified_e00 = _resolve_verified_e00_reference(
        meta_path.parent,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        paths=paths,
        update_e00_artifacts=update_artifacts_on_rescore,
    )
    if verified_e00 is not None:
        data["reference_exp_id"] = "E00"
        data["reference_wrmsse"] = float(verified_e00["val_wrmsse_mean"])
        data["delta_wrmsse"] = float(actual_mean - float(verified_e00["val_wrmsse_mean"]))
        data["decision"] = "keep" if data["delta_wrmsse"] < 0.0 else "discard"
    else:
        data["reference_exp_id"] = None
        data["reference_wrmsse"] = None
        data["delta_wrmsse"] = None
        data["decision"] = "baseline"
    data["notes"] = _format_e01_notes(
        data.get("lgb_params") or {},
        n_estimators=data.get("n_estimators_budget"),
        fold_best_iterations=data.get("fold_best_iterations"),
        fold_wrmsse=actual_folds,
        runtime_profile=data.get("runtime_profile"),
        max_ram_mb_cfg=(
            float(data["configured_max_ram_mb"])
            if data.get("configured_max_ram_mb") is not None
            else None
        ),
        ref_exp_id=data["reference_exp_id"],
        ref_wrmsse=data["reference_wrmsse"],
        delta_wrmsse=data["delta_wrmsse"],
    )
    print(
        f"[E01] Legacy metadata detected (metric_version={data.get('metric_version')!r}); "
        f"rescored E01 OOF under {WRMSSE_METRIC_VERSION}: WRMSSE={actual_mean:.6f}",
        flush=True,
    )
    return data


def _resolve_baseline_e01_wrmsse(
    meta_path: Path,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int = M5_FORECAST_HORIZON,
    *,
    require_cv_protocol_version: bool = False,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    paths: M5Paths | None = None,
    update_artifacts_on_rescore: bool = False,
) -> float:
    """Đọc mốc WRMSSE của E01 đồng bộ phiên bản sau khi xác minh toàn vẹn OOF và ngữ cảnh."""
    meta = _resolve_baseline_e01_meta(
        meta_path=meta_path,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        require_cv_protocol_version=require_cv_protocol_version,
        expected_model_name=expected_model_name,
        expected_fit_context_sha256=expected_fit_context_sha256,
        expected_eval_context_sha256=expected_eval_context_sha256,
        paths=paths,
        update_artifacts_on_rescore=update_artifacts_on_rescore,
    )
    return float(meta["val_wrmsse_mean"])


def _normalize_selected_experiments(
    experiments: Sequence[str] | None,
    e06_variant_ids: Sequence[str],
) -> set[str]:
    """Chuẩn hóa mã thí nghiệm (không phân biệt hoa/thường, mở rộng `E06`/`E11DIR`)."""
    all_ids = (
        "E02",
        "E03",
        "E04",
        "E05",
        *e06_variant_ids,
        "E07",
        "E08",
        "E09",
        "E10",
        "E11",
        "E11-DIR",
        "E12",
        "E13",
    )
    if experiments is None:
        return set(all_ids)
    canon_map = {eid.upper(): eid for eid in all_ids}
    alias_map = {"E11DIR": "E11-DIR"}
    selected: set[str] = set()
    invalid: list[str] = []
    for raw in experiments:
        token = str(raw).strip()
        if not token:
            continue
        upper = token.upper()
        if upper == "E06" and "E06" not in canon_map:
            selected.update(e06_variant_ids)
        elif upper in alias_map:
            selected.add(alias_map[upper])
        elif upper in canon_map:
            selected.add(canon_map[upper])
        else:
            invalid.append(token)
    if invalid:
        raise ValueError(
            f"Unknown Stage 4 experiment ID(s): {invalid}. "
            f"Valid IDs: {list(all_ids)} (or aliases 'E06', 'E11DIR')."
        )
    if not selected:
        raise ValueError(
            "At least one valid Stage 4 experiment ID must be specified when "
            f"`experiments` is provided. Valid IDs: {list(all_ids)} (or aliases 'E06', 'E11DIR')."
        )
    return selected


def run_stage4_suite(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
    experiments: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Điều phối chuỗi vòng lặp 1-biến Giai đoạn 4 (`E02..E13`) có lưu checkpoint theo thí nghiệm.

    Tuân thủ nghiêm ngặt quy tắc đổi 1 biến mỗi bước: các đặc trưng hoặc hàm mất mát bị
    `discard` sẽ không được mang sang thí nghiệm tiếp theo; OOF của mọi ứng viên đa họ mô hình
    (`E06..E09`) đều được lưu trong `models/` để phục vụ `E10`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage4_config(config, resolved_paths)
    resolved_paths = _apply_config_paths(resolved_paths, cfg, explicit_override=config)

    seed = int((cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    valid_end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=resolved_paths.raw_data_dir,
        valid_end_day=valid_end_day,
    )

    folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
    folds_path = resolved_paths.processed_data_dir / folds_filename
    if not folds_path.is_file():
        raise FileNotFoundError(
            f"Locked folds file not found at {folds_path}. Run Stage 3 data preparation first."
        )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    folds_df = validate_locked_folds_frame(
        pd.read_csv(folds_path),
        valid_end_day=valid_end_day,
        embargo_days=embargo_days,
    )

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
    day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col)

    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df)

    s4_cfg = cfg.get("stage4", {})
    feat_cfg = s4_cfg.get("features", {})
    store = Stage4FeatureStore(
        sales_val_df=sales_val_df,
        calendar_df=calendar_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=tuple(int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS)),
        min_lag=int(feat_cfg.get("min_lag", M5_FORECAST_HORIZON)),
        rolling_windows=tuple(
            int(w) for w in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS)
        ),
        te_smoothing=float(feat_cfg.get("te_smoothing", 10.0)),
        event_dist_cap=float(feat_cfg.get("event_dist_cap", 30.0)),
    )

    # Đọc mốc WRMSSE của E01 đồng bộ phiên bản công thức & giao thức CV làm điểm neo cho E02.
    # Tuyệt đối không âm thầm rơi về E01 legacy ở thư mục v1 hay dùng `+inf` khi thiếu E01.
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    fp_cache = DatasetFingerprintCache(
        sales_val_df=sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        d_nums=d_nums,
        calendar_df=calendar_df,
        day_cols=day_cols,
    )
    e01_lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    e01_params, e01_n_est, e01_es = _build_lgb_train_params(e01_lgb_cfg)
    e01_model_name = str(e01_lgb_cfg.get("model_name", "lightgbm_tweedie"))
    e01_seed = int(e01_params.get("random_state", seed))
    e01_ctx_fps = fp_cache.experiment_context_fingerprints(
        exp_id="E01",
        model_name=e01_model_name,
        protocol_versions={
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": "disabled",
        },
        feature_config={"feature_names": list(E01_FEATURE_NAMES)},
        model_config={
            "lgb_params": e01_params,
            "n_estimators": e01_n_est,
            "early_stopping_rounds": e01_es,
        },
        seed=e01_seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        uses_past_fold_selection=False,
        include_weight_window_in_fit=False,
    )
    e01_meta_path = resolved_paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    e01_meta = _resolve_baseline_e01_meta(
        e01_meta_path,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        require_cv_protocol_version=True,
        expected_model_name=e01_model_name,
        expected_fit_context_sha256=e01_ctx_fps["fit_context_sha256"],
        expected_eval_context_sha256=e01_ctx_fps["eval_context_sha256"],
        paths=resolved_paths,
        update_artifacts_on_rescore=True,
    )
    e01_wrmsse = float(e01_meta["val_wrmsse_mean"])
    e01_actual_lgb_params = e01_meta.get("lgb_params") or e01_params
    e01_actual_objective = str(e01_actual_lgb_params.get("objective", "tweedie"))
    e01_actual_tweedie_power: float | None = (
        float(e01_actual_lgb_params["tweedie_variance_power"])
        if e01_actual_objective == "tweedie"
        and e01_actual_lgb_params.get("tweedie_variance_power") is not None
        else None
    )

    lgb_ab = dict(s4_cfg.get("lgbm_ablation", {}))
    ab_subsample, ab_subsample_freq = _resolve_lgb_bagging_params(lgb_ab)
    base_lgb_params: dict[str, Any] = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": float(lgb_ab.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_ab.get("num_leaves", 63)),
        "min_child_samples": int(lgb_ab.get("min_child_samples", 50)),
        "subsample": ab_subsample,
        "subsample_freq": ab_subsample_freq,
        "colsample_bytree": float(lgb_ab.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": bool(lgb_ab.get("deterministic", True)),
        "force_col_wise": bool(lgb_ab.get("force_col_wise", True)),
        "n_jobs": int(lgb_ab.get("n_jobs", -1)),
    }
    ab_n_est = int(lgb_ab.get("n_estimators", 200))
    ab_es = int(lgb_ab.get("early_stopping_rounds", 50))

    e06_variants = s4_cfg.get(
        "e06_variants",
        [
            {
                "exp_id": "E06a",
                "objective": "tweedie",
                "tweedie_variance_power": 1.2,
                "label": "Tweedie p=1.2",
            },
            {
                "exp_id": "E06b",
                "objective": "poisson",
                "tweedie_variance_power": None,
                "label": "Poisson",
            },
        ],
    )
    e06_variant_ids = [str(v["exp_id"]) for v in e06_variants]
    selected = _normalize_selected_experiments(experiments, e06_variant_ids)

    # PT02-L1-01 (Phương án A — Giao thức v4): Cấu hình đặc trưng và hàm mất mát của từng
    # thí nghiệm được khai báo trước, độc lập hoàn toàn với điểm outer CV của các bước trước.
    # Điểm outer CV (`best_lgbm_wrmsse`, `best_single_wrmsse`, `keep/discard`) chỉ phục vụ
    # Lớp 3 (đối chứng, xếp hạng và lựa chọn triển khai sau CV), không bao giờ tác động ngược
    # vào cấu hình huấn luyện của bất kỳ fold nào.
    e02_spec = Stage4FeatureSpec(filter_structural_zeros=True)
    e03_spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    e04_spec = Stage4FeatureSpec(
        filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
    )
    e05_spec = Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_loo_te=True,
        use_price_snap_interactions=True,
    )
    downstream_spec = e05_spec

    dl_cfg = s4_cfg.get("downstream_loss") or {}
    downstream_objective = str(dl_cfg.get("objective", "tweedie"))
    if downstream_objective == "tweedie":
        raw_dl_p = dl_cfg.get("tweedie_variance_power", 1.1)
        downstream_tweedie_power: float | None = float(raw_dl_p) if raw_dl_p is not None else 1.1
    else:
        downstream_tweedie_power = None

    downstream_lgb_base_params = dict(base_lgb_params)
    downstream_lgb_base_params["objective"] = downstream_objective
    if downstream_tweedie_power is not None:
        downstream_lgb_base_params["tweedie_variance_power"] = downstream_tweedie_power
    else:
        downstream_lgb_base_params.pop("tweedie_variance_power", None)

    store_feat_cfg = {
        "lags": list(store.lags),
        "min_lag": int(store.min_lag),
        "rolling_windows": list(store.rolling_windows),
        "te_smoothing": float(store.te_smoothing),
        "event_dist_cap": float(store.event_dist_cap),
    }

    results: dict[str, Any] = {}
    invalid_cached_meta: dict[str, Path] = {}
    best_lgbm_wrmsse = float(e01_wrmsse)
    best_single_wrmsse = float(e01_wrmsse)
    best_single_exp_id = "E01"
    # PT02-L2-07: Khởi tạo loss của LightGBM thắng từ bản ghi E01 thực tế,
    # tách biệt với cấu hình `downstream_objective` / `downstream_tweedie_power` chốt trước.
    best_objective = e01_actual_objective
    best_tweedie_power: float | None = e01_actual_tweedie_power
    best_lgbm_exp_id = "E01"

    def _validate_fold_scores_for_ranking(exp_id: str, res_obj: Mapping[str, Any] | None) -> None:
        if res_obj is None:
            return
        folds_raw = res_obj.get("fold_wrmsse")
        if not isinstance(folds_raw, list) or len(folds_raw) != len(fold_splits):
            raise ValueError(
                f"[{exp_id}] Invalid or missing fold_wrmsse ({folds_raw!r}); refusing to rank."
            )
        for idx, fv in enumerate(folds_raw):
            if not is_valid_finite_nonneg_number(fv):
                raise ValueError(
                    f"[{exp_id}] Invalid fold_wrmsse[{idx}] ({fv!r}); refusing to rank."
                )

    def _update_best_single(
        exp_id: str,
        score: Any,
        res_obj: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal best_single_wrmsse, best_single_exp_id
        if not is_valid_finite_nonneg_number(score):
            raise ValueError(
                f"[{exp_id}] Invalid val_wrmsse_mean ({score!r}); refusing to rank."
            )
        _validate_fold_scores_for_ranking(exp_id, res_obj)
        s_val = float(score)
        if s_val < best_single_wrmsse:
            best_single_wrmsse = s_val
            best_single_exp_id = exp_id

    def _update_best_lgbm(
        exp_id: str,
        score: Any,
        *,
        obj: str,
        pwr: float | None,
        res_obj: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal best_lgbm_wrmsse, best_lgbm_exp_id, best_objective, best_tweedie_power
        if not is_valid_finite_nonneg_number(score):
            raise ValueError(
                f"[{exp_id}] Invalid val_wrmsse_mean ({score!r}); refusing to rank."
            )
        _validate_fold_scores_for_ranking(exp_id, res_obj)
        s_val = float(score)
        if s_val < best_lgbm_wrmsse:
            best_lgbm_wrmsse = s_val
            best_lgbm_exp_id = exp_id
            best_objective = str(obj)
            best_tweedie_power = float(pwr) if (str(obj) == "tweedie" and pwr is not None) else None

    def _refresh_cached_baseline_comparison(
        exp_id: str,
        cached: dict[str, Any],
        *,
        reference_exp_id: str | None,
        reference_wrmsse: float | None,
    ) -> dict[str, Any]:
        """PT02-L1-12 & PT02-L2-05: Luôn tính lại `delta` & `decision` theo đối chứng hiện tại."""
        eval_rescored = bool(cached.pop("_eval_rescored", False))
        if reference_wrmsse is None:
            return cached
        ref_val = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
        cand_val = float(cached["val_wrmsse_mean"])
        new_delta = cand_val - ref_val
        new_decision: Literal["keep", "discard"] = "keep" if new_delta < 0.0 else "discard"

        old_ref_id = cached.get("reference_exp_id")
        old_ref_val = cached.get("reference_wrmsse")
        old_dec = cached.get("decision")
        old_delta = cached.get("delta_wrmsse")

        ref_changed = (
            eval_rescored
            or old_ref_id != reference_exp_id
            or not is_valid_finite_nonneg_number(old_ref_val)
            or abs(float(old_ref_val) - ref_val) > 1e-12
            or old_dec != new_decision
            or old_delta is None
            or abs(float(old_delta) - new_delta) > 1e-12
        )
        if ref_changed:
            cached["reference_exp_id"] = reference_exp_id
            cached["reference_wrmsse"] = float(ref_val)
            cached["delta_wrmsse"] = float(new_delta)
            cached["decision"] = new_decision
            if exp_id == "E10":
                cached["best_single_wrmsse"] = float(ref_val)
            cached["notes"] = _rebuild_rescored_notes(exp_id, cached)

            meta_p_str = cached.get("meta_path")
            if meta_p_str:
                meta_p = Path(meta_p_str)
                # Chỉ cập nhật trong `resolved_paths.models_dir` hiện tại, không chạm v1/v2.
                try:
                    meta_p.resolve().relative_to(resolved_paths.models_dir.resolve())
                    _atomic_write_json(
                        meta_p, _prepare_portable_meta_payload(cached, resolved_paths.root)
                    )
                except ValueError:
                    pass
            record = ExperimentRecord(
                exp_id=exp_id,
                hypothesis=str(cached.get("hypothesis", "")),
                model_name=str(cached.get("model_name", "")),
                val_wrmsse_mean=cand_val,
                val_wrmsse_std=float(cached.get("val_wrmsse_std", 0.0)),
                train_time_sec=float(cached.get("train_time_sec", 0.0)),
                peak_ram_mb=float(cached.get("peak_ram_mb", 0.0)),
                decision=new_decision,
                notes=str(cached.get("notes", "")),
                reference_exp_id=str(reference_exp_id) if reference_exp_id is not None else None,
                reference_wrmsse=float(ref_val),
                delta_wrmsse=float(new_delta),
            )
            log_experiment(
                record,
                resolved_paths.reports_dir / "experiments.csv",
                use_mlflow=False,
                replace_existing=True,
            )
        return cached

    def _build_ctx_fps(
        exp_id: str,
        model_name: str,
        *,
        feature_spec: Stage4FeatureSpec | None = None,
        model_config: dict[str, Any] | None = None,
        dependency_fingerprints: dict[str, str] | None = None,
        candidate_names: Sequence[str] | None = None,
        uses_past_fold_selection: bool = False,
        require_rec: bool = False,
        require_ens_ver: bool = False,
        require_l9_w_ver: bool = False,
    ) -> dict[str, str]:
        p_vers: dict[str, Any] = {
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
            **_feature_impl_versions_for_spec(feature_spec),
        }
        if require_rec:
            p_vers["reconciliation_version"] = RECONCILIATION_VERSION
        if require_ens_ver:
            p_vers["ensemble_selection_version"] = ENSEMBLE_SELECTION_VERSION
        if require_l9_w_ver:
            p_vers["l9_weight_window_version"] = L9_WEIGHT_WINDOW_VERSION
        return fp_cache.experiment_context_fingerprints(
            exp_id=exp_id,
            model_name=model_name,
            protocol_versions=p_vers,
            feature_spec=feature_spec,
            feature_config=store_feat_cfg if feature_spec is not None else None,
            model_config=model_config,
            seed=seed,
            weight_window_days=weight_window_days,
            embargo_days=embargo_days,
            dependency_fingerprints=dependency_fingerprints,
            candidate_names=candidate_names,
            uses_past_fold_selection=uses_past_fold_selection,
        )

    def _run_or_load(
        exp_id: str,
        model_name: str,
        runner: Any,
        meta_filename: str | None = None,
        *,
        expected_input_fingerprints: dict[str, str] | None = None,
        expected_candidate_names: Sequence[str] | None = None,
        require_raw_oof_fingerprint: bool = False,
        context_fingerprints: dict[str, str] | None = None,
        reference_exp_id: str | None = None,
        reference_wrmsse: float | None = None,
        rescore_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        slug = _exp_id_slug(exp_id)
        meta_p = resolved_paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
        require_sz = exp_id not in {"E00", "E01"}
        require_rec = exp_id in {"E10", "E12", "E13"}
        require_ens_ver = exp_id in {"E10", "E12", "E13"}
        require_l9_w_ver = exp_id in {"E12", "E13"}
        base_rc: dict[str, Any] = {
            "sales_val_df": sales_val_df,
            "cfg": cfg,
            "day_wm_yr_wk": store.day_wm_yr_wk,
            "models_dir": resolved_paths.models_dir,
        }
        if rescore_context:
            base_rc.update(rescore_context)
        cached = (
            None
            if (force and exp_id in selected)
            else _try_load_cached_meta(
                meta_p,
                price_mat=price_mat,
                fold_splits=fold_splits,
                require_release_zero_compliance=require_sz,
                require_reconciliation_version=require_rec,
                require_cv_protocol_version=True,
                require_ensemble_selection_version=require_ens_ver,
                require_l9_weight_window_version=require_l9_w_ver,
                require_oof_fingerprint=True,
                expected_input_fingerprints=expected_input_fingerprints,
                expected_candidate_names=expected_candidate_names,
                require_raw_oof_fingerprint=require_raw_oof_fingerprint,
                expected_exp_id=exp_id,
                expected_model_name=model_name,
                expected_fit_context_sha256=(
                    context_fingerprints.get("fit_context_sha256")
                    if context_fingerprints
                    else None
                ),
                expected_selection_context_sha256=(
                    context_fingerprints.get("selection_context_sha256")
                    if context_fingerprints
                    else None
                ),
                expected_eval_context_sha256=(
                    context_fingerprints.get("eval_context_sha256")
                    if context_fingerprints
                    else None
                ),
                evaluator=evaluator,
                sales_mat=sales_mat,
                weight_window_days=weight_window_days,
                rescore_context=base_rc,
            )
        )
        if cached is not None:
            cached = _refresh_cached_baseline_comparison(
                exp_id,
                cached,
                reference_exp_id=reference_exp_id,
                reference_wrmsse=reference_wrmsse,
            )
            print(
                f"[{exp_id}] Loaded cached result: WRMSSE={cached['val_wrmsse_mean']:.4f} "
                f"({cached['decision']})",
                flush=True,
            )
            return cached
        if not (force and exp_id in selected) and meta_p.is_file():
            invalid_cached_meta[exp_id] = meta_p
        if exp_id not in selected:
            return None
        if force:
            _cleanup_checkpoint_dir(_fold_checkpoint_dir(resolved_paths, exp_id, model_name))
            ckpt_root = resolved_paths.models_dir / ".checkpoints"
            if ckpt_root.is_dir():
                for db_p in ckpt_root.glob(f"{slug}_optuna*.db"):
                    try:
                        db_p.unlink()
                    except OSError:
                        pass
        out = runner()
        invalid_cached_meta.pop(exp_id, None)
        return out

    def _prereqs_satisfied(required_ids: Sequence[str]) -> bool:
        """PT02-L2-05: Chỉ cho phép tải gián tiếp cache khi đủ mọi thí nghiệm phụ thuộc."""
        return all(req in results for req in required_ids)

    def _require_prereqs(exp_id: str, required_ids: Sequence[str]) -> None:
        invalid = [
            req for req in required_ids if req in invalid_cached_meta and req not in results
        ]
        if invalid:
            raise ValueError(
                f"Cannot run {exp_id}: prerequisite experiment(s) {invalid} failed cache/OOF "
                f"integrity validation in {resolved_paths.models_dir} "
                f"({[str(invalid_cached_meta[r]) for r in invalid]}). "
                "Regenerate or restore the invalidated prerequisite(s) first."
            )
        missing = [req for req in required_ids if req not in results]
        if missing:
            raise FileNotFoundError(
                f"Cannot run {exp_id} without completed/cached prerequisite experiment(s) "
                f"{missing} in {resolved_paths.models_dir}. Run prerequisite Stage 4 "
                "experiments first so comparison baselines and dependencies remain faithful."
            )

    # --- E02: Lọc số 0 cấu trúc (SKU chưa mở bán) ---
    e02_ctx = _build_ctx_fps(
        "E02",
        "lightgbm_tweedie",
        feature_spec=e02_spec,
        model_config={
            "lgb_params": base_lgb_params,
            "n_estimators": ab_n_est,
            "early_stopping_rounds": ab_es,
        },
    )
    e02_ref_wrmsse, e02_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
    e02_res = _run_or_load(
        "E02",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E02",
            hypothesis="Loc so 0 cau truc (chi giu dong SKU da mo ban trong Train fold)",
            model_name="lightgbm_tweedie",
            spec=e02_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=e02_ref_wrmsse,
            reference_exp_id=e02_ref_id,
            enforce_release_zero_mask=True,
            context_fingerprints=e02_ctx,
        ),
        context_fingerprints=e02_ctx,
        reference_exp_id=e02_ref_id,
        reference_wrmsse=e02_ref_wrmsse,
    )
    if e02_res is not None:
        results["E02"] = e02_res
        _update_best_single("E02", e02_res["val_wrmsse_mean"], e02_res)
        _update_best_lgbm(
            "E02",
            e02_res["val_wrmsse_mean"],
            obj=str(base_lgb_params["objective"]),
            pwr=base_lgb_params.get("tweedie_variance_power"),
            res_obj=e02_res,
        )

    # --- E03: Bổ sung đặc trưng trễ & trượt nhân quả (lag >= 28) ---
    if "E03" in selected:
        _require_prereqs("E03", ("E02",))
    if "E03" in selected or _prereqs_satisfied(("E02",)):
        e03_ctx = _build_ctx_fps(
            "E03",
            "lightgbm_tweedie",
            feature_spec=e03_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e03_ref_wrmsse, e03_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e03_res = _run_or_load(
            "E03",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E03",
                hypothesis=(
                    "Them CausalLagRolling "
                    "(lag>=28, roll_mean/std/max, zero_rate, days_since_sale)"
                ),
                model_name="lightgbm_tweedie",
                spec=e03_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e03_ref_wrmsse,
                reference_exp_id=e03_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e03_ctx,
            ),
            context_fingerprints=e03_ctx,
            reference_exp_id=e03_ref_id,
            reference_wrmsse=e03_ref_wrmsse,
        )
        if e03_res is not None:
            results["E03"] = e03_res
            _update_best_single("E03", e03_res["val_wrmsse_mean"], e03_res)
            _update_best_lgbm(
                "E03",
                e03_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e03_res,
            )

    # --- E04: Bổ sung InFoldTargetEncoder (LOO nội fold, L1.2) ---
    if "E04" in selected:
        _require_prereqs("E04", ("E02", "E03"))
    if "E04" in selected or _prereqs_satisfied(("E02", "E03")):
        e04_ctx = _build_ctx_fps(
            "E04",
            "lightgbm_tweedie",
            feature_spec=e04_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e04_ref_wrmsse, e04_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e04_res = _run_or_load(
            "E04",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E04",
                hypothesis=(
                    "Them InFoldTargetEncoder LOO noi fold "
                    "(item x store, dept x store x wday, item x wday, item x event)"
                ),
                model_name="lightgbm_tweedie",
                spec=e04_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e04_ref_wrmsse,
                reference_exp_id=e04_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e04_ctx,
            ),
            context_fingerprints=e04_ctx,
            reference_exp_id=e04_ref_id,
            reference_wrmsse=e04_ref_wrmsse,
        )
        if e04_res is not None:
            results["E04"] = e04_res
            _update_best_single("E04", e04_res["val_wrmsse_mean"], e04_res)
            _update_best_lgbm(
                "E04",
                e04_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e04_res,
            )

    # --- E05: Bổ sung tương tác giá nhân quả, lịch chu kỳ & SNAP × cat_id ---
    if "E05" in selected:
        _require_prereqs("E05", ("E02", "E03", "E04"))
    if "E05" in selected or _prereqs_satisfied(("E02", "E03", "E04")):
        e05_ctx = _build_ctx_fps(
            "E05",
            "lightgbm_tweedie",
            feature_spec=e05_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e05_ref_wrmsse, e05_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e05_res = _run_or_load(
            "E05",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E05",
                hypothesis=(
                    "Them dac trung gia nhan qua (rel_to_hist/max/dept, momentum_7d), "
                    "tuong tac SNAP x cat_id va khoang cach su kien"
                ),
                model_name="lightgbm_tweedie",
                spec=e05_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e05_ref_wrmsse,
                reference_exp_id=e05_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e05_ctx,
            ),
            context_fingerprints=e05_ctx,
            reference_exp_id=e05_ref_id,
            reference_wrmsse=e05_ref_wrmsse,
        )
        if e05_res is not None:
            results["E05"] = e05_res
            _update_best_single("E05", e05_res["val_wrmsse_mean"], e05_res)
            _update_best_lgbm(
                "E05",
                e05_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e05_res,
            )

    # --- E06: Thử nghiệm hàm mất mát (Tweedie p=1.1 vs p=1.2 vs Poisson) ---
    for var in e06_variants:
        vid = str(var["exp_id"])
        if vid in selected:
            _require_prereqs(vid, ("E02", "E03", "E04", "E05"))
        if vid not in selected and not _prereqs_satisfied(("E02", "E03", "E04", "E05")):
            continue
        vobj = str(var["objective"])
        vpwr = var.get("tweedie_variance_power", None)
        vlabel = str(var.get("label", vobj))
        m_name = (
            f"lightgbm_{vobj}"
            if vpwr is None
            else f"lightgbm_tweedie_{str(vpwr).replace('.', '')}"
        )
        v_params = dict(base_lgb_params)
        v_params["objective"] = vobj
        if vpwr is not None:
            v_params["tweedie_variance_power"] = float(vpwr)
        else:
            v_params.pop("tweedie_variance_power", None)

        v_ctx = _build_ctx_fps(
            vid,
            m_name,
            feature_spec=downstream_spec,
            model_config={
                "lgb_params": v_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        ref_before = best_lgbm_wrmsse
        ref_exp_before = best_lgbm_exp_id
        v_res = _run_or_load(
            vid,
            m_name,
            lambda _vid=vid,
            _m_name=m_name,
            _v_params=v_params,
            _vlabel=vlabel,
            _ref=ref_before,
            _ref_exp=ref_exp_before,
            _v_ctx=v_ctx: run_lgbm_experiment(
                exp_id=_vid,
                hypothesis=(
                    f"Thu nghiem ham mat mat {_vlabel} so voi moc tot nhat "
                    "tren cung bo dac trung"
                ),
                model_name=_m_name,
                spec=downstream_spec,
                lgb_params=_v_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=_ref,
                extra_note="OOF retained for E10 loss diversity",
                reference_exp_id=_ref_exp,
                enforce_release_zero_mask=True,
                context_fingerprints=_v_ctx,
            ),
            context_fingerprints=v_ctx,
            reference_exp_id=ref_exp_before,
            reference_wrmsse=ref_before,
        )
        if v_res is not None:
            results[vid] = v_res
            _update_best_single(vid, v_res["val_wrmsse_mean"], v_res)
            _update_best_lgbm(
                vid,
                v_res["val_wrmsse_mean"],
                obj=vobj,
                pwr=float(vpwr) if vpwr is not None else None,
                res_obj=v_res,
            )

    # --- E07: Đổi họ mô hình sang CatBoost trên bộ đặc trưng & loss khai báo trước ---
    if "E07" in selected:
        _require_prereqs("E07", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E07" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        e07_ctx = _build_ctx_fps(
            "E07",
            "catboost",
            feature_spec=downstream_spec,
            model_config={
                "catboost_cfg": dict(s4_cfg.get("catboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e07_ref_wrmsse, e07_ref_id = best_single_wrmsse, best_single_exp_id
        e07_res = _run_or_load(
            "E07",
            "catboost",
            lambda: run_catboost_experiment(
                exp_id="E07",
                hypothesis=(
                    "Doi ho mo hinh sang CatBoost (Oblivious Trees) tren bo dac trung co dinh"
                ),
                spec=downstream_spec,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e07_ref_wrmsse,
                reference_exp_id=e07_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e07_ctx,
            ),
            context_fingerprints=e07_ctx,
            reference_exp_id=e07_ref_id,
            reference_wrmsse=e07_ref_wrmsse,
        )
        if e07_res is not None:
            results["E07"] = e07_res
            _update_best_single("E07", e07_res["val_wrmsse_mean"], e07_res)

    # --- E08: Đổi họ mô hình sang XGBoost trên bộ đặc trưng & loss khai báo trước ---
    if "E08" in selected:
        _require_prereqs("E08", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E08" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        e08_ctx = _build_ctx_fps(
            "E08",
            "xgboost",
            feature_spec=downstream_spec,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e08_ref_wrmsse, e08_ref_id = best_single_wrmsse, best_single_exp_id
        e08_res = _run_or_load(
            "E08",
            "xgboost",
            lambda: run_xgboost_experiment(
                exp_id="E08",
                hypothesis=(
                    "Doi ho mo hinh sang XGBoost (Depth-wise Hist) tren bo dac trung co dinh"
                ),
                spec=downstream_spec,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e08_ref_wrmsse,
                reference_exp_id=e08_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e08_ctx,
            ),
            context_fingerprints=e08_ctx,
            reference_exp_id=e08_ref_id,
            reference_wrmsse=e08_ref_wrmsse,
        )
        if e08_res is not None:
            results["E08"] = e08_res
            _update_best_single("E08", e08_res["val_wrmsse_mean"], e08_res)

    # --- E09: Tinh chỉnh siêu tham số Optuna (LightGBM, TPESampler(seed=42)) ---
    if "E09" in selected:
        _require_prereqs("E09", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E09" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        e09_ctx = _build_ctx_fps(
            "E09",
            "lightgbm_tuned",
            feature_spec=downstream_spec,
            model_config={
                "base_lgb_params": downstream_lgb_base_params,
                "optuna_cfg": dict(s4_cfg.get("optuna", {})),
            },
        )
        e09_ref_wrmsse, e09_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e09_res = _run_or_load(
            "E09",
            "lightgbm_tuned",
            lambda: run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis=(
                    "Tinh chinh sieu tham so LightGBM bang Optuna TPESampler(seed=42) "
                    "long nhau theo tung fold tren inner_val"
                ),
                spec=downstream_spec,
                base_lgb_params=downstream_lgb_base_params,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e09_ref_wrmsse,
                reference_exp_id=e09_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e09_ctx,
                force_fresh_study=bool(force and "E09" in selected),
            ),
            context_fingerprints=e09_ctx,
            reference_exp_id=e09_ref_id,
            reference_wrmsse=e09_ref_wrmsse,
        )
        if e09_res is not None:
            results["E09"] = e09_res
            _update_best_lgbm(
                "E09",
                e09_res["val_wrmsse_mean"],
                obj=downstream_objective,
                pwr=downstream_tweedie_power,
                res_obj=e09_res,
            )
            _update_best_single("E09", e09_res["val_wrmsse_mean"], e09_res)

    # --- E10: OOF Blending (Strict Past-Only Temporal) + Kiểm chứng Reconciliation ---
    if "E10" in selected:
        # PT02-L1-02: Tuyệt đối KHÔNG chèn `best_lgbm_exp_id` từ outer CV vào danh sách ứng viên.
        # - Thiếu khóa `candidate_exp_ids`: dùng danh sách mặc định cố định khai báo trước.
        # - Khóa có mặt nhưng bằng `null` hoặc rỗng hoặc sai ID: báo `ValueError` tường minh.
        ens_section = s4_cfg.get("ensemble", {})
        if "candidate_exp_ids" in ens_section:
            raw_cfg_cands = ens_section.get("candidate_exp_ids")
            if raw_cfg_cands is None:
                raise ValueError(
                    "Invalid stage4.ensemble.candidate_exp_ids: got null. "
                    "Omit the key to use the fixed default candidate list "
                    f"{list(DEFAULT_E10_CANDIDATE_EXP_IDS)} or pass a non-empty list."
                )
            if not isinstance(raw_cfg_cands, (list, tuple)) or len(raw_cfg_cands) == 0:
                raise ValueError(
                    "Invalid stage4.ensemble.candidate_exp_ids: expected a non-empty list of "
                    f"experiment IDs, got {raw_cfg_cands!r}."
                )
            raw_cand_ids = list(raw_cfg_cands)
        else:
            raw_cand_ids = list(DEFAULT_E10_CANDIDATE_EXP_IDS)

        valid_e10_cands = {"E02", "E03", "E04", "E05", *e06_variant_ids, "E07", "E08", "E09"}
        cand_ids_cfg = list(dict.fromkeys(str(c).strip() for c in raw_cand_ids if str(c).strip()))
        if not cand_ids_cfg:
            raise ValueError("stage4.ensemble.candidate_exp_ids resolved to an empty list.")
        unknown_cands = [cid for cid in cand_ids_cfg if cid not in valid_e10_cands]
        if unknown_cands:
            raise ValueError(
                f"Unknown or unsupported E10 candidate_exp_ids: {unknown_cands}. "
                f"Allowed candidates: {sorted(valid_e10_cands)}."
            )

        invalid_cands = [
            cid for cid in cand_ids_cfg if cid in invalid_cached_meta and cid not in results
        ]
        if invalid_cands:
            raise ValueError(
                f"Cannot run E10: candidate experiment(s) {invalid_cands} failed cache/OOF "
                f"integrity validation in {resolved_paths.models_dir} "
                f"({[str(invalid_cached_meta[c]) for c in invalid_cands]}). "
                "Refusing to drop corrupted candidate(s) silently."
            )

        missing_cands = [cid for cid in cand_ids_cfg if cid not in results]
        if missing_cands:
            raise FileNotFoundError(
                f"Cannot run E10 OOF blend: missing candidate experiment(s) {missing_cands} "
                f"from configured candidate_exp_ids={cand_ids_cfg} in {resolved_paths.models_dir}. "
                "Refusing to silently drop missing candidates."
            )

        candidate_oof_paths: dict[str, Path] = {}
        candidate_oof_fingerprints: dict[str, str] = {}
        missing_oof_cands: list[str] = []
        for cid in cand_ids_cfg:
            oof_p = _resolve_artifact_path(
                results[cid].get("oof_path"),
                resolved_paths.models_dir,
            )
            if oof_p is None:
                missing_oof_cands.append(cid)
            else:
                cand_key = f"{cid}_{results[cid]['model_name']}"
                candidate_oof_paths[cand_key] = oof_p
                candidate_oof_fingerprints[cand_key] = compute_file_sha256(oof_p)

        if missing_oof_cands:
            raise FileNotFoundError(
                f"Cannot run E10 OOF blend: missing OOF artifact file(s) for candidate(s) "
                f"{missing_oof_cands} in {resolved_paths.models_dir}."
            )

        e10_ctx = _build_ctx_fps(
            "E10",
            "oof_ensemble",
            model_config={
                "ensemble_cfg": {
                    "n_random_starts": int(ens_section.get("n_random_starts", 40)),
                    "max_opt_iter": int(ens_section.get("max_opt_iter", 200)),
                    "check_reconciliation": bool(ens_section.get("check_reconciliation", True)),
                    "calibration_bounds": list(ens_section.get("calibration_bounds", [0.90, 1.10])),
                },
                "candidate_exp_ids": cand_ids_cfg,
            },
            dependency_fingerprints=candidate_oof_fingerprints,
            candidate_names=list(candidate_oof_paths.keys()),
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
        )
        e10_ref_wrmsse, e10_ref_id = best_single_wrmsse, best_single_exp_id

        def _run_e10() -> dict[str, Any]:
            candidate_oofs = {k: np.load(p) for k, p in candidate_oof_paths.items()}
            return run_e10_oof_blend_and_reconciliation(
                candidate_oofs=candidate_oofs,
                sales_val_df=sales_val_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                best_single_wrmsse=e10_ref_wrmsse,
                day_wm_yr_wk=store.day_wm_yr_wk,
                candidate_oof_fingerprints=candidate_oof_fingerprints,
                reference_exp_id=e10_ref_id,
                context_fingerprints=e10_ctx,
            )

        e10_res = _run_or_load(
            "E10",
            "oof_ensemble",
            _run_e10,
            expected_input_fingerprints=candidate_oof_fingerprints,
            expected_candidate_names=list(candidate_oof_paths.keys()),
            context_fingerprints=e10_ctx,
            reference_exp_id=e10_ref_id,
            reference_wrmsse=e10_ref_wrmsse,
            rescore_context={"candidate_oof_paths": candidate_oof_paths},
        )
        if e10_res is not None:
            results["E10"] = e10_res

    # --- E11: XGBoost Tweedie với lịch sự kiện đầy đủ + 4 đặc trưng xu hướng/nghi hết hàng ---
    e00_oof_for_cs: np.ndarray | None = None
    e00_oof_path = resolved_paths.models_dir / "oof_e00_seasonal_naive_7.npy"
    if e00_oof_path.is_file() and ("E11" in selected or "E11-DIR" in selected):
        e00_oof_for_cs = np.load(e00_oof_path)

    if "E11" in selected:
        _require_prereqs("E11", ("E08",))
    if "E11" in selected or _prereqs_satisfied(("E08",)):
        e11_ref = float(results["E08"]["val_wrmsse_mean"])
        e11_ref_id = "E08"
        e11_ctx = _build_ctx_fps(
            "E11",
            "xgboost_trend",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e11_res = _run_or_load(
            "E11",
            "xgboost_trend",
            lambda: run_xgboost_experiment(
                exp_id="E11",
                hypothesis="Full calendar days_to_next_event + 4 causal trend/stockout features",
                spec=E11_SPEC,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e11_ref,
                model_name="xgboost_trend",
                baseline_oof=e00_oof_for_cs,
                reference_exp_id=e11_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e11_ctx,
            ),
            context_fingerprints=e11_ctx,
            reference_exp_id=e11_ref_id,
            reference_wrmsse=e11_ref,
        )
        if e11_res is not None:
            results["E11"] = e11_res
            _update_best_single("E11", e11_res["val_wrmsse_mean"], e11_res)

    # --- E11-DIR: Ràng buộc đơn điệu chọn lọc (-1) trên 3 cột giá tương đối ---
    if "E11-DIR" in selected:
        _require_prereqs("E11-DIR", ("E11",))
    if "E11-DIR" in selected or _prereqs_satisfied(("E11",)):
        sel_mono_cols = tuple(
            str(c)
            for c in s4_cfg.get("e11_e13", {}).get("selective_monotone_cols", SELECTIVE_MONO_COLS)
        )
        e11_fnames = store.feature_names_for_spec(E11_SPEC)
        mono_vec = tuple(-1 if name in sel_mono_cols else 0 for name in e11_fnames)
        dir_cfg = _deep_merge(cfg, {"stage4": {"xgboost": {"monotone_constraints": mono_vec}}})
        e11_dir_ref = float(results["E11"]["val_wrmsse_mean"])
        e11_dir_ref_id = "E11"
        e11_dir_ctx = _build_ctx_fps(
            "E11-DIR",
            "xgboost_mono",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dict(dir_cfg.get("stage4", {}).get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e11_dir_res = _run_or_load(
            "E11-DIR",
            "xgboost_mono",
            lambda: run_xgboost_experiment(
                exp_id="E11-DIR",
                hypothesis="Selective monotone constraints (-1) on relative price columns",
                spec=E11_SPEC,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=dir_cfg,
                paths=resolved_paths,
                reference_wrmsse=e11_dir_ref,
                model_name="xgboost_mono",
                baseline_oof=e00_oof_for_cs,
                reference_exp_id=e11_dir_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e11_dir_ctx,
            ),
            context_fingerprints=e11_dir_ctx,
            reference_exp_id=e11_dir_ref_id,
            reference_wrmsse=e11_dir_ref,
        )
        if e11_dir_res is not None:
            results["E11-DIR"] = e11_dir_res
            _update_best_single("E11-DIR", e11_dir_res["val_wrmsse_mean"], e11_dir_res)

    # --- E12: LightGBM Tweedie L9 (Store x Dept) + Reconciliation theo thời gian ---
    if "E12" in selected:
        _require_prereqs("E12", ("E08",))
    e08_oof_p_for_l9: Path | None = None
    e08_oof_sha256: str | None = None
    if "E08" in results:
        e08_oof_p_for_l9 = _resolve_artifact_path(
            results["E08"].get("oof_path"),
            resolved_paths.models_dir,
        )
        if e08_oof_p_for_l9 is not None:
            e08_oof_sha256 = compute_file_sha256(e08_oof_p_for_l9)
    l9_expected_inputs: dict[str, str] | None = (
        {"base_e08": e08_oof_sha256} if e08_oof_sha256 is not None else {"base_e08": ""}
    )
    e11_e13_section = s4_cfg.get("e11_e13", {})

    if "E12" in selected or (_prereqs_satisfied(("E08",)) and e08_oof_p_for_l9 is not None):
        e12_ctx = _build_ctx_fps(
            "E12",
            "l9_lightgbm_reconciled",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "l9_lgbm": dict(e11_e13_section.get("l9_lgbm", {})),
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            dependency_fingerprints=l9_expected_inputs,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
        e12_ref_wrmsse = float(results["E08"]["val_wrmsse_mean"])

        def _run_e12() -> dict[str, Any]:
            if e08_oof_p_for_l9 is None:
                raise FileNotFoundError(
                    f"Cannot run E12: E08 OOF file not found in {resolved_paths.models_dir}."
                )
            e08_oof_arr = np.load(e08_oof_p_for_l9)
            return run_e12_l9_reconciliation(
                base_oof=e08_oof_arr,
                sales_val_df=sales_val_df,
                calendar_df=calendar_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_cols=day_cols,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=float(results["E08"]["val_wrmsse_mean"]),
                save_models=False,
                day_wm_yr_wk=store.day_wm_yr_wk,
                base_oof_fingerprint=e08_oof_sha256,
                reference_exp_id="E08",
                context_fingerprints=e12_ctx,
            )

        e12_res = _run_or_load(
            "E12",
            "l9_lightgbm_reconciled",
            _run_e12,
            meta_filename="e12_l9_reconciled_meta.json",
            expected_input_fingerprints=l9_expected_inputs,
            require_raw_oof_fingerprint=True,
            context_fingerprints=e12_ctx,
            reference_exp_id="E08",
            reference_wrmsse=e12_ref_wrmsse,
            rescore_context={"base_e08_oof_path": e08_oof_p_for_l9},
        )
        if e12_res is not None:
            results["E12"] = e12_res

    # --- E13: PyTorch Residual MLP + Entity Embeddings L9 + Reconciliation theo thời gian ---
    if "E13" in selected:
        _require_prereqs("E13", ("E08", "E12"))
    if "E13" in selected or (_prereqs_satisfied(("E08", "E12")) and e08_oof_p_for_l9 is not None):
        e13_ctx = _build_ctx_fps(
            "E13",
            "mlp_l9_entity_embeddings",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "e13_mlp": dict(e11_e13_section.get("e13_mlp", {})),
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            dependency_fingerprints=l9_expected_inputs,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
        e13_ref_wrmsse = float(results["E12"]["val_wrmsse_mean"])

        def _run_e13() -> dict[str, Any]:
            if e08_oof_p_for_l9 is None:
                raise FileNotFoundError(
                    f"Cannot run E13: E08 OOF file not found in {resolved_paths.models_dir}."
                )
            e08_oof_arr = np.load(e08_oof_p_for_l9)
            return run_e13_mlp_l9_reconciliation(
                base_oof=e08_oof_arr,
                sales_val_df=sales_val_df,
                calendar_df=calendar_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_cols=day_cols,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=float(results["E12"]["val_wrmsse_mean"]),
                save_models=True,
                day_wm_yr_wk=store.day_wm_yr_wk,
                base_oof_fingerprint=e08_oof_sha256,
                reference_exp_id="E12",
                context_fingerprints=e13_ctx,
            )

        e13_res = _run_or_load(
            "E13",
            "mlp_l9_entity_embeddings",
            _run_e13,
            meta_filename="e13_mlp_l9_meta.json",
            expected_input_fingerprints=l9_expected_inputs,
            require_raw_oof_fingerprint=True,
            context_fingerprints=e13_ctx,
            reference_exp_id="E12",
            reference_wrmsse=e13_ref_wrmsse,
            rescore_context={"base_e08_oof_path": e08_oof_p_for_l9},
        )
        if e13_res is not None:
            results["E13"] = e13_res

    return {
        "experiments": results,
        "final_feature_spec": asdict(downstream_spec),
        "best_lgbm_exp_id": best_lgbm_exp_id,
        "best_lgbm_wrmsse": float(best_lgbm_wrmsse),
        "best_single_exp_id": best_single_exp_id,
        "best_single_wrmsse": float(best_single_wrmsse),
        "best_objective": best_objective,
        "best_tweedie_power": best_tweedie_power,
        "downstream_objective": downstream_objective,
        "downstream_tweedie_power": downstream_tweedie_power,
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
    }


def migrate_v2_metadata_integrity(
    paths: M5Paths | None = None,
    *,
    verify_scores: bool = True,
    tol: float = 1e-6,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Di trú an toàn & idempotent cho metadata v2: chấm lại E00 fallback và gắn SHA-256.

    Nguyên tắc an toàn:
    - Mọi fingerprint được cache tin cậy chỉ được ghi khi `verify_scores=True` và toàn bộ
      kiểm tra điểm WRMSSE v2, structural-zero và dự báo phụ thuộc (E10 blend, E12/E13
      reconciliation từ E08 + raw L9, E00 fallback) đều đạt.
    - Khi `verify_scores=False`: chạy ở chế độ CHỈ ĐỌC & CHẨN ĐOÁN — không ghi metadata,
      không cập nhật bất kỳ fingerprint nào trên đĩa, phát cảnh báo rõ kết quả chưa xác minh.
    - Lập kế hoạch và xác minh trọn bộ trước khi ghi (two-phase): nếu một mô hình phụ thuộc
      thất bại, không có tệp metadata nào bị cập nhật dở dang.
    """
    base_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage4_config(config, base_paths)
    resolved_paths = (
        _apply_config_paths(base_paths, cfg, explicit_override=config)
        if paths is None or config is not None
        else base_paths
    )
    models_dir = resolved_paths.models_dir
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    meta_files = sorted(models_dir.glob("*_meta.json"))
    if not meta_files:
        raise FileNotFoundError(f"No *_meta.json files found in {models_dir}")

    unverified_warning: str | None = None
    if not verify_scores:
        unverified_warning = (
            "migrate_v2_metadata_integrity(verify_scores=False) is running in read-only "
            "diagnostic mode: scores and dependent forecasts are NOT verified and NO "
            "metadata or cache fingerprints will be written to disk."
        )
        warnings.warn(unverified_warning, UserWarning, stacklevel=2)

    sales_mat: np.ndarray | None = None
    price_mat: np.ndarray | None = None
    evaluator: M5HierarchyMatrixEvaluator | None = None
    fold_splits: list[dict[str, Any]] | None = None
    sales_val_df: pd.DataFrame | None = None
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )

    if verify_scores:
        valid_end_day = _validate_valid_end_day(
            int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
        )
        calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
            raw_dir=resolved_paths.raw_data_dir,
            valid_end_day=valid_end_day,
        )
        folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
        folds_path = resolved_paths.processed_data_dir / folds_filename
        embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
        folds_df = validate_locked_folds_frame(
            pd.read_csv(folds_path),
            valid_end_day=valid_end_day,
            embargo_days=embargo_days,
        )
        day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
        day_to_col_idx = {int(d): idx for idx, d in enumerate(d_nums)}
        fold_splits = _extract_fold_splits(folds_df, day_to_col_idx)
        sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32, copy=False)
        price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
        evaluator = M5HierarchyMatrixEvaluator(sales_val_df[list(HIERARCHY_METADATA_COLS)])

    loaded_meta: dict[str, tuple[Path, dict[str, Any]]] = {}
    oof_paths_by_id: dict[str, Path] = {}
    oof_sha_by_id: dict[str, str] = {}

    for mp in meta_files:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid metadata at {mp}: expected JSON object, got {type(payload).__name__}"
            )
        exp_id = str(payload.get("exp_id", ""))
        if not exp_id:
            continue
        if payload.get("metric_version") != WRMSSE_METRIC_VERSION:
            raise ValueError(
                f"[{exp_id}] Cannot migrate metadata with incompatible metric_version="
                f"{payload.get('metric_version')!r} (expected {WRMSSE_METRIC_VERSION!r})"
            )
        oof_p = _resolve_artifact_path(payload.get("oof_path"), mp.parent)
        if oof_p is None:
            raise FileNotFoundError(f"[{exp_id}] OOF file not found for {mp}")
        oof_arr = np.load(oof_p, allow_pickle=False)
        if (
            not isinstance(oof_arr, np.ndarray)
            or not np.issubdtype(oof_arr.dtype, np.number)
            or np.issubdtype(oof_arr.dtype, np.complexfloating)
            or oof_arr.ndim != 3
            or not np.isfinite(oof_arr).all()
        ):
            raise ValueError(f"[{exp_id}] OOF array is invalid or non-finite: {oof_p}")

        if verify_scores:
            assert sales_mat is not None and price_mat is not None
            assert evaluator is not None and fold_splits is not None
            if (
                oof_arr.shape[0] != len(fold_splits)
                or oof_arr.shape[1] != sales_mat.shape[0]
                or not all(oof_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
            ):
                raise ValueError(
                    f"[{exp_id}] OOF shape mismatch for {oof_p}: got {oof_arr.shape}, "
                    f"expected ({len(fold_splits)}, {sales_mat.shape[0]}, horizon)"
                )
            recomputed_folds: list[float] = []
            for f_pos, sp in enumerate(fold_splits):
                ev = evaluator.evaluate_fold(
                    train_sales_2d=sales_mat[:, sp["train_idx"]],
                    train_prices_2d=price_mat[:, sp["train_idx"]],
                    val_true_2d=sales_mat[:, sp["val_idx"]],
                    val_pred_2d=oof_arr[f_pos],
                    weight_window_days=weight_window_days,
                )
                recomputed_folds.append(float(ev["wrmsse"]))
            raw_stored_folds = payload.get("fold_wrmsse")
            if not isinstance(raw_stored_folds, list) or len(raw_stored_folds) != len(
                recomputed_folds
            ):
                raise ValueError(f"[{exp_id}] Stored fold_wrmsse length mismatch or invalid type")
            stored_folds: list[float] = []
            for v in raw_stored_folds:
                if v is None or isinstance(v, bool):
                    raise ValueError(f"[{exp_id}] Invalid stored fold_wrmsse entry: {v!r}")
                fv = float(v)
                if not np.isfinite(fv):
                    raise ValueError(f"[{exp_id}] Non-finite stored fold_wrmsse entry: {v!r}")
                stored_folds.append(fv)
            stored_mean_raw = payload.get("val_wrmsse_mean")
            if stored_mean_raw is None or isinstance(stored_mean_raw, bool):
                raise ValueError(f"[{exp_id}] Invalid stored val_wrmsse_mean: {stored_mean_raw!r}")
            stored_mean = float(stored_mean_raw)
            if not np.isfinite(stored_mean):
                raise ValueError(f"[{exp_id}] Non-finite stored val_wrmsse_mean: {stored_mean!r}")
            max_fold_diff = max(
                abs(a - b) for a, b in zip(recomputed_folds, stored_folds)
            )
            mean_diff = abs(float(np.mean(recomputed_folds)) - stored_mean)
            if (
                not np.isfinite(max_fold_diff)
                or not np.isfinite(mean_diff)
                or max_fold_diff > tol
                or mean_diff > tol
            ):
                raise ValueError(
                    f"[{exp_id}] Refusing to certify stale metadata: WRMSSE mismatch "
                    f"(max_fold_diff={max_fold_diff:.2e}, mean_diff={mean_diff:.2e})"
                )
            need_sz = exp_id not in {"E00", "E01"}
            if need_sz:
                audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
                if not audit["compliant"]:
                    raise ValueError(
                        f"[{exp_id}] Refusing to certify metadata: structural-zero audit failed "
                        f"(n_unreleased_nonzero={audit['n_unreleased_nonzero']})"
                    )

        loaded_meta[exp_id] = (mp, payload)
        oof_paths_by_id[exp_id] = oof_p
        oof_sha_by_id[exp_id] = compute_file_sha256(oof_p)

    report: dict[str, Any] = {
        "models_dir": str(models_dir),
        "verified": bool(verify_scores),
        "read_only": not bool(verify_scores),
        "status": "verified_and_applied" if verify_scores else "unverified_read_only",
        "warning": unverified_warning,
        "updated_files": [],
        "unchanged_files": [],
        "planned_updates": [],
        "e00_fallback_before": None,
        "e00_fallback_after": None,
        "fingerprints": dict(oof_sha_by_id),
    }

    # Precompute L9 group codes & price masks if E12 or E13 need reconciliation verification.
    group_codes: np.ndarray | None = None
    price_val_masks: list[np.ndarray] | None = None
    if verify_scores and any(eid in loaded_meta for eid in ("E12", "E13")):
        assert sales_val_df is not None and price_mat is not None and fold_splits is not None
        _, group_codes = _build_l9_metadata(sales_val_df)
        price_val_masks = [
            np.isfinite(price_mat[:, sp["val_idx"]]) & (price_mat[:, sp["val_idx"]] > 0.0)
            for sp in fold_splits
        ]

    # Phase 1: Lập kế hoạch & xác minh toàn bộ mô hình trước khi ghi bất kỳ tệp nào.
    planned_writes: list[tuple[Path, dict[str, Any]]] = []
    unchanged_candidates: list[str] = []

    for exp_id, (mp, orig_payload) in sorted(loaded_meta.items()):
        new_payload = dict(orig_payload)
        new_payload["oof_sha256"] = oof_sha_by_id[exp_id]
        new_payload["fingerprint_algorithm"] = OOF_FINGERPRINT_ALGORITHM

        # --- E00: chấm lại fallback 28 ngày bằng WRMSSE v2 và gắn fallback_oof_sha256 ---
        if exp_id == "E00" and orig_payload.get("fallback_oof_path"):
            fb_p = _resolve_artifact_path(orig_payload.get("fallback_oof_path"), mp.parent)
            if fb_p is None:
                raise FileNotFoundError(f"[E00] Fallback OOF file not found: {orig_payload}")
            fb_arr = np.load(fb_p)
            if fb_arr.ndim != 3 or not np.isfinite(fb_arr).all() or float(np.min(fb_arr)) < 0.0:
                raise ValueError(
                    "[E00] Fallback OOF is invalid or has negative/non-finite cells"
                )
            report["e00_fallback_before"] = {
                "fallback_fold_wrmsse": list(orig_payload.get("fallback_fold_wrmsse", [])),
                "fallback_val_wrmsse_mean": orig_payload.get("fallback_val_wrmsse_mean"),
                "fallback_val_wrmsse_std": orig_payload.get("fallback_val_wrmsse_std"),
            }
            if verify_scores:
                assert sales_mat is not None and price_mat is not None
                assert evaluator is not None and fold_splits is not None
                if (
                    fb_arr.shape[0] != len(fold_splits)
                    or fb_arr.shape[1] != sales_mat.shape[0]
                    or not all(fb_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
                ):
                    raise ValueError(f"[E00] Fallback OOF shape mismatch: {fb_arr.shape}")
                fb_folds: list[float] = []
                for f_pos, sp in enumerate(fold_splits):
                    fb_ev = evaluator.evaluate_fold(
                        train_sales_2d=sales_mat[:, sp["train_idx"]],
                        train_prices_2d=price_mat[:, sp["train_idx"]],
                        val_true_2d=sales_mat[:, sp["val_idx"]],
                        val_pred_2d=fb_arr[f_pos],
                        weight_window_days=weight_window_days,
                    )
                    fb_folds.append(float(fb_ev["wrmsse"]))
                fb_mean = float(np.mean(fb_folds))
                fb_std = float(np.std(fb_folds, ddof=0))
                new_payload["fallback_fold_wrmsse"] = fb_folds
                new_payload["fallback_val_wrmsse_mean"] = fb_mean
                new_payload["fallback_val_wrmsse_std"] = fb_std
                report["e00_fallback_after"] = {
                    "fallback_fold_wrmsse": fb_folds,
                    "fallback_val_wrmsse_mean": fb_mean,
                    "fallback_val_wrmsse_std": fb_std,
                }
            new_payload["fallback_oof_sha256"] = compute_file_sha256(fb_p)

        # --- E10: xác minh tái tạo ensemble từ các candidate OOF trước khi gắn fingerprint ---
        if exp_id == "E10":
            cand_names = list(orig_payload.get("candidate_names") or [])
            if not cand_names:
                raise ValueError("[E10] Missing candidate_names in metadata")
            cand_fps: dict[str, str] = {}
            cand_arrays: list[np.ndarray] = []
            for cname in cand_names:
                cid = cname.split("_", 1)[0]
                if cid not in oof_paths_by_id:
                    raise FileNotFoundError(
                        f"[E10] Candidate OOF for {cname!r} (id={cid}) not found in {models_dir}"
                    )
                cand_fps[cname] = oof_sha_by_id[cid]
                if verify_scores:
                    cand_arrays.append(np.load(oof_paths_by_id[cid]))
            if verify_scores:
                assert sales_val_df is not None and price_mat is not None
                assert fold_splits is not None
                e10_stored = np.load(oof_paths_by_id["E10"])
                lofo_w = orig_payload.get("lofo_weights_per_fold") or []
                lofo_scales = orig_payload.get("lofo_cat_scales_per_fold") or []
                if len(lofo_w) != len(fold_splits):
                    raise ValueError("[E10] lofo_weights_per_fold length mismatch")
                rec_applied = bool(orig_payload.get("reconciliation_applied", False))
                cat_arr = sales_val_df["cat_id"].astype(str).to_numpy()
                rebuilt_e10 = np.empty_like(e10_stored, dtype=np.float32)
                for f_pos, sp in enumerate(fold_splits):
                    weights = np.asarray(lofo_w[f_pos], dtype=np.float64)
                    if weights.ndim != 1 or len(weights) != len(cand_arrays) or not np.isfinite(
                        weights
                    ).all():
                        raise ValueError(
                            f"[E10] Invalid or non-finite lofo_weights_per_fold at fold {f_pos}"
                        )
                    blend_f = np.zeros_like(cand_arrays[0][f_pos], dtype=np.float64)
                    for w_i, arr_i in zip(weights, cand_arrays):
                        if w_i != 0.0:
                            blend_f += w_i * arr_i[f_pos].astype(np.float64)
                    blend_f = blend_f.astype(np.float32).astype(np.float64)
                    if rec_applied and f_pos < len(lofo_scales):
                        scales_map = lofo_scales[f_pos]
                        for cat_name, sc in scales_map.items():
                            sc_f = float(sc)
                            if not np.isfinite(sc_f):
                                raise ValueError(
                                    f"[E10] Non-finite category scale for {cat_name!r} "
                                    f"at fold {f_pos}"
                                )
                            blend_f[cat_arr == str(cat_name)] *= sc_f
                    val_prices = price_mat[:, sp["val_idx"]]
                    unreleased = (~np.isfinite(val_prices)) | (val_prices <= 0.0)
                    blend_f[unreleased] = 0.0
                    rebuilt_e10[f_pos] = np.clip(blend_f, 0.0, None).astype(np.float32)
                max_diff = float(np.max(np.abs(rebuilt_e10 - e10_stored)))
                if not np.isfinite(max_diff) or max_diff > 1e-5:
                    raise ValueError(
                        f"[E10] Refusing to certify input fingerprints: rebuilt ensemble differs "
                        f"from stored OOF (max_abs_diff={max_diff:.2e})"
                    )
            new_payload["input_oof_fingerprints"] = cand_fps

        # --- E12 & E13: xác minh tái tạo reconciliation từ E08 + raw L9 ---
        if exp_id in {"E12", "E13"}:
            if "E08" not in oof_paths_by_id:
                raise FileNotFoundError(f"[{exp_id}] Base E08 OOF not found in {models_dir}")
            raw_p = _resolve_artifact_path(orig_payload.get("raw_oof_path"), mp.parent)
            if raw_p is None:
                raise FileNotFoundError(f"[{exp_id}] Raw L9 OOF file not found")
            raw_sha = compute_file_sha256(raw_p)
            if verify_scores:
                assert group_codes is not None and price_val_masks is not None
                e08_arr = np.load(oof_paths_by_id["E08"])
                raw_arr = np.load(raw_p)
                if not np.isfinite(raw_arr).all():
                    raise ValueError(f"[{exp_id}] Raw L9 OOF contains non-finite values: {raw_p}")
                rec_stored = np.load(oof_paths_by_id[exp_id])
                lams = [float(v) for v in orig_payload.get("nested_lofo_lambdas_e08", [])]
                cbounds = orig_payload.get("clip_bounds", [0.75, 1.25])
                clip_tuple = (float(cbounds[0]), float(cbounds[1]))
                if len(lams) != rec_stored.shape[0]:
                    raise ValueError(f"[{exp_id}] nested_lofo_lambdas_e08 length mismatch")
                rebuilt = np.empty_like(rec_stored, dtype=np.float32)
                for f_pos, lam_f in enumerate(lams):
                    rec_f = reconcile_l9_to_l12(
                        base_oof=e08_arr[f_pos : f_pos + 1],
                        l9_pred=raw_arr[f_pos : f_pos + 1],
                        group_codes=group_codes,
                        lam=lam_f,
                        price_val_masks=[price_val_masks[f_pos]],
                        clip_bounds=clip_tuple,
                    )
                    rebuilt[f_pos] = rec_f[0].astype(np.float32)
                max_diff = float(np.max(np.abs(rebuilt - rec_stored)))
                if not np.isfinite(max_diff) or max_diff > 1e-5:
                    raise ValueError(
                        f"[{exp_id}] Refusing to certify input fingerprints: rebuilt "
                        f"reconciliation from E08 + raw L9 differs from stored OOF "
                        f"(max_abs_diff={max_diff:.2e})"
                    )
            new_payload["raw_oof_sha256"] = raw_sha
            new_payload["input_oof_fingerprints"] = {"base_e08": oof_sha_by_id["E08"]}

        portable_new = _prepare_portable_meta_payload(new_payload, resolved_paths.root)
        if portable_new != orig_payload:
            planned_writes.append((mp, portable_new))
            report["planned_updates"].append(str(mp))
        else:
            unchanged_candidates.append(str(mp))

    # Phase 2: Chỉ ghi khi `verify_scores=True` và toàn bộ kiểm tra ở Phase 1 đã đạt.
    if verify_scores:
        for mp, portable_new in planned_writes:
            _atomic_write_json(mp, portable_new)
            report["updated_files"].append(str(mp))
        report["unchanged_files"] = unchanged_candidates
    else:
        report["updated_files"] = []
        report["unchanged_files"] = [str(mp) for _, (mp, _) in sorted(loaded_meta.items())]

    return report


STAGE3_4_FIGURE_NAMES: tuple[str, ...] = (
    "stage3_temporal_cv_splits.png",
    "stage3_baseline_comparison.png",
    "stage3_sanity_checks.png",
    "stage4_experiment_progression.png",
    "stage4_fe_and_hierarchy_impact.png",
    "stage4_loss_and_model_diversity.png",
    "stage4_optuna_tuning.png",
    "stage4_ensemble_and_reconciliation.png",
    "stage4_l9_reconciliation_and_dl.png",
)


def _mean_level_scores(meta: dict[str, Any]) -> list[float]:
    """Tính WRMSSE trung bình qua các fold cho từng cấp phân cấp 1..12."""
    fold_levels = meta["fold_level_wrmsse"]
    fold_keys = sorted(fold_levels.keys(), key=int)
    return [
        float(np.mean([float(fold_levels[fk][str(lv)]) for fk in fold_keys]))
        for lv in range(1, 13)
    ]


def generate_stage3_4_figures(
    paths: M5Paths | None = None,
    output_dir: Path | None = None,
    dpi: int = 300,
    config: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Tái tạo trọn bộ biểu đồ Giai đoạn 3–4 (300 DPI) từ các artifact TV2 đã lưu.

    - Khi `paths=None` (mặc định), tự động nạp cấu hình để dùng đúng kho v2
      (`models/v2_m5_guide_wrmsse/`, `reports/v2_m5_guide_wrmsse/`,
      `reports/v2_m5_guide_wrmsse/figures/`), bảo toàn tuyệt đối biểu đồ v1.
    - Khi truyền `paths` tường minh cùng `config`, áp dụng `_apply_config_paths`.
    - Nếu thiếu tệp phụ không bắt buộc (`stage3_sanity_checks.json` hoặc `e09_optuna_study.json`),
      bỏ qua minh bạch riêng biểu đồ tương ứng kèm cảnh báo thay vì dừng toàn bộ hay sao chép
      dữ liệu v1 dưới nhãn v2.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if paths is None:
        base_paths = M5Paths.from_root()
        cfg = _resolve_stage3_config(config, base_paths)
        resolved_paths = _apply_config_paths(base_paths, cfg, explicit_override=config)
    elif config is not None:
        cfg = _resolve_stage3_config(config, paths)
        resolved_paths = _apply_config_paths(paths, cfg, explicit_override=config)
    else:
        resolved_paths = paths

    out_dir = Path(output_dir) if output_dir is not None else resolved_paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_path = resolved_paths.processed_data_dir / "folds.csv"
    exp_csv_path = resolved_paths.reports_dir / "experiments.csv"
    sanity_path = resolved_paths.reports_dir / "stage3_sanity_checks.json"
    optuna_path = resolved_paths.models_dir / "e09_optuna_study.json"

    for req_path in (folds_path, exp_csv_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Required Stage 3-4 artifact not found: {req_path}")

    folds_df = pd.read_csv(folds_path)
    exp_df = pd.read_csv(exp_csv_path)

    sanity: dict[str, Any] | None = None
    if sanity_path.is_file():
        with sanity_path.open("r", encoding="utf-8") as fh:
            sanity = json.load(fh)
    else:
        warnings.warn(
            f"Skipping stage3_sanity_checks.png: missing {sanity_path}. "
            "Refusing to substitute historical v1 sanity check results under v2.",
            UserWarning,
            stacklevel=2,
        )

    optuna_study: dict[str, Any] | None = None
    if optuna_path.is_file():
        with optuna_path.open("r", encoding="utf-8") as fh:
            optuna_study = json.load(fh)
    else:
        warnings.warn(
            f"Skipping stage4_optuna_tuning.png: missing {optuna_path}. "
            "Refusing to substitute historical v1 Optuna search history under v2.",
            UserWarning,
            stacklevel=2,
        )

    meta_by_id: dict[str, dict[str, Any]] = {}
    for mp in sorted(resolved_paths.models_dir.glob("*_meta.json")):
        with mp.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if "exp_id" in payload:
            meta_by_id[str(payload["exp_id"])] = payload

    core_ids = (
        "E00",
        "E01",
        "E02",
        "E03",
        "E04",
        "E05",
        "E06a",
        "E06b",
        "E07",
        "E08",
        "E09",
        "E10",
        "E11",
        "E11-DIR",
        "E12",
        "E13",
    )
    missing_meta = [eid for eid in core_ids if eid not in meta_by_id]
    if missing_meta:
        raise FileNotFoundError(f"Missing model metadata JSON for: {missing_meta}")

    outputs: dict[str, Path] = {}
    level_labels = [f"L{i}" for i in range(1, 13)]

    # 1. Stage 3: 5-Fold Expanding Origin CV splits (`d_1..d_1913`, Test sealed `d_1914..d_1941`).
    fig, ax = plt.subplots(figsize=(12, 4.8))
    fold_ids = sorted(int(f) for f in folds_df["fold"].unique())
    for pos, fid in enumerate(fold_ids):
        sub = folds_df[folds_df["fold"] == fid]
        tr = sub[sub["split"] == "train"]["d_num"]
        va = sub[sub["split"] == "val"]["d_num"]
        ax.barh(
            pos,
            int(tr.max()) - int(tr.min()) + 1,
            left=int(tr.min()),
            color="#4C72B0",
            label="Train" if pos == 0 else None,
        )
        ax.barh(
            pos,
            int(va.max()) - int(va.min()) + 1,
            left=int(va.min()),
            color="#DD8452",
            label="Val (28d)" if pos == 0 else None,
        )
    ax.axvspan(1914, 1941, color="#C44E52", alpha=0.25, label="Sealed Test (d_1914..d_1941)")
    ax.set_yticks(range(len(fold_ids)))
    ax.set_yticklabels([f"Fold {f}" for f in fold_ids])
    ax.set_xlabel("Day Index (d_num)")
    ax.set_title("5-Fold Expanding Origin Temporal CV Splits (Stage 3 — L1.1 Sealed)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    p1 = out_dir / "stage3_temporal_cv_splits.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    outputs["stage3_temporal_cv_splits"] = p1

    # 2. Stage 3: Baseline Tier-1 (E00) vs Tier-2 (E01) across folds and 12 hierarchy levels.
    e00, e01 = meta_by_id["E00"], meta_by_id["E01"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(e01["fold_wrmsse"]))
    w = 0.27
    ax1.bar(x - w, e00["fold_wrmsse"], w, label=f"E00 Naive(7) ({e00['val_wrmsse_mean']:.4f})")
    if "fallback_fold_wrmsse" in e00:
        ax1.bar(
            x,
            e00["fallback_fold_wrmsse"],
            w,
            label=f"E00 Ref(28) ({e00['fallback_val_wrmsse_mean']:.4f})",
        )
    ax1.bar(x + w, e01["fold_wrmsse"], w, label=f"E01 LGBM ({e01['val_wrmsse_mean']:.4f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {i}" for i in range(len(x))])
    ax1.set_ylabel("Hierarchical WRMSSE (12 levels)")
    ax1.set_title("Stage 3 Baselines per Fold (E00 vs E01)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(level_labels, _mean_level_scores(e00), marker="s", label="E00 SeasonalNaive(7)")
    ax2.plot(level_labels, _mean_level_scores(e01), marker="o", label="E01 LightGBM Tweedie")
    ax2.set_ylabel("Mean WRMSSE across 5 folds")
    ax2.set_title("WRMSSE by M5 Hierarchy Level (L1..L12)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    p2 = out_dir / "stage3_baseline_comparison.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    outputs["stage3_baseline_comparison"] = p2

    # 3. Stage 3: 3 Sanity Checks (Gate 3) — chỉ vẽ khi có đúng artifact cùng phiên bản.
    if sanity is not None:
        c1 = sanity["checks"]["check_1_initial_loss_and_metric"]
        c2 = sanity["checks"]["check_2_zero_input_baseline"]
        c3 = sanity["checks"]["check_3_single_subset_overfit"]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))
        ax1.bar(
            ["Train Mean", "Fold0 Init", "E01 OOF", "E00 OOF"],
            [
                c1["train_mean_5fold"],
                c1["fold0_init_pred_mean"],
                c1["e01_oof_mean"],
                c1["e00_oof_mean"],
            ],
            color=["#7F7F7F", "#55A868", "#4C72B0", "#DD8452"],
        )
        ax1.set_title(f"Check #1 Scale Sanity (Init/Train={c1['init_to_train_ratio']:.4f})")
        ax1.set_ylabel("Mean Daily Sales")
        ax1.grid(axis="y", alpha=0.3)

        fx = np.arange(len(c2["e01_fold_wrmsse"]))
        ax2.bar(fx - 0.18, c2["zero_input_fold_wrmsse"], 0.36, label="Zero-Input", color="#C44E52")
        ax2.bar(fx + 0.18, c2["e01_fold_wrmsse"], 0.36, label="E01 Real X", color="#4C72B0")
        ax2.set_xticks(fx)
        ax2.set_xticklabels([f"F{i}" for i in range(len(fx))])
        ax2.set_title(f"Check #2 Zero-Input (-{c2['wrmsse_improvement_pct']:.1f}%)")
        ax2.set_ylabel("WRMSSE")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)

        ax3.bar(
            ["Init RMSSE", "Final RMSSE", "Init RMSE", "Final RMSE"],
            [
                c3["initial_train_rmsse_mean"],
                c3["final_train_rmsse_mean"],
                c3["initial_train_rmse"],
                c3["final_train_rmse"],
            ],
            color=["#DD8452", "#55A868", "#DD8452", "#55A868"],
        )
        ax3.set_title(f"Check #3 Subset Overfit (-{c3['rmsse_reduction_pct']:.1f}%)")
        ax3.grid(axis="y", alpha=0.3)
        p3 = out_dir / "stage3_sanity_checks.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=dpi)
        plt.close(fig)
        outputs["stage3_sanity_checks"] = p3

    # 4. Stage 4: E00..E13 Progression & Resource Trade-off.
    core_rows = exp_df.set_index("exp_id").loc[list(core_ids)].reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    colors = [
        "#8C8C8C"
        if d == "baseline"
        else (
            "#2CA02C"
            if eid == "E13"
            else (
                "#55A868"
                if eid in ("E10", "E12")
                else ("#4C72B0" if d == "keep" else "#C44E52")
            )
        )
        for eid, d in zip(core_rows["exp_id"], core_rows["decision"])
    ]
    ax1.bar(
        core_rows["exp_id"],
        core_rows["val_wrmsse_mean"],
        yerr=core_rows["val_wrmsse_std"],
        color=colors,
        capsize=3,
    )
    ax1.set_ylabel("Hierarchical WRMSSE (mean +/- std)")
    ax1.set_title("1-Variable Experiment Progression (E00..E13)")
    ax1.tick_params(axis="x", rotation=40)
    ax1.grid(axis="y", alpha=0.3)

    sizes = np.clip(core_rows["peak_ram_mb"].to_numpy(dtype=float) / 20.0, 40.0, 900.0)
    ax2.scatter(
        core_rows["train_time_sec"] / 60.0,
        core_rows["val_wrmsse_mean"],
        s=sizes,
        c=colors,
        alpha=0.8,
        edgecolors="black",
    )
    scatter_label_offsets: dict[str, tuple[float, float]] = {
        "E00": (10, -3),
        "E01": (-28, 14),
        "E02": (-30, -14),
        "E03": (-18, 16),
        "E04": (16, 10),
        "E05": (-36, -20),
        "E06a": (18, -12),
        "E06b": (18, -2),
        "E07": (16, 12),
        "E08": (16, -24),
        "E09": (-10, -24),
        "E10": (-24, -26),
        "E11": (18, 12),
        "E11-DIR": (-32, 34),
        "E12": (-30, 14),
        "E13": (12, -16),
    }
    for _, r in core_rows.iterrows():
        eid_str = str(r["exp_id"])
        dx, dy = scatter_label_offsets.get(eid_str, (6, 6))
        dist = float(np.hypot(dx, dy))
        arrow_kw = (
            {"arrowstyle": "-", "color": "#666666", "lw": 0.6, "alpha": 0.6}
            if dist >= 16.0
            else None
        )
        ax2.annotate(
            eid_str,
            (float(r["train_time_sec"]) / 60.0, float(r["val_wrmsse_mean"])),
            fontsize=8,
            xytext=(dx, dy),
            textcoords="offset points",
            arrowprops=arrow_kw,
        )
    ax2.axvline(45.0, color="#C44E52", linestyle="--", label="CV Budget 45 min")
    ax2.margins(x=0.08, y=0.10)
    ax2.set_xlabel("5-Fold CV Step Runtime (minutes; GPU: E07, E08, E11, E11-DIR, E13)")
    ax2.set_ylabel("Mean Val WRMSSE")
    ax2.set_title("WRMSSE vs Step Runtime & Peak RAM (bubble size; E10 E2E=49.4m)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    p4 = out_dir / "stage4_experiment_progression.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    outputs["stage4_experiment_progression"] = p4

    # 5. Stage 4: Feature & Constraint Delta (E02..E05, E11/E11-DIR) & 12-Level Hierarchy Impact.
    fe_steps = [
        ("E02 ZeroFilt", meta_by_id["E02"]["val_wrmsse_mean"] - e01["val_wrmsse_mean"]),
        (
            "E03 CausalLags",
            meta_by_id["E03"]["val_wrmsse_mean"] - meta_by_id["E02"]["val_wrmsse_mean"],
        ),
        (
            "E04 LOO TE",
            meta_by_id["E04"]["val_wrmsse_mean"] - meta_by_id["E03"]["val_wrmsse_mean"],
        ),
        (
            "E05 Price+SNAP",
            meta_by_id["E05"]["val_wrmsse_mean"] - meta_by_id["E03"]["val_wrmsse_mean"],
        ),
        (
            "E11 Trend/Stock",
            meta_by_id["E11"]["val_wrmsse_mean"] - meta_by_id["E08"]["val_wrmsse_mean"],
        ),
        (
            "E11-DIR Mono",
            meta_by_id["E11-DIR"]["val_wrmsse_mean"] - meta_by_id["E11"]["val_wrmsse_mean"],
        ),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
    fe_labels = [s[0] for s in fe_steps]
    fe_deltas = [float(s[1]) for s in fe_steps]
    ax1.barh(
        fe_labels,
        fe_deltas,
        color=["#55A868" if d < 0 else "#C44E52" for d in fe_deltas],
    )
    ax1.axvline(0.0, color="black", linewidth=0.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Delta Val WRMSSE vs Reference")
    ax1.set_title("1-Variable Feature & Constraint Impact (E02..E05, E11/E11-DIR)")
    ax1.grid(axis="x", alpha=0.3)

    for eid, lbl in (
        ("E01", "E01 Baseline"),
        ("E03", "E03 + CausalLags"),
        ("E08", "E08 XGBoost"),
        ("E10", "E10 Ensemble"),
        ("E12", "E12 + L9 LGBM Rec"),
        ("E13", "E13 + L9 MLP Rec"),
    ):
        ax2.plot(level_labels, _mean_level_scores(meta_by_id[eid]), marker="o", label=lbl)
    ax2.set_ylabel("Mean WRMSSE (5 folds)")
    ax2.set_title("Hierarchy Level WRMSSE Progression (L1..L12)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    p5 = out_dir / "stage4_fe_and_hierarchy_impact.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=dpi)
    plt.close(fig)
    outputs["stage4_fe_and_hierarchy_impact"] = p5

    # 6. Stage 4: Loss Function Comparison (E05/E06a/E06b) & Model Diversity (E07..E13).
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
    loss_ids = ("E05", "E06a", "E06b")
    ax1.bar(
        ["E05 Tweedie 1.1", "E06a Tweedie 1.2", "E06b Poisson"],
        [meta_by_id[eid]["val_wrmsse_mean"] for eid in loss_ids],
        yerr=[meta_by_id[eid]["val_wrmsse_std"] for eid in loss_ids],
        color=["#4C72B0", "#C44E52", "#C44E52"],
        capsize=4,
    )
    ax1.set_ylabel("Val WRMSSE (mean +/- std)")
    ax1.set_title("Loss Function Comparison on 37 Features")
    ax1.grid(axis="y", alpha=0.3)

    for eid, lbl in (
        ("E07", "E07 CatBoost"),
        ("E09", "E09 LGBM Optuna"),
        ("E08", "E08 XGBoost"),
        ("E10", "E10 OOF Ensemble"),
        ("E12", "E12 L9 LGBM Rec"),
        ("E13", "E13 L9 MLP Rec"),
    ):
        f_vals = meta_by_id[eid]["fold_wrmsse"]
        ax2.plot([f"F{i}" for i in range(len(f_vals))], f_vals, marker="o", label=lbl)
    ax2.set_ylabel("Fold WRMSSE")
    ax2.set_title("Model Family Diversity across 5 Folds")
    ax2.legend()
    ax2.grid(alpha=0.3)
    p6 = out_dir / "stage4_loss_and_model_diversity.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=dpi)
    plt.close(fig)
    outputs["stage4_loss_and_model_diversity"] = p6

    # 7. Stage 4: Optuna TPE Search History & E05 vs E09 5-Fold Comparison (khi có study cùng bản).
    if optuna_study is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.0))
        comp_x, comp_y, prun_x, prun_y = [], [], [], []
        best_curve_x, best_curve_y = [], []
        best_so_far = float("inf")
        for tr in optuna_study["trials"]:
            t_num = int(tr["trial"])
            if tr.get("status") == "complete" and tr.get("wrmsse") is not None:
                val = float(tr["wrmsse"])
                comp_x.append(t_num)
                comp_y.append(val)
                best_so_far = min(best_so_far, val)
                best_curve_x.append(t_num)
                best_curve_y.append(best_so_far)
            else:
                p_val = tr.get("partial_wrmsse")
                if p_val is not None:
                    prun_x.append(t_num)
                    prun_y.append(float(p_val))
        ax1.scatter(comp_x, comp_y, label="Complete", color="#4C72B0", s=60)
        if prun_x:
            ax1.scatter(prun_x, prun_y, marker="X", label="Pruned (partial)", color="#C44E52", s=60)
        ax1.plot(best_curve_x, best_curve_y, linestyle="--", color="#55A868", label="Best-so-far")
        ax1.set_xticks(range(int(optuna_study["n_trials"])))
        ax1.set_xticklabels([f"T{i}" for i in range(int(optuna_study["n_trials"]))])
        ax1.set_ylabel("Search Objective WRMSSE")
        ax1.set_title(
            f"Optuna {optuna_study['sampler']} "
            f"(Best T{optuna_study['best_trial_number']}={optuna_study['best_search_wrmsse']:.4f})"
        )
        ax1.legend()
        ax1.grid(alpha=0.3)

        e05_f = meta_by_id["E05"]["fold_wrmsse"]
        e09_f = meta_by_id["E09"]["fold_wrmsse"]
        fx = np.arange(len(e09_f))
        ax2.bar(fx - 0.18, e05_f, 0.36, label="E05 Default", color="#DD8452")
        ax2.bar(fx + 0.18, e09_f, 0.36, label="E09 Tuned", color="#4C72B0")
        ax2.set_xticks(fx)
        ax2.set_xticklabels([f"F{i}" for i in range(len(e09_f))])
        ax2.set_ylabel("Fold WRMSSE")
        ax2.set_title("5-Fold CV Refit: E05 Default vs E09 Optuna Tuned")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)
        p7 = out_dir / "stage4_optuna_tuning.png"
        fig.tight_layout()
        fig.savefig(p7, dpi=dpi)
        plt.close(fig)
        outputs["stage4_optuna_tuning"] = p7

    # 8. Stage 4: E10 Nested LOFO Weights, Cat-Scale Reconciliation & Cold-Start (Satisficing #3).
    e10 = meta_by_id["E10"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.0))
    cand_names = list(e10["candidate_names"])
    idx_xgb = cand_names.index("E08_xgboost")
    idx_lgb = cand_names.index("E09_lightgbm_tuned")
    lofo_w = e10["lofo_weights_per_fold"]
    w_xgb = [float(row[idx_xgb]) * 100.0 for row in lofo_w] + [
        float(e10["consensus_weights"]["E08_xgboost"]) * 100.0
    ]
    w_lgb = [float(row[idx_lgb]) * 100.0 for row in lofo_w] + [
        float(e10["consensus_weights"]["E09_lightgbm_tuned"]) * 100.0
    ]
    lbls = [f"F{i}" for i in range(len(lofo_w))] + ["Consensus"]
    ax1.bar(lbls, w_xgb, label="E08 XGBoost", color="#4C72B0")
    ax1.bar(lbls, w_lgb, bottom=w_xgb, label="E09 LGBM Optuna", color="#8172B3")
    ax1.set_ylabel("Blend Weight (%)")
    ax1.set_title("E10 Nested LOFO Blend Weights")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    fl = [f"F{i}" for i in range(len(e10["fold_wrmsse"]))]
    ax2.plot(fl, meta_by_id["E08"]["fold_wrmsse"], marker="o", linestyle="--", label="E08 Single")
    ax2.plot(fl, e10["bottom_up_fold_wrmsse"], marker="s", linestyle=":", label="E10 Pure BU")
    ax2.plot(fl, e10["fold_wrmsse"], marker="^", label="E10 + Cat-Scale Rec")
    ax2.set_ylabel("Fold WRMSSE")
    ax2.set_title("Bottom-Up vs Category-Scale Reconciliation")
    ax2.legend()
    ax2.grid(alpha=0.3)

    cs = e10.get("cold_start_diagnostics") or {}
    recent_map = cs.get("cold_recent_ratio_per_fold") or {}
    unseen_map = cs.get("unseen_in_train_ratio_per_fold") or {}
    f_keys = sorted(recent_map.keys(), key=int)
    fx = np.arange(len(f_keys))
    ax3.bar(fx - 0.18, [float(recent_map[k]) for k in f_keys], 0.36, label="Recent <=8w")
    ax3.bar(
        fx + 0.18,
        [float(unseen_map.get(k, 0.0)) for k in f_keys],
        0.36,
        label="Unseen in Train",
    )
    ax3.axhline(float(cs.get("max_allowed_ratio", 1.25)), color="#C44E52", linestyle="--")
    ax3.set_xticks(fx)
    ax3.set_xticklabels([f"F{k}" for k in f_keys])
    ax3.set_ylabel("RMSE Ratio vs SeasonalNaive")
    ax3.set_title("Satisficing #3: Cold-Start Bound (PASS <= 1.25x)")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)
    p8 = out_dir / "stage4_ensemble_and_reconciliation.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=dpi)
    plt.close(fig)
    outputs["stage4_ensemble_and_reconciliation"] = p8

    # 9. Stage 4: Direct L9 WRMSSE (E08-sum vs E12 vs E13) & 12-Level Summary (E08..E13).
    e08_l9_vals = [float(meta_by_id["E08"]["fold_level_wrmsse"][str(f)]["9"]) for f in range(5)]
    e12_l9_vals = [float(v) for v in meta_by_id["E12"]["l9_fold_wrmsse_e12_raw"]]
    e13_l9_vals = [float(v) for v in meta_by_id["E13"]["l9_fold_wrmsse_e13_raw"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
    fx9 = np.arange(len(e08_l9_vals))
    w9 = 0.25
    ax1.bar(
        fx9 - w9,
        e08_l9_vals,
        w9,
        label=f"E08 sum L12->L9 ({np.mean(e08_l9_vals):.4f})",
        color="#4C72B0",
    )
    ax1.bar(
        fx9,
        e12_l9_vals,
        w9,
        label=f"E12 L9 LGBM raw ({np.mean(e12_l9_vals):.4f})",
        color="#DD8452",
    )
    ax1.bar(
        fx9 + w9,
        e13_l9_vals,
        w9,
        label=f"E13 L9 MLP raw ({np.mean(e13_l9_vals):.4f})",
        color="#2CA02C",
    )
    ax1.set_xticks(fx9)
    ax1.set_xticklabels([f"Fold {i}" for i in fx9])
    ax1.set_ylim(0.0, max(max(e08_l9_vals), max(e12_l9_vals), max(e13_l9_vals)) * 1.22)
    ax1.set_ylabel("Direct L9 WRMSSE (lower is better)")
    ax1.set_title("Direct Level-9 WRMSSE by Fold (70 Store x Dept)")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    cmp_ids = ("E08", "E09", "E10", "E11", "E11-DIR", "E12", "E13")
    cmp_means = [float(meta_by_id[eid]["val_wrmsse_mean"]) for eid in cmp_ids]
    cmp_stds = [float(meta_by_id[eid]["val_wrmsse_std"]) for eid in cmp_ids]
    cmp_colors = [
        "#2CA02C"
        if eid == "E13"
        else (
            "#55A868"
            if eid == "E12"
            else ("#4C72B0" if eid in ("E08", "E09", "E10") else "#C44E52")
        )
        for eid in cmp_ids
    ]
    y_pos = np.arange(len(cmp_ids))
    ax2.barh(y_pos, cmp_means[::-1], xerr=cmp_stds[::-1], color=cmp_colors[::-1], capsize=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(list(cmp_ids)[::-1])
    for idx_b, (m_val, s_val) in enumerate(zip(cmp_means[::-1], cmp_stds[::-1])):
        ax2.text(m_val + s_val + 0.003, idx_b, f"{m_val:.4f}", va="center", fontsize=8)
    ax2.set_xlim(min(cmp_means) - 0.09, max(m + s for m, s in zip(cmp_means, cmp_stds)) + 0.06)
    ax2.set_xlabel("12-Level Hierarchical WRMSSE (mean +/- std)")
    ax2.set_title("5-Fold CV Comparison: E08..E13 (12 Levels)")
    ax2.grid(axis="x", alpha=0.3)
    p9 = out_dir / "stage4_l9_reconciliation_and_dl.png"
    fig.tight_layout()
    fig.savefig(p9, dpi=dpi)
    plt.close(fig)
    outputs["stage4_l9_reconciliation_and_dl"] = p9

    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho huấn luyện GĐ 3 (`baseline`), GĐ 4 (`stage4`) và xuất biểu đồ (`figures`).

    Ví dụ:
        python -m m5_forecasting.train --mode baseline --config configs/local.yaml
        python -m m5_forecasting.train --mode stage4 --config configs/stage4.yaml
        python -m m5_forecasting.train --mode figures
    """
    parser = argparse.ArgumentParser(
        prog="python -m m5_forecasting.train",
        description=(
            "Run M5 Stage 3 baselines (E00-E01), Stage 4 1-variable loop (E02..E13), "
            "or regenerate Stage 3-4 figures."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "stage4", "figures"),
        default="baseline",
        help=(
            "Execution mode: 'baseline' for Stage 3 (E00-E01), 'stage4' for E02..E13, "
            "or 'figures' to regenerate Stage 3-4 300-DPI PNGs."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional YAML override config path (defaults to configs/stage4.yaml in stage4 mode)."
        ),
    )
    parser.add_argument(
        "--experiments",
        default=None,
        help=(
            "Comma-separated Stage 4 experiment IDs (e.g., E02,E03,E04). "
            "Only valid with --mode stage4."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun selected Stage 4 experiments even if cached meta/OOF exist.",
    )
    args = parser.parse_args(argv)

    if args.mode != "stage4" and (args.experiments is not None or args.force):
        parser.error("--experiments and --force are only supported with --mode stage4.")

    paths = M5Paths.from_root()
    config_arg = args.config
    if config_arg is None and args.mode == "stage4":
        config_arg = "configs/stage4.yaml"

    override_cfg: dict[str, Any] | None = None
    if config_arg is not None:
        resolved_override = _resolve_override_path(config_arg, project_root=paths.root)
        override_cfg = _read_yaml_dict(resolved_override)

    if args.mode == "figures":
        fig_cfg = _resolve_stage3_config(override_cfg, paths)
        fig_paths = _apply_config_paths(paths, fig_cfg, explicit_override=override_cfg)
        generated = generate_stage3_4_figures(paths=fig_paths)
        print(
            f"Generated {len(generated)} Stage 3-4 figures in {fig_paths.figures_dir}",
            flush=True,
        )
        return 0

    if args.mode == "baseline":
        run_training(config=override_cfg, paths=paths)
        return 0

    exp_list: list[str] | None = None
    if args.experiments is not None:
        exp_list = [e.strip() for e in str(args.experiments).split(",") if e.strip()]
        if not exp_list:
            parser.error("--experiments must specify at least one experiment ID (e.g., E02,E03).")
    summary = run_stage4_suite(
        config=override_cfg or {},
        paths=paths,
        experiments=exp_list,
        force=bool(args.force),
    )
    print("\n=== Stage 4 Summary ===", flush=True)
    for eid, res in summary["experiments"].items():
        print(
            f"  {eid:5s} | {res['model_name']:22s} | WRMSSE={res['val_wrmsse_mean']:.4f} "
            f"+/- {res['val_wrmsse_std']:.4f} | time={res['train_time_sec']:.1f}s | "
            f"RAM={res['peak_ram_mb']:.1f}MB | {res['decision']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
