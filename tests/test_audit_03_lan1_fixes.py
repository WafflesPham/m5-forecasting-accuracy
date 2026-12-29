"""Kiểm thử hồi quy cho 5 phát hiện trong Phúc tra Độc lập Lần 1 — Phần 03/05 (TV2).

Bao phủ đầy đủ 5 phát hiện từ `PHUC_TRA_TV2_03_LAN_1.md`:
- PT03-L1-01 (MEDIUM): `CausalLagRollingTransformer.transform` không làm mất ngày lịch sử đã biết
  khi `X` chồng lấn khuyết ngày (integer & datetime64).
- PT03-L1-02 (MEDIUM): `CausalLagRollingTransformer.transform` không cấp phát dense grid tỷ lệ
  theo toàn bộ span thời gian khi có khoảng trống lớn bên trong `X`.
- PT03-L1-03 (LOW): `_resolve_lgb_bagging_params` kiểm tra chặt miền/kiểu và `E12` (cả runner lẫn
  fingerprint `run_stage4_suite`) dùng chung helper chuẩn hóa alias.
- PT03-L1-04 (MEDIUM): `CausalLagRollingTransformer` kiểm tra khóa nhóm/thời gian, từ chối
  null/NaT/inf/phân số, chuẩn hóa float nguyên an toàn và không âm thầm dịch hàng.
- PT03-L1-05 (LOW): `InFoldTargetEncoder` xử lý khóa thiếu (`NaN`/`pd.NA`/`None`, khóa ghép khuyết)
  bằng `mu[-i]` khi train và `global_mean_` khi serving, không gộp thành chuỗi `"nan"`/`"<NA>"`.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from m5_forecasting import features as feat_mod
from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.features import (
    CausalLagRollingTransformer,
    InFoldTargetEncoder,
)
from m5_forecasting.train import (
    M5HierarchyMatrixEvaluator,
    _resolve_lgb_bagging_params,
    run_e12_l9_reconciliation,
)

# ---------------------------------------------------------------------------
# Oracle độc lập (không gọi helper production)
# ---------------------------------------------------------------------------


def _oracle_causal_lag_rolling(
    fit_df: pd.DataFrame,
    trans_df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = (28, 35, 42, 56),
    rolling_windows: tuple[int, ...] = (7, 28),
    min_lag: int = 28,
    group_cols: tuple[str, ...] = ("id",),
    time_col: str = "d_num",
    target_col: str = "sales",
) -> pd.DataFrame:
    """Oracle tọa độ thời gian độc lập cho `CausalLagRollingTransformer`."""

    def _to_day_int(val: Any) -> int:
        if isinstance(val, (pd.Timestamp, np.datetime64)):
            return int(np.datetime64(pd.Timestamp(val), "D").astype(np.int64))
        return int(val)

    history_len = max(
        max(lags),
        (min_lag + max(rolling_windows) - 1) if rolling_windows else min_lag,
    )

    # Giữ đúng đuôi history_len quan sát mới nhất theo từng nhóm từ fit_df
    fit_by_group: dict[tuple[Any, ...], list[tuple[int, float]]] = {}
    for _, row in fit_df.iterrows():
        g = tuple(row[c] for c in group_cols)
        t = _to_day_int(row[time_col])
        y = float(row[target_col]) if pd.notna(row[target_col]) else np.nan
        fit_by_group.setdefault(g, []).append((t, y))

    lookup: dict[tuple[tuple[Any, ...], int], float] = {}
    for g, pairs in fit_by_group.items():
        pairs.sort(key=lambda item: item[0])
        for t, y in pairs[-history_len:]:
            lookup[(g, t)] = y

    # Ưu tiên target hợp lệ từ trans_df; nếu NaN/vắng cột thì giữ giá trị từ fit history
    has_target = target_col in trans_df.columns
    for _, row in trans_df.iterrows():
        g = tuple(row[c] for c in group_cols)
        t = _to_day_int(row[time_col])
        if has_target and pd.notna(row[target_col]):
            lookup[(g, t)] = float(row[target_col])

    rows_out: list[dict[str, float]] = []
    for _, row in trans_df.iterrows():
        g = tuple(row[c] for c in group_cols)
        t = _to_day_int(row[time_col])
        rec: dict[str, float] = {}
        for lag in lags:
            rec[f"lag_{lag}"] = lookup.get((g, t - lag), np.nan)
        for win in rolling_windows:
            vals = [
                lookup[(g, d)]
                for d in range(t - min_lag - win + 1, t - min_lag + 1)
                if (g, d) in lookup and np.isfinite(lookup[(g, d)])
            ]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                rec[f"roll_mean_{win}"] = float(np.mean(arr))
                rec[f"roll_std_{win}"] = float(np.std(arr, ddof=0))
            else:
                rec[f"roll_mean_{win}"] = np.nan
                rec[f"roll_std_{win}"] = 0.0
        rows_out.append(rec)

    return pd.DataFrame(rows_out, index=trans_df.index)


def _oracle_loo_te_with_missing(
    df: pd.DataFrame,
    group_cols: tuple[str, ...],
    y: np.ndarray,
    smoothing: float,
) -> np.ndarray:
    """Oracle brute-force loại trực tiếp dòng i cho `InFoldTargetEncoder.fit_transform`."""
    n = len(df)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    keys: list[tuple[str, ...] | None] = []
    for i in range(n):
        vals = [df[c].iloc[i] for c in group_cols]
        if any(pd.isna(v) for v in vals):
            keys.append(None)
        else:
            keys.append(tuple(str(v) for v in vals))

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        others_y = [float(y[j]) for j in range(n) if j != i]
        mu_minus_i = float(np.mean(others_y))
        if keys[i] is None:
            out[i] = mu_minus_i
            continue
        same_y = [float(y[j]) for j in range(n) if j != i and keys[j] == keys[i]]
        if not same_y:
            out[i] = mu_minus_i
        else:
            denom = len(same_y) + smoothing
            if denom <= 0.0:
                out[i] = mu_minus_i
            else:
                out[i] = (sum(same_y) + smoothing * mu_minus_i) / denom
    return out


def _assert_feature_frames_match(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    cols: list[str],
    atol: float = 1e-12,
) -> None:
    """So khớp chính xác cả mặt nạ NaN lẫn giá trị hữu hạn trên từng cột đặc trưng."""
    assert list(actual.index) == list(expected.index)
    for col in cols:
        a = actual[col].to_numpy(dtype=np.float64)
        e = expected[col].to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(e), err_msg=f"NaN mask mismatch: {col}")
        fin = ~np.isnan(e)
        if np.any(fin):
            np.testing.assert_allclose(a[fin], e[fin], rtol=0.0, atol=atol, err_msg=f"Col {col}")


# ---------------------------------------------------------------------------
# 1. PT03-L1-01 — Missing Fitted History During Overlap (MEDIUM)
# ---------------------------------------------------------------------------


class TestPT03L101OverlapHistory:
    """Bảo toàn lịch sử đã fit khi `X` chồng lấn nhưng khuyết ngày trung gian."""

    def test_mandatory_day84_reproduction_int_and_target_modes(self) -> None:
        """Phản ví dụ bắt buộc ngày 84: A == B == C cho cả 3 chế độ cột `sales`."""
        fit_df = pd.DataFrame(
            {
                "id": ["A"] * 56,
                "d_num": np.arange(1, 57, dtype=np.int64),
                "sales": np.arange(1, 57, dtype=np.float64),
            }
        )
        trf = CausalLagRollingTransformer().fit(fit_df)
        hist_snapshot = trf.history_df_.copy(deep=True)

        days_a = np.arange(57, 85, dtype=np.int64)
        days_b = np.concatenate([[55], np.arange(57, 85, dtype=np.int64)])
        days_c = np.concatenate([[55, 56], np.arange(57, 85, dtype=np.int64)])

        df_a = pd.DataFrame({"id": ["A"] * len(days_a), "d_num": days_a})
        df_b_no_y = pd.DataFrame({"id": ["A"] * len(days_b), "d_num": days_b})
        df_b_nan_y = pd.DataFrame({"id": ["A"] * len(days_b), "d_num": days_b, "sales": np.nan})
        df_b_real_y = pd.DataFrame(
            {"id": ["A"] * len(days_b), "d_num": days_b, "sales": days_b.astype(np.float64)}
        )
        df_c = pd.DataFrame({"id": ["A"] * len(days_c), "d_num": days_c})

        out_a = trf.transform(df_a)
        out_b_no_y = trf.transform(df_b_no_y)
        out_b_nan_y = trf.transform(df_b_nan_y)
        out_b_real_y = trf.transform(df_b_real_y)
        out_c = trf.transform(df_c)

        for label, out_df in [
            ("A", out_a),
            ("B_no_y", out_b_no_y),
            ("B_nan_y", out_b_nan_y),
            ("B_real_y", out_b_real_y),
            ("C", out_c),
        ]:
            row84 = out_df.loc[out_df["d_num"] == 84].iloc[0]
            assert np.isclose(row84["lag_28"], 56.0), f"{label} lag_28={row84['lag_28']}"
            assert np.isclose(row84["roll_mean_7"], 53.0), (
                f"{label} roll_mean_7={row84['roll_mean_7']}"
            )

        # Đối chiếu toàn bộ ma trận đặc trưng với oracle độc lập
        feat_cols = [
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_56",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_28",
            "roll_std_28",
        ]
        for src, out_df in [
            (df_b_no_y, out_b_no_y),
            (df_b_nan_y, out_b_nan_y),
            (df_b_real_y, out_b_real_y),
        ]:
            exp = _oracle_causal_lag_rolling(fit_df, src)
            _assert_feature_frames_match(out_df, exp, feat_cols)

        # Trạng thái đã fit bất biến
        pd.testing.assert_frame_equal(trf.history_df_, hist_snapshot)

    def test_overlap_missing_days_datetime64(self) -> None:
        """Phản ví dụ overlap khuyết ngày với `datetime64`."""
        dates_fit = pd.date_range("2020-01-01", periods=56, freq="D")
        fit_df = pd.DataFrame(
            {"id": ["A"] * 56, "date": dates_fit, "sales": np.arange(1, 57, dtype=np.float64)}
        )
        trf = CausalLagRollingTransformer(time_col="date").fit(fit_df)

        dates_b = pd.DatetimeIndex([dates_fit[54]]).append(
            pd.date_range("2020-02-26", periods=28, freq="D")
        )
        df_b = pd.DataFrame({"id": ["A"] * len(dates_b), "date": dates_b})
        out_b = trf.transform(df_b)

        exp = _oracle_causal_lag_rolling(fit_df, df_b, time_col="date")
        feat_cols = [
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_56",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_28",
            "roll_std_28",
        ]
        _assert_feature_frames_match(out_b, exp, feat_cols)
        assert np.isclose(out_b.iloc[-1]["lag_28"], 56.0)
        assert np.isclose(out_b.iloc[-1]["roll_mean_7"], 53.0)

    def test_conflicting_valid_target_composite_keys_shuffled_and_duplicate_index(self) -> None:
        """Ưu tiên target hợp lệ từ X khi overlap xung đột, khóa ghép, xáo trộn và index trùng."""
        rows = []
        for s in ("S1", "S2"):
            for it in ("I1", "I2"):
                offset = 100.0 if s == "S2" else 0.0
                for d in range(1, 61):
                    rows.append({"store": s, "item": it, "d_num": d, "sales": offset + float(d)})
        fit_df = pd.DataFrame(rows)

        trf = CausalLagRollingTransformer(
            lags=(7, 14),
            rolling_windows=(3, 7),
            min_lag=7,
            group_cols=("store", "item"),
            time_col="d_num",
        ).fit(fit_df)

        # Nhiều ngày overlap khuyết xen kẽ + giá trị target mới khác fit tại ngày 58
        trans_rows = [
            {"store": "S1", "item": "I1", "d_num": 55, "sales": np.nan},  # điền từ fit (55.0)
            {"store": "S1", "item": "I1", "d_num": 58, "sales": 999.0},  # ưu tiên X (999.0)
            {
                "store": "S1",
                "item": "I1",
                "d_num": 65,
                "sales": np.nan,
            },  # lag_7 đọc 999.0; roll nhìn 56,57,58,59,60
            {"store": "S1", "item": "I1", "d_num": 66, "sales": np.nan},  # lag_7 đọc 59.0 (từ fit!)
            {
                "store": "S2",
                "item": "I2",
                "d_num": 50,
                "sales": np.nan,
            },  # dải thời gian khác nhóm 1
            {"store": "S2", "item": "I2", "d_num": 64, "sales": np.nan},
        ]
        trans_df = pd.DataFrame(trans_rows, index=[5, 5, 2, 1, 2, 9])
        trans_df = trans_df.iloc[[3, 0, 5, 2, 4, 1]]  # xáo trộn thứ tự
        orig_copy = trans_df.copy(deep=True)

        out = trf.transform(trans_df)
        pd.testing.assert_frame_equal(trans_df, orig_copy)
        exp = _oracle_causal_lag_rolling(
            fit_df,
            trans_df,
            lags=(7, 14),
            rolling_windows=(3, 7),
            min_lag=7,
            group_cols=("store", "item"),
            time_col="d_num",
        )
        feat_cols = ["lag_7", "lag_14", "roll_mean_3", "roll_std_3", "roll_mean_7", "roll_std_7"]
        _assert_feature_frames_match(out, exp, feat_cols)


# ---------------------------------------------------------------------------
# 2. PT03-L1-02 — Unbounded Dense Grid Allocation (MEDIUM)
# ---------------------------------------------------------------------------


class TestPT03L102SparseGapSafety:
    """Không cấp phát dense grid tỷ lệ theo span thời gian lớn của đầu vào thưa."""

    def test_huge_int_gap_and_80_year_datetime_gap_no_large_allocation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spy an toàn chặn mọi yêu cầu `np.arange` / `pd.date_range` > 10_000 phần tử."""
        real_arange = feat_mod.np.arange
        real_date_range = feat_mod.pd.date_range
        max_allowed = 10_000

        def guarded_arange(*args: Any, **kwargs: Any) -> Any:
            if len(args) == 1:
                est = int(args[0])
            elif len(args) >= 2:
                step = args[2] if len(args) >= 3 else kwargs.get("step", 1)
                step = 1 if step is None else step
                est = int(max(0, (args[1] - args[0]) // step))
            else:
                est = 0
            if est > max_allowed:
                raise MemoryError(f"Blocked huge np.arange allocation of size {est}")
            return real_arange(*args, **kwargs)

        def guarded_date_range(*args: Any, **kwargs: Any) -> Any:
            if len(args) >= 2 and args[0] is not None and args[1] is not None:
                est = int((pd.Timestamp(args[1]) - pd.Timestamp(args[0])).days) + 1
                if est > max_allowed:
                    raise MemoryError(f"Blocked huge pd.date_range allocation of size {est}")
            return real_date_range(*args, **kwargs)

        monkeypatch.setattr(feat_mod.np, "arange", guarded_arange)
        monkeypatch.setattr(feat_mod.pd, "date_range", guarded_date_range)

        # 1) Gap 10 triệu ngày (integer)
        fit_int = pd.DataFrame(
            {
                "id": ["A"] * 56,
                "d_num": np.arange(1, 57, dtype=np.int64),
                "sales": np.arange(1, 57, dtype=np.float64),
            }
        )
        trf_int = CausalLagRollingTransformer().fit(fit_int)
        trans_int = pd.DataFrame({"id": ["A", "A"], "d_num": [57, 10_000_057]})
        out_int = trf_int.transform(trans_int)

        exp_int = _oracle_causal_lag_rolling(fit_int, trans_int)
        feat_cols = [
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_56",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_28",
            "roll_std_28",
        ]
        _assert_feature_frames_match(out_int, exp_int, feat_cols)
        assert np.isclose(out_int.iloc[0]["lag_28"], 29.0)
        assert np.isnan(out_int.iloc[1]["lag_28"])

        # 2) Gap ~80 năm (datetime64)
        fit_dt = pd.DataFrame(
            {
                "id": ["A"] * 56,
                "date": pd.date_range("2020-01-01", periods=56, freq="D"),
                "sales": np.arange(1, 57, dtype=np.float64),
            }
        )
        trf_dt = CausalLagRollingTransformer(time_col="date").fit(fit_dt)
        trans_dt = pd.DataFrame(
            {"id": ["A", "A"], "date": pd.to_datetime(["2020-02-26", "2100-04-23"])}
        )
        out_dt = trf_dt.transform(trans_dt)

        exp_dt = _oracle_causal_lag_rolling(fit_dt, trans_dt, time_col="date")
        _assert_feature_frames_match(out_dt, exp_dt, feat_cols)
        assert np.isclose(out_dt.iloc[0]["lag_28"], 29.0)
        assert np.isnan(out_dt.iloc[1]["lag_28"])

    def test_multiple_gaps_mixed_contiguous_and_sparse_groups(self) -> None:
        """Nhiều nhóm pha trộn liên tục và khoảng trống (trong overlap & giữa fit/transform)."""
        fit_df = pd.concat(
            [
                pd.DataFrame(
                    {
                        "id": "CONTIG",
                        "d_num": np.arange(1, 57),
                        "sales": np.arange(1, 57, dtype=float),
                    }
                ),
                pd.DataFrame(
                    {
                        "id": "SPARSE",
                        "d_num": np.arange(1, 57),
                        "sales": np.arange(101, 157, dtype=float),
                    }
                ),
            ],
            ignore_index=True,
        )
        trf = CausalLagRollingTransformer().fit(fit_df)
        trans_df = pd.concat(
            [
                pd.DataFrame({"id": "CONTIG", "d_num": np.arange(57, 70)}),
                pd.DataFrame(
                    {
                        "id": "SPARSE",
                        "d_num": [55, 57, 60, 500_000, 500_028, 5_000_000],
                        "sales": [np.nan, 200.0, 210.0, 300.0, 310.0, 400.0],
                    }
                ),
            ],
            ignore_index=True,
        )
        out = trf.transform(trans_df)
        exp = _oracle_causal_lag_rolling(fit_df, trans_df)
        feat_cols = [
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_56",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_28",
            "roll_std_28",
        ]
        _assert_feature_frames_match(out, exp, feat_cols)
        # Ngày 500_028 phải nhìn thấy sales=300.0 tại ngày 500_000 qua lag_28!
        row_500028 = out[(out["id"] == "SPARSE") & (out["d_num"] == 500_028)].iloc[0]
        assert np.isclose(row_500028["lag_28"], 300.0)


# ---------------------------------------------------------------------------
# 3. PT03-L1-04 — Group and Time Key Validation (MEDIUM)
# ---------------------------------------------------------------------------


class TestPT03L104GroupAndTimeValidation:
    """Kiểm tra chặt khóa nhóm/thời gian ở cả `fit` và `transform`, không silent row-shift."""

    def test_missing_group_key_rejected_descriptively_in_fit_and_transform(self) -> None:
        """Thiếu group key ở fit/transform/khóa ghép phải ném ValueError đúng lý do."""
        fit_bad = pd.DataFrame({"id": ["A", np.nan], "d_num": [1, 2], "sales": [1.0, 2.0]})
        with pytest.raises(ValueError, match="group"):
            CausalLagRollingTransformer().fit(fit_bad)

        fit_ok = pd.DataFrame(
            {"id": ["A"] * 56, "d_num": np.arange(1, 57), "sales": np.arange(1, 57, dtype=float)}
        )
        trf = CausalLagRollingTransformer().fit(fit_ok)
        trans_bad = pd.DataFrame({"id": ["A", "A", np.nan], "d_num": [57, 60, 57]})
        with pytest.raises(ValueError, match="group"):
            trf.transform(trans_bad)

        # Khóa ghép thiếu 1 thành phần
        fit_comp = pd.DataFrame(
            {"s": ["S1", "S1"], "i": ["I1", None], "d_num": [1, 2], "sales": [1.0, 2.0]}
        )
        with pytest.raises(ValueError, match="group"):
            CausalLagRollingTransformer(group_cols=("s", "i")).fit(fit_comp)

    def test_integral_float_time_normalized_with_calendar_gap_and_invalid_times_rejected(
        self,
    ) -> None:
        """Float nguyên chuẩn hóa đúng lịch ngày; phân số/NaN/NaT/inf/string/mismatch bị từ chối."""
        fit_ok = pd.DataFrame(
            {
                "id": ["A"] * 56,
                "d_num": np.arange(1, 57, dtype=np.int64),
                "sales": np.arange(1, 57, dtype=float),
            }
        )
        trf = CausalLagRollingTransformer().fit(fit_ok)

        # Integral float với gap [57.0, 60.0] -> lag_28 = [29.0, 32.0] (không phải [29.0, 30.0])
        trans_float_ok = pd.DataFrame({"id": ["A", "A"], "d_num": [57.0, 60.0]})
        out_float = trf.transform(trans_float_ok)
        np.testing.assert_allclose(out_float["lag_28"].to_numpy(), [29.0, 32.0])
        assert out_float["d_num"].dtype == np.float64  # bảo toàn cột gốc

        # Nullable Int64 hợp lệ
        trans_nullable = pd.DataFrame(
            {"id": ["A", "A"], "d_num": pd.array([57, 60], dtype="Int64")}
        )
        out_nullable = trf.transform(trans_nullable)
        np.testing.assert_allclose(out_nullable["lag_28"].to_numpy(), [29.0, 32.0])

        # NaN trong time_col -> ValueError (không silent row-shift)
        with pytest.raises(ValueError, match="time_col"):
            trf.transform(pd.DataFrame({"id": ["A", "A"], "d_num": [57.0, np.nan]}))

        # Fractional float -> ValueError
        with pytest.raises(ValueError, match="time_col"):
            trf.transform(pd.DataFrame({"id": ["A", "A"], "d_num": [57.5, 60.0]}))

        # Infinity -> ValueError
        with pytest.raises(ValueError, match="time_col"):
            trf.transform(pd.DataFrame({"id": ["A", "A"], "d_num": [57.0, np.inf]}))

        # String / unsupported dtype -> ValueError
        with pytest.raises(ValueError, match="time_col"):
            trf.transform(pd.DataFrame({"id": ["A", "A"], "d_num": ["d_57", "d_60"]}))

        # Time type mismatch (fit=int, transform=datetime64) -> ValueError
        with pytest.raises(ValueError, match="time"):
            trf.transform(pd.DataFrame({"id": ["A"], "d_num": pd.to_datetime(["2020-02-26"])}))

        # NaT trong datetime64 -> ValueError
        fit_dt = pd.DataFrame(
            {
                "id": ["A"] * 3,
                "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
                "sales": [1.0, 2.0, 3.0],
            }
        )
        trf_dt = CausalLagRollingTransformer(
            lags=(1,), rolling_windows=(2,), min_lag=1, time_col="date"
        ).fit(fit_dt)
        with pytest.raises(ValueError, match="time_col"):
            trf_dt.transform(pd.DataFrame({"id": ["A"], "date": pd.to_datetime(["NaT"])}))

        # Duplicate sau khi chuẩn hóa float nguyên (57.0 và 57.0) -> ValueError
        with pytest.raises(ValueError, match="Duplicate"):
            trf.transform(pd.DataFrame({"id": ["A", "A"], "d_num": [57.0, 57.0]}))

        # Empty input hợp lệ vẫn chạy sạch
        empty_in = pd.DataFrame({"id": pd.Series(dtype=str), "d_num": pd.Series(dtype=np.int64)})
        empty_out = trf.transform(empty_in)
        assert len(empty_out) == 0
        assert "lag_28" in empty_out.columns

    def test_int64_overflow_underflow_and_datetime64_resolutions(self) -> None:
        """Tránh tràn số `int64` ở `t_diff`/`keep_mask` và hỗ trợ mọi đơn vị `datetime64`."""
        # 1) int64 overflow trong t_diff: -5e18 và +5e18 cách nhau 1e19 > int64.max -> không shift!
        fit_b = pd.DataFrame({"id": ["B"] * 3, "d_num": [1, 2, 3], "sales": [1.0, 2.0, 3.0]})
        trf_ovf = CausalLagRollingTransformer(lags=(1,), rolling_windows=(2,), min_lag=1).fit(fit_b)
        out_ovf = trf_ovf.transform(
            pd.DataFrame(
                {
                    "id": ["A", "A"],
                    "d_num": np.array([-5 * 10**18, 5 * 10**18], dtype=np.int64),
                    "sales": [100.0, 200.0],
                }
            )
        )
        assert np.isnan(out_ovf["lag_1"].iloc[0])
        assert np.isnan(out_ovf["lag_1"].iloc[1])
        assert np.isnan(out_ovf["roll_mean_2"].iloc[1])

        # 2) int64.min underflow trong keep_mask: fit ở min64, transform ở min64+2 -> lag_2=10.0
        min64 = np.iinfo(np.int64).min
        fit_min = pd.DataFrame(
            {"id": ["A"], "d_num": np.array([min64], dtype=np.int64), "sales": [10.0]}
        )
        trf_min = CausalLagRollingTransformer(lags=(2,), rolling_windows=(2,), min_lag=2).fit(
            fit_min
        )
        out_min = trf_min.transform(
            pd.DataFrame({"id": ["A"], "d_num": np.array([min64 + 2], dtype=np.int64)})
        )
        assert np.isclose(out_min["lag_2"].iloc[0], 10.0)

        # 3) datetime64 mọi đơn vị [s], [ms], [us], [ns] và năm 2500 ([s])
        for unit in ("s", "ms", "us", "ns"):
            dates_fit = pd.date_range("2020-01-01", periods=5, freq="D").astype(
                f"datetime64[{unit}]"
            )
            trf_u = CausalLagRollingTransformer(
                lags=(1,), rolling_windows=(2,), min_lag=1, time_col="dt"
            ).fit(
                pd.DataFrame(
                    {"id": ["A"] * 5, "dt": dates_fit, "sales": [1.0, 2.0, 3.0, 4.0, 5.0]}
                )
            )
            dates_tr = pd.Series(pd.to_datetime(["2020-01-06", "2100-01-01"])).astype(
                f"datetime64[{unit}]"
            )
            out_u = trf_u.transform(pd.DataFrame({"id": ["A", "A"], "dt": dates_tr}))
            assert np.isclose(out_u["lag_1"].iloc[0], 5.0)
            assert np.isnan(out_u["lag_1"].iloc[1])

        dt_2500_fit = pd.Series(
            np.array(["2500-01-01", "2500-01-02", "2500-01-03"], dtype="datetime64[s]")
        )
        trf_2500 = CausalLagRollingTransformer(
            lags=(1,), rolling_windows=(2,), min_lag=1, time_col="dt"
        ).fit(pd.DataFrame({"id": ["A"] * 3, "dt": dt_2500_fit, "sales": [1.0, 2.0, 3.0]}))
        dt_2500_tr = pd.Series(np.array(["2500-01-04", "2600-01-01"], dtype="datetime64[s]"))
        out_2500 = trf_2500.transform(pd.DataFrame({"id": ["A", "A"], "dt": dt_2500_tr}))
        assert np.isclose(out_2500["lag_1"].iloc[0], 3.0)
        assert np.isnan(out_2500["lag_1"].iloc[1])


# ---------------------------------------------------------------------------
# 4. PT03-L1-03 — LightGBM Bagging Validation & E12 Consistency (LOW)
# ---------------------------------------------------------------------------


class TestPT03L103LgbBaggingValidationAndE12:
    """Validation chặt miền/kiểu cho `_resolve_lgb_bagging_params` và tích hợp E12."""

    @pytest.mark.parametrize(
        "bad_cfg",
        [
            {"subsample": 0.0},
            {"subsample": -0.5},
            {"subsample": 1.5},
            {"subsample": float("nan")},
            {"subsample": float("inf")},
            {"subsample": True},
            {"bagging_fraction": -0.1},
            {"bagging_fraction": False},
            {"subsample_freq": -1},
            {"subsample_freq": 1.9},
            {"subsample_freq": float("nan")},
            {"subsample_freq": float("inf")},
            {"subsample_freq": True},
            {"bagging_freq": -2},
            {"bagging_freq": 2.5},
            {"bagging_freq": False},
            {"subsample_freq": 1e20},
            # Xung đột alias hoặc giá trị sai kể cả khi subsample=1.0
            {"subsample": 1.0, "subsample_freq": -1},
            {"subsample": 1.0, "subsample_freq": 1, "bagging_freq": 0},
        ],
    )
    def test_resolve_lgb_bagging_params_rejects_invalid_domains_and_types(
        self, bad_cfg: dict[str, Any]
    ) -> None:
        """Mọi cấu hình sai miền/kiểu phải ném `ValueError`."""
        with pytest.raises(ValueError):
            _resolve_lgb_bagging_params(bad_cfg)

    def test_resolve_lgb_bagging_params_preserves_valid_numeric_and_alias_rules(self) -> None:
        """Bảo toàn hành vi hợp lệ với Python/NumPy numeric và chuẩn hóa alias."""
        assert _resolve_lgb_bagging_params({}) == (0.8, 1)
        assert _resolve_lgb_bagging_params({"subsample": np.float32(0.8)}) == (
            pytest.approx(0.8),
            1,
        )
        assert _resolve_lgb_bagging_params({"subsample": 0.8, "subsample_freq": np.int64(0)}) == (
            0.8,
            0,
        )
        assert _resolve_lgb_bagging_params({"subsample": 0.8, "subsample_freq": 3.0}) == (0.8, 3)
        assert _resolve_lgb_bagging_params({"subsample": 1.0, "subsample_freq": 1}) == (1.0, 0)
        assert _resolve_lgb_bagging_params({"bagging_fraction": 0.75, "bagging_freq": 2}) == (
            0.75,
            2,
        )
        assert _resolve_lgb_bagging_params(
            {"subsample": 0.8, "bagging_fraction": 0.8, "subsample_freq": 2, "bagging_freq": 2}
        ) == (0.8, 2)

    def test_e12_runner_uses_shared_helper_for_aliases_validation_and_booster(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`run_e12_l9_reconciliation` chuẩn hóa alias cho inner/outer `lgb.train` và chặn sai."""
        rng = np.random.default_rng(123)
        n_series, n_days, horizon = 4, 120, 7
        day_cols = [f"d_{d}" for d in range(1, n_days + 1)]
        sales_mat = rng.poisson(lam=5.0, size=(n_series, n_days)).astype(np.float32)
        price_mat = np.full((n_series, n_days), 2.5, dtype=np.float32)

        sales_val_df = pd.DataFrame(
            {
                "id": [f"FOODS_1_00{i}_CA_1_validation" for i in range(n_series)],
                "item_id": [f"FOODS_1_00{i}" for i in range(n_series)],
                "dept_id": ["FOODS_1", "FOODS_1", "FOODS_2", "FOODS_2"],
                "cat_id": ["FOODS"] * n_series,
                "store_id": ["CA_1"] * n_series,
                "state_id": ["CA"] * n_series,
            }
        )
        calendar_df = pd.DataFrame(
            {
                "date": pd.date_range("2011-01-29", periods=n_days, freq="D").strftime("%Y-%m-%d"),
                "d": day_cols,
                "wm_yr_wk": [11101 + (d // 7) for d in range(n_days)],
                "wday": [(d % 7) + 1 for d in range(n_days)],
                "month": [((d // 30) % 12) + 1 for d in range(n_days)],
                "year": [2011] * n_days,
                "snap_CA": [1 if d % 3 == 0 else 0 for d in range(n_days)],
                "snap_TX": [0] * n_days,
                "snap_WI": [0] * n_days,
                "event_name_1": [np.nan] * n_days,
                "event_type_1": [np.nan] * n_days,
                "event_name_2": [np.nan] * n_days,
                "event_type_2": [np.nan] * n_days,
            }
        )
        fold_splits = [
            {
                "fold": 0,
                "train_idx": np.arange(0, 90, dtype=np.int64),
                "val_idx": np.arange(90, 90 + horizon, dtype=np.int64),
            },
            {
                "fold": 1,
                "train_idx": np.arange(0, 97, dtype=np.int64),
                "val_idx": np.arange(97, 97 + horizon, dtype=np.int64),
            },
        ]
        evaluator = M5HierarchyMatrixEvaluator(metadata_df=sales_val_df)
        base_oof = np.full((2, n_series, horizon), 5.0, dtype=np.float32)
        paths = M5Paths(
            root=tmp_path,
            raw_data_dir=tmp_path,
            interim_data_dir=tmp_path,
            processed_data_dir=tmp_path,
            configs_dir=tmp_path,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            figures_dir=tmp_path / "figures",
        )

        # 1) Cấu hình sai miền bị từ chối trước khi huấn luyện
        bad_cfg = {
            "cv": {"weight_window_days": horizon},
            "satisficing_thresholds": {
                "max_train_time_sec": 600.0,
                "max_ram_mb": 24576.0,
                "min_pred": 0.0,
            },
            "stage4": {
                "features": {"event_dist_cap": 30.0},
                "e11_e13": {
                    "l9_dataset": {"stride": 7, "min_origin": 35, "clip_bounds": [0.75, 1.25]},
                    "l9_lgbm": {"subsample": -0.5, "n_estimators": 10},
                },
            },
        }
        with pytest.raises(ValueError):
            run_e12_l9_reconciliation(
                base_oof=base_oof,
                sales_val_df=sales_val_df,
                calendar_df=calendar_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_cols=day_cols,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=bad_cfg,
                paths=paths,
                reference_wrmsse=1.0,
                save_models=False,
            )

        # 2) Alias bagging_fraction=0.75 (thiếu freq) -> chuẩn hóa (0.75, 1) ở inner & outer
        seen_params: list[dict[str, Any]] = []
        real_lgb_train = train_mod.lgb.train

        def spy_lgb_train(params: dict[str, Any], *args: Any, **kwargs: Any) -> lgb.Booster:
            seen_params.append(dict(params))
            return real_lgb_train(params, *args, **kwargs)

        monkeypatch.setattr(train_mod.lgb, "train", spy_lgb_train)

        alias_cfg = {
            "cv": {"weight_window_days": horizon},
            "satisficing_thresholds": {
                "max_train_time_sec": 600.0,
                "max_ram_mb": 24576.0,
                "min_pred": 0.0,
            },
            "stage4": {
                "features": {"event_dist_cap": 30.0},
                "e11_e13": {
                    "l9_dataset": {"stride": 7, "min_origin": 35, "clip_bounds": [0.75, 1.25]},
                    "l9_lgbm": {
                        "bagging_fraction": 0.75,
                        "n_estimators": 8,
                        "early_stopping_rounds": 4,
                        "num_leaves": 7,
                        "min_child_samples": 2,
                    },
                },
            },
        }
        run_e12_l9_reconciliation(
            base_oof=base_oof,
            sales_val_df=sales_val_df,
            calendar_df=calendar_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=alias_cfg,
            paths=paths,
            reference_wrmsse=1.0,
            save_models=True,
        )
        # 2 fold × (inner + outer) = 4 lời gọi lgb.train
        assert len(seen_params) == 4
        for p in seen_params:
            assert p["subsample"] == pytest.approx(0.75)
            assert p["subsample_freq"] == 1
            assert "bagging_fraction" not in p
            assert "bagging_freq" not in p

        # Booster serialized phản ánh đúng bagging_fraction=0.75 & bagging_freq=1
        model_text = (paths.models_dir / "e12_l9_lgbm_fold_0.txt").read_text(encoding="utf-8")
        assert "[bagging_fraction: 0.75]" in model_text
        assert "[bagging_freq: 1]" in model_text

    def test_e12_fingerprint_canonicalization_default_preservation_and_stale_rejection(
        self,
    ) -> None:
        """Fingerprint E12 chuẩn hóa alias, giữ mặc định stage4.yaml và từ chối cấu hình sai."""
        default_l9 = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "subsample": 0.8,
            "subsample_freq": 1,
            "num_leaves": 31,
        }
        # 1) Mặc định stage4.yaml giữ nguyên 100% (không vô hiệu hóa thừa cache hợp lệ)
        canon_default = train_mod._canonicalize_lgb_bagging_cfg(default_l9)
        assert canon_default == default_l9

        # 2) Alias tương đương chuẩn hóa về cùng dict -> cùng context SHA-256
        alias_equiv = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "num_leaves": 31,
        }
        alias_implicit_freq = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "subsample": 0.8,
            "num_leaves": 31,
        }
        assert train_mod._canonicalize_lgb_bagging_cfg(alias_equiv) == canon_default
        assert train_mod._canonicalize_lgb_bagging_cfg(alias_implicit_freq) == canon_default

        # 3) Alias từng bị E12 bỏ qua (bagging_fraction=0.7) đổi dict -> không tái dùng artifact cũ
        raw_old_ignored = {"objective": "tweedie", "bagging_fraction": 0.7}
        canon_new = train_mod._canonicalize_lgb_bagging_cfg(raw_old_ignored)
        assert canon_new != raw_old_ignored
        assert canon_new["subsample"] == pytest.approx(0.7)
        assert canon_new["subsample_freq"] == 1
        assert "bagging_fraction" not in canon_new

        # 4) Cấu hình sai bị từ chối ngay ở bước chuẩn hóa (trước cache lookup)
        with pytest.raises(ValueError):
            train_mod._canonicalize_lgb_bagging_cfg({"subsample": 0.8, "bagging_fraction": 0.7})
        with pytest.raises(ValueError):
            train_mod._canonicalize_lgb_bagging_cfg({"subsample": -0.5})

        # 5) l9_lgbm=None không gây TypeError
        assert train_mod._canonicalize_lgb_bagging_cfg(None) == {
            "subsample": 0.8,
            "subsample_freq": 1,
        }

    def test_e12_run_stage4_suite_end_to_end_cache_hit_miss_and_invalid_rejection(
        self, tmp_path: Path
    ) -> None:
        """End-to-end `run_stage4_suite`: alias tương đương hit cache, đổi alias retrain."""
        from tests.test_audit_02_lan3_fixes import _run_real_e00, _run_real_e01, _setup_ws

        paths, cfg, splits = _setup_ws(tmp_path / "ws")
        e00 = _run_real_e00(paths, cfg, splits)
        _run_real_e01(paths, cfg, splits, e00_val_wrmsse_mean=e00["val_wrmsse_mean"])
        cfg["stage4"].setdefault("e11_e13", {})
        cfg["stage4"]["e11_e13"]["l9_dataset"] = {
            "stride": 3,
            "min_origin": 20,
            "clip_bounds": [0.75, 1.25],
        }
        cfg["stage4"]["e11_e13"]["l9_lgbm"] = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "metric": "rmse",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 2,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "n_estimators": 6,
            "early_stopping_rounds": 3,
            "n_jobs": 1,
        }

        res1 = train_mod.run_stage4_suite(
            paths=paths,
            config=cfg,
            experiments=["E02", "E03", "E04", "E05", "E06a", "E08", "E12"],
        )
        fp1 = res1["experiments"]["E12"]["fit_context_sha256"]

        # Alias tương đương -> CACHE HIT (không gọi lại run_e12_l9_reconciliation)
        cfg_equiv = copy.deepcopy(cfg)
        cfg_equiv["stage4"]["e11_e13"]["l9_lgbm"]["subsample"] = None
        cfg_equiv["stage4"]["e11_e13"]["l9_lgbm"]["subsample_freq"] = None
        cfg_equiv["stage4"]["e11_e13"]["l9_lgbm"]["bagging_fraction"] = 0.8
        cfg_equiv["stage4"]["e11_e13"]["l9_lgbm"]["bagging_freq"] = 1
        with patch.object(
            train_mod,
            "run_e12_l9_reconciliation",
            side_effect=AssertionError("Equivalent alias must hit E12 cache"),
        ):
            res2 = train_mod.run_stage4_suite(paths=paths, config=cfg_equiv, experiments=["E12"])
        assert res2["experiments"]["E12"]["fit_context_sha256"] == fp1

        # Đổi alias bagging_fraction=0.7 -> CACHE MISS và huấn luyện lại
        cfg_diff = copy.deepcopy(cfg)
        cfg_diff["stage4"]["e11_e13"]["l9_lgbm"]["subsample"] = None
        cfg_diff["stage4"]["e11_e13"]["l9_lgbm"]["subsample_freq"] = None
        cfg_diff["stage4"]["e11_e13"]["l9_lgbm"]["bagging_fraction"] = 0.7
        calls: list[int] = []
        real_e12 = train_mod.run_e12_l9_reconciliation

        def spy_e12(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(1)
            return real_e12(*args, **kwargs)

        with patch.object(train_mod, "run_e12_l9_reconciliation", side_effect=spy_e12):
            res3 = train_mod.run_stage4_suite(paths=paths, config=cfg_diff, experiments=["E12"])
        assert len(calls) == 1
        assert res3["experiments"]["E12"]["fit_context_sha256"] != fp1

        # Cấu hình sai khi cache đang có sẵn -> phải ném ValueError trước khi đọc cache
        cfg_bad = copy.deepcopy(cfg)
        cfg_bad["stage4"]["e11_e13"]["l9_lgbm"]["subsample"] = -0.5
        with pytest.raises(ValueError, match="subsample"):
            train_mod.run_stage4_suite(paths=paths, config=cfg_bad, experiments=["E12"])


# ---------------------------------------------------------------------------
# 5. PT03-L1-05 — Missing Group Key in InFoldTargetEncoder (LOW)
# ---------------------------------------------------------------------------


class TestPT03L105MissingGroupInTargetEncoder:
    """`InFoldTargetEncoder` xử lý khóa thiếu không rò rỉ tự thân và không gộp với chuỗi thật."""

    def test_mandatory_reproduction_and_self_target_invariance(self) -> None:
        """Phản ví dụ `['a', NaN, 'a']`, `y=[10, 20, 30]`, `smoothing=0` -> `[30, 20, 10]`."""
        df = pd.DataFrame({"g": ["a", np.nan, "a"], "sales": [10.0, 20.0, 30.0]})
        enc = InFoldTargetEncoder(group_cols=("g",), target_col="sales", smoothing=0.0)
        out = enc.fit_transform(df)
        np.testing.assert_allclose(out["te_sales"].to_numpy(), [30.0, 20.0, 10.0])

        # Serving: khóa thiếu hoặc chưa thấy -> global_mean_ = 20.0
        serv = pd.DataFrame({"g": ["a", np.nan, None, pd.NA, "unseen"]})
        serv_out = enc.transform(serv)
        np.testing.assert_allclose(serv_out["te_sales"].to_numpy(), [20.0, 20.0, 20.0, 20.0, 20.0])

        # Nhiễu từng y[i] không làm đổi te_sales[i]
        for i in range(len(df)):
            df_pert = df.copy()
            df_pert.loc[i, "sales"] = df.loc[i, "sales"] + 500.0
            out_pert = InFoldTargetEncoder(
                group_cols=("g",), target_col="sales", smoothing=0.0
            ).fit_transform(df_pert)
            assert np.isclose(out_pert["te_sales"].iloc[i], out["te_sales"].iloc[i])

    def test_missing_not_merged_with_literal_nan_strings_and_composite_keys(self) -> None:
        """Phân biệt `np.nan`/`pd.NA`/`None` với chuỗi `'nan'`/`'<NA>'`, nhiều khóa thiếu & ghép."""
        df = pd.DataFrame(
            {
                "g1": ["nan", "nan", "<NA>", "<NA>", np.nan, pd.NA, None, "ok", "ok"],
                "g2": ["x", "x", "x", "x", "x", "x", "x", np.nan, "y"],
                "sales": [10.0, 30.0, 100.0, 200.0, 50.0, 70.0, 90.0, 40.0, 60.0],
            },
            index=[10, 20, 30, 40, 50, 60, 70, 80, 90],
        )
        for smoothing in (0.0, 10.0):
            enc = InFoldTargetEncoder(
                group_cols=("g1", "g2"), target_col="sales", smoothing=smoothing
            )
            out = enc.fit_transform(df)
            expected = _oracle_loo_te_with_missing(
                df, ("g1", "g2"), df["sales"].to_numpy(), smoothing
            )
            np.testing.assert_allclose(out["te_sales"].to_numpy(), expected, rtol=0.0, atol=1e-12)

            # Kiểm tra khóa thiếu không nằm trong encoding_map_
            for k in enc.encoding_map_:
                assert k is not None
                if isinstance(k, tuple):
                    assert all(part is not None for part in k)

            # Bất biến nhãn tự thân trên mọi dòng
            for pos in range(len(df)):
                df_p = df.copy()
                df_p.iloc[pos, df_p.columns.get_loc("sales")] += 1000.0
                out_p = InFoldTargetEncoder(
                    group_cols=("g1", "g2"), target_col="sales", smoothing=smoothing
                ).fit_transform(df_p)
                assert np.isclose(out_p["te_sales"].iloc[pos], out["te_sales"].iloc[pos])

    def test_all_missing_keys_and_single_row_and_categorical(self) -> None:
        """Toàn bộ khóa thiếu, N=1, và cột kiểu Categorical."""
        # Toàn bộ thiếu
        df_all_nan = pd.DataFrame({"g": [np.nan, None, np.nan], "sales": [10.0, 20.0, 30.0]})
        enc = InFoldTargetEncoder(group_cols=("g",), smoothing=5.0)
        out = enc.fit_transform(df_all_nan)
        np.testing.assert_allclose(out["te_sales"].to_numpy(), [25.0, 20.0, 15.0])
        assert enc.encoding_map_ == {}
        serv_out = enc.transform(pd.DataFrame({"g": [np.nan, "x"]}))
        np.testing.assert_allclose(serv_out["te_sales"].to_numpy(), [20.0, 20.0])

        # N = 1
        df_one = pd.DataFrame({"g": [np.nan], "sales": [99.0]})
        out_one = InFoldTargetEncoder(group_cols=("g",), smoothing=0.0).fit_transform(df_one)
        assert out_one["te_sales"].iloc[0] == 0.0

        # Categorical dtype có NaN
        df_cat = pd.DataFrame(
            {"g": pd.Categorical(["a", np.nan, "a"]), "sales": [10.0, 20.0, 30.0]}
        )
        out_cat = InFoldTargetEncoder(group_cols=("g",), smoothing=0.0).fit_transform(df_cat)
        np.testing.assert_allclose(out_cat["te_sales"].to_numpy(), [30.0, 20.0, 10.0])


# ---------------------------------------------------------------------------
# 6. Tương thích sklearn API
# ---------------------------------------------------------------------------


def test_sklearn_api_compatibility_after_fixes() -> None:
    """Kiểm chứng clone, get_params/set_params, Pipeline, pickle/unpickle và refit."""
    fit_df = pd.DataFrame(
        {
            "id": ["A"] * 56,
            "d_num": np.arange(1, 57, dtype=np.int64),
            "sales": np.arange(1, 57, dtype=float),
        }
    )
    val_df = pd.DataFrame({"id": ["A"] * 5, "d_num": [55, 57, 58, 59, 60]})

    pipe = Pipeline(
        [
            ("lag", CausalLagRollingTransformer(lags=(28,), rolling_windows=(7,), min_lag=28)),
            ("te", InFoldTargetEncoder(group_cols=("id",), smoothing=5.0)),
        ]
    )
    cloned = clone(pipe)
    assert cloned.get_params(deep=True)["lag__min_lag"] == 28
    cloned.set_params(lag__min_lag=28)

    pipe.fit(fit_df)
    out1 = pipe.transform(val_df)
    restored = pickle.loads(pickle.dumps(pipe))
    out2 = restored.transform(val_df)
    pd.testing.assert_frame_equal(out1, out2)
