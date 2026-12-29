# M5 Forecasting Accuracy — Thiết Kế Lại Theo Chuẩn CCDS v2 & Quy Trình Khoa Học 8 Giai Đoạn

Dự án dự báo nhu cầu bán lẻ phân cấp đa cấp độ (**M5 Walmart Hierarchical Retail Demand Forecasting**) được tái thiết kế hoàn toàn từ nguyên lý gốc (*first-principles*) theo cấu trúc **Cookiecutter Data Science v2 (CCDS v2)** và **Quy trình ML End-to-End 8 Giai đoạn (Cổng kiểm soát 0–5)**, bảo đảm chống rò rỉ dữ liệu 8 lớp (Kapoor & Narayanan, 2023), tái lập tất định và bám sát thang chấm đồ án ML.

> **Tài liệu liên quan:**
> - Kế hoạch kỹ thuật 8 giai đoạn & Cổng chất lượng 0–5: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)
> - Bảng quy đổi Phiếu chấm điểm, phân công 3 thành viên & chuẩn bị Vấn đáp: [`docs/RUBRIC_AND_TEAM_PLAN.md`](docs/RUBRIC_AND_TEAM_PLAN.md)
> - Hồ sơ dữ liệu (Gebru et al., 2021): [`references/DATASHEET.md`](references/DATASHEET.md)
> - Thẻ mô hình (Mitchell et al., 2019): [`models/MODEL_CARD.md`](models/MODEL_CARD.md)

---

## 1. Stage 0 — Project Charter (Tuyên Ngôn Bài Toán)

### 1.1 Mục tiêu & Tính cần thiết của Machine Learning
- **Mục tiêu:** Dự báo chính xác doanh số đơn vị hàng ngày trong chân trời **28 ngày tiếp theo** ($h = 28$, tương ứng `d_1914..d_1941`) cho **30.490 chuỗi thời gian cấp đáy** (`item_id × store_id`) và tổng cộng **42.840 chuỗi** trên toàn bộ **12 cấp độ phân cấp** của Walmart tại 3 bang (`CA`, `TX`, `WI`) và 10 cửa hàng.
- **Vì sao cần Machine Learning (Quality Gate 0):** Các chuỗi bán lẻ M5 có độ thưa cao (*zero-inflation / intermittent demand*), chịu tác động phi tuyến của lịch sự kiện (SuperBowl, Tết/lễ), chương trình trợ cấp **SNAP** theo từng bang, co giãn giá bán (`sell_price`) và hiệu ứng chéo giữa `cat_id`/`dept_id`/`store_id`. Các quy tắc `if-else` thủ công không thể mô hình hóa đồng thời tương tác đa chiều trên 30.490 SKU và liên kết phân cấp 12 tầng.

### 1.2 Đặc tả Toán học (`Input → Output`) & Ràng buộc Suy luận (`Inference-Time Constraints`)
- **Đầu vào ($X_{i,t}$):**
  - Định danh phân cấp: `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.
  - Lịch đã biết trước tại thời điểm dự báo: `wday`, `month`, `year`, sự kiện (`event_name_*`, `event_type_*`), cờ trợ cấp `snap_CA`, `snap_TX`, `snap_WI`.
  - Giá bán niêm yết hợp lệ theo tuần (`sell_price` theo `(store_id, item_id, wm_yr_wk)`) và biến động giá nhân quả so với quá khứ.
  - Đặc trưng trễ nhân quả của chuỗi bán hàng lịch sử: $\text{lag} \ge 28$ (`28, 35, 42, 56`) và thống kê trượt dịch chuyển tối thiểu $28$ ngày (`roll_mean_{7,28}`, `roll_std_{7,28}`).
- **Đầu ra ($\hat{y}_{i, T+1:T+28}$):** Doanh số dự báo không âm ($\hat{y} \ge 0$) cho 28 ngày liên tiếp kể từ gốc dự báo $T$.
- **Ràng buộc tại thời điểm suy luận (*Anti-Leakage L2 & L3.1*):**
  - Với gốc dự báo $T$ và ngày mục tiêu $t = T + h$ ($1 \le h \le 28$), tuyệt đối **không** sử dụng giá trị `sales` tương lai trong khoảng $(T, T+28]$; mọi lịch sử bán hàng tại hoặc trước gốc dự báo ($\le T$, bao gồm $[T-27, T]$) đều hợp lệ và đã biết tại thời điểm suy luận. Cụ thể, mọi đặc trưng trễ tại ngày mục tiêu $t = T + h$ phải thỏa mãn $t - \text{lag} \le T$ với mọi $1 \le h \le 28 \iff \text{lag} \ge 28$ (ví dụ $\text{lag}=28$ tại $t = T+1$ đọc $T-27 \le T$).
  - Trọng số đô-la doanh thu của WRMSSE **chỉ** được tính trên cửa sổ 28 ngày cuối của **tập huấn luyện** thuộc từng fold CV (`L2`).
  - Tập kiểm thử cuối cùng `d_1914..d_1941` bị khóa hoàn toàn trong suốt Giai đoạn 2–4 (`L1.1`), chỉ mở đúng **1 lần** ở Giai đoạn 5.

### 1.3 Hệ chỉ số Đánh giá (`1 Optimizing + 3 Satisficing` — Andrew Ng)

| Vai trò | Chỉ số | Công thức / Ngưỡng yêu cầu |
| :--- | :--- | :--- |
| **Optimizing (1)** | **Hierarchical WRMSSE (12 levels)** | Trung bình có trọng số doanh thu (chuẩn hóa mỗi cấp tổng $= 1/12$, tổng 12 cấp $= 1.0$) của $\text{RMSSE} = \sqrt{\frac{\frac{1}{h}\sum_{t=1}^{h}(y_t - \hat{y}_t)^2}{\frac{1}{n-s}\sum_{t=s+1}^{n}(y_{\text{train},t} - y_{\text{train},t-1})^2}}$, với $s$ là ngày đầu tiên chuỗi (sau cộng gộp) có doanh số dương theo M5 Competitors' Guide |
| **Satisficing #1** | Thời gian huấn luyện CV (5 folds) | `< 45 phút` (`<= 2700s`) trên cấu hình chuẩn |
| **Satisficing #2** | Bộ nhớ RAM đỉnh (`Peak RAM`) | Chuẩn thống nhất của nhóm trên Google Colab High-RAM: **`<= 50 GB`** (`51.200 MB`, `configs/base.yaml`); trên máy cục bộ 32 GB RAM (`configs/local.yaml`, `configs/stage4.yaml`) giới hạn chặt hơn ở **`<= 24 GB`** (`24.576 MB`), vẫn ép kiểu gọn `float32`/`int8..int32` |
| **Satisficing #3** | Ràng buộc vật lý & Cold-start | Dự đoán không âm ($\hat{y} \ge 0$), không `NaN/Inf` và sai số ổn định trên SKU mới phát hành |

### 1.4 Benchmark Proxy (HLP / Heuristic Floor)
- **Tier-1 Non-ML Proxy:** `SeasonalNaiveBaseline` chu kỳ 7 ngày ($\hat{y}_{i, t+h} = y_{i, t+h-7}$ lặp theo tuần gần nhất, hoặc 28 ngày). Mọi mô hình ML (Tier-2 LightGBM Tweedie trở lên) bắt buộc phải vượt qua mốc này có ý nghĩa thống kê trên 5-fold CV.

---

## 2. Cấu Trúc Dự Án Chuẩn CCDS v2

```text
m5-forecasting-accuracy/
├── README.md                 # Tổng quan bài toán, kết quả chính & lệnh chạy tái lập
├── pyproject.toml            # Khai báo gói `m5_forecasting` & thư viện (uv / pip)
├── requirements.txt          # Danh sách thư viện chuẩn (`pip install -r requirements.txt`)
├── configs/                  # Cấu hình YAML (base, cv_temporal, baseline, local, stage4)
├── data_raw/                 # Dữ liệu gốc M5 bất biến (chỉ đọc, cấm chỉnh sửa thủ công)
├── data/
│   ├── interim/              # Dữ liệu trung gian sau làm sạch & ép kiểu
│   └── processed/            # Tập đặc trưng & file `folds.csv` cố định
├── docs/                     # Kế hoạch 8 giai đoạn, đối chiếu Phiếu chấm điểm & phân công 3 SV
├── notebooks/                # `01-eda.ipynb` (khám phá) & `02-error-analysis.ipynb` (phân tích lỗi)
├── models/                   # Trọng số mô hình, dự đoán OOF & `MODEL_CARD.md`
├── references/               # `DATASHEET.md` (hồ sơ dữ liệu & kiểm toán 8 loại Leakage)
├── reports/figures/          # Biểu đồ sắc nét phục vụ báo cáo & slide thuyết trình
├── tests/                    # Kiểm thử dữ liệu, chống rò rỉ pipeline & hành vi mô hình (`pytest`)
└── m5_forecasting/           # Package Python chính (notebook & CLI cùng gọi lại)
    ├── __main__.py           # Chạy trọn chuỗi DAG 1 lệnh (`python -m m5_forecasting`)
    ├── config.py             # Đường dẫn, nạp YAML & `seed_everything(42)`
    ├── dataset.py            # Đọc dữ liệu, ép kiểu & sinh `folds.csv` theo thời gian
    ├── features.py           # Tạo đặc trưng nhân quả (lag >= 28, LOO target encoding)
    ├── train.py              # Baseline, huấn luyện mô hình & ghi log thí nghiệm (E00–E13)
    ├── evaluate.py           # Tính WRMSSE 12 cấp, kiểm định thống kê & Error Analysis
    └── demo.py               # Demo sản phẩm trực tiếp cục bộ (Gradio / Notebook)
```

---

## 3. Cài Đặt & Tái Lập (Setup & Reproducibility)

### Cách 1: Dùng `pip` & `requirements.txt` (Khuyến nghị — Chuẩn Rubric đồ án)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
ruff check m5_forecasting tests
pytest -q
```

### Cách 2: Dùng `uv` (Tùy chọn — cài nhanh qua `pyproject.toml`)
```bash
uv sync
uv run ruff check m5_forecasting tests
uv run pytest -q
```

### Chạy trọn chuỗi DAG bằng 1 lệnh (Clean-Slate Reproducibility)
```bash
python -m m5_forecasting --stage data                                     # Xác thực dữ liệu thô & khóa folds.csv (d_1..d_1913)
python -m m5_forecasting --stage train --config configs/local.yaml        # Chạy GĐ 3 (E00–E01 + 3 Sanity Checks) trên máy local
python -m m5_forecasting.train --mode stage4 --config configs/stage4.yaml # Chạy chuỗi vòng lặp 1-biến GĐ 4 (E02–E13)
python -m m5_forecasting.train --mode figures                             # Tái tạo các biểu đồ GĐ 3–4 bản v2 (300 DPI) vào reports/v2_m5_guide_wrmsse/figures/
# Huấn luyện lại riêng E13 (PyTorch MLP L9) từ đầu cần cài thêm: pip install -e ".[dl]"
# DAG toàn dự án (chỉ chạy trọn sau khi TV3 mở khóa GĐ 5; hiện dừng ở `evaluate` với NotImplementedError,
# và nếu không truyền `--config configs/local.yaml` sẽ dùng `configs/baseline.yaml` n_estimators=1000):
python -m m5_forecasting --config configs/local.yaml
```
> *Lưu ý điểm dừng hiện tại (**Hoàn tất GĐ 4 / Gate 4 PASS — `T05` của TV2**):* Toàn bộ GĐ 3 (`prepare_dataset()`, `run_training()` với `E00–E01` + 3 Sanity Checks), GĐ 4 (`run_stage4_suite()` trong `m5_forecasting/train.py` với chuỗi 1-biến `E02..E13`, lưu đủ OOF + model trong `models/` và `reports/experiments.csv`) và tái tạo 9 biểu đồ GĐ 3–4 (`generate_stage3_4_figures()` / `--mode figures`) đã hoàn tất nghiệm thu. Entrypoint `run_evaluation()` (`--stage evaluate`) vẫn được khóa an toàn bằng `NotImplementedError` chờ GĐ 5 của TV3; tập kiểm thử `d_1914..d_1941` vẫn niêm phong tuyệt đối.

**4 chốt kỹ thuật bảo đảm tái lập sạch từ đầu (DAG):**
1. **1 lệnh điều phối DAG:** `m5_forecasting/__main__.py` gọi tuần tự `seed_everything(42)` → `dataset` → `train` → `evaluate` (tự động xuất biểu đồ vào `reports/figures/`).
2. **Khóa phiên bản (`==`):** `requirements.txt` pin chính xác 15 thư viện lõi (bao gồm `lightgbm==4.7.0`, `catboost==1.2.10`, `xgboost==3.5.0`, `optuna==5.1.0` trên Python `3.12`); `mlflow` và `gradio` tùy chọn sẽ khóa thêm ở GĐ 6.
3. **Tính tất định thuật toán:** `configs/baseline.yaml` khóa đủ 4 seed LightGBM + `deterministic: true` + `force_col_wise: true`; sắp xếp dữ liệu dùng `kind="mergesort"`; Optuna dùng `TPESampler(seed=42)`.
4. **Dấu vết môi trường & ngưỡng đối chiếu:** `get_reproducibility_metadata()` ghi nhận phiên bản Python/OS/CPU/thư viện; cùng CPU+OS khớp **bit-for-bit** (`0.0`), khác máy cho phép sai số dấu phẩy động `<= 1e-4` trên WRMSSE.

### Chạy Demo Sản Phẩm Trực Tiếp cục bộ (Stage 6 — Offline)
```bash
python -c "from m5_forecasting.demo import launch_demo; launch_demo()"
# Mở trình duyệt tại http://127.0.0.1:7860 (hoặc gọi trực tiếp predict_single_series() trong Notebook Demo)
```

---

## 4. Tiến Độ Hiện Tại & Bảng Tổng Kết Thí Nghiệm

> **Cấu hình mặc định hiện hành (`v4_temporal_selection_clean` — sau sửa phúc tra Phần 02 lần 3):**
> - **Thư mục đầu ra mặc định** (`configs/base.yaml`, `configs/local.yaml`, `configs/stage4.yaml`, `_apply_config_paths()`): `models/v4_temporal_selection_clean/`, `reports/v4_temporal_selection_clean/experiments.csv`, và `reports/v4_temporal_selection_clean/figures/`.
> - **Phiên bản giao thức hiện hành:** Công thức metric giữ nguyên `m5_guide_leading_zero_v2` và mặt nạ số 0 cấu trúc `causal_release_price_gt0_v2` (áp dụng bắt buộc lên đầu ra mọi mô hình `E02..E13`, tách biệt khỏi tùy chọn lọc hàng huấn luyện); giao thức CV và chọn mô hình nâng lên `strict_temporal_inner_val_v4`, `fixed_prespecified_ablation_v4`, `strict_past_only_temporal_v4`, `causal_inner_train_split_w_v4`, fingerprint ngữ cảnh `ctx_sha256_v2`, trạng thái RNG Optuna `tpe_rng_json_v2` và chính sách chọn fold triển khai E09 `latest_train_end_day_then_max_fold_id`.
> - **Nguyên tắc kiểm định & chống rò rỉ trong mã nguồn `v4`:**
>   1. *Inner validation & Early stopping:* Mọi bước dừng sớm (`E01..E09`, `E11`, `E11-DIR`, `E12`, `E13`) và tinh chỉnh Optuna (`E09`) đều chạy trên `(inner_train, inner_val)` nằm hoàn toàn trong `outer train`, sau đó refit trên toàn bộ `outer train` và dự báo `outer val` đúng 1 lần.
>   2. *Chọn đặc trưng & hàm mất mát:* Cấu hình đặc trưng `E02..E05` và cấu hình đặc trưng/hàm mất mát cho nhánh kế tiếp (`E06a..E09`, `E11`, `E11-DIR`) được khai báo trước (`stage4.downstream_loss`, độc lập với điểm outer CV); kết quả outer CV chỉ dùng ở Lớp 3 để so sánh và xếp hạng sau khi đã chốt OOF.
>   3. *Ensemble (`E10`) & Reconciliation (`E12`, `E13`):* Danh sách ứng viên `E10` cố định theo cấu hình (tuyệt đối không tự chèn người thắng toàn CV); tối ưu trọng số blend, hệ số hiệu chỉnh theo ngành hàng và hệ số `lambda` cho fold `f` chỉ sử dụng tập fold lịch sử hợp lệ `S_f = {j | end_val[j] <= end_train[f]}` (dùng fallback chốt trước khi `S_f` rỗng); trọng số doanh thu `L9` dùng đúng cửa sổ `W = weight_window_days` độc lập với `H`.
>   4. *Tính tương thích artifact & giới hạn đã biết:* Toàn bộ artifact `v1` (`models/`, `reports/experiments.csv`) và `v2` (`models/v2_m5_guide_wrmsse/`, `reports/v2_m5_guide_wrmsse/`) được bảo toàn nguyên trạng làm mốc đối chiếu lịch sử và không được tự động di trú sang `v4`; giao thức trung gian `v3_temporal_cv_clean` đã bị thay thế. **Chưa có bộ kết quả WRMSSE mới trên toàn tập M5 cho `v4` và chưa tuyên bố đã qua phúc tra nghiệm thu độc lập lần 4.** Tập `d_1914..d_1941` vẫn niêm phong tuyệt đối và `run_evaluation()` tiếp tục khóa chờ GĐ 5.

### Tóm tắt Phát hiện Chính Giai đoạn 2 (EDA & Leakage Audit — `d_1..d_1913`)
- **Thừa số 0 & Gián đoạn (SBC):** `68,20%` ô bằng `0` toàn tập (`59,70%` vùng đang bán), `skewness = 17,21`, **`91,08%`** chuỗi đang bán thuộc nhóm `Intermittent` (`72,83%`) + `Lumpy` (`18,25%`) $\rightarrow$ cơ sở trực tiếp chọn hàm mất mát **Tweedie/Poisson** và **WRMSSE 12 cấp**.
- **Số 0 cấu trúc:** `12.299.413` ô (`21,09%` toàn tập, `30,92%` tổng số ô `0`) nằm trước tuần `wm_yr_wk` có giá bán đầu tiên với **`0` giao dịch dương** $\rightarrow$ tách nhân quả bằng `StructuralZeroTransformer`.
- **Phân cấp, Lịch & SNAP:** Cộng tính 12 cấp (`42.840` chuỗi) có sai số `0.0`; cuối tuần tăng ~36–38%; ngày SNAP tăng mạnh theo bang (**`WI +21,78%`**, **`TX +11,49%`**, **`CA +7,98%`**); `FOODS` đổi giá tuần `1,65%` (gấp đôi `HOBBIES`/`HOUSEHOLD`).
- **Dịch chuyển phân bố & Lệch mùa vụ (`L3.3`):** Adversarial Validation (`d_1886..d_1913` vs `d_1830..d_1885`) đạt `ROC-AUC = 0,9962` (có `month`) và `0,8570` (bỏ `month`); **`22/28` ngày (`78,57%`)** của tập Test `d_1914..d_1941` rơi vào tháng 5 (ngoài cửa sổ Val tháng 12–4).

### Bảng Tổng Kết Thí Nghiệm Lịch Sử (`v1` & `v2_m5_guide_wrmsse` — Chỉ dùng đối chiếu tham khảo)

> **Lưu ý nguồn số liệu lịch sử:** Bảng dưới lưu lại kết quả lịch sử của `v1` (`reports/experiments.csv`) và `v2` (`reports/v2_m5_guide_wrmsse/experiments.csv`, công thức `m5_guide_leading_zero_v2`). Các kết quả `v1`/`v2` này thuộc giai đoạn **trước khi áp dụng giao thức CV thời gian nghiêm ngặt `v4`** (trong `v1`/`v2`, early stopping/Optuna còn dùng outer validation và `E10`/`E12`/`E13` dùng `j != f` LOFO chứa fold tương lai). Không dùng điểm lịch sử `v1`/`v2` làm chứng nhận cho giao thức `v4` và không trộn giữa các phiên bản giao thức khi so sánh mô hình.

| Exp ID | Giả thuyết & Thay đổi (chỉ 1 biến) | Mô hình | Val WRMSSE (`v2` chuẩn M5) | WRMSSE (`v1` lưu trữ) | Train Time (s) | Peak RAM (MB) | Quyết định (`v2`) | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `E00` | Sàn tối thiểu: lặp chu kỳ 7 ngày gần nhất | `SeasonalNaiveBaseline(7)` | `1.0713` | `1.1235` | `9.8` | `1,537.1` | `baseline` | Tier-1 Non-ML Proxy (chấm lại từ OOF gốc) |
| `E01` | Baseline ML đầu tiên (Tweedie `p=1.1`, 17 đặc trưng tĩnh + lịch + giá) | `LightGBM Tweedie (1.1)` | `0.8043` | `0.8496` | `2,000.5` | `6,329.4` | `baseline` | Tier-2 End-to-End (chủ đích chưa bật lọc structural zeros, chấm lại từ OOF gốc) |
| `E02` | Lọc số 0 cấu trúc (~12,3M dòng chưa mở bán/fold) | `LightGBM Tweedie (1.1)` | **`0.7964`** | `0.8435` | `1,330.7` | `4,500.2` | **`keep`** | Data-Centric: `-0.0079` vs `E01` (`v2`), `n_unreleased_nonzero = 0` |
| `E03` | Bổ sung 13 đặc trưng `CausalLagRolling` ($\text{lag} \ge 28$) | `LightGBM Tweedie (1.1)` | **`0.6619`** | `0.7014` | `2,184.9` | `9,675.9` | **`keep`** | Đòn bẩy #1 lớn nhất: `-0.1345` vs `E02` (`v2`), `n_unreleased_nonzero = 0` |
| `E04` | Bổ sung 4 đặc trưng `InFoldTargetEncoder` (LOO nội fold) | `LightGBM Tweedie (1.1)` | `0.7446` | `0.7855` | `1,635.1` | `10,120.2` | **`discard`** | `+0.0827` vs `E03` (`v2`) → loại, `n_unreleased_nonzero = 0` |
| `E05` | Bổ sung 7 đặc trưng giá nhân quả, `SNAP × FOODS` & `days_to_next_event` | `LightGBM Tweedie (1.1)` | **`0.6573`** | `0.6968` | `1,488.6` | `11,351.7` | **`keep`** | `-0.0046` vs `E03` (`v2`), 37 đặc trưng (bỏ `E04`), `n_unreleased_nonzero = 0` |
| `E06a` | Đổi hàm mất mát sang `Tweedie p=1.2` (cùng 37 đặc trưng) | `LightGBM Tweedie (1.2)` | `0.6586` | `0.6981` | `1,484.6` | `11,761.4` | **`discard`** | `+0.0013` vs `E05` (`v2`), lưu OOF v2 cho `E10` |
| `E06b` | Đổi hàm mất mát sang `Poisson` (cùng 37 đặc trưng) | `LightGBM Poisson` | `0.7018` | `0.7418` | `1,657.7` | `11,361.0` | **`discard`** | `+0.0445` vs `E05` (`v2`) → giữ `Tweedie p=1.1` |
| `E07` | Đổi họ mô hình sang `CatBoost` GPU (Oblivious Trees, `RMSE`, `depth=6`) | `CatBoost GPU` | `0.7327` | `0.7736` | `845.7` | `11,918.6` | **`discard`** | `+0.0754` vs `E05` (`v2`), lưu OOF v2 cho `E10` |
| `E08` | Đổi họ mô hình sang `XGBoost` CUDA (`QuantileDMatrix`, `reg:tweedie p=1.1`, `depth=8`) | `XGBoost CUDA` | **`0.6284`** | `0.6683` | `595.6` | `13,579.0` | **`keep`** | Đơn mô hình tốt nhất: `-0.0289` vs `E05` (`v2`), `n_unreleased_nonzero = 0` |
| `E09` | Tinh chỉnh LightGBM bằng `Optuna TPESampler(seed=42)` (10 trials, `n_est=250`) | `LightGBM Tuned` | **`0.6413`** | `0.6807` | `2,263.9` | `11,092.3` | **`keep`** | `-0.0160` vs `E05` (`v2`), `n_unreleased_nonzero = 0` |
| `E10` | OOF Blending (lịch sử `v2` dùng `j != f` LOFO) + Category-Scale Reconciliation + Cold-Start Check | `OOF Ensemble` | **`0.6254`** | `0.6650` | `106.9` | `1,675.0` | **`keep`** | Kết quả lịch sử `v2` (`j != f`, trước `v4` past-only): `-0.0031` vs `E08` (`v2`), `n_unreleased_nonzero = 0` |
| `E11` | Bổ sung lịch sự kiện đầy đủ (`d_1..d_1969`) + 4 đặc trưng xu hướng/nghi hết hàng nhân quả (41 feats) | `XGBoost Trend` | `0.6347` | `0.6745` | `711.1` | `13,491.6` | **`discard`** | `+0.0063` vs `E08` (`v2`), `n_unreleased_nonzero = 0` → loại |
| `E11-DIR` | Ràng buộc đơn điệu chọn lọc (`-1`) trên 3 cột giá tương đối (41 feats) | `XGBoost Mono` | `0.6352` | `0.6750` | `640.4` | `14,733.7` | **`discard`** | `+0.0004` vs `E11` (`v2`), `DIR` pass `96.17%`, `n_unreleased_nonzero = 0` → không giữ |
| `E12` | LightGBM Tweedie neo gốc `origin` ở cấp `L9` (`70 Store × Dept`) + Damped Proportional Reconciliation `L9→L12` (`Nested LOFO`) | `L9 LightGBM Rec` | **`0.6195`** | `0.6594` | `95.6` | `2,410.1` | **`keep`** | Tái phân bổ trên `E08` v2 (`E08-sum L9 = 0.691183`), `lambdas=[0.5, 0.5, 0.35, 0.4, 0.4]`, `-0.0089` vs `E08` (`v2`) |
| `E13` | PyTorch Residual MLP + Entity Embeddings `L9` (`84,367` params) + Damped Proportional Reconciliation `L9→L12` (`Nested LOFO`) | `L9 MLP EntityEmb` | **`0.5984`** | `0.6381` | `356.5` | `2,449.9` *(504.5 MB VRAM)* | **`keep`** | Mô hình tốt nhất: tái phân bổ trên `E08` v2 (`E08-sum L9 = 0.691183`), `lambdas=[0.55, 0.5, 0.55, 0.5, 0.55]`, `-0.0212` vs `E12` (`v2`), `-25.6%` vs `E01` (`v2`) |

#### Lưu ý trung thực về tài nguyên, kiểm thử hành vi & hạn chế cấu trúc (`E00..E13`)
- **Thời gian đầu-cuối & thiết bị GPU vs CPU:** Bảng trên ghi thời gian từng bước gia tăng (*incremental step*). Các thí nghiệm `E07`, `E08`, `E11`, `E11-DIR`, `E13` chạy trên **GPU** (RTX 4060 Laptop 8 GB), trong khi `E01..E06b`, `E09`, `E12` chạy trên **CPU** (riêng `E08` thuần CPU tốn `~3.058,6 s > 2.700 s`; tìm kiếm Optuna `E09` 10 trials trên folds `[2, 4]` tốn `2.708,7 s`, tách biệt với refit 5-fold `2.263,9 s`). Xét tổng thời gian **đầu-cuối (end-to-end)**: `E12` = **`691,2 s`** (`<= 2.700 s`) và `E13` = **`952,1 s`** (`<= 2.700 s`), còn `E10` = `E08 (595,6 s) + E09 (2.263,9 s) + blend (106,9 s)` = **`2.966,4 s > 2.700 s`**. Về bộ nhớ, chuẩn nhóm thống nhất là **`51.200 MB` (`<= 50 GB`, Google Colab High-RAM)** tại `configs/base.yaml`, và máy cục bộ 32 GB RAM đặt trần chặt hơn **`24.576 MB`** (`configs/local.yaml`, `configs/stage4.yaml`); `E12` chủ ý đặt `save_models=False` (`model_files=[]`, chỉ lưu `oof_e12_l9_raw.npy` và `oof_e12_l9_reconciled.npy` vì là mốc trung gian trước `E13`).
- **CheckList `DIR` giảm giá 20% & cảnh báo không dùng `E08`/`E11` mô phỏng khuyến mãi:** Khi hạ đồng loạt 20% giá trên Fold 4, `E08` chỉ đạt `DIR pass = 49,05%` (`total_ratio = 0,7711`, tức tổng dự báo **giảm `-22,89%`**) và `E11` đạt `52,85%` (`0,7930`) do tương quan quan sát (*confounding*: trong lịch sử bán lẻ, giảm giá xả kho thường gắn với SKU bán chậm). `E11-DIR` (áp `monotone_constraints=-1` trên 3 cột giá tương đối) sửa đúng chiều kinh tế (`DIR pass = 96,17%` trên 5 cột giá, `100%` trên 3 cột giá tương đối, `total_ratio = 1,1403 / 1,1607`) nhưng làm WRMSSE xấu hơn (`+0,0005` vs `E11`, `+0,0067` vs `E08`) nên giữ `keep_monotone=False` (`discard`). **Cảnh báo:** không dùng `E08` hay `E11` để mô phỏng kịch bản khuyến mãi/giảm giá (*what-if*); chỉ dùng cho dự báo nhu cầu tự nhiên, hoặc dùng nhánh ràng buộc đơn điệu nếu cần mô phỏng độ co giãn giá.
- **Cold-Start (`E08` OOF gốc vs `E10..E13`):** `E10`, `E11`, `E11-DIR`, `E12`, `E13` đã áp dụng `apply_causal_release_zero_mask` và đạt `<= 0,92×` Naive (`PASS <= 1,25×` ở cả 2 cách đo). Bản `oof_e08_xgboost.npy` được lưu trước khi gắn zero-mask nên còn một số ô chưa mở bán dự báo dương ở Fold 0–2 (`1,7239×` trên nhóm `unseen_in_train` chưa mask; sau zero-mask đạt `<= 0,92×`, và theo cách đo RMSSE có trọng số `< 56` ngày của TV3 đạt `0,7287× <= 1,25×`).
- **Thiên lệch âm ngành `FOODS`, `L1–L9` & WAPE 28 ngày:** `E13` giảm WRMSSE `L1–L9` từ `0,5436` (`E08`) xuống **`0,5049`** (thắng `E08` trên 5/5 folds), giảm WAPE tổng 28 ngày toàn hệ thống từ `2,48%` xuống **`2,05%`** (vượt `MA28` `3,53%`), và thu hẹp thiên lệch âm ngành `FOODS` từ `-3,51%` xuống **`-2,86%`** — nhưng **chưa xóa hoàn toàn** (`FOODS` vẫn lệch âm ở 10/10 cửa hàng, nặng nhất `WI_2` `-6,86%`).
- **Hạn chế cấu trúc (`lag >= 28` & `stockout`), Lịch sử `v1`/`v2`/`v3` & Giao thức `v4`:** Trên bảng kết quả lịch sử `v1`/`v2` ở trên, `E01..E11` còn dùng outer validation cho early stopping/Optuna và `E10/E12/E13` dùng `j != f` LOFO (có chứa các fold tương lai); giao thức trung gian `v3_temporal_cv_clean` đã bị thay thế sau phúc tra độc lập lần 1. Từ phiên bản mã nguồn `v4` (`models/v4_temporal_selection_clean`, giao thức `strict_temporal_inner_val_v4` + `fixed_prespecified_ablation_v4`), các cấu hình đặc trưng/loss được khai báo trước, early stopping/Optuna chạy trên `inner_val`, cửa sổ trọng số `L9` tách biệt theo `W = weight_window_days`, cache/checkpoint/study khóa theo ngữ cảnh `ctx_sha256_v2` (cùng RNG Optuna `tpe_rng_json_v2` và checksum trường triển khai `eval_dependent_sha256`) và lựa chọn blend/reconciliation/lambda chỉ dùng các fold quá khứ `end_val[j] <= end_train[f]`. Cần huấn luyện lại toàn bộ `E00..E13` dưới `v4` trước khi công bố điểm WRMSSE mới. Phản ứng trễ khi doanh số đảo chiều đột ngột (`drop50 +29,5%`, `surge100 -24,9%`) vẫn là giới hạn cấu trúc của ràng buộc nhân quả `lag >= 28`, và thiếu dữ liệu tồn kho (`stockout`) là giới hạn khách quan của bộ dữ liệu M5.
- **Cập nhật đặc trưng & huấn luyện (Phần 03 — `TV2-P03-06/08/09/19`):** (1) Cờ `suspected_stockout_28` (`TREND_STOCKOUT_IMPL_VERSION = "in_window_triple_zero_v2"`) chỉ đếm chuỗi 3 ngày bán bằng `0` nằm hoàn toàn trong cửa sổ 28 ngày `[t-27..t]` (26 vị trí kết thúc hợp lệ `[t-25..t]`, loại bỏ 10.013 ô false positive vượt biên trái trên M5 `d_1..d_1913`); (2) Leave-One-Out Target Encoding (`LOO_TE_IMPL_VERSION = "strict_loo_prior_v2"`) loại `y[i]` khỏi cả thống kê nhóm lẫn prior toàn cục `mu[-i] = (sum(y) - y[i]) / (N - 1)` (với `N=1` dùng hằng số dự phòng `0.0`) ở cả `compute_in_fold_loo_te` lẫn `InFoldTargetEncoder`; (3) Cấu hình LightGBM (`configs/baseline.yaml`, `configs/stage4.yaml`, `_build_lgb_train_params`, `run_lgbm_experiment`) bật tường minh `subsample: 0.8` cùng `subsample_freq: 1` (tôn trọng tắt tường minh `subsample_freq: 0`, chuẩn hóa `subsample_freq: 0` khi `subsample >= 1.0`, kiểm tra mâu thuẫn alias, không ghi đè không gian Optuna `E09` `[0, 1]` hay cấu hình `E12`); (4) `CausalLagRollingTransformer.fit()` lưu đuôi lịch sử gọn `history_df_` (`history_len_ = max(max(lags), min_lag + max(rolling_windows) - 1)`) để `transform()` trên tập validation/tương lai riêng biệt nối đúng lịch sử (hỗ trợ cả khoảng trống ngày số nguyên/datetime, chồng lấn thiếu `target_col` và bỏ qua lịch sử vượt ngoài `history_len_`).

---

## 5. Phân Công Vai Trò 3 Thành Viên (`TV1`, `TV2`, `TV3`)

Chi tiết ánh xạ theo Phiếu chấm điểm (`8.0` điểm nhóm + `2.0` điểm vấn đáp cá nhân, tổng quỹ nhóm tối đa `24.0`), nhật ký Task Log và ngân hàng câu hỏi bảo vệ xem tại [`docs/RUBRIC_AND_TEAM_PLAN.md`](docs/RUBRIC_AND_TEAM_PLAN.md).

| Thành viên | Vai trò chính | Module & Tài liệu phụ trách | Giai đoạn chủ trì |
| :--- | :--- | :--- | :--- |
| **TV1** — **Lê Nguyễn Đức Anh** (`2451060001`) | **Data Engineering, EDA & Anti-Leakage Lead** | `dataset.py`, `features.py`, `tests/test_data.py`, `notebooks/01-eda.ipynb`, `references/DATASHEET.md` | Stages 0, 2, 3 (`folds.csv`, kiểm toán 8 loại Leakage, Adversarial Validation) — **Hoàn tất `T02–T03` (Gate 2 PASS)** |
| **TV2** — **Phạm Minh Thiện** (`2451062037`) | **Modeling, Experimentation & Tuning Lead** | `train.py`, `configs/`, `tests/test_pipeline.py`, `reports/experiments.csv`, `pyproject.toml`, `requirements.txt` | Stages 1, 3, 4 (CCDS v2, Baselines 2 tầng, 3 Sanity Checks, LightGBM/CatBoost/XGBoost, Optuna, OOF Blending, L9 Reconciliation & MLP Entity Embeddings, Experiment Log `E00..E13`) — **Hoàn tất `T01`, `T04–T05` (Gate 3–4 PASS)** |
| **TV3** — **Đinh Huy Hoàng** (`2451062013`) | **Evaluation, XAI & Demo Lead** | `evaluate.py`, `demo.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` | Stages 5, 6, 7 (WRMSSE 12 cấp, Error Analysis 100 mẫu, Ablation, kiểm định thống kê, SHAP, Demo trực tiếp Gradio/Notebook) |
