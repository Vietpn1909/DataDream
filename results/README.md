# results/

Chỉ chứa **bảng số liệu nhỏ (CSV)** và **hình dùng cho báo cáo** (`results/figures/`).
Không để ảnh sinh, checkpoint hay log tensorboard ở đây — những thứ đó lên Drive chung.

## Quy ước cột (bắt buộc giống nhau giữa mọi người)

Mọi file `results/*.csv` dùng đúng header trong `results_template.csv`:

| cột | ý nghĩa | ví dụ |
|---|---|---|
| `run_name` | tên lần chạy, trùng với tên zip đã bàn giao | `aircraft20_dset_K16_n200` |
| `dataset` | tên dataset trong code | `fgvc_aircraft` |
| `variant` | biến thể dữ liệu train | `real`, `sdbase`, `issynth`, `dset`, `cls`, `dset-unetonly` |
| `K` | số shot thật dùng để fine-tune (0 nếu không dùng) | `16` |
| `n_img` | số ảnh sinh mỗi lớp | `200` |
| `seed` | fewshot seed | `0` |
| `setting` | cấu hình classifier | `clip-lora`, `clip-linear` |
| `acc` | top-1 accuracy trên tập test (%) | `62.4` |
| `date` | ngày chạy, `YYYY-MM-DD` | `2026-11-05` |
| `commit` | 7 ký tự đầu commit git lúc chạy | `a71515f` |
| `note` | ghi chú ngắn, để trống nếu không có | `OOM, bs=5` |

Hai cột `date` và `commit` là bắt buộc: không có chúng thì một tháng sau
không ai dựng lại được con số trong bảng của báo cáo.

## Mỗi người một file, đừng sửa chung một file

- `results/gen_timing.csv` — Việt: thời gian fine-tune và sinh ảnh (số liệu cho phần compute).
  Cột riêng: `stage` (finetune/generate), `n_units` + `unit` (bước hoặc ảnh), `minutes`,
  `sec_per_unit`. Cùng một máy: RTX 5070 Ti 16 GB, Windows 11, PyTorch 2.11 + CUDA 12.8;
  sinh ảnh fp16, batch 10, 50 bước; fine-tune bf16, batch 8. Thời gian gồm cả nạp model
- `results/clf_main.csv` — TV4: bảng chính, ghi bằng `notebooks/tv4_clip.ipynb`. `run_name` =
  tên bộ ảnh (`eurosat_dset_K16_n200`), thêm `_pooled` nếu train thật + sinh; chỉ ảnh thật là
  `<ds>_real_K16`. `setting`: `clip-lora` (chỉ thật hoặc chỉ sinh), `clip-lora-pooled` (thật + sinh,
  λ = 0,8). `acc` = top-1 ở **epoch cuối**. Số "best" chọn theo tập test chỉ ghi trong `note`, cùng
  hyperparameter. Bảng so với Table 1 của paper: `python scripts/make_table_main.py` (thêm
  `--latex` cho báo cáo)
- `results/clf_ablation.csv` — TV5: bảng ablation
- [`results/fid.csv`](fid.csv) — FID theo lớp trên tám bộ ảnh sinh, xem [cách chạy và đọc kết quả](#fid-theo-lớp).
- `results/diag_class_collapse.csv` — Việt: chẩn đoán lỗi sập lớp, cột riêng do `scripts/diag_eval.py` ghi ([giải thích](../docs/investigations/class-collapse.md))
- `results/clf_zeroshot.csv` — Vinh: CLIP ViT-B/16 zero-shot (chưa train, tức điểm xuất phát của
  classifier) trên đúng tập test của `classify/`, ghi bằng `scripts/zeroshot_clip.py --csv`. Hai dòng
  mỗi dataset: prompt `classify` (đầu phân loại classify bắt đầu train) và `reference` (template
  zero-shot của CoOp); khoảng tin cậy Wilson 95% nằm ở cột `note`. Aircraft ở đây là **Aircraft-20**:
  không so với 23,8% của paper (100 lớp)

Ghi thêm dòng thì **append vào cuối file**, đừng sắp xếp lại — git merge dễ hơn nhiều.

## FID theo lớp

Mỗi dòng trong [fid.csv](fid.csv) so sánh 200 ảnh sinh với **toàn bộ ảnh test
thật cùng lớp**. Bảng giữ các cột của mẫu chung, để trống `acc` và bổ sung
`class_name`, `n_test` (số ảnh thật), `fid`. Bốn biến thể gồm SD 2.1 gốc,
DataDream dset, DataDream cls và IsSynth. Mỗi lần chạy đủ hai dataset ghi 120 dòng.

| Tập test dùng chung với `classify/` | Điểm từng lớp và histogram | Hai ảnh mỗi nguồn và lớp, seed 0 |
|---|---|---|
| EuroSAT · 8.100 ảnh test theo file chia CoOp | [10 lớp](figures/fid_eurosat_hist.png) | [Lưới EuroSAT](figures/fid_eurosat_grid.jpg) |
| FGVC-Aircraft · 668 ảnh test sau khi lọc theo variant | [20 lớp](figures/fid_aircraft20_hist.png) | [Lưới Aircraft-20](figures/fid_aircraft20_grid.jpg) |

Mỗi histogram đếm số lớp trong từng khoảng FID. Số trung bình là trung bình cộng
các lớp, mỗi lớp có trọng số bằng nhau. FID thấp hơn cho thấy phân phối đặc trưng
gần mốc thật hơn. Nên so các biến thể trong cùng lớp vì FID nhạy với cỡ mẫu,
đặc biệt với Aircraft chỉ có 33–34 ảnh test mỗi lớp.

FID trung bình theo lớp trên [dữ liệu Kaggle phiên bản 4](https://www.kaggle.com/datasets/vitphmnguyn/datadream/versions/4),
chạy ngày 14/12/2026 bằng commit `ff8cf30`, với 24.000 ảnh sinh.

| Tập test | SD 2.1 | DataDream dset | DataDream cls | IsSynth |
|---|---:|---:|---:|---:|
| EuroSAT | 296,28 | **153,92** | 175,13 | 165,36 |
| Aircraft-20 | 69,43 | **43,40** | 44,08 | 46,49 |

DataDream dset có FID thấp nhất ở 8/10 lớp EuroSAT. IsSynth dẫn đầu ở
`Forest` và `SeaLake`. Trên Aircraft-20, DataDream dset dẫn đầu ở 10 lớp,
DataDream cls ở 6 lớp và IsSynth ở 4 lớp.

### Chạy lại

Dùng Python 3.11 với PyTorch và torchvision tương thích (đã chạy trên CPU với
torch 2.8.0 và torchvision 0.23.0). Giải nén [dữ liệu Kaggle của nhóm](../docs/data.md#bàn-giao-dữ-liệu)
vào thư mục repo để có `handoff/synthetic/<run_name>/train/<lớp>/`, hoặc truyền
`--synthetic /đường/dẫn/handoff/synthetic`. Chỉ cần tám thư mục có đuôi `_n200`.

```bash
python -m pip install pytorch-fid==0.3.0 matplotlib munch tensorboard gdown
python scripts/test_fid.py
python scripts/eval_fid.py --download --output outputs/fid
```

`--download` tải EuroSAT và FGVC-Aircraft bằng torchvision cùng file
`split_zhou_EuroSAT.json` vào `data/`. Bỏ cờ này khi đã có dữ liệu. Chọn riêng
`--dataset eurosat` hoặc `--dataset fgvc_aircraft` nếu cần. Bỏ `--output` để
ghi thêm vào `results/fid.csv` và cập nhật hình trong `results/figures/`.

Script dùng Inception v3 của `pytorch-fid`, đầu ra pool3 2.048 chiều. Ảnh RGB
được nội suy song tuyến tính về 299 × 299 trước khi ghép batch. Ảnh Aircraft
giữ nguyên dải bản quyền như khi đánh giá CLIP. Phần hiệp phương sai tính
bằng SVD trên tích hai ma trận đặc trưng đã trừ trung bình và chia cho
`sqrt(n - 1)` của mỗi phía. Cách này giữ đủ 2.048 chiều ngay cả khi hiệp
phương sai suy biến.
