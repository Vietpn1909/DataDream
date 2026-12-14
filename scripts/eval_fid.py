"""FID từng lớp giữa ảnh sinh và ảnh test thật của classify/."""
import argparse
import csv
import random
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torchvision as tv
from PIL import Image
from pytorch_fid.inception import InceptionV3
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "classify"))
from data import filter_aircraft_classes, split_eurosat
from util_data import SUBSET_NAMES

PREFIX = {"eurosat": "eurosat", "fgvc_aircraft": "aircraft20"}
SHOTS = {"sdbase": 0, "dset": 16, "cls": 16, "issynth": 16}


def run_name(dataset, variant):
    return f"{PREFIX[dataset]}_{variant}_K{SHOTS[variant]}_n200"


def test_paths(data, dataset, download=False):
    root = data / dataset / "train"
    if dataset == "eurosat":
        raw = tv.datasets.EuroSAT(str(root), download=download)
        split = root / "split_zhou_EuroSAT.json"
        if download and not split.exists():
            import gdown
            gdown.download(id="1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o", output=str(split))
        test = split_eurosat(str(root), "test", raw)
        pairs = test.samples
        expected = 8100
    else:
        raw = tv.datasets.FGVCAircraft(str(root), split="test", annotation_level="variant",
                                       download=download)
        test = filter_aircraft_classes(raw)
        pairs = list(zip(test._image_files, test._labels))
        expected = 668

    groups = {name: [] for name in SUBSET_NAMES[dataset]}
    for path, label in pairs:
        groups[test.classes[label]].append(Path(path))
    if len({p for p, _ in pairs}) != expected or len(pairs) != expected:
        raise ValueError(f"{dataset}: cần {expected} ảnh test khác nhau, thấy {len(pairs)} ảnh")
    if any(len(paths) < 2 for paths in groups.values()):
        raise ValueError(f"{dataset}: thiếu ảnh test theo lớp")
    return groups


def synthetic_paths(synthetic, dataset, variant):
    root = synthetic / run_name(dataset, variant) / "train"
    names = SUBSET_NAMES[dataset]
    folders = {p.name for p in root.iterdir() if p.is_dir()}
    if folders != set(names):
        raise ValueError(f"{root}: lớp thiếu hoặc thừa {folders ^ set(names)}")
    groups = {}
    for name in names:
        paths = sorted(p for p in (root / name).iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file())
        if len(paths) != 200:
            raise ValueError(f"{root / name}: cần 200 ảnh, thấy {len(paths)}")
        groups[name] = paths
    return groups


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            x = tv.transforms.functional.to_tensor(image.convert("RGB"))
        # Cùng phép resize với pytorch-fid, trước khi ghép batch vì Aircraft khác kích thước.
        return torch.nn.functional.interpolate(
            x[None], size=(299, 299), mode="bilinear", align_corners=False
        )[0]


def inception(device):
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=False)
    return model.eval().to(device=device, memory_format=torch.channels_last)


@torch.inference_mode()
def extract(model, groups, device, batch_size, workers, desc):
    images = Images([path for paths in groups.values() for path in paths])
    loader = DataLoader(images, batch_size=batch_size, num_workers=workers)
    batches = []
    for batch in tqdm(loader, desc=desc, mininterval=5):
        x = batch.to(device=device, memory_format=torch.channels_last)
        batches.append(model(x)[0].flatten(1).cpu().numpy())
    cuts = np.cumsum([len(paths) for paths in groups.values()])[:-1]
    return dict(zip(groups, np.split(np.concatenate(batches), cuts)))


def class_fid(real, synth):
    """FID với hiệp phương sai mẫu, kể cả khi số ảnh nhỏ hơn số chiều."""
    a, b = np.asarray(real, dtype=np.float64), np.asarray(synth, dtype=np.float64)
    if min(len(a), len(b)) < 2:
        raise ValueError("FID cần ít nhất hai ảnh mỗi phía")
    ma, mb = a.mean(0), b.mean(0)
    x = (a - ma) / np.sqrt(len(a) - 1)
    y = (b - mb) / np.sqrt(len(b) - 1)
    # C_real = X.T X, C_synth = Y.T Y. Trị riêng khác 0 của tích hai
    # covariance là bình phương các giá trị kỳ dị của X Y.T.
    cross = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    score = np.sum((ma - mb)**2) + np.sum(x**2) + np.sum(y**2) - 2 * cross
    if not np.isfinite(score) or score < -1e-8:
        raise ValueError(f"FID không hợp lệ: {score}")
    return max(0., score)


LABELS = {"sdbase": "SD 2.1", "dset": "DD dset", "cls": "DD cls", "issynth": "IsSynth"}
TITLES = {"eurosat": "EuroSAT", "fgvc_aircraft": "FGVC-Aircraft · 20 lớp"}
COLORS = ["#54677e", "#3075b6", "#008579", "#b45617"]
INK = "#142d43"


def histogram(dataset, scores, path):
    """Chung khoảng chia cho 4 histogram, kèm bảng để tra từng lớp."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    names = list(next(iter(scores.values())))
    values = np.array([[by_class[c] for by_class in scores.values()] for c in names])
    fig = Figure(figsize=(12, max(7, len(names) * .43)))
    fig.text(.04, .935, f"{TITLES[dataset]}    /    FID theo lớp", fontsize=19, weight="bold", color=INK)
    fig.text(.04, .89, "So với ảnh test thật cùng lớp. Số in đậm là FID thấp nhất mỗi hàng. DD = DataDream.",
             color=INK, fontsize=11)
    table = fig.add_axes([.21, .08, .36, .73])
    heat = table.imshow(values, aspect="auto", cmap="Blues", vmin=values.min() * .9)
    table.set_xticks(range(len(scores)), labels=[LABELS[v] for v in scores])
    table.set_yticks(range(len(names)), labels=names)
    table.tick_params(length=0, pad=7, colors=INK)
    table.xaxis.tick_top()
    table.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        table.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=10,
                   weight="bold" if value == values[i].min() else "normal",
                   color="white" if heat.norm(value) > .6 else INK)

    bins = MaxNLocator(nbins=9, integer=True).tick_values(values.min(), values.max())
    max_count = max(np.histogram(col, bins)[0].max() for col in values.T)
    for i, (variant, color) in enumerate(zip(scores, COLORS)):
        ax = fig.add_axes([.65, .08 + (3 - i) * .19, .31, .135])
        col = values[:, i]
        ax.hist(col, bins=bins, color=color, rwidth=.93)
        ax.set_title(f"{LABELS[variant]}    ·    Trung bình {col.mean():.1f}",
                     loc="left", color=color, weight="bold", fontsize=11)
        ax.set(xlim=(bins[0], bins[-1]), ylim=(0, max_count + .5), ylabel="Số lớp")
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.set_xticks(bins)
        ax.tick_params(labelbottom=i == 3, labelsize=9, length=0, colors=INK)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9e2eb")
    ax.set_xlabel("FID")
    fig.savefig(path, dpi=180)


def grid(dataset, groups, path):
    """Hai mẫu cố định mỗi nguồn và lớp, giữ tỉ lệ khung hình."""
    from matplotlib import font_manager
    from PIL import ImageDraw, ImageFont, ImageOps

    def font(size, weight="normal"):
        prop = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        return ImageFont.truetype(font_manager.findfont(prop), size)

    names = list(groups["test"])
    size, stride, left, top = 160, 344, 286, 148
    canvas = Image.new("RGB", (left + stride * len(groups), top + 168 * len(names) + 16), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 18), TITLES[dataset], fill=INK, font=font(37, "bold"))
    draw.text((24, 70), "Hai ảnh mỗi nguồn và lớp, chọn ngẫu nhiên với seed 0. DD = DataDream.",
              fill=INK, font=font(22))
    body, header = font(21), font(23, "bold")
    for j, (variant, classes) in enumerate(groups.items()):
        x = left + stride * j
        label = "Ảnh thật · test" if j == 0 else LABELS[variant]
        draw.text((x, top - 40), label, fill=INK if j == 0 else COLORS[j - 1], font=header)
        rng = random.Random(0)
        for i, name in enumerate(names):
            y = top + i * 168
            if j == 0:
                draw.text((24, y + size // 2), name, font=body, fill=INK, anchor="lm")
            for k, p in enumerate(rng.sample(classes[name], 2)):
                with Image.open(p) as image:
                    thumb = ImageOps.pad(image.convert("RGB"), (size, size), color="#edf1f5")
                canvas.paste(thumb, (x + k * (size + 4), y))
    canvas.save(path, quality=92, subsampling=0)


def save_results(output, dataset, groups, scores, commit):
    csv_path = output / "fid.csv"
    with (REPO / "results/results_template.csv").open(encoding="utf-8") as f:
        fields = next(csv.reader(f)) + ["class_name", "n_test", "fid"]
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open(encoding="utf-8") as f:
            if next(csv.reader(f)) != fields:
                raise ValueError(f"Header không khớp: {csv_path}")

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    prefix = PREFIX[dataset]
    histogram(dataset, scores, figures / f"fid_{prefix}_hist.png")
    grid(dataset, groups, figures / f"fid_{prefix}_grid.jpg")

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if f.tell() == 0:
            writer.writeheader()
        for variant, by_class in scores.items():
            for name, score in by_class.items():
                writer.writerow(dict(
                    run_name=run_name(dataset, variant), dataset=dataset, variant=variant,
                    K=SHOTS[variant], n_img=len(groups[variant][name]),
                    seed=0 if SHOTS[variant] else "", setting="fid-inception-v3-2048",
                    date=date.today().isoformat(), commit=commit, class_name=name,
                    n_test=len(groups["test"][name]), fid=f"{score:.6f}",
                ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=REPO / "handoff/synthetic")
    parser.add_argument("--data", type=Path, default=REPO / "data")
    parser.add_argument("--download", action="store_true", help="Tải ảnh thật và file chia EuroSAT")
    parser.add_argument("--dataset", choices=PREFIX, help="Mặc định chạy cả hai dataset")
    parser.add_argument("--output", type=Path, default=REPO / "results",
                        help="Thư mục ghi thêm vào fid.csv và cập nhật figures/")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True)[:7]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = inception(device)
    for dataset in ([args.dataset] if args.dataset else PREFIX):
        groups = {"test": test_paths(args.data, dataset, args.download)}
        for variant in SHOTS:
            groups[variant] = synthetic_paths(args.synthetic, dataset, variant)
        real = extract(model, groups["test"], device, args.batch_size, args.workers, dataset + "_test")
        scores = {}
        for variant in SHOTS:
            name = run_name(dataset, variant)
            synth = extract(model, groups[variant], device, args.batch_size, args.workers, name)
            scores[variant] = {c: class_fid(real[c], synth[c]) for c in real}
            print(f"{name}: FID trung bình theo lớp = {np.mean(list(scores[variant].values())):.2f}")
        save_results(args.output, dataset, groups, scores, commit)


if __name__ == "__main__":
    main()
