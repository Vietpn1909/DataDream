"""Kiểm tra FID trên dữ liệu nhỏ, không tải dataset hoặc trọng số."""
import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.linalg import sqrtm

import eval_fid as fid


class TestFID(unittest.TestCase):
    def test_matches_covariance_formula(self):
        rng = np.random.default_rng(7)
        a, b = rng.normal(size=(32, 8)), rng.normal(size=(53, 8))
        ca, cb = np.cov(a.T), np.cov(b.T)
        expected = np.sum((a.mean(0) - b.mean(0)) ** 2) + np.trace(ca + cb - 2 * sqrtm(ca @ cb))
        self.assertAlmostEqual(fid.class_fid(a, b), expected)

    def test_few_samples(self):
        x = np.random.default_rng(1).normal(size=(33, 2048))
        self.assertAlmostEqual(fid.class_fid(x, x[::-1]), 0.)
        self.assertAlmostEqual(fid.class_fid(x, x + 1.), 2048.)
        with self.assertRaises(ValueError):
            fid.class_fid(x[:1], x)

    def test_variable_sizes_and_class_boundary_inside_batch(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.jpg" for i in range(4)]
            for i, path in enumerate(paths):
                Image.new("RGB", (40 + i, 32), ("black" if i < 2 else "white")).save(path)
            groups = {"z": paths[:2], "a": paths[2:]}
            features = fid.extract(lambda x: [x.mean((2, 3))], groups, "cpu", 3, 0, "test")
            np.testing.assert_allclose(features["z"], 0)
            np.testing.assert_allclose(features["a"], 1, atol=1e-6)

    def test_incomplete_handoff(self):
        with TemporaryDirectory() as tmp, patch.dict(fid.SUBSET_NAMES, {"eurosat": ["River"]}):
            root = Path(tmp)
            folder = root / "eurosat_issynth_K16_n200/train/River"
            folder.mkdir(parents=True)
            (folder / "prompts.json").touch()
            for i in range(199):
                (folder / f"{i}.png").touch()
            with self.assertRaisesRegex(ValueError, "199"):
                fid.synthetic_paths(root, "eurosat", "issynth")
            (folder / "199.png").touch()
            self.assertEqual(len(fid.synthetic_paths(root, "eurosat", "issynth")["River"]), 200)

    def test_csv_keeps_class_counts_and_header(self):
        with TemporaryDirectory() as tmp, patch.object(fid, "grid"), patch.object(fid, "histogram"):
            root = Path(tmp)
            for dataset in fid.PREFIX:
                names = fid.SUBSET_NAMES[dataset]
                groups = {v: {c: range(200) for c in names} for v in fid.SHOTS}
                groups["test"] = {c: range(33 + i) for i, c in enumerate(names)}
                scores = {v: {c: i + .5 for i, c in enumerate(names)} for v in fid.SHOTS}
                fid.save_results(root, dataset, groups, scores, "1234567")
            with (root / "fid.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 120)
            self.assertEqual(len({(r["run_name"], r["class_name"]) for r in rows}), 120)
            for row in rows:
                self.assertEqual(row["n_img"], "200")
                self.assertEqual(int(row["n_test"]), 33 + int(float(row["fid"])))
                self.assertEqual(row["acc"], "")


if __name__ == "__main__":
    unittest.main()
