"""智能优选、纹理方向和有噪声铺装的回归测试，不依赖个人上传的图片。"""
import io
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.adaptive import _probe, _profile, select
from src.directional import directional
from src.expansion import layout, expand
from src.expansion_jobs import ExpansionJobs
from src.expansion_validation import split_center
from src.lattice import lattice, _skew
from training.expand import fit


def grain():
    y, x = np.indices((99, 137))
    tone = 140+30*np.sin(.46*y-.018*x)-.19*x
    rgb = tone[..., None]+[12, 0, -13]
    return (rgb+np.random.default_rng(21).normal(size=rgb.shape)).astype(np.uint8)


def pattern():
    tile = np.random.default_rng(15).integers(25, 200, (31, 37, 3), dtype=np.uint8)
    return np.tile(tile, (5, 5, 1))


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    def test_long_grain_both_axes_all_layouts(self):
        for axis, img in (("x", grain()), ("y", np.rot90(grain()).copy())):
            self.assertEqual(_profile(img)[1], axis)
            h, w = img.shape[:2]
            for side in ("up", "left", "right", "down", "all"):
                for scale in (2, 4):
                    p = layout((w, h), side, scale)
                    arr = directional(img, p, 41, axis, pixel=scale == 4)
                    self.assertEqual(arr.shape, (p.height, p.width, 3))
                    np.testing.assert_array_equal(arr[p.top:p.top+h, p.left:p.left+w], img)
                    if scale == 4:
                        self.assertTrue(np.isin(arr.view("V3"), img.view("V3")).all())
            np.testing.assert_array_equal(arr, directional(img, p, 41, axis, pixel=True))

    def test_noisy_long_period_and_skew(self):
        img = pattern().astype(np.int16)
        img += np.random.default_rng(9).integers(-3, 4, img.shape)
        img = img.astype(np.uint8)
        p = layout(img.shape[1::-1], "all", 2)
        result, meta = lattice(img, p)
        self.assertEqual(meta["strategy"], "pattern")
        np.testing.assert_array_equal(result[p.top:p.top+len(img), p.left:p.left+img.shape[1]], img)
        rng = np.random.default_rng(6)
        tile = rng.integers(0, 256, (45, 63, 3), dtype=np.uint8)

        def truth(y, x):
            return tile[y % 45, (x-(y//45)*17) % 63]
        src = truth(*np.indices((131, 146)))
        p = layout((146, 131), "right", 2)
        result, meta = _skew(src, p)
        self.assertEqual(meta["strategy"], "skew")
        np.testing.assert_array_equal(result, truth(*np.indices((p.height, p.width))))

    def test_perspective_grout_and_palette(self):
        y, x = np.indices((480, 610)) - np.array([240, 305])[:, None, None]
        denom = 1. + .00025*y
        a = ((x-.36*y)/denom+7) % 121
        b = ((y+.38*x)/denom+10) % 85
        z = np.where((a < 4) | (b < 4), 20, 195)
        img = np.repeat(z[..., None], 3, 2).astype(np.uint8)
        p = layout((610, 480), "all", 2)
        arr, meta = lattice(img, p, pixel=True)
        self.assertEqual(meta["strategy"], "paving")
        self.assertTrue(np.isin(arr, [20, 195]).all())
        np.testing.assert_array_equal(split_center(arr)[0], img)

    def test_grid_anomaly_handling_only_changes_extension(self):
        from src.lattice import _grid_sample, _indices
        img = pattern()
        img[65:70, 79:84] = 0
        p = layout(img.shape[1::-1], "all", 2)
        x = _indices(img, 37, p.width, p.left, False)
        y = _indices(img.swapaxes(0, 1), 31, p.height, p.top, False)
        result = _grid_sample(img, x, y, 37, 31, p)
        np.testing.assert_array_equal(split_center(result)[0], img)
        self.assertTrue(np.isin(result.view("V3"), img.view("V3")).all())

    def test_minimum_crop_and_multiscale_keeps_colors(self):
        img = grain()[:64, :64].copy()
        truth, small, p = _probe(img)
        self.assertFalse(np.shares_memory(truth, small))
        self.assertEqual(small.shape, (48, 48, 3))
        net, _ = fit(img, "cpu", lambda _: None, steps=2)
        out = expand(small, p, net, 77, multiscale=True, pixel=True)
        self.assertTrue(np.isin(out.view("V3"), small.view("V3")).all())
        np.testing.assert_array_equal(out[8:-8, 8:-8], small)

    @patch("src.adaptive.PROBE_STEPS", 2)
    def test_recheck_declines_false_geometry(self):
        img = pattern()
        trial, center, plan = _probe(img)
        with patch("src.adaptive.continue_structure",
                   side_effect=[(trial, {"strategy": "periodic"}), None]):
            report, match = select(img, layout(img.shape[1::-1], "up", 2), 73, True, lambda _: None)
        self.assertIsNone(match)
        self.assertTrue(report["candidates"][0]["rejected"])
        self.assertNotEqual(report["chosen"], "periodic")

    @patch("src.adaptive.PROBE_STEPS", 3)
    def test_blind_auto_validation_and_reload(self):
        img = pattern()
        base = np.tile(img, (2, 2, 1))
        other = 255-base
        center, plan = split_center(base)
        other[plan.top:plan.top+len(center), plan.left:plan.left+center.shape[1]] = center
        with TemporaryDirectory() as root:
            jobs = ExpansionJobs(Path(root))
            rows = []
            for source in (base, other):
                stream = io.BytesIO()
                Image.fromarray(source).save(stream, format="PNG")
                job = jobs.submit(stream.getvalue(), "all", 2, 2026, validate=True, mode="auto")
                end = time.monotonic()+30
                while "seconds" not in job and time.monotonic() < end:
                    time.sleep(.03)
                    job = jobs.status(job["id"])
                self.assertEqual(job["stage"], "done")
                self.assertEqual(job["strategy"], "periodic")
                self.assertTrue(job["preserved"])
                self.assertNotIn("model", job)
                self.assertEqual(job, ExpansionJobs(Path(root)).status(job["id"]))
                json.dumps(job, allow_nan=False)
                rows.append(job)
            self.assertEqual(rows[0]["selection"], rows[1]["selection"])
            self.assertNotEqual(rows[0]["scores"], rows[1]["scores"])
            self.assertEqual(rows[0]["scores"]["methods"]["ai"]["mae"], 0)
            self.assertFalse((Path(root)/"models").exists())
