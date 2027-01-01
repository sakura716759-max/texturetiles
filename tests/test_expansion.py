import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import torch

from src import config, server
from src.expansion import decode, expand, layout
from src.expansion_jobs import ExpansionJobs
from src.expansion_validation import evaluate, split_center, _baseline, _repeat_percent
from src.structure import continue_structure
from training.expand import GroundFill, TRANSFER_VERSION, fit, _batch, VERSION


def encoded(array, fmt="PNG"):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format=fmt)
    return out.getvalue()


def sample():
    return decode(config.MATERIALS["grass"]["reference"].read_bytes())[23:94, 103:198].copy()


class ExpansionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        cls.photo = sample()
        cls.net, cls.history = fit(cls.photo, "cpu", lambda _: None, steps=12)

    def test_pretraining_splits_and_normalization(self):
        from training.pretrain_expansion import sources
        rows = sources(include_test=True)
        self.assertEqual([sum(r["split"] == group for r in rows)
                          for group in ("train", "validation", "test")], [64, 8, 16])
        self.assertFalse(any(r["split"] == "test" for r in sources()))
        body = self.net.body.state_dict()
        before = {k: v.clone() for k, v in body.items()}
        sample = 255-self.photo
        net, _ = fit(sample, "cpu", lambda _: None, steps=2, prior=body)
        np.testing.assert_allclose(net.mean.flatten(), sample.mean((0, 1)), atol=.001)
        np.testing.assert_allclose(net.std.flatten(), sample.std((0, 1)).clip(8), atol=.001)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in body.items()))
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in net.body.state_dict().items()))

    def test_rectangular_odd_extents(self):
        self.assertEqual(self.history[-1][0], 12)
        self.assertTrue(np.isfinite(self.history).all())
        h, w = self.photo.shape[:2]
        for s in (2, 4):
            x, y = (s-1)*w, (s-1)*h
            cases = dict(left=(x, 0, s*w, h), right=(0, 0, s*w, h), up=(0, y, w, s*h),
                         down=(0, 0, w, s*h), all=(x//2, y//2, s*w, s*h))
            for d, (left, top, width, height) in cases.items():
                with self.subTest(direction=d, scale=s):
                    p = layout((w, h), d, s)
                    self.assertEqual((p.left,p.top,p.width,p.height), (left,top,width,height))
                    result = expand(self.photo, p, self.net, 2026)
                    self.assertEqual(result.shape, (height, width, 3))
                    self.assertTrue(np.array_equal(result[top:top+h, left:left+w], self.photo))
                    self.assertTrue(np.all(result.max(axis=2) > 0))

    def test_training_scales_on_small_and_large_sources(self):
        for size in (64, 129):
            photo = np.full((size, size+3, 3), 93, dtype=np.uint8)
            with patch("training.expand._batch", wraps=_batch) as sample_batch:
                _, history = fit(photo, "cpu", lambda _: None, steps=4)
            self.assertEqual([(args[0].shape[0], args[3]) for args, _ in sample_batch.call_args_list],
                             [(size, 32), (size, 48), (size, 64), (size//2, size//2)])
            self.assertTrue(np.isfinite(history).all())

    def test_reproducible_and_not_tiled(self):
        p = layout((95,71), "right", 2)
        first = expand(self.photo, p, self.net, 17)
        self.assertTrue(np.array_equal(first, expand(self.photo, p, self.net, 17)))
        self.assertFalse(np.array_equal(first, expand(self.photo, p, self.net, 18)))
        self.assertFalse(np.array_equal(first[:, 95:], self.photo))

    def test_color_and_invalid_samples(self):
        for fmt in ("PNG", "WEBP", "JPEG"):
            self.assertEqual(decode(encoded(self.photo, fmt)).shape, self.photo.shape)
        for raw in (b"", b"bad", encoded(self.photo[:30]), encoded(np.zeros((70, 70, 4), np.uint8))):
            with self.assertRaises(ValueError):
                decode(raw)
        for d, s, size in (("any", 2, (128,128)), ("all", 1, (128,128)), ("all", 4, (1024,1024)),
                           ("up", 4, (64,2048)), ("left", True, (64,64))):
            with self.assertRaises(ValueError):
                layout(size, d, s)

    def test_grayscale_stays_neutral(self):
        grey = self.photo.copy()
        grey[:] = grey[..., :1]
        result = expand(grey, layout((95, 71), "left", 2), self.net, 42)
        self.assertTrue(np.array_equal(result, np.broadcast_to(result[..., :1], result.shape)))

    def test_bundled_example(self):
        root = config.DATA_DIR / "expansion_demo"
        record = json.loads((root / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(record["loss"][-1][0], record["steps"])
        original = decode((root / "original.png").read_bytes())
        result = decode((root / "map.png").read_bytes())
        self.assertTrue(np.array_equal(original, result[128:384,192:576]))
        self.assertTrue(np.array_equal(original, decode(config.MATERIALS["grass"]["reference"].read_bytes())[128:384,64:448]))


class ValidationTests(unittest.TestCase):
    def test_repeats_at_every_offset_and_flip(self):
        rng = np.random.default_rng(164)
        image = rng.integers(0, 256, (143, 34, 3), dtype=np.uint8)
        image[126:, 12:29] = image[5:22, 1:18][::-1, ::-1]
        mask = np.ones(image.shape[:2], dtype=bool)
        mask[45:75, 17:24] = False
        # Brute force on a small image including copies straddling a band boundary.
        keys = []
        for y in range(len(image)-7):
            for x in range(image.shape[1]-7):
                if mask[y:y+8, x:x+8].all():
                    b = image[y:y+8, x:x+8]
                    keys.append(min(b[::i, ::j].tobytes() for i in (-1,1) for j in (-1,1)))
        self.assertGreater(len(keys), len(set(keys)))
        self.assertAlmostEqual(_repeat_percent(image, mask), 100*(1-len(set(keys))/len(keys)))

    def test_odd_and_even_periods_keep_detecting_copies(self):
        photo = np.random.default_rng(42).integers(256, size=(512, 512, 3), dtype=np.uint8)
        for n in (254, 256, 510, 512):
            truth = photo[:n, :n]
            center, p = split_center(truth)
            mask = np.ones((n, n), bool)
            mask[p.top:p.top+n//2, p.left:p.left+n//2] = False
            self.assertEqual(_repeat_percent(truth, mask), 0)
            for mirror in (True, False):
                self.assertGreater(_repeat_percent(_baseline(center, p, mirror), mask), 55)

    def test_perfect_reconstruction_and_hidden_only_error(self):
        truth = np.zeros((128, 130, 3), dtype=np.uint8)
        center, plan = split_center(truth)
        self.assertFalse(np.shares_memory(center, truth))
        scores = evaluate(truth, center, plan, truth)
        self.assertEqual(scores["pixels"], 128*130 - 64*65)
        for metrics in scores["methods"].values():
            self.assertTrue(all(v == 0 for v in metrics.values()))
        changed = np.full_like(truth, 255)
        changed[plan.top:plan.top+64, plan.left:plan.left+65] = center
        ai = evaluate(truth, center, plan, changed)["methods"]["ai"]
        self.assertEqual(ai, dict(mae=255, gradient=0, color=255, seam=255, repeat=0))

    def test_odd_geometry_and_mirror_alignment(self):
        photo = np.random.default_rng(42).integers(256, size=(131, 173, 3), dtype=np.uint8)
        center, p = split_center(photo)
        self.assertEqual((p.width, p.height, p.left, p.top), (173, 131, 43, 33))
        self.assertTrue(np.array_equal(center, photo[33:98, 43:129]))
        for mirror, mode in ((False, "wrap"), (True, "symmetric")):
            expected = np.pad(center, ((33, 33), (43, 44), (0, 0)), mode=mode)
            self.assertTrue(np.array_equal(_baseline(center, p, mirror), expected))

    def test_demo_scores_match_bundled_png(self):
        demo = ExpansionJobs(Path("."), demo=True)
        status = demo.status("validation-demo")
        truth = decode(demo.original_path("validation-demo").read_bytes())
        center, plan = split_center(truth)
        result = decode((demo.folder("validation-demo") / "map.png").read_bytes())
        self.assertTrue(np.array_equal(center, result[64:192, 96:288]))
        self.assertEqual(status["scores"], evaluate(truth, center, plan, result))
        self.assertEqual(status["scores"]["pixels"], 73728)
        self.assertEqual(status["scores"]["repeat_method"], "sliding-8-v2")
        self.assertGreater(status["scores"]["methods"]["tile"]["repeat"], 55)
        self.assertEqual(status["model_version"], VERSION)
        self.assertNotEqual(status["model"], demo.status("demo")["model"])


def brick_pattern(y, x):
    col = (x + 11 * ((y // 13) % 2)) % 22
    value = np.where((y % 13 < 2) | (col < 2), 35, np.where(col < 5, 217, 160))
    return np.stack((value, value//2, value//3), axis=-1).astype(np.uint8)


def noisy_road(band, seed=512):
    rgb = np.where(band[..., None], [42, 51, 65], [169, 151, 87])
    noise = np.random.default_rng(seed).integers(-18, 19, size=rgb.shape)
    return (rgb + noise).astype(np.uint8)


class StructureTests(unittest.TestCase):
    def test_noisy_road_mask_and_palette(self):
        y, x = np.indices((259, 307))
        for dx, dy in ((1, 0), (0, 1), (3, 5), (1, -2), (3, -1), (4, 3), (1, 1)):
            with self.subTest(dx=dx, dy=dy):
                band = np.abs(dx*(y-134) - dy*(x-151)) <= 8*max(dx, abs(dy))
                center, plan = split_center(noisy_road(band))
                result, info = continue_structure(center, plan)
                self.assertEqual(info["strategy"], "road")
                self.assertEqual(info["fit_iou"], 1)
                self.assertTrue(np.array_equal(result[:, :, 0] < 105, band))
                self.assertTrue(np.isin(result.view("V3"), center.view("V3")).all())
                self.assertTrue(np.array_equal(result[plan.top:plan.top+129, plan.left:plan.left+153], center))

    def test_noisy_road_directional_expansion(self):
        y, x = np.indices((117, 175))
        a = noisy_road(np.abs(3*y + x - 268) <= 28)
        for direction in ("all", "left", "right", "up", "down"):
            plan = layout((175, 117), direction, 4)
            result, info = continue_structure(a, plan)
            self.assertEqual(info["vector"], [3, -1])
            yy, xx = np.indices((plan.height, plan.width))
            expected = np.abs(3*(yy-plan.top) + (xx-plan.left) - 268) <= 28
            self.assertTrue(np.array_equal(result[:, :, 0] < 105, expected))

    def test_unsupported_shapes_and_scattered_marks_rejected(self):
        y, x = np.indices((128, 128)) - 64
        for band in (np.abs(y - 15*np.sin(x/12)) <= 8, (np.abs(y) < 9) | (np.abs(x-y) < 6),
                     (np.abs(y) <= 7) & (np.abs(x) < 44), np.random.default_rng(9).random(x.shape) < .18):
            self.assertIsNone(continue_structure(noisy_road(band), layout((128, 128), "all", 2)))

    def test_clean_and_noisy_bends_both_axes(self):
        y, x = np.indices((256, 256)) - 128
        for sign in (-1, 1):
            mask = np.abs(y - sign*(x**2/180-26)) <= 8
            for axis, band in (("x", mask), ("y", mask.T)):
                plain = np.repeat(np.where(band, 210, 45).astype(np.uint8)[..., None], 3, axis=2)
                for truth in (plain, noisy_road(band)):
                    center, plan = split_center(truth)
                    result, info = continue_structure(center, plan)
                    self.assertEqual((info["strategy"], info["axis"]), ("curve", axis))
                    self.assertTrue(np.array_equal(result[64:192, 64:192], center))
                    self.assertTrue(np.isin(result.view("V3"), center.view("V3")).all())
                    outer = np.ones(band.shape, dtype=bool)
                    outer[64:192, 64:192] = False
                    actual = result[..., 0] > 128 if truth is plain else result[..., 0] < 105
                    self.assertGreater(((actual & band) & outer).sum()/((actual | band) & outer).sum(), .92)

    def test_three_and_four_arm_intersections(self):
        y, x = np.indices((256, 256)) - 128
        for leg in (y >= 0, np.ones_like(x, bool)):
            shape = (np.abs(y) < 9) | ((np.abs(x) < 6) & leg)
            for i in range(4):
                band = np.rot90(shape, i)
                center, plan = split_center(noisy_road(band))
                result, info = continue_structure(center, plan)
                self.assertEqual((info["strategy"], info["arms"]), ("junction", 4 if leg.all() else 3))
                self.assertTrue(np.array_equal(result[..., 0] < 105, band))

    def test_curve_directional_expansion_and_determinism(self):
        y, x = np.indices((109, 153))
        src = noisy_road(np.abs(y - 43 - (x-72)**2/200) < 8)
        for direction in ("all", "up", "down", "left", "right"):
            plan = layout((153, 109), direction, 4)
            result, info = continue_structure(src, plan)
            self.assertEqual(info["strategy"], "curve")
            self.assertTrue(np.array_equal(result, continue_structure(src, plan)[0]))
            self.assertTrue(np.array_equal(src, result[plan.top:plan.top+109, plan.left:plan.left+153]))

    def test_straight_bands_from_center_only(self):
        y, x = np.indices((256, 256)) - 128
        for dx, dy in ((2, 1), (2, -1), (1, 2), (1, -2), (0, 1), (1, 0), (1, 1), (4, 3)):
            with self.subTest(dx=dx, dy=dy):
                band = np.abs(dx*y - dy*x) <= 8*max(dx, dy)
                truth = np.repeat(np.where(band, 210, 45).astype(np.uint8)[..., None], 3, axis=2)
                result, info = continue_structure(*split_center(truth))
                self.assertEqual(info["strategy"], "linear")
                self.assertTrue(np.array_equal(result, truth))

    def test_off_center_road_in_rectangular_crop(self):
        y, x = np.indices((192, 416))
        for dy in (-1, 1):
            with self.subTest(dy=dy):
                band = np.abs(2*(y-156) - dy*(x-208)) <= 16
                truth = np.repeat(np.where(band, 200, 50).astype(np.uint8)[..., None], 3, axis=2)
                result, info = continue_structure(*split_center(truth))
                self.assertEqual(info["vector"], [2, dy])
                self.assertTrue(np.array_equal(result, truth))

    def test_periodic_stripes_on_one_axis(self):
        y, x = np.indices((163, 217))
        for axis, period in ((x, [11, 1]), (y, [1, 11])):
            truth = np.repeat(np.where(axis % 11 < 2, 35, 160).astype(np.uint8)[..., None], 3, axis=2)
            result, info = continue_structure(*split_center(truth))
            self.assertEqual(info["period"], period)
            self.assertTrue(np.array_equal(result, truth))

    def test_brick_phase_all_directions(self):
        h, w = 79, 107
        source = brick_pattern(*np.indices((h, w)))
        for direction in ("all", "left", "right", "up", "down"):
            for scale in (2, 4):
                p = layout((w, h), direction, scale)
                y, x = np.indices((p.height, p.width))
                result, info = continue_structure(source, p)
                self.assertEqual(info["period"], [22, 26])
                self.assertTrue(np.array_equal(result, brick_pattern(y-p.top, x-p.left)))

    def test_texture_and_plain_color_reject_false_geometry(self):
        for source in (sample(), np.full_like(sample(), 48)):
            self.assertIsNone(continue_structure(source, layout((95, 71), "all", 2)))


class ExpansionApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = server.create_server("127.0.0.1", 0)
        self.server.expansions = ExpansionJobs(Path(self.tmp.name), demo=True)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/api/expand"
        self.raw = encoded(sample())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def req(self, path, data=None):
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type":"application/octet-stream"})
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.load(response)

    def wait(self, job):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status = self.req("/" + job["id"])
            if "seconds" in status:
                return status
            time.sleep(.05)
        self.fail("扩图任务超时")

    @patch("torch.cuda.is_available", return_value=False)
    @patch("training.expand.STEPS", 8)
    def test_train_cache_and_export(self, _):
        first = self.wait(self.req("?direction=up&seed=12&scale=2", self.raw))
        self.assertEqual(first["stage"], "done")
        self.assertEqual(first["loss"][-1][0], 8)
        self.assertFalse(first["cached"])
        self.assertTrue(first["preserved"])
        second = self.wait(self.req("?direction=left&seed=123&scale=4", self.raw))
        self.assertTrue(second["cached"])
        self.assertEqual(second["model"], first["model"])
        self.assertNotEqual(first["id"], second["id"])
        with urllib.request.urlopen(self.base + "/" + second["id"] + "/export", timeout=10) as resp:
            self.assertIn('ground_left_4x_123.png', resp.headers["Content-Disposition"])
            result = decode(resp.read())
            self.assertEqual(result.shape, (71,380,3))
            self.assertTrue(np.array_equal(result[:, -95:], sample()))
        self.assertEqual(self.req("/" + first["id"]), first)

    @patch("torch.cuda.is_available", return_value=False)
    @patch("training.expand.TRANSFER_STEPS", 2)
    @patch("training.expand.STEPS", 2)
    def test_transfer_cache_and_export(self, _):
        weights = Path(self.tmp.name) / "test.pt"
        query = "?direction=right&mode=pretrained&pixel=1&seed=52"
        with patch("training.expand.PRIOR", weights):
            torch.save(dict(version=TRANSFER_VERSION, body=GroundFill().body.state_dict()), weights)
            first = self.wait(self.req(query, self.raw))
            self.assertEqual(first["stage"], "done")
            self.assertEqual(first["strategy"], "pretrained")
            self.assertEqual(first["model_version"], TRANSFER_VERSION)
            self.assertEqual(first["loss"][-1][0], 2)
            self.assertFalse(first["cached"])
            with urllib.request.urlopen(self.base + "/" + first["id"] + "/export") as response:
                self.assertIn("_pretrained_pixel.png", response.headers["Content-Disposition"])
                self.assertTrue(np.isin(decode(response.read()).view("V3"), sample().view("V3")).all())
            second = self.wait(self.req(query, self.raw))
            self.assertTrue(second["cached"])
            torch.save(dict(version=TRANSFER_VERSION, body=GroundFill().body.state_dict()), weights)
            third = self.wait(self.req(query, self.raw))
            self.assertFalse(third["cached"])
            original = self.wait(self.req("?direction=right", self.raw))
            self.assertEqual(len({j["model"] for j in (first, third, original)}), 3)

    @patch("torch.cuda.is_available", return_value=False)
    @patch("src.adaptive.PROBE_STEPS", 2)
    @patch("training.expand.STEPS", 2)
    def test_optional_prior_unavailable(self, _):
        weights = Path(self.tmp.name) / "missing.pt"
        with patch("training.expand.PRIOR", weights):
            manual = self.wait(self.req("?mode=pretrained", self.raw))
            self.assertEqual(manual["stage"], "failed")
            self.assertIn("预训练权重", manual["message"])
            torch.save({"version": "wrong"}, weights)
            auto = self.wait(self.req("?mode=auto&direction=left", self.raw))
            self.assertEqual(auto["stage"], "done")
            self.assertNotIn("pretrained", [r["method"] for r in auto["selection"]["candidates"]])

    def test_bad_inputs_and_paths(self):
        for path, data in (("?seed=-1", self.raw), ("?scale=8", self.raw), ("", b"not a file"),
                           ("/demo/status.json", None), ("/models", None), ("/demo/../original.png", None)):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.req(path, data)
            self.assertIn(e.exception.code, (400, 404))
            e.exception.close()

    def test_validation_requires_a_sufficient_center_and_fixed_layout(self):
        for query in ("?validate=1", "?validate=yes", "?validate=1&validate=0",
                      "?validate=1&direction=right", "?validate=1&scale=4"):
            raw = self.raw if query == "?validate=1" else encoded(np.zeros((128, 128, 3), np.uint8))
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.req(query, raw)
            self.assertEqual(e.exception.code, 400)
            e.exception.close()

    @patch("torch.cuda.is_available", return_value=False)
    @patch("training.expand.STEPS", 6)
    def test_held_out_truth_changes_only_scores(self, _):
        a = np.zeros((131, 173, 3), np.uint8)
        b = np.full_like(a, 255)
        a[33:98, 43:129] = b[33:98, 43:129] = sample()[:65, :86]
        def verify(truth):
            job = self.wait(self.req("?validate=1&seed=2", encoded(truth)))
            self.assertEqual(job["stage"], "done")
            self.assertTrue(job["validation"])
            self.assertEqual(job["size"], [86, 65])
            base = self.base + "/" + job["id"]
            with urllib.request.urlopen(base+"/original.png") as original:
                self.assertTrue(np.array_equal(decode(original.read()), truth))
            with urllib.request.urlopen(base+"/export") as export:
                self.assertIn("validation_2.png", export.headers["Content-Disposition"])
                result = decode(export.read())
            self.assertEqual(result.shape, a.shape)
            self.assertTrue(np.array_equal(result[33:98, 43:129], sample()[:65, :86]))
            self.assertEqual(job["scores"], evaluate(truth, *split_center(truth), result))
            return job, result
        first, one = verify(a)
        second, two = verify(b)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["model"], second["model"])
        self.assertEqual(first["loss"], second["loss"])
        self.assertTrue(np.array_equal(one, two))
        self.assertNotEqual(first["scores"], second["scores"])
        normal = self.wait(self.req("?seed=2", encoded(a)))
        self.assertNotEqual(first["model"], normal["model"])
        self.assertNotIn("scores", normal)

    def test_busy_and_cancel(self):
        started, resume = threading.Event(), threading.Event()

        def blocked(*args):
            started.set()
            resume.wait(10)
            args[-1]([[1, .5]])

        with patch("training.expand.learn", blocked):
            job = self.req("", self.raw)
            try:
                self.assertTrue(started.wait(10))
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.req("", self.raw)
                self.assertEqual(e.exception.code, 409)
                e.exception.close()
                self.req("/" + job["id"] + "/cancel", b"")
            finally:
                resume.set()
            self.assertEqual(self.wait(job)["stage"], "cancelled")

    def test_geometry_skips_training_and_keeps_validation_blind(self):
        truth = brick_pattern(*np.indices((161, 215)))
        center, p = split_center(truth)
        altered = np.zeros_like(truth)
        altered[p.top:p.top+len(center), p.left:p.left+center.shape[1]] = center
        with patch("training.expand.learn", side_effect=AssertionError("unexpected training")):
            a, b = [self.wait(self.req("?mode=structure&pixel=1&validate=1", encoded(photo)))
                    for photo in (truth, altered)]
        for job in (a, b):
            self.assertEqual(job["stage"], "done")
            self.assertEqual(job["strategy"], "periodic")
            self.assertNotIn("model", job)
            self.assertEqual(job["loss"], [])
            with urllib.request.urlopen(self.base+"/"+job["id"]+"/export") as response:
                self.assertIn("_structure_pixel.png", response.headers["Content-Disposition"])
                self.assertTrue(np.array_equal(decode(response.read()), truth))
        self.assertEqual(a["scores"]["methods"]["ai"]["mae"], 0)
        self.assertGreater(b["scores"]["methods"]["ai"]["mae"], 0)

    def test_noisy_road_uses_only_center_and_survives_reload(self):
        y, x = np.indices((256, 256)) - 128
        truth = noisy_road(np.abs(2*y - x) <= 16)
        other = 255 - truth
        other[64:192, 64:192] = truth[64:192, 64:192]
        results = []
        with patch("training.expand.learn", side_effect=AssertionError("unexpected training")):
            for photo in (truth, other):
                job = self.wait(self.req("?mode=structure&validate=1", encoded(photo)))
                self.assertEqual(job["strategy"], "road")
                self.assertEqual(job["vector"], [2, 1])
                self.assertEqual(job["loss"], [])
                restored = ExpansionJobs(Path(self.tmp.name)).status(job["id"])
                self.assertEqual({"ok": True, **restored}, job)
                with urllib.request.urlopen(self.base+"/"+job["id"]+"/map.png") as response:
                    results.append(decode(response.read()))
        self.assertTrue(np.array_equal(*results))
        self.assertTrue(np.array_equal(results[0][..., 0] < 105, truth[..., 0] < 105))

    def test_curve_and_junction_ignore_held_out_pixels(self):
        y, x = np.indices((224, 320))
        for expected, band in (("curve", np.abs(y-86-(x-158)**2/240) <= 11),
                               ("junction", (np.abs(y-105) <= 12) | ((y>105) & (np.abs(x-170) <= 10)))):
            truth = noisy_road(band)
            other = 255 - truth
            other[56:168, 80:240] = truth[56:168, 80:240]
            with patch("training.expand.learn", side_effect=AssertionError("unexpected training")):
                jobs = [self.wait(self.req("?mode=structure&validate=1", encoded(a))) for a in (truth, other)]
            for job in jobs:
                self.assertEqual(job["strategy"], expected)
                self.assertGreaterEqual(job["fit_iou"], .96)
                self.assertEqual(job["loss"], [])
            self.assertEqual(*[(Path(self.tmp.name)/j["id"]/"map.png").read_bytes() for j in jobs])

    @patch("torch.cuda.is_available", return_value=False)
    @patch("training.expand.STEPS", 4)
    def test_pixel_fallback_keeps_palette(self, _):
        rgb = np.array([[19, 31, 50], [63, 140, 85], [245, 203, 82]], np.uint8)
        sample_rgb = rgb[np.random.default_rng(9).integers(3, size=(65, 81))]
        for mode in ("structure", "texture"):
            job = self.wait(self.req("?mode="+mode+"&pixel=1", encoded(sample_rgb)))
            self.assertEqual(job["strategy"], "texture")
            self.assertTrue(job["pixel"])
            self.assertTrue(job["preserved"])
            with urllib.request.urlopen(self.base+"/"+job["id"]+"/map.png") as response:
                pixels = decode(response.read())
            self.assertTrue(np.isin(pixels.view("V3"), rgb.view("V3")).all())

    def test_reject_unknown_or_ambiguous_render_settings(self):
        # Exercise the upload path with more than one socket buffer of data.
        raw = encoded(np.random.default_rng(17).integers(256, size=(256, 256, 3), dtype=np.uint8))
        for query, expected in (("?mode=wrong", "扩图方式"), ("?pixel=2", "pixel"),
                                ("?mode=structure&mode=texture", "mode"), ("?pixel=0&pixel=1", "pixel")):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.req(query, raw)
            self.assertEqual(e.exception.code, 400)
            with e.exception as response:
                self.assertIn(expected, json.load(response)["error"])
