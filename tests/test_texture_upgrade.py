"""Checks for material-aware expansion without any private photos or model downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.expansion import DIRECTIONS, layout
from src.lattice import _lighting, lattice, seamless, wrap
from src.material_bands import continue_bands
from src.seam_refiner import refine
from training.seam import PatchJudge, Policy, SeamUNet, choices, features
from training.train_seam import batch, errors, train_policy


def mosaic():
    y,x=np.mgrid[:246,:265]
    rng=np.random.default_rng(7)
    a,b=(x-1)//38,(y+6)//38
    accent=(((a%6==0)&(b%3==0)) | ((b%6==0)&(a%3==0))
            | (abs(a%6-3)<=1)&(abs(b%6-3)<=1))
    tile=((x-1)%38<35)&((y+6)%38<35)
    values=np.where((accent&tile)[...,None],[216,206,192],np.where(tile[...,None],[248,246,243],[255,254,252]))
    noise=rng.normal(size=tile.shape)*np.where(accent&tile,14,4)
    return np.clip(values+noise[...,None],0,255).astype('uint8')


class GroundTests(unittest.TestCase):
    def test_repeated_shadow_is_attenuated_outside_the_photo(self):
        y, x = np.indices((144, 192))
        surface = 145 + 9*((y % 24 < 3) | (x % 32 < 3)) - 65*(x < 52)
        a = np.repeat(surface[..., None], 3, 2).astype(np.uint8)
        p = layout((192, 144), "right", 2)
        tiled = np.tile(a, (1, 2, 1))
        _lighting(tiled, a, 32, 24, p)
        np.testing.assert_array_equal(tiled[:, :192], a)
        self.assertGreater(tiled[:, 213:235].mean(), a[:, 21:43].mean()+20)

    def test_pale_mosaic_repeats_whole_motif(self):
        # Six cells per motif, with the outside cells partly cut off.
        source = mosaic()
        for margin in (0, 3):
            a = source[margin:246-margin, margin:265-margin].copy()
            p = layout(a.shape[1::-1], "all", 2)
            result, meta = lattice(a, p)
            self.assertEqual(meta["period"], [228, 228])
            np.testing.assert_array_equal(result[p.top:p.top+len(a), p.left:p.left+a.shape[1]], a)
            np.testing.assert_array_equal(result[p.top:p.top+len(a), :p.left], a[:, 228-p.left:228])

    def test_wrapping_requires_both_edges_and_a_texture(self):
        rng = np.random.default_rng(89)
        noise = rng.normal(size=(256, 256, 3))
        a = sum(np.roll(noise, (i, j), (0, 1)) for i in range(4) for j in range(4))
        a = np.clip(a*6+128, 0, 255).astype(np.uint8)
        self.assertTrue(seamless(a))
        self.assertFalse(seamless(a[:, :-8]))
        self.assertFalse(seamless(np.full_like(a, 89)))
        self.assertFalse(seamless(rng.integers(0, 256, a.shape, dtype=np.uint8)))
        p = layout((256, 256), "all", 2)
        y, x = np.indices((512, 512))
        np.testing.assert_array_equal(wrap(a, p), a[(y-p.top) % 256, (x-p.left) % 256])

    def test_strips_and_t_junctions_do_not_add_new_exits(self):
        y, x = np.indices((80, 96))
        rng = np.random.default_rng(29)
        for tee in (False, True):
            mask = ((y >= 32) & (y < 48)) | (tee & (y < 48) & (x >= 40) & (x < 56))
            source = np.where(mask[..., None], [169, 113, 75], [57, 159, 64])
            source += rng.integers(-21, 22, source.shape)
            source[3::13, 1::17] = [215, 225, 132]
            for turns in range(4):
                a = np.rot90(source.astype(np.uint8), turns).copy()
                h, w = a.shape[:2]
                for scale in (2, 4):
                    p = layout((w, h), "all", scale)
                    out, info = continue_bands(a, p)
                    self.assertEqual(info["strategy"], "junction" if tee else "road")
                    np.testing.assert_array_equal(out[p.top:p.top+h, p.left:p.left+w], a)
                    self.assertTrue(np.isin(out.view("V3"), a.view("V3")).all())
                    red = out[..., 0] > out[..., 1]
                    expected = np.pad(np.rot90(mask, turns), ((p.top, p.top), (p.left, p.left)), mode="edge")
                    self.assertGreater((red == expected).mean(), .98)


class SeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_optimisation_and_inference_features(self):
        with torch.random.fork_rng(devices=[]):
            rng = torch.Generator().manual_seed(2)
            data = torch.randint(256, (2, 256, 256, 3), generator=rng, dtype=torch.uint8)
            corrupt, truth = batch(data, 4, rng)
            net, judge = SeamUNet(), PatchJudge()
            options = choices(net, corrupt)
            self.assertEqual(tuple(options.shape), (4, 4, 3, 64, 64))
            expected = truth[:, None].expand_as(options)
            self.assertTrue(torch.equal(options[..., :32], expected[..., :32]))
            self.assertTrue(torch.equal(options[..., 56:], expected[..., 56:]))
            scores = judge(corrupt, options[:, 2])
            self.assertEqual(len(scores), 2)
            loss = errors(options[:, 2], truth).mean() - .0015*sum(s.mean() for s in scores)
            loss.backward()
            self.assertGreater(net.out[-1].weight.grad.abs().sum().item(), 0.)
            obs = features(options.detach())
            policy = train_policy(obs, torch.ones(4, 4), 1)
            logits, values = policy(obs)
            self.assertEqual(tuple(logits.shape), (4, 4))
            self.assertTrue(torch.isfinite(values).all())

    def test_missing_and_invalid_optional_weights(self):
        a = np.zeros((64, 64, 3), dtype=np.uint8)
        plan = layout((64, 64), "up", 2)
        out = np.tile(a, (2, 1, 1))
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"model.pt"
            with patch("training.seam.WEIGHTS", file):
                for payload in (None, b"not weights"):
                    if payload:
                        file.write_bytes(payload)
                    result, info = refine(out, a, plan)
                    self.assertIs(result, out)
                    self.assertIsNone(info)

    def test_invalid_model_version_is_ignored(self):
        a = np.zeros((64, 64, 3), dtype=np.uint8)
        plan = layout((64, 64), "left", 2)
        out = np.tile(a, (1, 2, 1))
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"old.pt"
            torch.save({"version": "unrelated"}, file)
            with patch("training.seam.WEIGHTS", file):
                result, info = refine(out, a, plan)
            self.assertIs(result, out)
            self.assertIsNone(info)

    def test_refine_preserves_known_pixels_and_far_field(self):
        a = np.full((65, 91, 3), 85, np.uint8)
        generator, policy = SeamUNet().eval(), Policy().eval()
        # Force the tone option. The guard must still leave clean joins alone.
        with torch.no_grad():
            policy.actor.weight.zero_()
            policy.actor.bias.copy_(torch.tensor([0., 4., 0., 0.]))
        with patch("src.seam_refiner._load", return_value=(generator, policy)), \
                patch("training.seam.WEIGHTS", Path(__file__)):
            for direction in DIRECTIONS:
                p = layout(a.shape[1::-1], direction, 2)
                image = np.full((p.height, p.width, 3), 109, np.uint8)
                inside = np.s_[p.top:p.top+65, p.left:p.left+91]
                image[inside] = a
                result, info = refine(image, a, p)
                self.assertGreater(info["pixels"], 0)
                np.testing.assert_array_equal(result[inside], a)
                self.assertEqual(image.max(), 109)
                y, x = np.indices(image.shape[:2])
                far = ((x < p.left-24) | (x >= p.left+91+24) |
                       (y < p.top-24) | (y >= p.top+65+24))
                np.testing.assert_array_equal(result[far], image[far])
                clean = np.full_like(image, 85)
                self.assertEqual(refine(clean, a, p)[1]["pixels"], 0)
