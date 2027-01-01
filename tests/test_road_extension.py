"""Regression tests using generated shapes, without the optional sample archive."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.adaptive import select
from src.expansion import expand, layout
from src.expansion_validation import split_center
from src.structure import continue_structure
from src.tracks import direction
from src.verges import align_shoulders, verges
from training.expand import fit


def scene(mask):
    rng = np.random.default_rng(20)
    values = np.where(mask[..., None], [175, 172, 168], [53, 92, 40])
    return (values + rng.integers(-9, 10, values.shape)).astype(np.uint8)


class RoadExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_clipped_s_and_skew_crossings(self):
        y, x = np.indices((280, 420)) - np.array([140, 210])[:, None, None]
        wave = abs(y - 65*np.sin(x/49)) <= 11
        cross = (abs(y-.13*x) <= 11) | (abs(x+.46*y) <= 12)
        for expected, mask in (("wave", wave), ("crossing", cross)):
            for m in (mask, np.rot90(mask)):
                truth = scene(m)
                center, plan = split_center(truth)
                result, info = continue_structure(center, plan)
                self.assertEqual(info["strategy"], expected)
                self.assertGreater(info["fit_iou"], .98)
                self.assertLess(np.mean((result[..., 0] > 110) != m), .01)
                np.testing.assert_array_equal(split_center(result)[0], center)
                self.assertTrue(np.isin(result.view("V3"), center.view("V3")).all())
                json.dumps(info, allow_nan=False)

    @patch("src.adaptive.PROBE_STEPS", 2)
    def test_verified_road_beats_local_texture(self):
        y, x = np.indices((144, 204))
        img = scene((abs(y-68) < 12) | ((y > 68) & (abs(x-101) < 11)))
        plan = layout((204, 144), "all", 2)
        report, match = select(img, plan, 10, False, lambda _: None)
        self.assertEqual(report["chosen"], "junction")
        self.assertGreater(report["candidates"][0]["road_iou"], .95)
        self.assertEqual(match[1]["arms"], 3)

    def test_guided_placement_works_in_all_rotations(self):
        y, x = np.indices((128, 176))
        img = scene(abs(y-64-.37*(x-88)) <= 9)
        aligned = direction(img)
        self.assertIsNotNone(aligned)
        self.assertAlmostEqual(aligned[1], .37, delta=.03)
        net, _ = fit(img, "cpu", lambda _: None, 2)
        for side in ("left", "right", "up", "down", "all"):
            plan = layout((176, 128), side, 2)
            guide, _ = verges(img, plan)
            for options in (dict(tracks=aligned), dict(guide=guide)):
                arr = expand(img, plan, net, 99, pixel=True, diverse=True, **options)
                np.testing.assert_array_equal(arr[plan.top:plan.top+128, plan.left:plan.left+176], img)
                self.assertTrue(np.isin(arr.view("V3"), img.view("V3")).all())

    def test_isolated_markings_are_not_road_exits(self):
        y, x = np.indices((128, 176))
        img = scene((x-96)**2+(y-60)**2 < 32**2)
        self.assertIsNone(verges(img, layout((176, 128), "all", 2)))
        self.assertIsNone(direction(np.full_like(img, 42)))

    def test_shallow_exit_near_corner(self):
        y, x = np.indices((256, 416))
        road = (abs(x-70) < 14) | (abs(x+2.2*y-389) <= 28)
        img = scene(road)
        plan = layout((416, 256), "all", 2)
        guide, count = verges(img, plan)
        self.assertGreaterEqual(count, 3)
        self.assertTrue(guide[plan.top-60, plan.left+521])
        result = np.zeros_like(guide, dtype=np.uint8)
        result = np.repeat(result[..., None], 3, axis=-1)
        result[plan.top:plan.top+256, plan.left:plan.left+416] = img
        align_shoulders(result, img, guide, plan, False)
        self.assertGreater(result[plan.top-60, plan.left+521, 0], 150)
        np.testing.assert_array_equal(split_center(result)[0], img)

    def test_dark_asphalt_between_light_shoulders(self):
        y, x = np.indices((256, 320))
        dist = np.minimum(abs(x-160), abs(y-128))
        img = scene(dist < 40)
        img[dist < 12] = [96, 96, 97]
        plan = layout((320, 256), "all", 2)
        guide, count = verges(img, plan)
        self.assertEqual(count, 4)
        self.assertTrue(guide[:, plan.left+160].all())
        self.assertTrue(guide[plan.top+128].all())
        self.assertFalse(guide[0, 0])
