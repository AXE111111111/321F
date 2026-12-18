"""One-command unit tests independent of saved results. Additional checks in run_all."""

import os

os.environ["MPLBACKEND"] = "Agg"
import unittest
import numpy as np
import bench, bathymetry, observations, event, reflection
from wavesystem import matrices, wave, upwind, multiply


class WaveTests(unittest.TestCase):
    def test_near_boundary_hand(self):
        # x=0,1,2, with q0=0, q1=1, q2=0 and zero rate, c=h=1, k=1/2.
        # a=(−2,2), q^1=(3/4,1/4); at next step:
        # (1+nu)q2^2 = 2(1/4) + 2 nu^2 (3/4−1/4) = 3/4.
        q = [0.0, 1.0, 0.0]
        for steps, goal in [(1, [0, 0.75, 0.25]), (2, [0, 1.5 - 1 - 0.3125, 0.5])]:
            result = wave("LF", 1.0, np.ones(2), 0.5, steps, q, [0.0, 0.0, 0.0], outgoing=1.0)[0]
            np.testing.assert_allclose(result, goal)

    def test_positive_energy(self):
        a = np.array([2.0, 1.0, 4.0, 3.0])
        m, r, d, b = matrices(0.25, a, np.sqrt(3))
        p = np.array([3.0, -1.0, 2.0, 0.5])
        self.assertAlmostEqual(p @ multiply(d, b, p), np.dot(a, np.diff(np.r_[0, p]) ** 2) / 0.25)
        self.assertAlmostEqual(m[-1], 0.125)

    def test_energy_exit(self):
        x = np.linspace(0, 1, 101)
        for method in ["MP", "LF"]:
            for ratio in ([0.4, 1.3, 6.0] if method == "MP" else [0.4, 0.95]):
                _, _, b, res, _ = wave(
                    method,
                    0.01,
                    np.ones(100),
                    ratio * 0.01,
                    150,
                    np.where(x < 0.5, np.sin(2 * np.pi * x) ** 2, 0),
                    np.zeros_like(x),
                    1.0,
                    budget=True,
                )
                self.assertLess(np.max(abs((b[:, 1] + b[:, 2]) / b[0, 1] - 1)), 2e-10)
                self.assertLess(res, 1e-10)
                self.assertGreater(b[-1, 2], 0.0)
                self.assertTrue((np.diff(b[:, 2]) >= 0).all())

    def test_zero(self):
        for method in ["LF", "MP"]:
            q = wave(method, 0.1, np.ones(10), 0.04, 10, np.zeros(11), np.zeros(11), 1.0)[0]
            self.assertEqual(np.count_nonzero(q), 0)
        self.assertFalse(upwind(np.zeros(6), np.zeros(6), 0.5, 10, 3.0, False).any())

    def test_one_step_upwind(self):
        u = np.array([0.0, 0.0, 0.0, 1.0])
        v = np.zeros_like(u)
        self.assertEqual(upwind(u, v, 1.0, 2, 2.5, False)[-1], -1.0)
        self.assertEqual(upwind(u, v, 1.0, 2, 2.5, True)[-1], 0.0)

    def test_guards(self):
        with self.assertRaises(ValueError):
            matrices(0.1, [1.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            wave("LF", 0.1, np.ones(4), 0.11, 4, np.zeros(5), np.zeros(5))
        with self.assertRaises(ValueError):
            upwind(np.zeros(6), np.zeros(6), 1.05, 4, 2.0, False)
        with self.assertRaises(ValueError):
            wave("MP", 0.1, np.ones(4), 0.11, 4, np.ones(5), np.zeros(5))

    def test_driven(self):
        for method in ["LF", "MP"]:
            for w in [3, 12, 40, 160]:
                for nu in [0.23, 0.5, 0.91]:
                    theory, z = reflection.reflection(method, w, nu)
                    self.assertLess(abs(theory - z), 1.0e-10)

    def test_modal(self):
        bench.check()

    def test_noaa_clock(self):
        observations.check_inputs()
        observations.verify()
        for s in event.stations:
            H, p, l, d = observations.station_info(s)
            self.assertEqual((p, l, H), event.stations[s])
            self.assertAlmostEqual(event.distance(s), d)
            self.assertFalse(event.detector(np.array([1, 121]), np.array([0.1, 0.2])))
            self.assertEqual(event.detector(np.array([1, 61, 121]), np.array([0.1, 0.1, 0.2])), 1)

    def test_relief_and_geometry(self):
        for s in event.stations:
            x, H = bathymetry.profile(s)
            self.assertLess(abs(1000 * x[-1] - event.distance(s)), 1.0e-6)
            self.assertTrue(np.all(np.diff(x) > 0))
            self.assertTrue(0 < H.min() < H.max() < 12000)
            t = bathymetry.travel_seconds(x, H)
            self.assertGreater(t, event.distance(s) / np.sqrt(event.G * H.max()))
            self.assertLess(t, event.distance(s) / np.sqrt(event.G * H.min()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
