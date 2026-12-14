"""Regression tests for the cyclic headway constraint and repeatable experiments."""

import unittest

import numpy as np

from sim_core import DT, LANE_CHANGE_TIME, MIN_HEADWAY, TRACK_LENGTH, Simulation


class SimulationTests(unittest.TestCase):
    def assert_headway(self, sim):
        reserved = sim._lane_masks()
        for lane in range(5):
            positions = np.sort(sim.progress[(reserved & (1 << lane)) != 0] % TRACK_LENGTH)
            if len(positions) < 2:
                continue
            gaps = np.diff(positions, append=positions[0] + TRACK_LENGTH)
            self.assertGreaterEqual(float(gaps.min()), MIN_HEADWAY - 1e-9)

    def test_maximum_grid_keeps_headway_through_start_finish(self):
        sim = Simulation(24, 30)
        crossed = np.zeros(54, dtype=bool)
        for _ in range(5600):
            before = sim.progress % TRACK_LENGTH
            sim.step()
            crossed |= sim.progress % TRACK_LENGTH < before
            self.assert_headway(sim)
        self.assertTrue(np.any(crossed[:24]))
        self.assertTrue(np.any(crossed[24:]))

    def test_initial_and_reset_grids_are_double_file_with_hypercars_first(self):
        sim = Simulation(23, 0)
        hypercar_progress = sim.progress.copy()
        sim.set_gt3_count(30)
        np.testing.assert_array_equal(sim.progress[:23], hypercar_progress)
        for positions, lanes in ((sim.progress[:23], sim.lane[:23]),
                                 (sim.progress[23:], sim.lane[23:])):
            np.testing.assert_array_equal(lanes[::2], -1)
            np.testing.assert_array_equal(lanes[1::2], 1)
            self.assertTrue(np.all(np.diff(positions[::2]) == np.diff(positions[::2])[0]))
        self.assertEqual(sim.progress[0], 0)
        self.assertTrue(np.all((sim.progress > -426) & (sim.progress <= 0)))
        self.assertGreater(sim.progress[22], sim.progress[23])
        self.assertEqual(len(set(sim.speed)), 1)
        self.assert_headway(sim)
        positions = sim.progress.copy()
        lanes = sim.lane.copy()
        sim.step(30)
        np.testing.assert_array_equal(sim.lateral, lanes)
        self.assertEqual(sim.timed_from[0], 0)
        self.assertGreater(sim.timed_from[1], 0)
        sim.step(200).reset()
        np.testing.assert_array_equal(sim.progress, positions)

    def test_lane_change_takes_time_and_reserves_both_lanes(self):
        sim = Simulation(2, 0)
        sim.progress[:] = [500, 100]
        sim.step()
        self.assertEqual(sim.lane[0], -1)
        self.assertGreater(sim.lateral[0], -1)
        self.assertLess(sim.lateral[0], -0.95)
        self.assertEqual(sim._lane_masks()[0], 0b00110)
        sim.step(round(LANE_CHANGE_TIME / DT) - 2)
        self.assertLess(sim.lateral[0], 0)
        sim.step()
        self.assertEqual(sim.lateral[0], 0)
        self.assertEqual(sim._lane_masks()[0], 0b00100)

    def test_gt3_injection_preserves_hypercar_state(self):
        sim = Simulation(12, 0).step(900)
        control = sim.snapshot()
        sim.set_gt3_count(30)
        sim.set_gt3_count(20)
        mixed = sim.snapshot()
        self.assertEqual(mixed["time"], control["time"])
        self.assertEqual(mixed["cars"][:12], control["cars"])
        self.assertEqual(mixed["gt3"], 20)
        self.assert_headway(sim)

    def test_seeded_replay(self):
        one = Simulation(seed=11)
        two = Simulation(seed=11)
        for sim in (one, two):
            sim.step(150)
            sim.set_gt3_count(20)
            sim.step(300)
        self.assertEqual(one.snapshot(), two.snapshot())

    def test_over_limit_in_porsche_curves_scrubs_and_pushes_outward(self):
        sim = Simulation(2, 0)
        sim.progress[0] = 12200
        sim.lane[0] = -1
        sim.speed[0] = 75
        sim.step()
        self.assertEqual(sim.lane[0], -1)
        self.assertEqual(sim.lane_target[0], -2)
        self.assertLess(sim.lateral[0], -1)
        self.assertEqual(sim.warnings[0], 1)
        self.assertEqual(sim.overshoots, 1)
        self.assertLess(sim.speed[0], 60)


if __name__ == "__main__":
    unittest.main()
