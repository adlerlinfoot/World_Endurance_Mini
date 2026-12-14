"""Regression tests for the cyclic headway constraint and repeatable experiments."""

import unittest

import numpy as np

from sim_core import (
    BRAKING_EFFICIENCY, CAR_LENGTH, CAR_WIDTH, CLASSES, DT, LANE_CHANGE_TIME,
    LANE_LIMIT, LINE_TRANSITION_GRACE, LOOKAHEAD, MIN_HEADWAY, TRACK_LENGTH,
    TRACTION_SCRUB, Simulation, braking_target, lane_mask, mass_scalar,
)


class SimulationTests(unittest.TestCase):
    def assert_headway(self, sim):
        reserved = sim._lane_masks()
        for lane in range(2 * LANE_LIMIT + 1):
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
            np.testing.assert_array_equal(lanes[::2], -2)
            np.testing.assert_array_equal(lanes[1::2], 2)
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
        sim.lane[:] = sim.lateral[:] = sim.lane_from[:] = sim.lane_target[:] = [-1, 1]
        sim.step()
        self.assertEqual(sim.lane[0], -1)
        self.assertGreater(sim.lateral[0], -1)
        self.assertLess(sim.lateral[0], -0.95)
        self.assertEqual(sim._lane_masks()[0], lane_mask(-1, 0))
        sim.step(round(LANE_CHANGE_TIME / DT) - 2)
        self.assertLess(sim.lateral[0], 0)
        sim.step()
        self.assertEqual(sim.lateral[0], 0)
        self.assertEqual(sim._lane_masks()[0], lane_mask(0, 0))

    def test_collision_footprint_uses_all_nine_lanes(self):
        self.assertAlmostEqual(CAR_LENGTH, 3.6)
        self.assertEqual(CAR_WIDTH, 1.5)
        self.assertEqual(lane_mask(-4, 4), 0b111111111)
        self.assertEqual(lane_mask(-3, -3), 0b000000010)
        self.assertEqual(lane_mask(3, 3), 0b010000000)
        self.assertEqual(lane_mask(0, 0) & lane_mask(1, 1), 0)
        self.assertEqual(lane_mask(0.1, 0.1), lane_mask(0, 1))

    def test_braking_uses_exact_corner_distance_and_efficiency(self):
        self.assertEqual(LOOKAHEAD, 175)
        self.assertEqual((CLASSES["HY"].acceleration, CLASSES["HY"].braking), (10.5, 28))
        self.assertEqual((CLASSES["GT3"].acceleration, CLASSES["GT3"].braking), (7.2, 19.5))
        y = np.array([8160.0, 8168.0, 8210.0])
        speed = np.array([95.0, 105.0, 95.0])
        cap = braking_target(y, speed, np.full(3, 27.5), np.full(3, 28.0))
        self.assertTrue(np.isinf(cap[0]))
        expected = np.sqrt(27.5 * 62 + 2 * BRAKING_EFFICIENCY * 28 * (8350 - y[1:] - speed[1:] * DT))
        np.testing.assert_allclose(cap[1:], expected)

    def test_clean_air_race_pace_for_both_classes(self):
        for counts, low, high, porsche_kph in (((1, 0), 206, 209, 265), ((0, 1), 236, 240, 215)):
            with self.subTest(grid=counts):
                sim = Simulation(*counts, seed=42)
                lap_times = []
                peak_porsche = 0.0
                for _ in range(round(2 * high / DT)):
                    sim.step()
                    if 12200 < sim.progress[0] % TRACK_LENGTH < 13100:
                        peak_porsche = max(peak_porsche, sim.speed[0] * 3.6)
                    if sim.laps[0] > len(lap_times):
                        lap_times.append(sim.last_lap[0])
                self.assertEqual(len(lap_times), 2)
                self.assertTrue(all(low <= lap <= high for lap in lap_times), lap_times)
                self.assertAlmostEqual(peak_porsche, porsche_kph, delta=2)
                self.assertEqual(sim.overshoots, 0)

    def test_hypercar_control_grid_keeps_pace_after_rolling_start(self):
        sim = Simulation(12, 0, seed=42).step(round(450 / DT))
        self.assertTrue(np.all(sim.laps == 2))
        self.assertTrue(np.all((sim.last_lap >= 206) & (sim.last_lap <= 209)), sim.last_lap)
        self.assertEqual(sim.overshoots, 0)

    def test_clean_apex_transition_keeps_grip_at_race_pace(self):
        sim = Simulation(1, 0)
        sim.progress[0] = 12445
        sim.speed[0] = sim.integrated_speed[0] = 73
        sim.step()
        self.assertEqual(sim.lane_target[0], 2)
        self.assertEqual(sim.lane_transition_timer[0] - sim.lane_ticks[0], round(LINE_TRANSITION_GRACE / DT))
        for _ in range(35):
            sim.step()
            self.assertGreater(sim.speed[0], 72)
        self.assertEqual(sim.lane[0], 2)
        self.assertEqual(sim.overshoots, 0)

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
        sim = Simulation(1, 0)
        sim.progress[0] = 12200
        sim.speed[0] = 90
        braking = sim.parameters[0, 2] * mass_scalar(sim.progress[0] - sim.start[0])
        sim.step()
        self.assertEqual(sim.lane[0], -2)
        self.assertEqual(sim.lane_target[0], -3)
        self.assertLess(sim.lateral[0], -2)
        self.assertEqual(sim.warnings[0], 1)
        self.assertEqual(sim.overshoots, 1)
        self.assertAlmostEqual(sim.speed[0], (90 - braking * DT) * TRACTION_SCRUB)

    def test_an_overcommitted_pass_can_still_trigger_traction_loss(self):
        sim = Simulation(1, 0)
        sim.progress[0] = 8351
        sim.speed[0] = sim.integrated_speed[0] = 65
        sim._begin_lane_change(0, -1, sim._lane_masks(), passing=True)
        sim.step()
        self.assertEqual(sim.warnings[0], 1)
        self.assertEqual(sim.lane_target[0], -3)


if __name__ == "__main__":
    unittest.main()
