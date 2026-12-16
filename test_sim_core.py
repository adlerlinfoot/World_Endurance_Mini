"""Regression tests for the cyclic headway constraint and repeatable experiments."""

import unittest
from unittest.mock import patch

import numpy as np

from sim_core import (
    FCY_SPEED, PUNCTURE_SPEED, REPAIR_SECONDS, PaceMode, Problem,
    BRAKING_EFFICIENCY, CAR_LENGTH, CAR_WIDTH, CLASSES, CRASH_LENGTH, DT, LANE_LIMIT, LOOKAHEAD,
    MAX_LAT_RATE, MIN_HEADWAY, ON_TRACK_LIMIT, PIT_ENTRY, PIT_EXIT, PIT_EXIT_HOLD, PIT_LIMIT,
    PIT_MERGE_X, PIT_SPEED_LINE, REJOIN_ACCEL, REJOIN_ALIGNED_SLOPE, REJOIN_SPEED, LANE_WIDTH,
    SPIN_SECONDS, SPIN_SPEED,
    SEGMENTS, TRACK_LENGTH,
    TRACTION_SCRUB, TIRE_SERVICE_SECONDS, PitPhase, Simulation, apex_scalar, braking_target,
    lateral_overlap, mass_scalar, sector_at, thermal_grip, tire_scalar, wear_grip,
)


class SimulationTests(unittest.TestCase):
    def test_live_traffic_policies_change_an_approach_without_resetting(self):
        def approach(hypercar, gt3, distance=100, gap=60):
            sim = Simulation(1, 1, seed=42)
            sim.set_traffic_policies(hypercar, gt3)
            corner = next(segment for segment in SEGMENTS if segment.name == "Dunlop Chicane")
            sim.progress[:] = [corner.start - distance, corner.start - distance + gap]
            sim.x[:] = 0
            sim.speed[:] = sim.integrated_speed[:] = [40, 30]
            sim.step()
            self.assertEqual(sim.steps, 1)
            return sim

        greedy = approach("greedy", "hold_line")
        selective = approach("selective", "hold_line")
        yielding = approach("selective", "yield")
        self.assertEqual(greedy.pass_leader[0], 1)
        self.assertEqual(greedy.throttle[0], 1)
        self.assertEqual(selective.pass_leader[0], -1)
        self.assertEqual(selective.throttle[0], 0.65)
        self.assertLess(selective.speed[0], 40)
        self.assertEqual(selective.target_x[1], 0)
        self.assertEqual(yielding.target_x[1], 0.85)
        self.assertEqual(yielding.throttle[1], 0.85)
        self.assertEqual(approach("selective", "hold_line", gap=111).throttle[0], 1)
        self.assertEqual(approach("selective", "hold_line", distance=130).throttle[0], 1)
        self.assertEqual(approach("greedy", "hold_line", distance=-45, gap=30).pass_leader[0], 1)
        self.assertEqual(approach("selective", "hold_line", distance=-45, gap=30).pass_leader[0], -1)
        self.assertGreater(selective.selective_hold_to[0], selective.progress[0])
        self.assertEqual(approach("selective", "yield", gap=76).throttle[1], 1)
        yielding.reset(seed=42)
        self.assertEqual(yielding.snapshot()["gt3_policy"], "yield")

    def test_yield_detects_an_approaching_hypercar_across_the_timing_line(self):
        sim = Simulation(1, 1, seed=42, gt3_policy="yield")
        sim.progress[:] = [TRACK_LENGTH - 20, TRACK_LENGTH + 40]
        sim.x[:] = 0
        sim.speed[:] = sim.integrated_speed[:] = [50, 35]
        sim.step()
        self.assertEqual(sim.target_x[1], 0.85)
        self.assertEqual(sim.throttle[1], 0.85)

    def test_gap_spread_excludes_untimed_and_lapped_cars(self):
        sim = Simulation(4, 0, seed=42)
        sim.progress[:] = [2 * TRACK_LENGTH + 100, 2 * TRACK_LENGTH + 80, 2 * TRACK_LENGTH + 40, 120]
        sim.timed_from[:] = 0
        snapshot = sim.snapshot()
        self.assertEqual(snapshot["gap_sample_cars"], 3)
        self.assertEqual(snapshot["gap_std"], 10)
        self.assertEqual(snapshot["p1_p2_gap"], 20)
        sim.timed_from[2] = np.nan
        self.assertIsNone(sim.snapshot()["gap_std"])

    def assert_headway(self, sim):
        y = sim.progress % TRACK_LENGTH
        gaps = (y[:, None] - y[None, :]) % TRACK_LENGTH
        np.fill_diagonal(gaps, np.inf)
        self.assertFalse(np.any(lateral_overlap(sim.x) & (gaps < MIN_HEADWAY - 1e-9)))

    def test_maximum_grid_keeps_headway_through_start_finish(self):
        sim = Simulation(32, 62, seed=42)
        crossed = np.zeros(94, dtype=bool)
        for _ in range(5600):
            before = sim.progress % TRACK_LENGTH
            sim.step()
            crossed |= sim.progress % TRACK_LENGTH < before
            self.assert_headway(sim)
        self.assertTrue(np.any(crossed[:32]))
        self.assertTrue(np.any(crossed[32:]))

    def test_initial_and_reset_grids_are_double_file_with_hypercars_first(self):
        sim = Simulation(23, 0)
        hypercar_progress = sim.progress.copy()
        sim.set_gt3_count(30)
        np.testing.assert_array_equal(sim.progress[:23], hypercar_progress)
        for positions, x in ((sim.progress[:23], sim.x[:23]), (sim.progress[23:], sim.x[23:])):
            np.testing.assert_array_equal(x[::2], -0.45)
            np.testing.assert_array_equal(x[1::2], 0.45)
            np.testing.assert_array_equal(positions[1::2], positions[:len(positions) // 2 * 2:2])
            np.testing.assert_array_equal(np.diff(positions[::2]), -14.0)
        self.assertEqual(sim.progress[0], 0)
        self.assertEqual(sim.progress[22] - sim.progress[23], 120.0)
        np.testing.assert_array_equal(sim.speed, 33.3)
        self.assert_headway(sim)
        positions = sim.progress.copy()
        x = sim.x.copy()
        sim.step(30)
        np.testing.assert_array_equal(sim.x, x)
        self.assertEqual(sim.timed_from[0], 0)
        self.assertEqual(sim.timed_from[1], 0)
        sim.step(200).reset()
        np.testing.assert_array_equal(sim.progress, positions)

    def test_race_speed_builds_before_start_finish(self):
        sim = Simulation(1, 0, seed=42)
        sim.progress[0] = TRACK_LENGTH - 100
        sim.speed[0] = sim.integrated_speed[0] = 40.0
        sim.step(16)
        self.assertLess(sim.progress[0], TRACK_LENGTH)
        self.assertGreater(sim.speed[0], 44.0)

    def test_grid_release_does_not_wait_for_each_car_to_cross_the_line(self):
        sim = Simulation(6, 0, seed=42)
        positions = sim.x.copy()
        sim.step(round(0.7 / DT))
        self.assertLess(sim.progress[-1], 0.0)
        self.assertGreater(sim.speed[-1], 33.3)
        np.testing.assert_array_equal(sim.x, positions)

    def test_pit_exit_accelerates_during_the_merge(self):
        sim = Simulation(1, 0, seed=42)
        sim.progress[0] = TRACK_LENGTH + PIT_EXIT
        sim.pit_origin[0] = TRACK_LENGTH
        sim.pit_phase[0] = PitPhase.MERGE
        sim.x[0] = 1.6
        sim.speed[0] = sim.integrated_speed[0] = PIT_LIMIT
        sim.step()
        self.assertEqual(sim.pit_phase[0], PitPhase.MERGE)
        self.assertGreater(sim.speed[0], PIT_LIMIT)

    def test_steering_takes_fractional_steps_at_the_rate_limit(self):
        sim = Simulation(2, 0)
        sim.progress[:] = [500, 100]
        sim.x[:] = [-1, 1]
        sim.step()
        np.testing.assert_allclose(sim.x, [-1 + MAX_LAT_RATE * DT, 1 - MAX_LAT_RATE * DT])
        self.assertIsInstance(sim.snapshot()["cars"][0]["x"], float)
        self.assertAlmostEqual(sim.snapshot()["cars"][0]["vx"], MAX_LAT_RATE)
        sim.step(9)
        np.testing.assert_array_equal(sim.x, [0.0, 0.0])

    def test_lateral_boxes_use_the_continuous_overlap_threshold(self):
        self.assertAlmostEqual(CAR_LENGTH, 4.65)
        self.assertEqual(CAR_WIDTH, 2.1)
        self.assertEqual(LANE_LIMIT, 2.0)
        np.testing.assert_array_equal(lateral_overlap(np.array([0.0, 0.719, 0.72, 1.0]))[0],
                                      [True, True, False, False])

    def test_headway_vetoes_a_lateral_merge_across_start_finish(self):
        sim = Simulation(2, 0)
        sim.x[:] = [-0.5, 0.5]
        sim.target_x[:] = [0.5, -0.5]
        gaps = np.array([[np.inf, 4.0], [TRACK_LENGTH - 4.0, np.inf]])
        sim.x, _ = sim._steering_step(gaps)
        np.testing.assert_allclose(sim.x, [-0.39, 0.39])
        next_x, swept = sim._steering_step(gaps)
        np.testing.assert_array_equal(next_x, sim.x)
        self.assertFalse(swept[0, 1])

    def test_straight_pass_avoids_a_neighbor_in_the_rear_clearance_window(self):
        sim = Simulation(3, 0)
        sim.progress[:] = [400, 420, 391]
        sim.x[:] = [0.0, 0.0, -1.0]
        sim.speed[:] = sim.integrated_speed[:] = [55, 35, 55]
        sim.step()
        self.assertEqual(sim.target_x[0], 0.85)
        self.assertAlmostEqual(sim.x[0], MAX_LAT_RATE * DT)
        self.assertEqual(sim.pass_leader[0], 1)
        sim.step(65)
        self.assertGreater(sim.progress[0], sim.progress[1])
        self.assert_headway(sim)

    def test_drivers_can_pass_on_either_side_and_export_actual_tow(self):
        for side in (-1, 1):
            sim = Simulation(2, 0)
            sim.progress[:] = [400, 420]
            sim.x[:] = 0
            sim.speed[:] = sim.integrated_speed[:] = [55, 35]
            sim.driver_style[0, 1] = 0.6 * side
            sim.step()
            self.assertEqual(sim.target_x[0], side * 0.85)
            car = next(car for car in sim.snapshot()["cars"] if car["id"] == "HY-1")
            self.assertEqual(car["sigma_air"], 1.04)
            sim.step(85)
            self.assertGreater(sim.progress[0], sim.progress[1])
            self.assert_headway(sim)

    def test_occupied_lanes_make_the_follower_yield_at_leader_speed_minus_half(self):
        sim = Simulation(4, 0, seed=42)
        sim.progress[:] = [3000, 3030, 2991, 3014]
        sim.x[:] = [0, 0, -0.85, 0.85]
        sim.speed[:] = sim.integrated_speed[:] = [49.8, 49, 50, 50]
        sim.step()
        self.assertEqual(sim.pass_leader[0], -1)
        self.assertEqual(sim.x[0], 0)
        self.assertAlmostEqual(sim.speed[0], 48.5)

    def test_two_drivers_do_not_reserve_the_same_passing_lane(self):
        sim = Simulation(4, 0, seed=42)
        sim.progress[:] = [3000, 3000, 3025, 3025]
        sim.x[:] = [-1.0, -0.25, -1.0, -0.25]
        sim.speed[:] = [55, 55, 47, 47]
        sim.driver_style[:2, 1] = 0.65
        y = sim.progress % TRACK_LENGTH
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, np.inf)
        segment = np.searchsorted([s.end for s in SEGMENTS], y, side="right")
        sim._plan_steering(y, segment, gaps, np.full(4, 80), np.ones(4, dtype=bool), np.zeros(4, dtype=bool))
        self.assertEqual(np.count_nonzero((sim.pass_leader[:2] >= 0) & (sim.target_x[:2] == 0.85)), 1)

    def test_slipstream_commands_a_pass_before_headway_braking(self):
        for flank_distance, can_pass in ((90, True), (9, False)):
            with self.subTest(can_pass=can_pass):
                sim = Simulation(4, 0)
                sim.progress[:] = 3000 + np.array([0, 17, flank_distance, flank_distance])
                sim.x[:] = [0, 0, -0.85, 0.85]
                sim.speed[:] = sim.integrated_speed[:] = [55, 49, 55, 55]
                sim.step()
                if can_pass:
                    self.assertEqual(abs(sim.target_x[0]), 0.85)
                    self.assertEqual(sim.pass_leader[0], 1)
                    self.assertGreater(sim.speed[0], 55)
                else:
                    self.assertEqual(sim.pass_leader[0], -1)
                    self.assertLess(sim.speed[0], 55)
                self.assert_headway(sim)

    def test_identical_toyotas_pass_on_the_mulsanne(self):
        sim = Simulation(10, 0)
        field = [sim.entries.index(next(entry for entry in sim.entries if entry.number == number))
                 for number in ("7", "8")]
        trial = Simulation(2, 0)
        trial.entries = [sim.entries[i] for i in field]
        for array in ("parameters", "driver_style", "archetype_factors", "ballast_kg", "pace"):
            values = getattr(sim, array)
            getattr(trial, array)[:] = values[field[0]]
        trial.progress[:] = [2100, 2120]
        trial.x[:] = 0
        trial.speed[:] = trial.integrated_speed[:] = 85
        trial.step()
        self.assertEqual(trial.pass_leader[0], 1)
        for _ in range(380):
            trial.step()
            self.assert_headway(trial)
            if trial.progress[0] > trial.progress[1] + MIN_HEADWAY:
                break
        self.assertGreater(trial.progress[0], trial.progress[1] + MIN_HEADWAY)
        self.assertLess(trial.progress[0], 4030)

    def test_cosine_apex_and_surface_geometry(self):
        hairpin = next(s for s in SEGMENTS if s.name == "Mulsanne Corner Hairpin")
        span = hairpin.end - hairpin.start
        sample = hairpin.start + span * np.array([0.35, 0.57, 0.79])
        np.testing.assert_allclose(sector_at(sample)[1], [-0.65, 0.125, 0.9], atol=1e-12)
        _, line = sector_at(np.array([9860, 10170]))
        self.assertLess(line[0], -0.7)
        self.assertGreater(line[1], 0.6)
        boundaries = np.array([s.start for s in SEGMENTS])
        _, before = sector_at(boundaries - 1e-4)
        _, after = sector_at(boundaries + 1e-4)
        np.testing.assert_allclose(before, after, atol=1e-6)
        np.testing.assert_allclose(
            apex_scalar(np.array([-1.15, 1.151, 0.5, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), True),
            [0.74, 0.52, 0.935, 0.87],
        )

    def test_braking_uses_exact_corner_distance_and_efficiency(self):
        self.assertEqual(LOOKAHEAD, 175)
        self.assertEqual((CLASSES["HY"].acceleration, CLASSES["HY"].braking), (10.5, 28))
        self.assertEqual((CLASSES["GT3"].acceleration, CLASSES["GT3"].braking), (7.2, 19.5))
        hairpin = next(s for s in SEGMENTS if s.name == "Mulsanne Corner Hairpin")
        y = hairpin.start - np.array([190.0, 182.0, 140.0])
        speed = np.array([95.0, 105.0, 95.0])
        cap = braking_target(y, speed, np.full(3, 27.5), np.full(3, 28.0))
        self.assertTrue(np.isinf(cap[0]))
        expected = np.sqrt(27.5 * 62 + 2 * BRAKING_EFFICIENCY * 28 * (hairpin.start - y[1:] - speed[1:] * DT))
        np.testing.assert_allclose(cap[1:], expected)

    def test_ballast_defaults_cap_and_grid_lifecycle(self):
        sim = Simulation(9, 8)
        expected = [0, 15, 30, 10, 20, 5, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 20]
        np.testing.assert_array_equal(sim.ballast_kg, expected)
        self.assertEqual(sim.adjust_ballast("HY-3"), 40)
        self.assertEqual(sim.adjust_ballast("HY-3"), 45)
        self.assertEqual(sim.adjust_ballast("HY-3"), 45)
        self.assertEqual(sim.adjust_ballast("HY-3", reset=True), 0)
        sim.step()
        sim.set_gt3_count(1)
        sim.set_gt3_count(8)
        expected[2] = 0
        np.testing.assert_array_equal(sim.ballast_kg, expected)
        car = next(car for car in sim.snapshot()["cars"] if car["id"] == "HY-3")
        self.assertEqual(car["ballast_kg"], 0)
        sim.reset()
        self.assertEqual(sim.ballast_kg[2], 30)

    def test_ballast_scales_acceleration_braking_grip_and_lap_wear(self):
        for counts, base_mass, car_id in (((1, 0), 1030, "HY-1"), ((0, 1), 1300, "GT3-1")):
            inertia = base_mass / (base_mass + 45)
            for station, speed in ((3100, 40), (4020, 75)):
                changes, inputs = [], []
                for loaded in (False, True):
                    sim = Simulation(*counts, seed=42)
                    if loaded:
                        for _ in range(5):
                            sim.adjust_ballast(car_id)
                    sim.progress[0] = station
                    sim.speed[0] = sim.integrated_speed[0] = speed
                    with patch("sim_core.braking_target", wraps=braking_target) as envelope:
                        sim.step()
                    changes.append(sim.speed[0] - speed)
                    inputs.append(envelope.call_args.args[2:4])
                self.assertAlmostEqual(changes[1], changes[0] * inertia)
                self.assertAlmostEqual(inputs[1][0][0], inputs[0][0][0] * inertia**0.45)
                self.assertAlmostEqual(inputs[1][1][0], inputs[0][1][0] * inertia)
            sim = Simulation(*counts)
            sim._update_stints(np.array([100.0]), np.array([False]), np.array([np.inf]), np.array([30.0]))
            unladen = sim.tire_wear[0]
            sim.tire_wear[0] = 0
            for _ in range(5):
                sim.adjust_ballast(car_id)
            sim._update_stints(np.array([100.0]), np.array([False]), np.array([np.inf]), np.array([30.0]))
            self.assertAlmostEqual(sim.tire_wear[0], unladen * 1.1125)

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
        self.assertTrue(np.all((sim.last_lap >= 206) & (sim.last_lap <= 209.5)), sim.last_lap)
        self.assertEqual(sim.overshoots, 0)

    def test_clean_apex_transition_keeps_grip_at_race_pace(self):
        sim = Simulation(1, 0)
        sim.progress[0] = 12445
        sim.x[0] = sector_at(sim.progress[0])[1]
        sim.speed[0] = sim.integrated_speed[0] = 73
        for _ in range(165):
            before = sim.x[0]
            sim.step()
            self.assertGreater(sim.speed[0], 72)
            self.assertLessEqual(abs(sim.x[0] - before), MAX_LAT_RATE * DT + 1e-9)
            self.assertAlmostEqual(sim.x[0], sector_at(sim.progress[0])[1], delta=0.02)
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
        self.assertEqual(mixed["leader_id"], control["leader_id"])
        self.assert_headway(sim)

    def test_overall_leader_follows_race_progress_across_the_finish_line(self):
        sim = Simulation(2, 1)
        sim.progress[:] = [TRACK_LENGTH + 3, TRACK_LENGTH - 1, TRACK_LENGTH + 5]
        self.assertEqual(sim.snapshot()["leader_id"], "GT3-1")
        sim.progress[0] += 4
        self.assertEqual(sim.snapshot()["leader_id"], "HY-1")

    def test_seeded_replay(self):
        one = Simulation(seed=11)
        two = Simulation(seed=11)
        for sim in (one, two):
            sim.step(150)
            sim.set_gt3_count(20)
            sim.step(300)
        self.assertEqual(one.snapshot(), two.snapshot())

    def test_reset_draws_entropy_unless_seed_is_explicit(self):
        with patch("sim_core.os.urandom", side_effect=[b"\0\0\0\x11", b"\0\0\0\x22"]) as entropy:
            sim = Simulation(2, 1)
            self.assertEqual(sim.snapshot()["seed"], 17)
            sim.reset()
            self.assertEqual(sim.active_seed, 34)
            sim.reset(seed=17)
            self.assertEqual(sim.active_seed, 17)
            self.assertEqual(entropy.call_count, 2)
        control = Simulation(2, 1, seed=17)
        np.testing.assert_array_equal(sim.launch_delay, control.launch_delay)
        np.testing.assert_array_equal(sim.lap_jitter, control.lap_jitter)

    def test_over_limit_in_porsche_curves_scrubs_and_pushes_outward(self):
        sim = Simulation(1, 0)
        sim.progress[0] = 12200
        sim.x[0] = start_x = sector_at(sim.progress[0])[1]
        sim.speed[0] = 90
        braking = sim.parameters[0, 2] * mass_scalar(sim.fuel_frac[0]) * tire_scalar(88, 0)
        sim.step()
        self.assertAlmostEqual(sim.x[0], start_x - MAX_LAT_RATE * DT)
        self.assertAlmostEqual(sim.target_x[0], start_x - 1)
        self.assertEqual(sim.warnings[0], 1)
        self.assertEqual(sim.overshoots, 1)
        self.assertAlmostEqual(sim.speed[0], (90 - braking * DT) * TRACTION_SCRUB)
        self.assertGreater(sim.snapshot()["cars"][0]["decel"], 5)

    def test_an_overcommitted_pass_can_still_trigger_traction_loss(self):
        sim = Simulation(2, 0)
        hairpin = next(s for s in SEGMENTS if s.name == "Mulsanne Corner Hairpin")
        sim.progress[:] = [hairpin.start + 1, hairpin.start + 15]
        sim.speed[0] = sim.integrated_speed[0] = 65
        sim.x[0] = -0.5
        sim.pass_leader[0] = 1
        sim.step()
        self.assertEqual(sim.warnings[0], 1)
        self.assertEqual(sim.target_x[0], -1.5)

    def test_soft_grip_and_stint_speed(self):
        np.testing.assert_allclose(thermal_grip([45, 65, 85, 102, 107, 112, 120]),
                                   [0.86, 0.93, 1.0, 1.0, 0.955, 0.91, 0.91])
        self.assertAlmostEqual(tire_scalar(88, 0), 1.035)
        self.assertAlmostEqual(wear_grip(1), 1 - 0.14 - 0.28 * 0.28**2)
        self.assertEqual(wear_grip(3), 0.35)
        normal = Simulation(1, 1)
        fast = Simulation(1, 1, stint_speed=4)
        for race in (normal, fast):
            race.speed[:] = 50
            race._update_stints(np.array([2.5, 2.5]), np.array([True, False]),
                                np.array([100.0, np.inf]), np.array([26.0, 19.0]))
        np.testing.assert_allclose(1 - fast.fuel_frac, 4 * (1 - normal.fuel_frac))
        np.testing.assert_allclose(fast.tire_wear, 4 * normal.tire_wear)
        np.testing.assert_array_equal(fast.tire_temp, normal.tire_temp)
        self.assertGreater(normal.tire_temp[0], 88)
        self.assertLess(normal.tire_temp[1], 88)
        self.assertGreater(normal.tire_wear[0], normal.tire_wear[1])

    def test_stall_assignments_and_undercut_thresholds(self):
        full = Simulation(32, 62)
        self.assertEqual(len(set(full.pit_box)), 94)
        np.testing.assert_array_equal(full.pit_box[:33], np.arange(40, 361, 10))
        sim = Simulation(4, 0)
        sim.progress[:] = [500, 600, 700, 800]
        sim.fuel_frac[:] = [0.19, 0.19, 1.0, 0.05]
        sim.tire_wear[2] = 0.75
        sim.traffic_mem[:] = [0.51, 0.50, 0.80, 0.0]
        sim.step()
        np.testing.assert_array_equal(sim.pit_armed, [True, False, True, True])
        sim.traffic_mem[:] = 0
        sim.step()
        self.assertTrue(sim.pit_armed[0])

    def test_pit_limiter_sequential_service_and_cold_out_lap(self):
        totals = []
        for wear in (0.35, 0.60):
            sim = Simulation(1, 0, seed=42)
            sim.progress[0] = PIT_ENTRY - 1
            sim.speed[0] = sim.integrated_speed[0] = 67
            sim.fuel_frac[0], sim.traffic_mem[0], sim.tire_wear[0] = 0.12, 0.80, wear
            seen = set()
            for _ in range(round(100 / DT)):
                sim.step()
                phase = sim.pit_phase[0]
                y = sim.progress[0] % TRACK_LENGTH
                if phase in (PitPhase.TO_BOX, PitPhase.EXIT):
                    self.assertLessEqual(sim.speed[0], PIT_LIMIT)
                if phase == PitPhase.TO_BOX and phase not in seen:
                    self.assertEqual(y, PIT_SPEED_LINE)
                    self.assertGreater(sim.x[0], ON_TRACK_LIMIT)
                if phase == PitPhase.SERVICE:
                    self.assertEqual(y, sim.pit_box[0])
                    self.assertEqual(sim.speed[0], 0)
                    self.assertLess(sim.fuel_frac[0], 0.12)
                    self.assertTrue(sim.tire_wear[0] >= wear)
                    if phase not in seen:
                        totals.append(sim.pit_total[0])
                if phase == PitPhase.EXIT and phase not in seen:
                    self.assertGreater(sim.fuel_frac[0], 0.999)
                    if wear > 0.42:
                        self.assertAlmostEqual(sim.tire_temp[0], 45, places=3)
                        self.assertLess(sim.tire_wear[0], 0.001)
                    else:
                        self.assertGreater(sim.tire_temp[0], 80)
                        self.assertGreater(sim.tire_wear[0], wear)
                if phase == PitPhase.MERGE and phase not in seen:
                    self.assertEqual(y, PIT_EXIT)
                seen.add(phase)
                if phase == PitPhase.RACE and sim.pit_stops[0] == 1:
                    break
            self.assertIn(PitPhase.MERGE, seen)
            self.assertEqual(sim.pit_phase[0], PitPhase.RACE)
            self.assertEqual(sim.pit_stops[0], 1)
            self.assertEqual(sim.x[0], PIT_MERGE_X)
            hold_end = TRACK_LENGTH + PIT_EXIT + PIT_EXIT_HOLD
            while sim.progress[0] < hold_end:
                sim.step()
                self.assertEqual(sim.x[0], PIT_MERGE_X)
            self.assertGreater(sim.speed[0], PIT_LIMIT)
            sim.step()
            self.assertLess(sim.x[0], PIT_MERGE_X)
        self.assertAlmostEqual(totals[1] - totals[0], TIRE_SERVICE_SECONDS)

    def test_pit_release_waits_for_gap(self):
        sim = Simulation(2, 0)
        sim.progress[:] = TRACK_LENGTH + np.array([40, 36])
        sim.pit_phase[:] = [PitPhase.WAIT, PitPhase.TO_BOX]
        sim._prepare_pits(np.array([40, 36]), np.array([[np.inf, TRACK_LENGTH - 4], [4, np.inf]]))
        self.assertEqual(sim.pit_phase[0], PitPhase.WAIT)
        sim._prepare_pits(np.array([40, 20]), np.array([[np.inf, TRACK_LENGTH - 20], [20, np.inf]]))
        self.assertEqual(sim.pit_phase[0], PitPhase.EXIT)


class RaceIncidentTests(unittest.TestCase):
    class FixedRandom:
        def __init__(self, value):
            self.value = value

        def random(self):
            return self.value

    def test_manufacturer_liveries_and_variation(self):
        from sim_core import ARCHETYPES

        full = Simulation(24, 10)
        by_number = {entry.number: (i, entry) for i, entry in enumerate(full.entries)}
        for numbers in (("7", "8"), ("15", "20"), ("50", "51", "83"), ("12", "38", "101"),
                        ("35", "36"), ("007", "009"), ("93", "94"), ("17", "19")):
            for number in numbers:
                i, entry = by_number[number]
                spec = ARCHETYPES[entry.model]
                np.testing.assert_allclose(full.archetype_factors[i], [spec.launch, spec.wear, spec.hazard])
                self.assertAlmostEqual(full.parameters[i, 0], CLASSES["HY"].top_speed * spec.top_speed, delta=0.29)
        self.assertLess(full.archetype_factors[by_number["8"][0], 2], full.archetype_factors[by_number["19"][0], 2])
        for number in ("85", "21", "33", "27", "31"):
            self.assertIn(by_number[number][1].model, ARCHETYPES)

    def test_pace_modes_and_fuel_stretch(self):
        sim = Simulation(2, 1)
        sim.progress[:] = [500, 540, 1480]
        sim.x[:] = 0
        sim.step()
        self.assertEqual(sim.pace_mode[0], PaceMode.PUSH)

        corner = next(s for s in SEGMENTS if s.name == "Mulsanne Corner Hairpin")
        sim.progress[:] = [corner.start + 15, 1000, corner.start + 31]
        sim.x[:] = 0
        sim.step()
        self.assertEqual(sim.pace_mode[0], PaceMode.SAVE)

        solo = Simulation(1, 0)
        solo.progress[0] = PIT_ENTRY - 280
        solo.fuel_frac[0] = 0.067
        solo.step()
        self.assertEqual(solo.pace_mode[0], PaceMode.SAVE)
        self.assertAlmostEqual(solo.stretch_until[0], PIT_ENTRY + TRACK_LENGTH)
        self.assertFalse(solo.pit_armed[0])
        solo.progress[0] = TRACK_LENGTH + PIT_ENTRY
        solo.step()
        self.assertEqual(solo.pit_phase[0], PitPhase.ENTRY)
        self.assertEqual(solo.pace_mode[0], PaceMode.PUSH)

    def test_gap_building_lifts_when_both_passing_lanes_are_blocked(self):
        chicane = next(s for s in SEGMENTS if s.name.startswith("Forza"))
        observed = []
        for distance in (930, 105):
            sim = Simulation(4, 0)
            sim.progress[:] = chicane.start - distance + np.array([0, 44, 12, 12])
            sim.x[:] = sim.target_x[:] = [0, 0, -1, 1]
            sim.speed[:] = sim.integrated_speed[:] = [55, 49, 55, 55]
            sim.step()
            self.assertEqual(sim.pass_leader[0], -1)
            observed.append(sim.speed[0])
        self.assertGreater(observed[0], 55)
        self.assertLess(observed[1], 55)

    def test_pace_changes_fuel_and_wear_by_the_specified_multipliers(self):
        sim = Simulation(3, 0)
        sim.pace_mode[:] = [PaceMode.STANDARD, PaceMode.PUSH, PaceMode.SAVE]
        sim._update_stints(np.full(3, 10.), np.zeros(3, dtype=bool), np.full(3, np.inf), np.full(3, 30.))
        ratios = np.array([1.0, 1.22, 0.82])
        fuel = (1 - sim.fuel_frac) / sim.fuel_per_m
        wear = sim.tire_wear / (sim.archetype_factors[:, 1] * (1 + 0.0025 * sim.ballast_kg))
        np.testing.assert_allclose(fuel / fuel[0], ratios)
        np.testing.assert_allclose(wear / wear[0], ratios)

    def test_demo_problem_targets_each_chosen_fault_with_random_events_off(self):
        sim = Simulation(4, 1)
        faults = [Problem.PUNCTURE, Problem.HYBRID_RESET, Problem.BRAKE_FADE, Problem.TERMINAL_DNF]
        for i, fault in enumerate(faults, start=1):
            entry = sim.trigger_problem(f"HY-{i}", fault)
            self.assertEqual(entry.id, f"HY-{i}")
        self.assertFalse(sim.problems_enabled)
        np.testing.assert_array_equal(sim.problem, [*faults, Problem.NONE])
        self.assertEqual(len(sim.incidents), 4)
        for car_id, message in (("HY-1", "already"), ("HY-4", "retired"), ("HY-24", "no longer")):
            with self.assertRaisesRegex(ValueError, message):
                sim.trigger_problem(car_id, Problem.BRAKE_FADE)
        self.assertEqual(len(sim.incidents), 4)

    def test_seeded_poisson_events_respect_the_mechanical_toggle(self):
        enabled = [Simulation(4, 0, seed=42, problems_enabled=True) for _ in range(2)]
        disabled = Simulation(4, 0, seed=42)
        with patch("sim_core.MECHANICAL_RATE", 1000):
            for sim in (*enabled, disabled):
                sim.progress += 600
                sim.step()
        self.assertEqual(enabled[0].snapshot(), enabled[1].snapshot())
        self.assertEqual(len(enabled[0].incidents), 4)
        self.assertFalse(disabled.incidents)

    def test_mechanical_puncture_forces_tires_and_adds_repairs(self):
        sim = Simulation(1, 0)
        sim.progress[0] = PIT_ENTRY + 2
        sim.speed[0] = sim.integrated_speed[0] = 75
        sim.repair[0] = True
        sim._mechanical_event(0, Problem.PUNCTURE)
        sim.step()
        self.assertLessEqual(sim.speed[0], PUNCTURE_SPEED)
        self.assertEqual(sim.pit_phase[0], PitPhase.ENTRY)
        for _ in range(round(90 / DT)):
            sim.step()
            if sim.pit_phase[0] == PitPhase.SERVICE:
                break
        self.assertEqual(sim.pit_phase[0], PitPhase.SERVICE)
        self.assertTrue(sim.pit_fresh_tires[0])
        self.assertGreater(sim.pit_total[0], REPAIR_SECONDS + TIRE_SERVICE_SECONDS - 1)
        sim.step(round(45 / DT))
        self.assertEqual(sim.problem[0], Problem.NONE)
        self.assertFalse(sim.repair[0])
        self.assertEqual(sim.pit_stops[0], 1)

    def test_hybrid_reset_and_brake_fade_clear(self):
        normal, affected = Simulation(1, 0, seed=42), Simulation(1, 0, seed=42)
        for sim in (normal, affected):
            sim.progress[0] = 380
            sim.speed[0] = sim.integrated_speed[0] = 35
        affected._mechanical_event(0, Problem.HYBRID_RESET)
        normal.step()
        affected.step()
        self.assertAlmostEqual(affected.speed[0] - 35, (normal.speed[0] - 35) * 0.75)
        affected.step(round(18 / DT))
        self.assertEqual(affected.problem[0], Problem.NONE)

        sim = Simulation(1, 0)
        corner = next(s for s in SEGMENTS if s.name == "Dunlop Chicane")
        sim.progress[0] = corner.start - 1
        sim.speed[0] = sim.integrated_speed[0] = 45
        sim._mechanical_event(0, Problem.BRAKE_FADE)
        sim.step(3)
        self.assertGreater(sim.tire_temp[0], 110)
        self.assertEqual(sim.runoff_x[0], 1.85)
        sim.step(round(3 / DT))
        self.assertEqual(sim.problem[0], Problem.NONE)

    def test_terminal_failure_excludes_leader_and_expires_local_yellow(self):
        sim = Simulation(2, 0)
        sim.progress[:] = [1150, 1100]
        sim.speed[:] = sim.integrated_speed[:] = 52
        sim._mechanical_event(0, Problem.TERMINAL_DNF)
        sim.step()
        self.assertGreater(sim.speed[1], FCY_SPEED)
        self.assertLess(sim.speed[1], 52)
        self.assertEqual(sim.snapshot()["leader_id"], "HY-2")
        self.assertEqual(sim.snapshot()["local_yellows"][0]["y"], 1150)
        sim.step(round(12 / DT))
        self.assertEqual(sim.x[0], -1.95)
        self.assertEqual(sim.speed[0], 0)
        self.assertFalse(sim.snapshot()["local_yellows"])

    def test_fcy_brakes_with_normal_deceleration_and_preserves_distance(self):
        sim = Simulation(2, 0, seed=42)
        sim.progress[:] = [3000, 3200]
        sim.speed[:] = sim.integrated_speed[:] = [70, 66]
        sim._deploy_fcy(25, 0, "Test")
        before = sim.progress.copy()
        sim.step()
        self.assertTrue(np.all(sim.speed > FCY_SPEED))
        self.assertTrue(np.all((np.array([70, 66]) - sim.speed) / DT < 30))
        self.assertTrue(np.all(sim.decel > 0))
        np.testing.assert_allclose(sim.progress - before, 0.5 * (np.array([70, 66]) + sim.speed) * DT)
        sim.step(round(4 / DT))
        np.testing.assert_allclose(sim.speed, FCY_SPEED)

    def test_fcy_from_an_impact_does_not_snap_an_uninvolved_car(self):
        sim = Simulation(3, 0, seed=42, crashes_enabled=True)
        sim.progress[:] = [600, 606, 3000]
        sim.x[:] = 0
        sim.speed[:] = sim.integrated_speed[:] = [89, 34, 70]
        sim.impact_rng = self.FixedRandom(0.55)
        sim.step()
        self.assertGreater(sim.fcy_until, sim.time)
        self.assertGreater(sim.speed[2], FCY_SPEED)
        self.assertGreater(sim.decel[2], 0)
        self.assertLess(sim.decel[2], 30)
        self.assertGreater(sim.progress[2] - 3000, 3)

    def test_fcy_debounces_and_waits_45_seconds_after_green(self):
        sim = Simulation(2, 0, seed=42)
        self.assertTrue(sim._deploy_fcy(10, 0, "First incident"))
        sim.steps = round(5 / DT)
        self.assertFalse(sim._deploy_fcy(35, 1, "Duplicate"))
        self.assertEqual(sim.fcy_until, 10)
        sim.steps = round(10 / DT)
        sim._update_incidents()
        sim.steps = round(55 / DT) - 1
        self.assertFalse(sim._deploy_fcy(25, 1, "During cooldown"))
        sim.steps += 1
        self.assertTrue(sim._deploy_fcy(25, 1, "After cooldown"))
        self.assertEqual([event["kind"] for event in sim.incidents], ["fcy", "green", "fcy"])

    def test_spin_only_triggers_fcy_if_it_stays_on_the_racing_line(self):
        sim = Simulation(2, 0, seed=42)
        sim.rejoin_pending[:] = True
        sim.spin_until[:] = 1
        sim.x[:] = [0.8, 0.7]
        sim.speed[:] = 0
        sim.steps = round(1 / DT)
        sim._update_incidents()
        sim.steps = round(3 / DT) - 1
        sim._update_incidents()
        self.assertEqual(sim.fcy_until, -np.inf)
        sim.steps += 1
        sim._update_incidents()
        self.assertEqual(sim.fcy_until, 28)
        np.testing.assert_array_equal(sim.spin_fcy_reported, [False, True])

    def test_first_25_seconds_can_downgrade_a_spin_to_a_gentle_rub(self):
        for time, result in ((24.95, "rub"), (25, "spin")):
            sim = Simulation(2, 0, seed=42, crashes_enabled=True)
            sim.steps = round(time / DT)
            sim.x[:] = 0
            sim.impact_rng = self.FixedRandom(0.6)
            speeds = np.array([50.0, 35.0])
            sim._impact(0, 1, 26, speeds)
            self.assertEqual(sim.incidents[-1]["kind"], result)
            if result == "rub":
                np.testing.assert_allclose(sim.rub_x, [-0.15, 0.15])
                np.testing.assert_allclose(speeds, [49.25, 34.475])

    def test_opening_headway_does_not_count_a_rejected_trajectory_as_contact(self):
        sim = Simulation(2, 0, seed=42, crashes_enabled=True)
        sim.progress[:] = [3000, 3000 + MIN_HEADWAY + 0.2]
        sim.x[:] = 0.0
        sim.speed[:] = sim.integrated_speed[:] = [90, 10]
        sim.impact_rng = self.FixedRandom(0.99)
        sim.step()
        self.assertFalse(sim.incidents)
        self.assertGreaterEqual(sim.progress[1] - sim.progress[0], MIN_HEADWAY)

    def test_cars_in_the_same_runoff_rejoin_in_order(self):
        sim = Simulation(2, 0, seed=42)
        sim.progress[:] = [3000, 2985.7]
        sim.x[:] = sim.runoff_x[:] = 1.85
        sim.speed[:] = sim.integrated_speed[:] = REJOIN_SPEED
        sim.rejoin_pending[:] = True
        sim.step()
        self.assertTrue(sim.rejoin_merging[0])
        self.assertLess(sim.x[0], 1.85)
        self.assertFalse(sim.rejoin_merging[1])
        self.assertEqual(sim.x[1], 1.85)
        sim.step(round(8 / DT))
        self.assertFalse(np.any(sim.rejoin_pending))

    def test_crash_detection_respects_switch_and_cooldown(self):
        for enabled in (False, True):
            sim = Simulation(2, 0, crashes_enabled=enabled)
            sim.progress[:] = [12000, 12005]
            sim.x[:] = 0
            sim.speed[:] = sim.integrated_speed[:] = 55
            sim.impact_rng = self.FixedRandom(0.2)
            sim.step(2)
            self.assertEqual(len(sim.incidents), int(enabled))
            if enabled:
                self.assertEqual(sim.incidents[-1]["kind"], "rub")
                np.testing.assert_allclose(sim.aero, 0.96)
                self.assertEqual(sim.impact_until[0, 1], 8.0)

    @staticmethod
    def check_contacts(sim, next_x=None):
        y = sim.progress % TRACK_LENGTH
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, np.inf)
        sim._check_crashes(gaps, sim.x if next_x is None else next_x,
                           np.zeros(len(y)), sim.speed.copy(), sim.speed)

    def test_impact_cooldown_is_per_pair_and_contact_must_end(self):
        sim = Simulation(3, 0, crashes_enabled=True)
        sim.x[:] = 0
        sim.impact_rng = self.FixedRandom(0.2)
        sim.progress[:] = [3000, 3006, 3100]
        self.check_contacts(sim)
        sim.steps = round(1 / DT)
        sim.progress[:] = [3000, 3100, 3006]
        self.check_contacts(sim)
        self.assertEqual(len(sim.incidents), 2)
        self.assertEqual(sim.impact_until[0, 1], 8.0)
        self.assertEqual(sim.impact_until[0, 2], 9.0)

        sim.steps = round(8 / DT) - 1
        sim.progress[:] = [3000, 3006, 3100]
        self.check_contacts(sim)
        self.assertEqual(len(sim.incidents), 2)
        sim.steps += 1
        self.check_contacts(sim)
        self.assertEqual(len(sim.incidents), 3)
        sim.steps += round(9 / DT)
        self.check_contacts(sim)
        self.assertEqual(len(sim.incidents), 3)

    def test_side_contact_nudges_without_triggering_a_spin(self):
        sim = Simulation(2, 0, seed=42, crashes_enabled=True)
        sim.impact_rng = self.FixedRandom(0.99)
        sim.progress[:] = [3000, 3004]
        sim.x[:] = [-0.43, 0.43]
        sim.speed[:] = sim.integrated_speed[:] = [85, 45]
        self.check_contacts(sim, np.array([-0.38, 0.38]))

        self.assertEqual([event["kind"] for event in sim.incidents], ["rub"])
        np.testing.assert_allclose(sim.rub_x, [-0.58, 0.58])
        self.assertFalse(np.any(sim.rejoin_pending | sim.repair | sim.retired))
        self.assertEqual(sim.fcy_until, -np.inf)
        np.testing.assert_array_equal(sim.damage_grip, [1, 1])
        sim.step()
        self.assertLess(sim.x[0], -0.43)
        self.assertGreater(sim.x[1], 0.43)
        self.assertLess(np.max(np.abs(sim.x - [-0.43, 0.43])), 0.04)

    def test_spin_rejoin_waits_for_closing_traffic_across_start_finish(self):
        sim = Simulation(3, 0, crashes_enabled=True)
        sim.impact_rng = self.FixedRandom(0.0)
        sim._impact(0, 1, 32, sim.speed.copy())
        sim.steps = round(8.0 / DT)
        sim.progress[:] = [TRACK_LENGTH + 7, TRACK_LENGTH + 180, TRACK_LENGTH - 30]
        sim.x[:] = [-1.75, 1.75, -0.94]
        sim.speed[:] = sim.integrated_speed[:] = [REJOIN_SPEED, REJOIN_SPEED, 65]
        sim.step()
        self.assertEqual(sim.x[0], -1.75)
        self.assertGreater(sim.progress[0], TRACK_LENGTH + 7)
        car = next(car for car in sim.snapshot()["cars"] if car["id"] == "HY-1")
        self.assertEqual(car["rejoin_state"], "waiting")
        self.assertEqual(sim.no_collision_until[0], -np.inf)

        sim.progress[2] = sim.progress[0] + 100
        time = sim.time
        before = sim.progress[0]
        sim.step()
        self.assertGreater(sim.x[0], -1.75)
        self.assertGreater(sim.progress[0], before)
        self.assertTrue(sim.rejoin_pending[0] and sim.rejoin_merging[0])
        self.assertAlmostEqual(sim.no_collision_until[0], time + 4)

        for _ in range(round(4 / DT)):
            if not sim.rejoin_pending[0]:
                break
            old_x, old_y = sim.x[0], sim.progress[0]
            sim.step()
            if sim.x[0] != old_x:
                self.assertGreater(sim.progress[0], old_y)
        self.assertAlmostEqual(sim.x[0], -1.0)
        self.assertFalse(sim.rejoin_pending[0])
        self.assertEqual([incident["kind"] for incident in sim.incidents], ["spin"])

    def test_stopped_recovery_starts_rolling_before_turning(self):
        sim = Simulation(2, 0, seed=42, crashes_enabled=True)
        sim.impact_rng = self.FixedRandom(0.0)
        sim._impact(0, 1, 32, sim.speed.copy())
        sim.steps = round(5 / DT)
        sim.progress[:] = [3000, 3200]
        sim.x[:] = [-1.75, 1.75]
        sim.speed[:] = sim.integrated_speed[:] = 0

        sim.step()
        self.assertEqual(sim.x[0], -1.75)
        self.assertGreater(sim.progress[0], 3000)
        sim.step()
        self.assertGreater(sim.x[0], -1.75)
        for _ in range(round(15 / DT)):
            old_x, old_y, old_speed = sim.x[0], sim.progress[0], sim.speed[0]
            sim.step()
            self.assertLessEqual(sim.speed[0], REJOIN_SPEED)
            self.assertLessEqual(sim.speed[0] - old_speed, REJOIN_ACCEL * DT + 1e-9)
            if not sim.rejoin_pending[0]:
                self.assertLessEqual(abs(sim.x[0] - old_x) * LANE_WIDTH,
                                     (sim.progress[0] - old_y) * REJOIN_ALIGNED_SLOPE + 1e-9)
                break
        self.assertFalse(sim.rejoin_pending[0])
        self.assertAlmostEqual(sim.x[0], -1.0)

    def test_recovery_reverses_around_a_blocker_and_preserves_lap_count(self):
        sim = Simulation(3, 0, seed=42, crashes_enabled=True)
        sim.progress[:] = [TRACK_LENGTH + 2, TRACK_LENGTH + 11, TRACK_LENGTH - 6]
        sim.x[:] = [1.85, 1.95, 1.95]
        sim.speed[:] = sim.integrated_speed[:] = 0
        sim._retire(1, 1)
        sim._retire(2, 1)
        sim.rejoin_pending[0] = True
        sim.runoff_x[0] = 1.85
        sim.laps[0] = 1
        sim.timed_from[0] = 0
        sim.step(5)
        self.assertEqual(sim.progress[0], TRACK_LENGTH + 2)
        self.assertFalse(sim.reverse_used[0])

        sim.progress[2] -= 60
        sim.step(20)
        self.assertLess(sim.progress[0], TRACK_LENGTH + 2)
        self.assertEqual(sim.x[0], 1.85)
        self.assertGreater(sim.reverse_speed[0], 0)
        sim.step(round(18 / DT))
        self.assertFalse(sim.rejoin_pending[0])
        self.assertEqual(sim.reverse_speed[0], 0.0)
        self.assertEqual(sim.laps[0], 1)

    def test_larger_hitbox_catches_close_contact_across_start_finish(self):
        for gap, lateral, expected in ((11.6, 0.78, True), (11.6, 1.17, False), (13.0, 0.78, False)):
            with self.subTest(gap=gap, lateral=lateral):
                sim = Simulation(2, 0, crashes_enabled=True)
                sim.progress[:] = [TRACK_LENGTH - 3, TRACK_LENGTH - 3 + gap]
                sim.x[:] = [-0.5, -0.5 + lateral]
                sim.speed[:] = sim.integrated_speed[:] = 40
                sim.impact_rng = self.FixedRandom(0.2)
                sim.step()
                self.assertEqual([event["kind"] for event in sim.incidents], ["rub"] if expected else [])

    def test_swept_hitbox_checks_both_axes_at_the_same_time(self):
        self.assertTrue(Simulation._contact(CRASH_LENGTH + 0.3, 0.90, -0.6, -0.14))
        self.assertFalse(Simulation._contact(CRASH_LENGTH + 0.3, 0.80, -0.6, 0.20))

    def test_higher_impact_outcomes_spin_pileup_and_retirement(self):
        for roll, kind, fcy in ((0.0, "spin", 0), (0.55, "pileup", 25), (0.99, "fireball", 35)):
            with self.subTest(kind=kind):
                sim = Simulation(2, 0, crashes_enabled=True)
                sim.progress[:] = [600, 606]
                sim.x[:] = 0
                sim.speed[:] = sim.integrated_speed[:] = [89, 34]
                sim.impact_rng = self.FixedRandom(roll)
                sim.step()
                state = sim.snapshot()
                self.assertIn(kind, [event["kind"] for event in state["incidents"]])
                self.assertAlmostEqual(state["fcy_remaining"], max(0.0, fcy - DT))
                if kind == "spin":
                    sim.step(round(1 / DT))
                    np.testing.assert_allclose(np.abs(sim.x), 1.75)
                    np.testing.assert_allclose(sim.speed, SPIN_SPEED - (SPIN_SPEED - REJOIN_SPEED) / SPIN_SECONDS)
                    np.testing.assert_allclose(sim.damage_grip, 0.88)
                    sim.step(round((SPIN_SECONDS - 1) / DT))
                    self.assertTrue(np.all(sim.speed <= REJOIN_SPEED + 1e-9))
                elif kind == "pileup":
                    self.assertTrue(all(sim.repair & sim.pit_armed))
                    sim.step(round(3 / DT))
                    self.assertTrue(all(sim.speed <= FCY_SPEED))
                else:
                    self.assertTrue(all(sim.retired))
                    self.assertTrue(all(sim.speed == 0))
                    self.assertIsNone(state["leader_id"])
                    sim.step(round(1.2 / DT))
                    np.testing.assert_allclose(np.abs(sim.x), 1.95)
                    self.assertTrue(all(sim.speed == 0))

    def test_suspension_incident_does_not_fabricate_contact_with_trailing_car(self):
        sim = Simulation(3, 0, crashes_enabled=True)
        sim.progress[:] = [600, 606, 576]
        sim.x[:] = 0
        sim.speed[:] = [85, 60, 92]
        next_speed = sim.speed.copy()
        sim.impact_rng = self.FixedRandom(0.55)
        sim._impact(0, 1, 40, next_speed)
        np.testing.assert_array_equal(sim.repair, [True, True, False])
        self.assertEqual(sim.fcy_until, 25)

    def test_wreck_caution_wraps_and_brakes_toward_30(self):
        sim = Simulation(3, 0, seed=42)
        sim.progress[:] = [TRACK_LENGTH - 400, 10, TRACK_LENGTH - 500]
        sim.x[:] = [0, 0.5, 0]
        sim.speed[:] = sim.integrated_speed[:] = [60, 0, 60]
        caution, ahead = sim._wreck_zones(sim.progress % TRACK_LENGTH)
        np.testing.assert_array_equal(caution, [True, True, False])
        self.assertEqual(ahead[0], 1)
        sim.step()
        self.assertGreater(sim.speed[0], 30)
        self.assertLess(sim.speed[0], 60)
        self.assertEqual(sim.target_x[0], -0.85)

    def test_stationary_wreck_leaves_a_marker_and_releases_its_hitbox(self):
        sim = Simulation(2, 0, seed=42, crashes_enabled=True)
        sim._retire(0, 1)
        sim.progress[:] = [3000, 2800]
        sim.x[:] = sim.runoff_x[0] = 0
        sim.speed[0] = sim.integrated_speed[0] = 0
        sim.step(round(60 / DT) - 1)
        self.assertFalse(sim.despawned[0])
        self.assertTrue(sim._wreck_mask()[0])
        sim.step()
        marker = next(car for car in sim.snapshot()["cars"] if car["id"] == "HY-1")
        self.assertTrue(marker["dnf"] and marker["despawned"])
        self.assertEqual((marker["y"], marker["x"]), (3000, 0))
        self.assertFalse(sim._wreck_mask()[0])

        sim.progress[1] = 3000 - MIN_HEADWAY
        sim.x[1] = 0
        sim.speed[1] = sim.integrated_speed[1] = 40
        sim.step(10)
        self.assertGreater(sim.progress[1], 3000)
        self.assertEqual((sim.progress[0], sim.x[0]), (3000, 0))
        self.assertFalse(any(event["kind"] in {"rub", "spin", "pileup", "fireball"} for event in sim.incidents))
        sim.reset(seed=42)
        self.assertFalse(np.any(sim.despawned | (sim.stationary_ticks > 0)))

    def test_stationary_timer_resets_for_movement_and_active_pit_service(self):
        sim = Simulation(3, 0, seed=42)
        sim.stationary_ticks[:] = round(60 / DT) - 1
        sim.pit_phase[2] = PitPhase.SERVICE
        sim._despawn_stationary(np.array([-0.01, 0, 0]), sim.x - [0, 0.01, 0])
        self.assertFalse(np.any(sim.despawned | (sim.stationary_ticks > 0)))

    def test_blocking_pileup_suspends_and_clears(self):
        sim = Simulation(4, 0, seed=42)
        sim.progress[:] = [12300, 12309, 12315, 12000]
        sim.x[:] = [-0.6, 0.6, 0.8, 0]
        sim.pileup[2] = True
        sim._protect_pileup([0, 1], 0)
        self.assertGreater(sim.suspended_until, 0)
        self.assertTrue(np.all(sim.retired[:3]))
        sim.step(round(3 / DT))
        self.assertTrue(np.all(np.abs(sim.x[:3]) > ON_TRACK_LIMIT))
        self.assertEqual(sim.speed[3], 0)



if __name__ == "__main__":
    unittest.main()
