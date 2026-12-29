# SPDX-License-Identifier: BSD-3-Clause
"""Batch independence: an environment's guidance must not depend on the others of its
batch (paired evaluation flies environment i of seed s as the same episode for every
method)."""
import numpy as np

from rocketsim.control.attitude import AttitudeController
from rocketsim.tasks import make
from rocketsim.tasks.conditions import evaluate_once


def test_terminal_command_keeps_the_timers_of_environments_it_does_not_command():
    task = make("recovery", num_envs=4, seed=0, preset="ship_catch")
    task.autoreset = False
    task.reset(seed=0)
    g = task.baseline().ap.g
    g.wait_t[:] = 1.5
    g.vz_int[:] = 0.7
    g._t_seen[:] = task.sim.t - 0.1
    seen = g._t_seen.copy()
    pe = np.tile([0.0, 0.0, 70.0], (4, 1))
    ve = np.tile([0.0, 0.0, -1.0], (4, 1))
    upd = np.array([True, False, True, False])
    g.terminal_command(pe, ve, np.zeros((4, 3)), np.zeros(4), np.full(4, 5.0), 1, upd=upd)
    assert np.all(g.wait_t[~upd] == 1.5) and np.all(g.vz_int[~upd] == 0.7)
    assert np.array_equal(g._t_seen[~upd], seen[~upd])
    assert np.all(g._t_seen[upd] == task.sim.t[upd])


def test_landing_controllers_share_one_gyro_filter():
    task = make("recovery", num_envs=2, seed=0, preset="ship_catch")
    task.autoreset = False
    task.reset(seed=0)
    ap = task.baseline().ap
    assert ap.att_land.rates_from is ap.att and ap.att_flip.rates_from is ap.att
    sim = task.sim
    sim.diag["bending_freq"] = np.full(2, 2.0)
    sim.diag["imu_w"] = np.zeros((2, 3))
    ap.att.measured_rates(sim)                                  # starts the filter
    sim.t = sim.t + 0.1
    sim.diag["imu_w"] = np.tile([0.0, 0.1, 0.0], (2, 1))
    w1 = ap.att.measured_rates(sim).copy()
    assert 0.0 < w1[0, 1] < 0.1                                 # filtered
    # A second call at the same time (another controller) returns the same rates
    # instead of restarting the filter on the raw gyro.
    assert np.array_equal(ap.att_land.measured_rates(sim), w1)
    assert np.array_equal(ap.att.measured_rates(sim), w1)


def test_attitude_filter_without_a_source_is_unchanged():
    assert AttitudeController().rates_from is None


def test_impact_point_timer_is_per_environment():
    task = make("recovery", num_envs=3, seed=0, preset="starship_catch")
    ap = task.baseline().ap
    assert ap._iip_t.shape == (3,)


def test_perturbing_half_a_batch_leaves_the_other_half_unchanged():
    """landing_burn (8 environments): a 1 m/s kick to the first four at the start
    changes nothing of the other four's episodes."""
    res = []
    for kick in (0.0, 1.0):
        task = make("recovery", num_envs=8, seed=3, preset="landing_burn")
        orig = task._reset_envs

        def _reset_envs(mask, _o=orig, _t=task, _k=kick):
            _o(mask)
            _t.sim.v[:4] += _k
        task._reset_envs = _reset_envs
        res.append(evaluate_once(task, seed=3)["episodes"])
    for a, b in zip(res[0][4:], res[1][4:]):
        assert a["outcome_name"] == b["outcome_name"]
        assert a["miss_m"] == b["miss_m"] and a["time_s"] == b["time_s"]
    assert any(a["miss_m"] != b["miss_m"] for a, b in zip(res[0][:4], res[1][:4]))
