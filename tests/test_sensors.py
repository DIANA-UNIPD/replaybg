"""Tests for the CGM sensors (``py_replay_bg.sensors``) and their use in ``replay()``.

Covers the sensor lifetime, the units of ``t_offset`` (integration steps, folded
into the age passed to ``measure`` in days), and carrying one sensor across
consecutive replay runs with ``continue_sensor=True``. The replay tests drive
``ReplayBG.replay`` with a constant-output stub model and a minimal data stub, so
any difference in the measurements comes from the sensor alone.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from py_replay_bg.replaybg import ReplayBG
from py_replay_bg.sensors import Sensor, Vettoretti19CGM


class ConstantModel:
    """Stub model whose output is a constant 100 mg/dl (no ``theta0``: no re-seed)."""

    def output(self, k):
        return 100.0

    def step(self, u, k):
        pass


def make_data(tsteps):
    """Minimal ``rbg_data`` stand-in exposing what ``replay()`` and ``ReplayContext`` read."""
    return SimpleNamespace(
        tsteps=tsteps,
        u=np.zeros((tsteps, 1)),
        y_idxs=np.array([], dtype=int),
        t_hour=np.zeros(tsteps, dtype=int),
        yts=5,
        data_to_input={0: 'basal'},
    )


class RecordingSensor(Sensor):
    """Noise-free sensor that records every connection and the age ``t`` it is asked at."""

    def __init__(self, max_lifetime=10 * 1440):
        self.connections = []
        self.calls = []
        super().__init__()
        self.max_lifetime = max_lifetime

    def connect_new(self, connected_at=0):
        super().connect_new(connected_at)
        self.connections.append(connected_at)

    def measure(self, value, past_values, t):
        self.calls.append(t)
        return value


def replay(sensor, tsteps, continue_sensor=False, ts=1, seed=1):
    rbg = ReplayBG(ts=ts, seed=seed, plot_mode=False, verbose=False)
    return rbg.replay(make_data(tsteps), model=ConstantModel(), sensor=sensor,
                      continue_sensor=continue_sensor)


# --- Sensor base class -------------------------------------------------------

def test_default_max_lifetime_is_ten_days():
    assert RecordingSensor().max_lifetime == 10 * 24 * 60


def test_age_counts_steps_since_connection_plus_offset():
    s = RecordingSensor()
    s.connect_new(connected_at=20)
    assert s.age(20) == 0
    assert s.age(50) == 30
    s.add_offset(7)
    assert s.age(50) == 37


def test_connect_new_resets_offset():
    s = RecordingSensor()
    s.add_offset(100)
    s.connect_new(connected_at=3)
    assert s.t_offset == 0
    assert s.age(3) == 0


# --- Vettoretti19CGM.measure -------------------------------------------------

def test_vettoretti_measure_uses_t_as_given():
    """``t`` already carries ``t_offset``; ``measure`` must not add it again."""
    s = Vettoretti19CGM()
    # Noise-free, offset-free calibration error: (1 + 0.1 t + 0.01 t^2) * value.
    s.cgm_error_parameters = np.array([1.0, 0.1, 0.01, 0.0, 0.0, 0.0, 0.0])
    s.ekm1 = s.ekm2 = 0.0
    s.t_offset = 5 * 1440  # would shift t by 7200 "days" if it leaked in
    assert s.measure(100.0, np.array([]), t=2.0) == pytest.approx((1 + 0.2 + 0.04) * 100.0)


# --- replay(): lifetime and age units ----------------------------------------

def test_replay_passes_age_in_days():
    s = RecordingSensor()
    replay(s, tsteps=31)
    assert s.calls == pytest.approx([k / 1440 for k in range(0, 31, 5)])


def test_replay_age_in_days_honours_environment_ts():
    """With 5-minute integration steps, one step is 5 minutes of sensor life."""
    s = RecordingSensor()
    replay(s, tsteps=31, ts=5)
    assert s.calls == pytest.approx([k * 5 / 1440 for k in range(0, 31, 5)])


def test_replay_reconnects_when_lifetime_is_reached():
    s = RecordingSensor(max_lifetime=10)
    replay(s, tsteps=31)
    # Constructor, replay start, then one reconnection per elapsed lifetime.
    assert s.connections == [0, 0, 10, 20, 30]
    assert s.calls == pytest.approx(np.array([0, 5, 0, 5, 0, 5, 0]) / 1440)


def test_fresh_replay_is_reproducible():
    s = Vettoretti19CGM()
    first = replay(s, tsteps=101)['measurement']
    second = replay(s, tsteps=101)['measurement']
    np.testing.assert_array_equal(first, second)


# --- replay(): continue_sensor -----------------------------------------------

def test_continue_sensor_keeps_aging_across_runs():
    s = RecordingSensor()
    replay(s, tsteps=30)
    n_conn = len(s.connections)
    s.calls.clear()

    replay(s, tsteps=30, continue_sensor=True)
    assert len(s.connections) == n_conn  # no reconnection
    assert s.calls == pytest.approx([(30 + k) / 1440 for k in range(0, 30, 5)])


def test_continue_sensor_honours_add_offset():
    s = RecordingSensor()
    replay(s, tsteps=30)
    s.add_offset(60)  # e.g. a one-hour gap before the next segment
    s.calls.clear()

    replay(s, tsteps=30, continue_sensor=True)
    assert s.calls[0] == pytest.approx(90 / 1440)


def test_continue_sensor_reconnects_at_end_of_life():
    s = RecordingSensor(max_lifetime=40)
    replay(s, tsteps=30)
    replay(s, tsteps=30, continue_sensor=True)
    # The sensor connected at step 0 of run 1 expires at age 40 = step 10 of run 2.
    assert s.connections[-1] == 10


def test_continue_sensor_with_expired_offset_reconnects_at_step_zero():
    s = RecordingSensor(max_lifetime=40)
    replay(s, tsteps=30)
    s.add_offset(100)
    s.calls.clear()
    replay(s, tsteps=30, continue_sensor=True)
    assert s.connections[-1] == 0
    assert s.calls[0] == 0.0


def test_fresh_replay_ignores_carried_over_offset():
    """Without ``continue_sensor`` every replay starts a new, unaged sensor."""
    s = RecordingSensor()
    replay(s, tsteps=30)
    s.add_offset(500)
    s.calls.clear()
    replay(s, tsteps=30)
    assert s.calls[0] == 0.0


def test_split_continued_replay_matches_single_replay():
    """Two back-to-back segments with ``continue_sensor=True`` see the same sensor
    realization as one replay over the whole span, across a reconnection too."""
    whole = Vettoretti19CGM()
    whole.max_lifetime = 150
    full = replay(whole, tsteps=200)['measurement']

    split = Vettoretti19CGM()
    split.max_lifetime = 150
    part1 = replay(split, tsteps=100)['measurement']
    part2 = replay(split, tsteps=100, continue_sensor=True)['measurement']

    np.testing.assert_allclose(np.concatenate([part1, part2]), full)
