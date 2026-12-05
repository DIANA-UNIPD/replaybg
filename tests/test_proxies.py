"""Tests for the prior proxies (``py_replay_bg.proxies``) and the twinner hook.

Three tiers:

* The band penalty and the generic :class:`Proxy` base, with hand-computed
  expectations.
* The twinner hook (``proxies``), driven with lightweight fakes so nothing
  depends on a physiological model: this is what keeps the twinner
  model-agnostic.
* The T1D proxies, pinned to ReplayBG's own replay of the scenario each one
  stands for. The proxies re-implement the model's Backward-Euler steps for
  speed, so these tests are what fails if a model's equations change.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py_replay_bg import ReplayBG
from py_replay_bg.data.multi_meal_extended_t1d_data import MultiMealExtendedT1DData
from py_replay_bg.data.multi_meal_t1d_data import MultiMealT1DData
from py_replay_bg.data.single_meal_t1d_data import SingleMealT1DData
from py_replay_bg.distributions import Normal
from py_replay_bg.model.multi_meal_extended_t1d import MultiMealExtendedT1DModel
from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel
from py_replay_bg.model.single_meal_t1d import SingleMealT1DModel
from py_replay_bg.proxies import (
    HypotreatmentRise,
    InsulinTLate50,
    Proxy,
    SuspensionRise,
    band_distance,
    band_penalty,
)
from py_replay_bg.proxies.t1d_proxies import _insulin_bolus
from py_replay_bg.twinner.twinner import Twinner
from py_replay_bg.utils.numba_dicts import to_typed_f64_dict

BW = 72.0


# --------------------------------------------------------------------------- #
# The band penalty
# --------------------------------------------------------------------------- #
def test_band_distance_is_zero_inside_and_one_at_the_warn_edges():
    pass_band, warn_band = (45.0, 240.0), (0.0, 290.0)
    assert band_distance(100.0, pass_band, warn_band) == 0.0
    assert band_distance(45.0, pass_band, warn_band) == 0.0
    assert band_distance(240.0, pass_band, warn_band) == 0.0
    assert band_distance(290.0, pass_band, warn_band) == pytest.approx(1.0)
    assert band_distance(0.0, pass_band, warn_band) == pytest.approx(1.0)
    assert band_distance(265.0, pass_band, warn_band) == pytest.approx(0.5)


def test_band_distance_open_side_is_never_violated():
    assert band_distance(1e9, (10.0, None), (0.0, None)) == 0.0
    assert band_distance(5.0, (10.0, None), (0.0, None)) == pytest.approx(0.5)


def test_band_penalty_shape():
    lam, kappa = 115.0, 10.0
    assert band_penalty(0.0) == 0.0
    assert band_penalty(-1.0) == 0.0
    assert band_penalty(0.5) == pytest.approx(lam * 0.25)
    assert band_penalty(1.0) == pytest.approx(lam)
    # Linear beyond the warn edge, with slope lam * kappa per unit of distance
    assert band_penalty(3.0) - band_penalty(2.0) == pytest.approx(lam * kappa)
    assert band_penalty(0.5, lam=2.0, kappa=3.0) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# The generic Proxy base
# --------------------------------------------------------------------------- #
class _GainProxy(Proxy):
    """A proxy on a made-up response of a made-up model: twice its ``gain``."""

    def value(self, model, rbg_data):
        return 2.0 * model.gain


def test_proxy_penalty_and_report_follow_the_bands():
    proxy = _GainProxy(pass_band=(0.0, 10.0), warn_band=(-5.0, 20.0), lam=4.0, kappa=2.0, unit='a.u.')
    assert proxy.name == '_GainProxy'

    inside = SimpleNamespace(gain=3.0)
    assert proxy.penalty(inside, None) == 0.0

    outside = SimpleNamespace(gain=7.5)  # value 15: halfway to the warn edge
    assert proxy.penalty(outside, None) == pytest.approx(4.0 * 0.25)
    report = proxy.report(outside, None)
    assert report == {'name': '_GainProxy', 'value': 15.0, 'unit': 'a.u.',
                      'pass_band': (0.0, 10.0), 'warn_band': (-5.0, 20.0),
                      'lam': 4.0, 'kappa': 2.0, 'penalty': pytest.approx(1.0)}


def test_proxy_base_requires_value():
    with pytest.raises(NotImplementedError):
        Proxy(pass_band=(0, 1), warn_band=(-1, 2)).penalty(None, None)


# --------------------------------------------------------------------------- #
# The twinner hook, with a model that is not a T1D model
# --------------------------------------------------------------------------- #
class _ToyModel:
    """Constant-output model with one parameter, recording what ``reset`` gets."""

    def __init__(self):
        self.gain = 0.0
        self.last_theta = None

    def reset(self, theta, g0=None, u0=None):
        self.last_theta = {k: float(theta[k]) for k in theta}
        for k, v in self.last_theta.items():
            setattr(self, k, v)

    def output(self, t):
        return 100.0

    def step(self, u, t):
        pass


class _BarePenalty:
    """The least a proxy can be: an object with ``penalty(model, rbg_data)``."""

    def __init__(self, amount):
        self.amount = amount

    def penalty(self, model, rbg_data):
        return self.amount


@pytest.fixture
def toy():
    y = np.array([90.0, 110.0, 100.0, 105.0, 95.0])
    rbg_data = SimpleNamespace(tsteps=10, yts=2, u=np.zeros((10, 2)), y=y, y_idxs=np.arange(5))
    prior = {'gain': {'prior': Normal(mu=5.0, sigma=2.0), 'min': 0.0, 'max': 20.0}}
    return _ToyModel(), rbg_data, prior


def test_proxies_subtract_their_penalties_from_the_log_prior(toy):
    model, rbg_data, prior = toy
    tw = Twinner(parallelize=False, verbose=False)
    x = np.array([7.5])
    lp0, ll0, post0 = tw._log_posterior(x, model, rbg_data, prior)

    gain = _GainProxy(pass_band=(0.0, 10.0), warn_band=(-5.0, 20.0), lam=4.0)
    tw.proxies = [gain, _BarePenalty(0.25)]
    lp1, ll1, post1 = tw._log_posterior(x, model, rbg_data, prior)

    assert lp0 - lp1 == pytest.approx(1.0 + 0.25)
    assert ll1 == ll0
    assert post1 == pytest.approx(lp1 + ll1)


def test_proxies_leave_an_out_of_bounds_prior_at_neg_inf(toy):
    model, rbg_data, prior = toy
    tw = Twinner(parallelize=False, verbose=False)
    tw.proxies = [_BarePenalty(1.0)]
    assert tw._log_posterior(np.array([25.0]), model, rbg_data, prior) == (-np.inf, -np.inf, -np.inf)


def test_twin_reports_proxies_at_the_estimate(toy):
    model, rbg_data, prior = toy
    # The data do not depend on gain, so the prior alone would put it at 5
    # (response 10). A proxy that wants the response in 14..16 moves it to 7.
    proxy = _GainProxy(pass_band=(14.0, 16.0), warn_band=(13.0, 17.0), lam=1e4, name='response')
    tw = Twinner(parallelize=False, n_starts=2, verbose=False)
    plain = tw.twin(model, rbg_data, prior)
    assert plain['proxies'] is None
    assert plain['x'][0] == pytest.approx(5.0, abs=1e-3)

    result = tw.twin(model, rbg_data, prior, proxies=[proxy, _BarePenalty(0.5)])
    assert result['x'][0] == pytest.approx(7.0, abs=1e-2)
    full, bare = result['proxies']
    assert full['name'] == 'response'
    assert full['value'] == pytest.approx(2.0 * result['x'][0])
    assert bare == {'name': '_BarePenalty', 'penalty': 0.5}
    # The model is left at the estimate
    assert model.last_theta == {'gain': result['x'][0]}

    # A later run without them starts clean
    assert tw.twin(model, rbg_data, prior)['x'][0] == pytest.approx(5.0, abs=1e-3)


def test_twin_parallel_with_proxies_matches_sequential(toy):
    model, rbg_data, prior = toy
    proxy = _GainProxy(pass_band=(14.0, 16.0), warn_band=(13.0, 17.0), lam=1e4)
    seq = Twinner(parallelize=False, n_starts=2, verbose=False).twin(model, rbg_data, prior, proxies=[proxy])
    par = Twinner(parallelize=True, n_jobs=2, n_starts=2, verbose=False).twin(model, rbg_data, prior,
                                                                             proxies=[proxy])
    np.testing.assert_array_equal(seq['x'], par['x'])
    assert seq['proxies'] == par['proxies']


def test_replaybg_twin_returns_proxies(toy):
    model, rbg_data, prior = toy
    rbg = ReplayBG(verbose=False, plot_mode=False)
    proxy = _GainProxy(pass_band=(14.0, 16.0), warn_band=(13.0, 17.0), lam=1e4, name='response')
    result = rbg.twin(rbg_data=rbg_data, model=model, unknown_parameters_prior=prior,
                      proxies=[proxy], n_starts=2)
    assert set(result) == {'theta', 'correlations', 'proxies', 'history'}
    assert list(result['theta']) == ['gain']
    assert result['proxies'][0]['name'] == 'response'

    plain = rbg.twin(rbg_data=rbg_data, model=model, unknown_parameters_prior=prior, n_starts=2)
    assert plain['proxies'] is None


# --------------------------------------------------------------------------- #
# The T1D proxies against ReplayBG's own replay
# --------------------------------------------------------------------------- #
# Parameter sets spread over the priors (everything not listed keeps the model default)
THETAS = [
    dict(Gb=119.0, SG=0.022, f=0.9, p2=0.012, ka2=0.014, kd=0.026, ke=0.127, kempt=0.18,
         SI_B=6e-4, SI_L=9e-4, SI_D=1.4e-3, kabs_H=0.012),
    dict(Gb=95.0, SG=0.006, f=1.2, p2=0.11, ka2=0.0137, kd=0.009, ke=0.125, kempt=0.07,
         SI_B=2.5e-3, SI_L=4e-4, SI_D=1.1e-3, kabs_H=0.15),
    dict(Gb=165.0, SG=0.04, f=0.6, p2=0.05, ka2=0.02, kd=0.06, ke=0.1, kempt=0.4,
         SI_B=3e-4, SI_L=1.8e-3, SI_D=7e-4, kabs_H=0.04),
]
U2SS = [0.15, 0.25, 0.35]  # mU/kg/min


def _frame(hours, basal_u_min, g0, events=(), start="2026-01-01 04:00"):
    """A scenario: ``events`` are ``(minute from start, 'cho'|'bolus', amount, label)``."""
    n = hours * 12
    df = pd.DataFrame({"t": pd.date_range(start, periods=n, freq="5min"), "glucose": np.nan,
                       "cho": 0.0, "bolus": 0.0, "basal": basal_u_min,
                       "cho_label": "", "bolus_label": ""})
    df.loc[0, "glucose"] = g0
    for minute, kind, amount, label in events:
        df.loc[minute // 5, kind] += amount / 5
        df.loc[minute // 5, f"{kind}_label"] = label
    return df


def _replay(df, theta, u2ss, data_cls=MultiMealT1DData, model_cls=MultiMealT1DModel):
    rbg = ReplayBG(plot_mode=False, verbose=False)
    data = data_cls(data=df, body_weight=BW, environment=rbg.environment)
    kwargs = {} if model_cls is SingleMealT1DModel else {"t_start": data.t_start}
    model = model_cls(u2ss=u2ss, theta0=to_typed_f64_dict(theta), tsteps=data.tsteps, **kwargs)
    out = rbg.replay(rbg_data=data, model=model)["output"]
    return np.asarray(out, float), model, data


@pytest.mark.parametrize("theta, u2ss", list(zip(THETAS, U2SS)))
def test_suspension_rise_matches_replay(theta, u2ss):
    for w in ("B", "L", "D"):
        proxy = SuspensionRise(si=f"SI_{w}")
        assert proxy.name == f"susp_SI_{w}"
        # The proxy holds one window's SI for the whole run: give it to all three
        held = {**theta, "SI_B": theta[f"SI_{w}"], "SI_L": theta[f"SI_{w}"], "SI_D": theta[f"SI_{w}"]}
        out, _, data = _replay(_frame(7, 0.0, theta["Gb"]), held, u2ss)
        # The model that produced the replay with every SI equal to window w's
        # differs from the twin only in the SIs the proxy does not read
        model = MultiMealT1DModel(u2ss=u2ss, theta0=to_typed_f64_dict(theta), tsteps=data.tsteps,
                                  t_start=data.t_start)
        assert proxy.value(model, data) == pytest.approx(out[360] - theta["Gb"], abs=1e-7)


def test_suspension_rise_duration_is_configurable():
    theta, u2ss = THETAS[0], U2SS[0]
    held = {**theta, "SI_L": theta["SI_B"], "SI_D": theta["SI_B"]}
    out, model, data = _replay(_frame(7, 0.0, theta["Gb"]), held, u2ss)
    assert SuspensionRise(si="SI_B", minutes=120).value(model, data) == pytest.approx(out[120] - theta["Gb"],
                                                                                    abs=1e-7)


@pytest.mark.parametrize("theta", THETAS)
def test_hypotreatment_rise_matches_replay(theta):
    u2ss = 0.2
    basal = u2ss * BW / 1000  # U/min that keeps the model at its basal steady state
    base, _, _ = _replay(_frame(6, basal, theta["Gb"]), theta, u2ss)
    # The treatment row starts at minute 60: the model consumes the t = 0 input
    # row at reset, not in a step, so a row at 0 would lose its first minute
    treated, model, data = _replay(_frame(6, basal, theta["Gb"], [(60, "cho", 15.0, "H")]), theta, u2ss)
    assert np.ptp(base) < 1e-9  # the basal steady state holds
    assert HypotreatmentRise().value(model, data) == pytest.approx(treated[90] - base[90], abs=1e-7)


@pytest.mark.parametrize("theta", THETAS)
def test_insulin_tail_matches_replay(theta):
    u2ss = 0.2
    basal = u2ss * BW / 1000
    _, model, data = _replay(_frame(50, basal, theta["Gb"], [(60, "bolus", 1.0, "C")]), theta, u2ss)
    ip = np.asarray(model.Ip, float) - float(model.Ipb)
    ref = ip[60:60 + 2880]
    mine = _insulin_bolus(theta["kd"], theta["ka2"], theta["ke"], 8, 2880)
    np.testing.assert_allclose(mine / mine.max(), ref / ref.max(), rtol=0, atol=1e-9)
    # First minute at or below half of the peak, on the way down
    i = int(np.argmax(ref))
    k = next(j for j in range(i + 1, len(ref)) if ref[j] <= ref[i] / 2)
    value = InsulinTLate50().value(model, data)
    assert k - 1 <= value <= k


def test_single_meal_model_suspension_and_insulin_tail():
    theta = dict(Gb=110.0, SG=0.02, p2=0.03, ka2=0.014, kd=0.03, ke=0.127, SI=9e-4)
    u2ss = 0.2
    out, model, data = _replay(_frame(7, 0.0, theta["Gb"], start="2026-01-01 08:00"), theta, u2ss,
                               SingleMealT1DData, SingleMealT1DModel)
    assert SuspensionRise().value(model, data) == pytest.approx(out[360] - theta["Gb"], abs=1e-7)
    assert 75.0 < InsulinTLate50().value(model, data) < 398.0


def test_extended_model_second_day_window():
    theta = dict(THETAS[0], SI_B2=2e-3)
    u2ss = 0.2
    # Every window at the second-day breakfast's SI, so the replay holds it
    held = {**theta, "SI_B": theta["SI_B2"], "SI_L": theta["SI_B2"], "SI_D": theta["SI_B2"]}
    out, _, data = _replay(_frame(7, 0.0, theta["Gb"]), held, u2ss,
                           MultiMealExtendedT1DData, MultiMealExtendedT1DModel)
    model = MultiMealExtendedT1DModel(u2ss=u2ss, theta0=to_typed_f64_dict(theta), tsteps=data.tsteps,
                                      t_start=data.t_start)
    assert SuspensionRise(si="SI_B2").value(model, data) == pytest.approx(out[360] - theta["Gb"], abs=1e-7)


def test_t1d_proxies_enter_the_twinner_objective():
    rbg = ReplayBG(plot_mode=False, verbose=False)
    data = MultiMealT1DData(data=_frame(6, 0.2 * BW / 1000, 119.0), body_weight=BW,
                            environment=rbg.environment)
    model = MultiMealT1DModel(u2ss=data.u2ss, tsteps=data.tsteps, t_start=data.t_start)
    prior = {"SI_B": {"prior": Normal(mu=1e-3, sigma=1e-3), "min": 0.0, "max": 0.01},
             "kd": {"prior": Normal(mu=0.03, sigma=0.02), "min": 0.0, "max": 0.5}}
    proxies = [SuspensionRise(si="SI_B"), SuspensionRise(si="SI_L"), SuspensionRise(si="SI_D"),
               HypotreatmentRise(), InsulinTLate50()]
    # A strong breakfast responder with a slow insulin: both bands are violated
    x = np.array([0.006, 0.003])

    tw = Twinner(parallelize=False, verbose=False)
    lp0, _, _ = tw._log_posterior(x, model, data, prior)
    tw.proxies = proxies
    lp1, ll1, post1 = tw._log_posterior(x, model, data, prior)

    reports = {p.name: p.report(model, data) for p in proxies}
    assert reports["susp_SI_B"]["penalty"] > 0 and reports["ins_tlate50"]["penalty"] > 0
    assert lp0 - lp1 == pytest.approx(sum(r["penalty"] for r in reports.values()), rel=1e-9)
    assert post1 == pytest.approx(lp1 + ll1)
