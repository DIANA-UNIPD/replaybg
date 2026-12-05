"""Tests for the recommended twinning configuration of the multi-meal blueprint."""
import inspect

import numpy as np
import pytest
from scipy import stats

from py_replay_bg import ReplayBG
from py_replay_bg.configurations import recommended_multi_meal_t1d
from py_replay_bg.configurations.multi_meal_t1d import CORRELATIONS
from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel
from py_replay_bg.proxies import GB_MAX, KD_MIN, SG_MIN
from py_replay_bg.twinner.twinner import _build_correlation_structure


def test_estimates_the_twelve_recommended_parameters():
    config = recommended_multi_meal_t1d()
    assert list(config["unknown_parameters_prior"]) == [
        "Gb", "SG", "f", "kd", "kempt", "SI_B", "SI_L", "SI_D",
        "kabs_B", "kabs_L", "kabs_D", "kabs_S"]
    assert config["n_starts"] == 512 and config["n_polish"] == 8
    assert "proxies" not in config
    prior = config["unknown_parameters_prior"]
    assert (prior["f"]["min"], prior["f"]["max"]) == (0.3, 1.5)
    assert prior["kd"]["max"] == 0.5
    assert (prior["Gb"]["min"], prior["Gb"]["max"]) == (70.0, 200.0)
    assert prior["SG"]["min"] == 0.0 and prior["kd"]["min"] == 0.0


def test_parameters_left_out_keep_the_model_defaults():
    """ka2, ke and p2 are not estimated: the model defaults are what the twin uses.

    For ka2 and ke the default is the median of the prior, to 4 decimals.
    """
    def median(dist, lo, hi):
        a, b = dist.cdf(lo), dist.cdf(hi)
        return float(dist.ppf(a + 0.5 * (b - a)))

    config = recommended_multi_meal_t1d(meals={"B", "L", "D", "S", "H"}, proxies=True)
    assert not {"ka2", "ke", "p2"} & set(config["unknown_parameters_prior"])

    model = MultiMealT1DModel(u2ss=0.2, tsteps=10)
    assert model.ka2 == pytest.approx(median(stats.lognorm(0.4274, scale=np.exp(-4.2875)), 0.0, 0.5), abs=5e-5)
    assert model.ke == pytest.approx(median(stats.lognorm(0.2977, scale=np.exp(-2.0811)), 0.0, 0.5), abs=5e-5)
    assert model.p2 == 0.012


def test_a_kabs_is_estimated_only_for_the_meals_present():
    prior = recommended_multi_meal_t1d(meals={"B", "D", "H"})["unknown_parameters_prior"]
    assert [p for p in prior if p.startswith("kabs_")] == ["kabs_B", "kabs_D", "kabs_H"]
    with pytest.raises(ValueError, match="unknown meal labels: X"):
        recommended_multi_meal_t1d(meals={"B", "X"})


def test_correlations_are_a_valid_copula_over_estimated_parameters():
    config = recommended_multi_meal_t1d(meals=())
    assert len(config["correlations"]) == 7
    structure = _build_correlation_structure(config["unknown_parameters_prior"], config["correlations"])
    assert set(structure["names"]) == {"Gb", "SG", "f", "SI_B", "SI_L", "SI_D"}


def test_proxies_tighten_three_bounds_and_estimate_kabs_h():
    config = recommended_multi_meal_t1d(meals={"B", "L", "D"}, proxies=True)
    prior = config["unknown_parameters_prior"]
    assert prior["SG"]["min"] == SG_MIN
    assert prior["Gb"]["max"] == GB_MAX
    assert prior["kd"]["min"] == KD_MIN
    assert "kabs_H" in prior and "kabs_S" not in prior
    assert [p.name for p in config["proxies"]] == [
        "susp_SI_B", "susp_SI_L", "susp_SI_D", "ht_rise", "ins_tlate50"]


def test_every_name_is_a_model_parameter_and_a_twin_argument():
    config = recommended_multi_meal_t1d(meals={"B", "L", "D", "S", "H"}, proxies=True)
    model = MultiMealT1DModel(u2ss=0.2, tsteps=10)
    for name in config["unknown_parameters_prior"]:
        assert hasattr(model, name), name
    assert set(config) <= set(inspect.signature(ReplayBG.twin).parameters)


def test_each_call_returns_independent_objects():
    a, b = recommended_multi_meal_t1d(), recommended_multi_meal_t1d()
    a["correlations"].clear()
    a["unknown_parameters_prior"]["Gb"]["max"] = 0.0
    assert b["correlations"] == CORRELATIONS
    assert b["unknown_parameters_prior"]["Gb"]["max"] == 200.0
