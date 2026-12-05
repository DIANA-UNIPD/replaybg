"""Tests for ``utils.convert_legacy_twin`` (py_replay_bg 1.x -> 2.x twins).

The 1.x twin files are rebuilt in memory with the exact layout 1.x wrote
(``{'draws': {np.str_: np.float64 | {'samples_N': ndarray}}, 'u2ss': float}``),
so no 1.x installation is needed.
"""
import pickle
import sys
import types

import numpy as np
import pytest

from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel
from py_replay_bg.replaybg import ReplayBG
from py_replay_bg.utils import convert_legacy_twin as clt
from py_replay_bg.utils.convert_legacy_twin import convert_legacy_twin, load_legacy_twin
from py_replay_bg.utils.load_results import load_results
from py_replay_bg.utils.numba_dicts import to_typed_f64_dict

MULTI_MEAL_DRAWS = {
    "Gb": 150.0, "SG": 0.02, "p2": 0.012, "ka2": 0.014, "kd": 0.026, "kempt": 0.18,
    "SI_B": 8e-4, "SI_L": 6e-4, "SI_D": 5e-4,
    "kabs_B": 0.012, "beta_B": 12.7, "kabs_S": 0.02, "beta_S": 0.99,
}
SINGLE_MEAL_DRAWS = {
    "Gb": 120.0, "SG": 0.02, "p2": 0.012, "ka2": 0.014, "kd": 0.026, "kempt": 0.18,
    "SI": 7e-4, "kabs": 0.012, "beta": 5.5,
}


def _write_map(path, draws, u2ss=0.25):
    legacy = {"draws": {np.str_(k): np.float64(v) for k, v in draws.items()}, "u2ss": u2ss}
    with open(path, "wb") as f:
        pickle.dump(legacy, f)
    return str(path)


def _write_mcmc(path, draws, u2ss=0.25, extra=None):
    rng = np.random.default_rng(0)
    mcmc = {}
    for k, v in draws.items():
        s1000 = v * (1 + 0.01 * rng.standard_normal(1000))
        mcmc[np.str_(k)] = {"samples_1000": s1000, "samples_100": s1000[:100],
                            "samples_10": s1000[:10], "samples_1": s1000[7:8]}
    legacy = {"draws": mcmc, "u2ss": u2ss, **(extra or {})}
    with open(path, "wb") as f:
        pickle.dump(legacy, f)
    return str(path), mcmc


def test_map_twin_maps_name_by_name(tmp_path):
    f = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS)
    twin = convert_legacy_twin(f)

    # The estimated parameters, then the 1.x default of ke (never estimated in
    # 1.x), whose 2.x default differs
    assert list(twin["theta"]) == [*MULTI_MEAL_DRAWS, "ke"]
    assert twin["theta"]["ke"] == 0.127
    assert all(type(k) is str and type(v) is float for k, v in twin["theta"].items())
    for name, value in MULTI_MEAL_DRAWS.items():
        if not name.startswith("beta"):
            assert twin["theta"][name] == value
    assert twin["correlations"] is None and twin["history"] is None


def test_parameters_whose_default_changed_keep_their_legacy_value(tmp_path):
    """ka2 and ke default to other values in 2.x: a twin keeps what it was fitted with."""
    draws = {k: v for k, v in MULTI_MEAL_DRAWS.items() if k != "ka2"}
    twin = convert_legacy_twin(_write_map(tmp_path / "map_no_ka2.pkl", draws))
    assert twin["theta"]["ka2"] == 0.014 and twin["theta"]["ke"] == 0.127

    # An estimated value is never overwritten
    draws = {**MULTI_MEAL_DRAWS, "ka2": 0.02}
    twin = convert_legacy_twin(_write_map(tmp_path / "map_ka2.pkl", draws))
    assert twin["theta"]["ka2"] == 0.02
    assert twin["u2ss"] == 0.25
    assert "rbg_data" not in twin
    assert twin["legacy"]["twinning_method"] == "map"
    assert twin["legacy"]["blueprint"] == "multi-meal"
    assert twin["legacy"]["mcmc_draw"] is None


def test_meal_delays_are_truncated(tmp_path):
    f = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS)
    theta = convert_legacy_twin(f)["theta"]
    assert theta["beta_B"] == 12.0
    assert theta["beta_S"] == 0.0

    f = _write_map(tmp_path / "map_sm.pkl", SINGLE_MEAL_DRAWS)
    twin = convert_legacy_twin(f)
    assert twin["theta"]["beta"] == 5.0
    assert twin["legacy"]["blueprint"] == "single-meal"


def test_extended_only_parameters_are_dropped(tmp_path):
    f = _write_map(tmp_path / "map_ext.pkl", {**MULTI_MEAL_DRAWS, "SI_B2": 1e-3, "kabs_B2": 0.01, "beta_B2": 3.0})
    theta = convert_legacy_twin(f)["theta"]
    assert not {"SI_B2", "kabs_B2", "beta_B2"} & set(theta)
    assert list(theta) == [*MULTI_MEAL_DRAWS, "ke"]


def test_mcmc_draw_selection(tmp_path):
    f, mcmc = _write_mcmc(tmp_path / "mcmc_day_1.pkl", MULTI_MEAL_DRAWS)

    twin = convert_legacy_twin(f)
    assert twin["legacy"]["twinning_method"] == "mcmc"
    assert twin["legacy"]["mcmc_draw"] == "representative"
    assert twin["theta"]["Gb"] == mcmc["Gb"]["samples_1"][0]

    assert convert_legacy_twin(f, mcmc_draw=3)["theta"]["SG"] == mcmc["SG"]["samples_1000"][3]
    assert convert_legacy_twin(f, mcmc_draw="median")["theta"]["SG"] == np.median(mcmc["SG"]["samples_1000"])
    assert convert_legacy_twin(f, mcmc_draw="mean")["theta"]["SG"] == np.mean(mcmc["SG"]["samples_1000"])

    with pytest.raises(ValueError, match="out of range"):
        convert_legacy_twin(f, mcmc_draw=1000)
    with pytest.raises(ValueError, match="mcmc_draw must be"):
        convert_legacy_twin(f, mcmc_draw="best")


def test_saved_chains_with_unimportable_classes_still_load(tmp_path):
    """A ``save_chains=True`` twin embeds objects whose classes do not exist in 2.x."""
    mod = types.ModuleType("legacy_only_module")

    class Sampler:
        def __init__(self):
            self.chain = np.zeros(3)

    Sampler.__module__ = "legacy_only_module"
    Sampler.__qualname__ = "Sampler"
    mod.Sampler = Sampler
    sys.modules["legacy_only_module"] = mod
    try:
        f, mcmc = _write_mcmc(tmp_path / "mcmc_chains.pkl", MULTI_MEAL_DRAWS,
                              extra={"sampler": Sampler(), "tau": 1.0, "thin": 1, "burnin": 10})
    finally:
        del sys.modules["legacy_only_module"]

    with pytest.raises(ModuleNotFoundError):
        with open(f, "rb") as fh:
            pickle.load(fh)

    twin = convert_legacy_twin(f)
    assert twin["theta"]["Gb"] == mcmc["Gb"]["samples_1"][0]


def test_rejects_files_that_are_not_legacy_twins(tmp_path):
    new = tmp_path / "twin_new.pkl"
    with open(new, "wb") as f:
        pickle.dump({"theta": {"Gb": 120.0}, "correlations": None, "history": None}, f)
    with pytest.raises(ValueError, match="already a ReplayBG 2.x twin"):
        load_legacy_twin(str(new))

    workspace = tmp_path / "workspace.pkl"
    with open(workspace, "wb") as f:
        pickle.dump({"glucose": {"median": np.zeros(3)}}, f)
    with pytest.raises(ValueError, match="not a py_replay_bg 1.x twin"):
        load_legacy_twin(str(workspace))


def test_save_and_default_name(tmp_path):
    f = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS)
    out = tmp_path / "v2"

    twin = convert_legacy_twin(f, path=str(out))
    assert (out / "twin_day_1.pkl").exists()
    assert load_results(str(out), "day_1", prefix="twin")["theta"] == twin["theta"]

    convert_legacy_twin(f, path=str(out), save_name="custom")
    assert (out / "twin_custom.pkl").exists()


def test_data_builds_rbg_data_and_keeps_legacy_u2ss(tmp_path, multi_meal_df, single_meal_df):
    f = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS, u2ss=0.31)

    with pytest.raises(ValueError, match="body_weight is required"):
        convert_legacy_twin(f, data=multi_meal_df)

    with pytest.warns(UserWarning, match="u2ss computed from data"):
        twin = convert_legacy_twin(f, data=multi_meal_df, body_weight=80.0)
    rbg_data = twin["rbg_data"]
    assert type(rbg_data).__name__ == "MultiMealT1DData"
    assert rbg_data.body_weight == 80.0
    assert rbg_data.u2ss == 0.31

    # 1.x-style timestamp strings are parsed.
    df = single_meal_df.copy()
    df["t"] = df["t"].dt.strftime(clt.LEGACY_TIME_FORMAT)
    f = _write_map(tmp_path / "map_sm.pkl", SINGLE_MEAL_DRAWS, u2ss=float(np.mean(df.basal) * 1000 / 70.0))
    twin = convert_legacy_twin(f, data=df, body_weight=70.0)
    assert type(twin["rbg_data"]).__name__ == "SingleMealT1DData"


def test_converted_twin_replays(tmp_path, multi_meal_df):
    """The converted file is a drop-in input for the 2.x replay workflow."""
    u2ss = float(np.mean(multi_meal_df.basal) * 1000 / 100.0)
    f = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS, u2ss=u2ss)
    convert_legacy_twin(f, path=str(tmp_path), data=multi_meal_df, body_weight=100.0)

    twin = load_results(str(tmp_path), "day_1", prefix="twin")
    rbg_data = twin["rbg_data"]
    model = MultiMealT1DModel(u2ss=rbg_data.u2ss, tsteps=rbg_data.tsteps,
                              theta0=to_typed_f64_dict(twin["theta"]), t_start=rbg_data.t_start)
    out = ReplayBG(verbose=False, plot_mode=False).replay(rbg_data=rbg_data, model=model)

    assert out["output"].shape == (rbg_data.tsteps,)
    assert np.all(np.isfinite(out["output"]))
    assert model.Gb == MULTI_MEAL_DRAWS["Gb"]
    assert model.beta_B == 12


def test_cli(tmp_path, capsys):
    a = _write_map(tmp_path / "map_day_1.pkl", MULTI_MEAL_DRAWS)
    b, _ = _write_mcmc(tmp_path / "mcmc_day_2.pkl", MULTI_MEAL_DRAWS)
    out = tmp_path / "v2"

    assert clt.main([a, b, "-o", str(out), "--mcmc-draw", "median"]) == 0
    assert (out / "twin_day_1.pkl").exists() and (out / "twin_day_2.pkl").exists()
    assert "no rbg_data" in capsys.readouterr().out

    # A bad file is reported, the others are still converted, exit status is 1.
    bad = tmp_path / "bad.pkl"
    with open(bad, "wb") as f:
        pickle.dump({"glucose": 1}, f)
    assert clt.main([str(bad), a, "-o", str(out), "--overwrite"]) == 1
    assert "FAILED" in capsys.readouterr().err

    # Existing output files are kept unless --overwrite is given.
    before = (out / "twin_day_1.pkl").read_bytes()
    assert clt.main([a, "-o", str(out), "--mcmc-draw", "mean"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert (out / "twin_day_1.pkl").read_bytes() == before

    # Two inputs that map to the same output name are refused up front.
    clash, _ = _write_mcmc(tmp_path / "mcmc_day_1.pkl", MULTI_MEAL_DRAWS)
    with pytest.raises(SystemExit):
        clt.main([a, clash, "-o", str(tmp_path / "v3")])
    assert not (tmp_path / "v3").exists()

    with pytest.raises(SystemExit):
        clt.main([a, b, "-o", str(out), "--name", "x"])
    with pytest.raises(SystemExit):
        clt.main([a, "-o", str(out), "--data", "whatever.csv"])
