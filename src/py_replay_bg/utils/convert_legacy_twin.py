"""Convert twins saved by ``py_replay_bg`` 1.x into the 2.x twin format.

``py_replay_bg`` 1.x pickled the result of ``rbg.twin()`` to
``<save_folder>/results/map/map_<save_name>.pkl`` (MAP twinning) or
``<save_folder>/results/mcmc/mcmc_<save_name>.pkl`` (MCMC twinning) as::

    {'draws': {<parameter name>: <value>, ...}, 'u2ss': <float>}

where, for MCMC twins, each value is itself a dict of posterior sample sets
(``samples_1000``, ``samples_100``, ``samples_10``, ``samples_1``).

ReplayBG 2.x stores a twin as ``<path>/twin_<save_name>.pkl``::

    {'theta': {<parameter name>: <float>, ...}, 'correlations': ..., 'history': ...,
     'rbg_data': <data object>}

The model equations and the parameter names did not change between the two
lines, so a 1.x twin maps onto a 2.x ``theta`` name by name. This module does
that mapping, either from Python (:func:`convert_legacy_twin`) or from the
command line::

    python -m py_replay_bg.utils.convert_legacy_twin results/map/map_day_1.pkl -o results_v2

Only twins are converted. Replay workspaces (``results/workspaces/*.pkl``) are
simulation outputs, not twins: regenerate them by replaying the converted twin.
"""

import argparse
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

from py_replay_bg.environment import Environment
from py_replay_bg.utils.save_results import save_results

__all__ = ["convert_legacy_twin", "load_legacy_twin"]

# Timestamp format of the 1.x data files (e.g. ``20-Dec-2013 10:35:00``).
LEGACY_TIME_FORMAT = "%d-%b-%Y %H:%M:%S"

# Parameters that exist only inside the 1.x "extended" twinning run. 1.x already
# removed them before saving; they are dropped here too in case a file kept them.
_EXTENDED_ONLY = ("SI_B2", "kabs_B2", "beta_B2", "kabs_L2", "beta_L2", "kabs_S2", "beta_S2")

_MCMC_SAMPLE_SETS = ("samples_1000", "samples_100", "samples_10", "samples_1")


class _Missing:
    """Stand-in for a pickled object whose class cannot be imported here."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _LenientUnpickler(pickle.Unpickler):
    """Unpickler that replaces classes it cannot import with a stand-in.

    A 1.x MCMC twin saved with ``save_chains=True`` embeds the ``emcee`` sampler,
    which references ``emcee`` and 1.x-only modules. Those objects are not needed
    for the conversion, so they are replaced instead of making the load fail.
    """

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _Missing


def load_legacy_twin(legacy_file: str) -> dict:
    """Loads a ``py_replay_bg`` 1.x twin pickle.

    Parameters
    ----------
    legacy_file : str
        Path of a 1.x ``map_<save_name>.pkl`` or ``mcmc_<save_name>.pkl`` file.

    Returns
    -------
    dict
        The unpickled 1.x twinning results, with keys ``draws`` and ``u2ss``.

    Raises
    ------
    ValueError
        If the file is not a 1.x twin (no ``draws`` key), for example a 1.x
        replay workspace or a file that is already in the 2.x format.
    """
    with open(legacy_file, "rb") as f:
        legacy = _LenientUnpickler(f).load()

    if isinstance(legacy, dict) and "theta" in legacy:
        raise ValueError(f"{legacy_file} is already a ReplayBG 2.x twin (it has a 'theta' key).")
    if not isinstance(legacy, dict) or "draws" not in legacy:
        raise ValueError(
            f"{legacy_file} is not a py_replay_bg 1.x twin: expected a dict with a 'draws' key "
            "(the files written to results/map/ and results/mcmc/). Replay workspaces "
            "(results/workspaces/) cannot be converted; replay the converted twin instead.")
    return legacy


# Defaults of the 1.x models that differ from the 2.x ones (0.0137 and 0.1248)
_LEGACY_DEFAULTS = {"ka2": 0.014, "ke": 0.127}


def _theta_from_draws(draws: dict, mcmc_draw) -> tuple[dict, str]:
    """Reduces 1.x ``draws`` to a single 2.x ``theta`` and reports the twinning method."""
    is_mcmc = any(isinstance(v, dict) for v in draws.values())

    theta = {}
    for name, value in draws.items():
        name = str(name)
        if name in _EXTENDED_ONLY:
            continue

        if is_mcmc:
            if mcmc_draw == "representative":
                if "samples_1" not in value:
                    raise ValueError(f"MCMC draws of '{name}' have no 'samples_1' set; "
                                     "use mcmc_draw='median', 'mean' or an integer index.")
                value = value["samples_1"][0]
            else:
                available = [s for s in _MCMC_SAMPLE_SETS if s in value]
                if not available:
                    raise ValueError(f"MCMC draws of '{name}' contain no sample set.")
                samples = np.asarray(value[available[0]], dtype=float)
                if mcmc_draw == "median":
                    value = np.median(samples)
                elif mcmc_draw == "mean":
                    value = np.mean(samples)
                elif isinstance(mcmc_draw, (int, np.integer)) and not isinstance(mcmc_draw, bool):
                    if not 0 <= mcmc_draw < samples.shape[0]:
                        raise ValueError(f"mcmc_draw={mcmc_draw} is out of range: "
                                         f"'{available[0]}' holds {samples.shape[0]} draws.")
                    value = samples[mcmc_draw]
                else:
                    raise ValueError("mcmc_draw must be 'representative', 'median', 'mean' "
                                     f"or an integer index, got {mcmc_draw!r}.")

        value = float(value)
        # Meal delays are integer minutes: 1.x truncated them when simulating and
        # so does the 2.x model. Store the value that is actually used.
        if name == "beta" or name.startswith("beta_"):
            value = float(np.trunc(value))
        theta[name] = value

    return theta, ("mcmc" if is_mcmc else "map")


def _infer_blueprint(theta: dict) -> str | None:
    """Infers the 1.x blueprint from the parameter names."""
    names = set(theta)
    if names & {"SI", "kabs", "beta"}:
        return "single-meal"
    if any(n.startswith(("SI_", "kabs_", "beta_")) for n in names):
        return "multi-meal"
    return None


def _build_rbg_data(data: pd.DataFrame, body_weight: float, blueprint: str, environment: Environment):
    """Prepares the 2.x data object for the recording the twin was fitted on."""
    data = data.copy()
    if not pd.api.types.is_datetime64_any_dtype(data["t"]):
        try:
            data["t"] = pd.to_datetime(data["t"], format=LEGACY_TIME_FORMAT)
        except (ValueError, TypeError):
            data["t"] = pd.to_datetime(data["t"])

    if blueprint == "single-meal":
        from py_replay_bg.data.single_meal_t1d_data import SingleMealT1DData
        return SingleMealT1DData(data=data, body_weight=body_weight, environment=environment)
    from py_replay_bg.data.multi_meal_t1d_data import MultiMealT1DData
    return MultiMealT1DData(data=data, body_weight=body_weight, environment=environment)


def convert_legacy_twin(legacy_file: str,
                        path: str | None = None, save_name: str | None = None,
                        data: pd.DataFrame | None = None, body_weight: float | None = None,
                        blueprint: str | None = None,
                        mcmc_draw: str | int = "representative",
                        environment: Environment | None = None,
                        ) -> dict:
    """Converts a ``py_replay_bg`` 1.x twin into a ReplayBG 2.x twin.

    The 1.x and 2.x models share the same equations, parameter names and units,
    so the conversion is a name-by-name copy of the estimated parameters into
    ``theta``. The defaults of ``ka2`` and ``ke`` differ between the two lines,
    so their 1.x values are added to ``theta`` when 1.x did not estimate them:
    the converted twin keeps the values it was identified with. Two more things
    are adjusted: the meal delays (``beta``, ``beta_B``, ...) are truncated to
    integer minutes, which is what both lines do when simulating, and the
    second-day parameters of the 1.x "extended" twinning (``SI_B2``, ...) are
    dropped, as 1.x did.

    If ``data`` is given, the 2.x data object for that recording is built and
    stored under ``rbg_data``, exactly as ``ReplayBG.twin()`` does, so the
    converted file can be passed straight to the 2.x replay and plotting
    utilities. Its ``u2ss`` is set to the value saved in the 1.x twin, since
    that is the basal steady state the twin was identified with.

    If ``path`` is given, the result is pickled to
    ``<path>/twin_<save_name>.pkl`` and can be read back with
    ``load_results(path, save_name, prefix='twin')``.

    Parameters
    ----------
    legacy_file : str
        Path of the 1.x twin: ``results/map/map_<save_name>.pkl`` or
        ``results/mcmc/mcmc_<save_name>.pkl``.
    path : str or None, optional, default : None
        The directory where the converted twin is pickled. If ``None``, nothing
        is written to disk.
    save_name : str or None, optional, default : None
        The name used when saving. If ``None``, it is the 1.x file name without
        its ``map_``/``mcmc_`` prefix, so ``map_day_1.pkl`` becomes
        ``twin_day_1.pkl``.
    data : pandas.DataFrame or None, optional, default : None
        The recording the twin was fitted on, in the 1.x/2.x data format
        (columns ``t``, ``glucose``, ``cho``, ``bolus``, ``basal``, plus the
        label columns the blueprint needs). ``t`` may hold datetimes or 1.x
        timestamp strings. If ``None``, the result has no ``rbg_data``.
    body_weight : float or None, optional, default : None
        The patient's body weight (kg), the ``bw`` passed to 1.x. Required when
        ``data`` is given.
    blueprint : {'single-meal', 'multi-meal'} or None, optional, default : None
        The 1.x blueprint of the twin. If ``None``, it is inferred from the
        parameter names. Only used to pick the data class when ``data`` is given.
    mcmc_draw : {'representative', 'median', 'mean'} or int, optional, default : 'representative'
        How to reduce an MCMC twin, which holds a posterior sample, to the single
        parameter set 2.x works with. ``'representative'`` takes the ``samples_1``
        realization selected by 1.x; an integer takes that joint draw of the
        largest sample set (``samples_1000``); ``'median'`` and ``'mean'`` are
        computed per parameter over the largest sample set, so the result is not
        a joint draw of the posterior. Ignored for MAP twins.
    environment : Environment or None, optional, default : None
        The environment used to build ``rbg_data``. If ``None``, the default
        ``Environment()`` (1-minute integration step) is used.

    Returns
    -------
    dict
        A dictionary with the keys written by ``ReplayBG.twin()``: ``theta``,
        ``correlations`` (``None``), ``history`` (``None``) and, when ``data``
        is given, ``rbg_data``; plus ``u2ss`` (the basal steady state saved by
        1.x) and ``legacy`` (provenance: source file, twinning method,
        blueprint and the ``mcmc_draw`` used).

    Raises
    ------
    ValueError
        If the file is not a 1.x twin, if ``data`` is given without
        ``body_weight``, or if the blueprint cannot be determined.
    """
    legacy = load_legacy_twin(legacy_file)
    theta, method = _theta_from_draws(legacy["draws"], mcmc_draw)
    u2ss = legacy.get("u2ss")
    u2ss = None if u2ss is None else float(u2ss)

    if blueprint is None:
        blueprint = _infer_blueprint(theta)
    elif blueprint not in ("single-meal", "multi-meal"):
        raise ValueError(f"blueprint must be 'single-meal' or 'multi-meal', got {blueprint!r}.")

    # Keep the 1.x value of the parameters whose default changed in 2.x
    for name, value in _LEGACY_DEFAULTS.items():
        theta.setdefault(name, value)

    ret = {
        "theta": theta,
        "correlations": None,
        "history": None,
        "u2ss": u2ss,
        "legacy": {
            "source": os.path.abspath(legacy_file),
            "twinning_method": method,
            "blueprint": blueprint,
            "mcmc_draw": mcmc_draw if method == "mcmc" else None,
        },
    }

    if data is not None:
        if body_weight is None:
            raise ValueError("body_weight is required when data is given (the 'bw' used in 1.x).")
        if blueprint is None:
            raise ValueError("Cannot infer the blueprint from the parameter names; "
                             "pass blueprint='single-meal' or 'multi-meal'.")
        rbg_data = _build_rbg_data(data, body_weight, blueprint, environment or Environment())
        if u2ss is not None:
            if not np.isclose(rbg_data.u2ss, u2ss, rtol=1e-6, atol=0.0):
                warnings.warn(
                    f"u2ss computed from data ({rbg_data.u2ss:.6g}) differs from the one saved in "
                    f"the 1.x twin ({u2ss:.6g}); keeping the 1.x value. Check that data and "
                    "body_weight are the ones the twin was fitted with.", stacklevel=2)
            rbg_data.u2ss = u2ss
        ret["rbg_data"] = rbg_data

    if path is not None:
        if save_name is None:
            save_name = _default_save_name(legacy_file)
        save_results(ret, path, save_name, prefix="twin")

    return ret


def _default_save_name(legacy_file: str) -> str:
    """Strips the 1.x ``map_``/``mcmc_`` prefix and the extension from the file name."""
    stem = os.path.splitext(os.path.basename(legacy_file))[0]
    for prefix in ("map_", "mcmc_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def _read_data(file: str) -> pd.DataFrame:
    """Reads a recording from a ``.csv`` or ``.parquet`` file."""
    if file.lower().endswith((".parquet", ".pq")):
        return pd.read_parquet(file)
    return pd.read_csv(file)


def _mcmc_draw_arg(value: str):
    """Parses the ``--mcmc-draw`` command-line value."""
    if value in ("representative", "median", "mean"):
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "must be 'representative', 'median', 'mean' or an integer index") from None


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. See ``--help``."""
    parser = argparse.ArgumentParser(
        prog="python -m py_replay_bg.utils.convert_legacy_twin",
        description="Convert twins saved by py_replay_bg 1.x (results/map/map_*.pkl, "
                    "results/mcmc/mcmc_*.pkl) into ReplayBG 2.x twins (twin_*.pkl).")
    parser.add_argument("legacy_files", nargs="+", metavar="LEGACY_PKL",
                        help="1.x twin file(s) to convert")
    parser.add_argument("-o", "--out", required=True, metavar="DIR",
                        help="directory where the 2.x twin_<name>.pkl files are written")
    parser.add_argument("--name", metavar="SAVE_NAME",
                        help="save name of the converted twin (single input file only); "
                             "default: the 1.x file name without its map_/mcmc_ prefix")
    parser.add_argument("--data", metavar="FILE",
                        help="recording the twin was fitted on (.csv or .parquet), to embed "
                             "the prepared rbg_data in the converted twin (single input file only)")
    parser.add_argument("--bw", type=float, metavar="KG",
                        help="patient body weight in kg; required with --data")
    parser.add_argument("--blueprint", choices=("single-meal", "multi-meal"),
                        help="1.x blueprint of the twin; default: inferred from the parameter names")
    parser.add_argument("--mcmc-draw", type=_mcmc_draw_arg, default="representative", metavar="DRAW",
                        help="how to reduce an MCMC twin to one parameter set: 'representative' "
                             "(default), 'median', 'mean' or the integer index of a posterior draw")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace twin_<name>.pkl files that already exist in the output directory")
    args = parser.parse_args(argv)

    if len(args.legacy_files) > 1 and (args.name or args.data):
        parser.error("--name and --data can only be used with a single input file")
    if args.data and args.bw is None:
        parser.error("--bw is required with --data")

    # Two inputs must not land on the same output file (e.g. map_day_1.pkl and
    # mcmc_day_1.pkl both become twin_day_1.pkl): refuse rather than overwrite.
    save_names = [args.name or _default_save_name(f) for f in args.legacy_files]
    clashes = sorted({n for n in save_names if save_names.count(n) > 1})
    if clashes:
        parser.error("several input files would be written to the same output: "
                     + ", ".join(f"twin_{n}.pkl" for n in clashes)
                     + ". Convert them into separate output directories "
                       "(e.g. MAP and MCMC twins apart) or one at a time with --name.")

    data = _read_data(args.data) if args.data else None

    failed = 0
    for legacy_file, save_name in zip(args.legacy_files, save_names):
        out_file = os.path.join(args.out, f"twin_{save_name}.pkl")
        if os.path.exists(out_file) and not args.overwrite:
            failed += 1
            print(f"FAILED {legacy_file}: {out_file} already exists (pass --overwrite to replace it)",
                  file=sys.stderr)
            continue
        try:
            twin = convert_legacy_twin(legacy_file, path=args.out, save_name=save_name,
                                       data=data, body_weight=args.bw,
                                       blueprint=args.blueprint, mcmc_draw=args.mcmc_draw)
        except (OSError, ValueError, KeyError, pickle.UnpicklingError) as e:
            failed += 1
            print(f"FAILED {legacy_file}: {e}", file=sys.stderr)
            continue
        info = twin["legacy"]
        extra = "" if "rbg_data" in twin else ", no rbg_data"
        print(f"{legacy_file} -> {out_file} "
              f"({info['twinning_method']}, {info['blueprint']}, {len(twin['theta'])} parameters{extra})")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
