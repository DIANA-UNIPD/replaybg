# Changelog

All notable changes to `py-replay-bg` are documented here. This project follows
[PEP 440](https://peps.python.org/pep-0440/) versioning; pre-releases (e.g. `2.0.0b1`) are
**not** installed by a plain `pip install` — pass `--pre` to opt in.

## 2.0.0b5 — 2026-12-05 (beta)

- **Prior proxies**: `ReplayBG.twin()` and `Twinner.twin()` take a new optional
  `proxies` list. A proxy is any object with a `penalty(model, rbg_data)` method;
  the penalties are subtracted from the log prior at every evaluation, so the
  prior can constrain how the model responds and not only single parameters.
  The twinner stays model-agnostic. New `py_replay_bg.proxies` package: the
  generic `Proxy` base (pass band, warn band, quadratic-then-linear penalty) and
  three literature-based proxies for the T1D models, `SuspensionRise`,
  `HypotreatmentRise` and `InsulinTLate50`, with the prior bounds that go with
  them (`SG_MIN`, `GB_MAX`, `KD_MIN`). `twin()` returns a `proxies` entry with
  one report per proxy at the estimate.
- **Changed model defaults**: in the three T1D models, `ka2` defaults to 0.0137
  (was 0.014) and `ke` to 0.1248 (was 0.127), the medians of their priors.
  Twinning and replay change wherever these parameters are not set explicitly.
  In particular, a twin saved by an earlier 2.x version, whose `theta` holds
  only the estimated parameters, replays differently unless the old values are
  added to `theta` (`{'ka2': 0.014, 'ke': 0.127}` for the ones it did not
  estimate). `convert_legacy_twin` does this for 1.x twins. The golden values of
  the `slow` twinning tests were regenerated.
- **Recommended configuration**: new
  `py_replay_bg.configurations.recommended_multi_meal_t1d(meals, proxies)`,
  which returns the `twin()` arguments recommended for the multi-meal blueprint
  (12 estimated parameters, `ka2`, `ke` and `p2` at the model defaults, seven
  prior correlations, 512 starts with 8 polished), optionally with the
  prior proxies. Its priors are bounded as in the evaluation of the proxies,
  with `f` in [0.3, 1.5] and `kd` in [0, 0.5]. New `example/twin_multi_meal_recommended.py`.
- Without `proxies` the twinning objective is unchanged.
- Added `tests/test_proxies.py` and `tests/test_configurations.py`.

## 2.0.0b4 — 2026-11-21 (beta)

- **Migration from 1.x**: new `py_replay_bg.utils.convert_legacy_twin` module, which
  converts twins saved by `py_replay_bg` 1.x (`results/map/map_*.pkl`,
  `results/mcmc/mcmc_*.pkl`) into 2.x `twin_*.pkl` files, from Python
  (`convert_legacy_twin()`) or the command line
  (`python -m py_replay_bg.utils.convert_legacy_twin`). Added
  `tests/test_convert_legacy_twin.py`.
- Documentation: the [migration guide](https://DIANA-UNIPD.github.io/replaybg/migration/)
  is now written, and several pages were corrected against the code.

## 2.0.0b3 — 2026-10-14 (beta)

- **Top-n polish**: the twinner now polishes the `n_polish` best multi-start
  results with distinct objectives (default 8) and keeps the best polished one,
  instead of polishing only the best raw start. The raw default-tolerance ranking
  is a poor guide to which start polishes into the best optimum. `n_polish` is a
  new optional argument of `ReplayBG.twin()` and `Twinner`; the polishes run in
  parallel on `n_jobs` when `parallelize=True`. `n_polish=1` restores the
  previous behaviour. The verbose twinning summary now reports the raw starts,
  the polished results and the final objective separately.
- Fixed duplicated rows in the optimisation history (`log_history=True`) in
  parallel mode: each worker returned its whole accumulated history instead of
  only the current start's evaluations.
- Fixed `ReplayContext.t_hour`: it was set once from the first step and never
  refreshed, so callbacks always saw the hour of day of step 0. It now follows
  the current step `k`.
- **CGM sensor fixes**:
    - `Sensor.max_lifetime` is now `1440 * 10` integration steps (10 days at
      `ts=1`); it was `1400 * 10` (about 9.72 days). Replays of 14000 steps or
      more get a different sensor realization, because the reconnection now
      happens at step 14400. Shorter replays are unchanged.
    - `t_offset` is now consistently in integration steps. `replay()` used it
      in steps, but `Vettoretti19CGM.measure` added it to `t` in days. The new
      `Sensor.age(k)` (`k - connected_at + t_offset`) drives both the lifetime
      check (now `age >= max_lifetime`) and the `t` passed to `measure`, which
      is the sensor's age in days with `t_offset` included. Custom sensors must
      not add `t_offset` themselves. The day conversion now honours
      `environment.ts` instead of assuming 1-minute steps.
    - Sharing a sensor across replay runs now works, through the new
      `replay(..., continue_sensor=False)` argument. When `True`, `replay()`
      keeps the sensor's error realization, noise memory and age instead of
      reseeding and reconnecting it. Before, `replay()` always reconnected the
      sensor, which also reset `t_offset`, so `add_offset()` had no effect.
      At the end of a run, `replay()` now rebases `sensor.connected_at` by
      `tsteps`, so back-to-back runs chain contiguously.
    - Added `tests/test_sensors.py`. `example/replay_multi_meal_intervals.py`
      now replays all days with one shared sensor (`continue_sensor=True`).
- Documentation brought in sync with the code: package-qualified imports
  (`py_replay_bg.*`) in every snippet, PyPI install instructions, `cho`/`bolus`
  units (rates per minute over the 5-minute row), the model `reset(theta0, g0,
  u0)` contract, the polish, and API reference rendering (NumPy docstring style).

## 2.0.0b2 — 2026-09-27

- **Model seeding fix**: the model now seeds the first CGM value and insulin
  from the actual starting data instead of basal values (previously the
  simulation's starting point was at basal values regardless of the real
  initial state). `model.reset()`'s signature changed across
  `SingleMealT1DModel`, `MultiMealT1DModel`, and `MultiMealExtendedT1DModel`
  to support this.
- Improved `log_prior` computation.
- Added `tests/test_model_seeding.py` and expanded coverage in `test_replay.py`,
  `test_twinner.py`, and the per-model test files; regenerated the `GOLDEN_X`
  fixtures used by the `slow` end-to-end tests.
- Minor example-script updates.

## 2.0.0b1 — 2026-07-20

First pre-release of the **2.x line**, a ground-up refactor of
[`py_replay_bg`](https://github.com/gcappon/py_replay_bg) 1.x. Published under the same PyPI
name (`py-replay-bg`) as a pre-release, so 1.x remains the default install during the beta.

### Migrating from 1.x

- **Python**: now requires **≥ 3.12** (1.x required ≥ 3.11).
- **Imports**: the public entry point is unchanged — `from py_replay_bg import ReplayBG` still
  works. Internal module paths are now package-qualified, e.g.
  `from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel`,
  `from py_replay_bg.data.multi_meal_t1d_data import MultiMealT1DData`.
- **API**: the twinning/replay workflow was reworked (see the README "Get started" tour and
  the `example/` scripts). Review your scripts against the 2.0 examples before upgrading.
- **Staying on 1.x**: keep using `pip install py-replay-bg` (resolves to the latest stable
  1.x). Once `2.0.0` final ships it becomes the default — pin `py-replay-bg<2` to stay on 1.x.

---

## 1.x

Maintained on the [`gcappon/py_replay_bg`](https://github.com/gcappon/py_replay_bg) repository.
Bug-fix releases (`1.x.z`) continue during the 2.0 beta period. See that repository's history
for 1.x release notes.
