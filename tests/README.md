# Tests

Unit test suite for ReplayBG, run with [pytest](https://docs.pytest.org/).

## Running

```bash
# All tests
uv run pytest

# A single file / test
uv run pytest tests/test_distributions.py
uv run pytest tests/test_numba_dicts.py::test_basic_conversion

# Verbose
uv run pytest -v

# Skip the slow end-to-end twinning tests
uv run pytest -m "not slow"
```

Configuration lives in `pyproject.toml` under `[tool.pytest.ini_options]`.
The package uses a src layout (`src/py_replay_bg`) and is installed editable by
`uv sync`, so tests import `from py_replay_bg.distributions import Normal`;
test-local helpers (`conftest.py`, `dataclass_contract.py`) resolve via pytest's
prepend import mode.

## Layout

- `conftest.py` — shared fixtures: `env` (a default `Environment`) and the
  in-memory input dataframes `single_meal_df`, `multi_meal_df`,
  `multi_meal_extended_df` reused across the data tests.
- `dataclass_contract.py` — not a test module; shared assertion helpers
  (`assert_shared_contract`, `assert_meal_routing`) covering the identical
  time / insulin / meal-core / `u`-matrix pipeline of the multi-meal classes.
- `test_distributions.py` — prior distributions (`Normal`, `LogNormal`, `Gamma`,
  `Uniform`), full method coverage: constructor, `evaluate` (pdf), `cdf`
  (vs `scipy` + support/edge cases), and `sample` (bounds, seed-reproducibility,
  clipping).
- `test_numba_dicts.py` — `to_typed_f64_dict` conversion helper.
- `test_environment.py` — `Environment` defaults and the `identity` decorator.
- `test_single_meal_data.py` — `SingleMealT1DData`: full conversion contract
  (time/hour/minute expansion, glucose/`y_idxs`, insulin & meal scaling, labels,
  raw `*_data` arrays, `u` matrix, custom `data_to_input`).
- `test_multi_meal_data.py` — `MultiMealT1DData`: shared contract + B/L/D/S/H
  meal-label routing + `data_to_input` map.
- `test_multi_meal_extended_data.py` — `MultiMealExtendedT1DData`: shared
  contract + routing including the second-occurrence channels (B2/L2/S2).
- `test_twinner.py` — `Twinner` (MAP estimator): deterministic unit tests for
  `_build_correlation_structure` and the objective methods (`_log_prior`,
  `_log_likelihood`, `_log_posterior`, incl. the Gaussian-copula correction and
  integer rounding), plus end-to-end `twin()` runs on the real single-meal
  model — over one real day (`example/data_day_1.parquet` +
  `example/patient_info.parquet`) — checking the return contract,
  rounding/clipping, determinism and recovery of a known `SI` from noise-free
  synthetic data.
- `test_proxies.py` — prior proxies: the band penalty and the generic `Proxy`
  base; the twinner hook (`proxies`) driven with a toy
  model, which is what keeps the twinner model-agnostic; and the T1D proxies
  (`SuspensionRise`, `HypotreatmentRise`, `InsulinTLate50`) pinned to ReplayBG's
  own replay of the scenario each stands for, on all three models. The proxies
  re-implement the models' integration steps, so these fail if a model's
  equations change.
- `test_configurations.py` — `recommended_multi_meal_t1d`: estimated
  parameters, the model defaults of the ones it leaves out, meal-dependent `kabs`, valid correlations, the changes made by
  `proxies=True`, and that every name exists on the model and in `twin()`.
- `test_single_meal_model.py` — end-to-end twinning **replicability** for the
  single-meal model: fits the full 10-parameter prior over
  `example/data_two_day_extended.parquet` sliced to 04:00 of the second day
  (~22 h, 265 samples) and asserts that two `twin()` runs return byte-identical
  parameters, checked per `n_starts` setting (1 and 4). Also pins the twinned
  parameters as golden values (`GOLDEN_X`) so the fit can't drift silently
  across suite runs; regenerate them if the model/optimiser/deps change.
- `test_multi_meal_model.py` — the multi-meal counterpart of the above: same
  data slice and replicability + golden-value checks, but fitting the full
  18-parameter multi-meal prior (per-meal `SI_*` / `kabs_*` / `beta_*`
  channels) with the `MultiMealT1DModel` (needs `t_start`). Also `slow`.
- `test_multi_meal_extended_model.py` — the extended variant: replicability +
  golden checks with the `MultiMealExtendedT1DModel`, fitting 25 parameters
  (multi-meal prior + the second-occurrence channels `kabs_B2`/`kabs_L2`/
  `kabs_S2`/`beta_B2`/`beta_L2`/`beta_S2`/`SI_B2`). Uses the *entire*
  `data_two_day_extended` trace (~29 h, 349 samples) so the second-day B2/S2
  meals exercise those channels (there is no L2 meal, so `kabs_L2`/`beta_L2`
  stay unconstrained). Heaviest test; `slow`.
- `test_sensors.py` — the CGM sensors and their use in `replay()`: default
  10-day lifetime, `Sensor.age` / `add_offset` / `connect_new`, that
  `Vettoretti19CGM.measure` uses the age it is given without re-adding
  `t_offset`, the age-in-days conversion (incl. `environment.ts != 1`),
  lifetime reconnections, and `continue_sensor=True` (aging across runs,
  offsets, end-of-life reconnection, and a split chain of runs matching one
  long replay bit for bit). Uses a constant-output stub model and data stub.
- `test_plot_utils.py` — the plotting utilities (`plot_replay`,
  `plot_twinning_history` and the shared `utils/plot_common.py`). Asserts what
  the figures *contain* rather than how they look: that every logged callback
  action reaches the canvas and is labelled with the field actually plotted, that
  channels are stemmed or stepped according to their sparsity, that
  `mask_inputs` / `input_groups` resolve as documented, that each history panel is
  filtered by its own non-finite values, and that the hover crosshair reads dense
  and sparse series correctly without disturbing the data limits. Renders on the
  `Agg` backend, so no display is needed.

- `test_model_seeding.py` — `reset(theta0, g0, u0)` cold-start seeding on all
  three models: `g0` seeds `G`/`IG`, is ignored with an explicit `x0` or on
  carry-over segments, and `u0` is re-seeded on every reset.
- `test_replay.py` — `replay()` seeds the model from the first observed glucose,
  and `ReplayContext.t_hour` follows the current step.
- `test_convert_legacy_twin.py` — conversion of `py_replay_bg` 1.x twins (MAP and
  MCMC) to the 2.x format: name-by-name mapping, truncated meal delays, MCMC draw
  selection, lenient loading of saved chains, `rbg_data` embedding, the
  command-line interface, and a replay of the converted twin.

The Numba `@jitclass` model classes are unit-tested directly only for `reset()`
seeding; their dynamics are covered indirectly through the `slow` end-to-end
twinning runs.

## Adding tests

Add `test_*.py` files under `tests/`. Keep them fast and free of network
I/O (file I/O is limited to the bundled `example/*.parquet` traces and `tmp_path`). Note the model classes are Numba `@jitclass` compiled, so the first test
that touches them pays a one-time JIT compilation cost.
