# Environment

The configuration object shared by twinning and replay (held on
`ReplayBG.environment`). Note that a bare `Environment()` defaults to `seed=42`,
whereas `ReplayBG()` creates one with `seed=1`.

::: py_replay_bg.environment.Environment

## JIT switch

The same module exports the decorators the built-in models are compiled with:
`jitclass_` and `njit_`. They are Numba's `jitclass` and `njit`, or no-ops when
the module-level `DEBUG` flag is set to `True` (plain Python, so you can step
through a model with a debugger). See
[Custom Blueprint](../blueprints/custom.md).
