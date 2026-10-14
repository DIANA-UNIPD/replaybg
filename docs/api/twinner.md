# Twinner

The MAP optimiser behind `ReplayBG.twin()` (multi-start Powell, polish of the
`n_polish` best distinct starts, optional parallelism). Used directly, `Twinner`
defaults to `parallelize=True` (unlike `ReplayBG.twin()`, which defaults to
`False`), exposes `polish=False` to skip the polish, and `twin()` returns
`{'fun', 'x'}` (the best negative log-posterior and parameter vector).

::: py_replay_bg.twinner.twinner.Twinner
