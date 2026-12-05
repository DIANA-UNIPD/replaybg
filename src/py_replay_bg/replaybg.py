from typing import Dict

import numpy as np

from py_replay_bg.callbacks.context import ReplayContext
from py_replay_bg.environment import Environment
from py_replay_bg.twinner.twinner import Twinner
from py_replay_bg.utils.save_results import save_results


class ReplayBG:
    """A class that represents the core entry point of the ReplayBG framework.

    ReplayBG is a digital-twin framework for Type 1 Diabetes glucose dynamics.
    It fits a physiological model to recorded data (the twinning step, exposed by
    :meth:`twin`) and then simulates counterfactual scenarios with the fitted
    model (the replay step, exposed by :meth:`replay`).

    ...
    Attributes
    ----------
    environment : Environment
        An Environment object collecting the hyperparameters (integration time,
        random seed, plot mode, verbosity) shared by the twinning and replay
        procedures.

    Methods
    -------
    twin(rbg_data, model, unknown_parameters_prior, ...):
        Runs the ReplayBG twinning (model identification) procedure.
    replay(rbg_data, model, callbacks, sensor, ...):
        Runs the ReplayBG replay (forward simulation) procedure.
    """

    def __init__(self,
                 ts: int = 1,
                 seed: int = 1,
                 plot_mode: bool = True, verbose: bool = True
                 ):
        """Constructs all the necessary attributes for the ReplayBG object.

        Parameters
        ----------
        ts : int, optional, default : 1
            An integer that specifies the integration time (in minutes).
        seed : int, optional, default : 1
            An integer that specifies the random seed. For reproducibility.
        plot_mode : bool, optional, default : True
            A boolean that specifies whether to show the plot of the results or not.
        verbose : bool, optional, default : True
            A boolean that specifies the verbosity of ReplayBG.
        """

        # TODO: Validate input

        # Initialize the environment parameters
        self.environment = Environment(ts=ts,
                                       seed=seed,
                                       plot_mode=plot_mode,
                                       verbose=verbose)

    def twin(self, rbg_data,
             model: object = None,
             unknown_parameters_prior: Dict = None,
             correlations: Dict = None,
             proxies: list | None = None,
             n_starts: int = 64,
             n_polish: int = 8,
             parallelize: bool = False, n_jobs: int | None = None,
             log_history: bool = False,
             path: str | None = None, save_name: str | None = None,
             ) -> Dict:
        """Runs the ReplayBG twinning procedure.

        Estimates the unknown model parameters ``theta`` from the recorded data
        via MAP estimation (multi-start Powell optimisation), delegating the work
        to a :class:`~twinner.twinner.Twinner`.

        If ``path`` is provided, the twinning results (the returned dictionary
        plus ``rbg_data``) are pickled to
        ``<path>/twin_<save_name>.pkl``. When ``save_name`` is omitted it
        defaults to ``twin_YYYY_mm_dd.pkl``.

        Parameters
        ----------
        rbg_data : object
            A data object (e.g. ``MultiMealT1DData``) holding the inputs, output
            timestamps and observed glucose values consumed by the model.
        model : object, optional, default : None
            A model instance implementing the model interface contract
            (``reset(theta0, g0, u0)``, ``step(u, t)``, ``output(t)``).
        unknown_parameters_prior : dict, optional, default : None
            A dictionary defining which parameters to estimate. Each entry maps a
            parameter name to a dict with keys ``prior`` (a distribution with
            ``log_pdf``, ``cdf`` and ``sample``), ``min``, ``max`` and optional
            ``integer``.
        correlations : dict, optional, default : None
            Optional pairwise prior correlations between parameters, specified as
            ``{(name_a, name_b): rho}`` with ``rho`` in ``[-1, 1]`` (unlisted
            pairs default to 0). When provided, the joint prior becomes a
            Gaussian copula over the named parameters: their marginals stay
            exactly as declared in ``unknown_parameters_prior`` and only the
            dependence structure is added. Correlated parameters must use a
            distribution that provides a ``cdf`` method. When ``None`` the
            parameters are treated as independent (the previous behaviour).
        proxies : list or None, optional, default : None
            Prior proxies: objects with a ``penalty(model, rbg_data)`` method
            whose non-negative result (log-posterior units) is subtracted from
            the log prior at every evaluation. They let the prior constrain how
            the model *responds*, not only single parameters; see
            :mod:`py_replay_bg.proxies`.
        n_starts : int, optional, default : 64
            An integer that specifies the number of multi-start optimisations.
        n_polish : int, optional, default : 8
            The number of best multi-start results (with distinct objectives)
            refined with a tight-tolerance polish; the best polished result is
            kept. Polishing several starts is far more reliable than polishing
            only the best one, since the raw ranking is a poor guide to which
            start polishes into the best optimum. The polishes run in parallel
            (on ``n_jobs``) when ``parallelize`` is ``True``. ``1`` polishes only
            the best start.
        parallelize : bool, optional, default : False
            A boolean that specifies whether to run the multi-start optimisation
            in parallel using multiprocessing.
        n_jobs : int or None, optional, default : None
            The number of parallel jobs to use. If ``None``, all available CPUs
            are used.
        log_history : bool, optional, default : False
            A boolean that specifies whether to record the optimisation history.
        path : str or None, optional, default : None
            The directory where the results are pickled. If ``None``, results are
            not saved to disk.
        save_name : str or None, optional, default : None
            The file name used when saving the results. If ``None``, it defaults
            to ``twin_YYYY_mm_dd.pkl``.

        Returns
        -------
        dict
            A dictionary with keys ``theta`` (the estimated parameters as a
            name->value mapping), ``correlations`` (the prior correlations used,
            or ``None``), ``proxies`` (one report per prior proxy at the
            estimate, or ``None``) and ``history`` (the optimisation history
            when ``log_history`` is ``True``, otherwise ``None``).
        """
        # TODO: validate the inputs

        # Initialize the twinner
        twinner = Twinner(parallelize=parallelize, n_jobs=n_jobs, n_starts=n_starts, n_polish=n_polish,
                          log_history=log_history, verbose=self.environment.verbose)

        # Run the twinning procedure
        theta_estimated = twinner.twin(model=model,
                                       rbg_data=rbg_data,
                                       unknown_parameters_prior=unknown_parameters_prior,
                                       correlations=correlations,
                                       proxies=proxies)

        ret = {
            'theta': dict(zip(unknown_parameters_prior.keys(), theta_estimated['x'])),
            'correlations': correlations,
            'proxies': theta_estimated.get('proxies'),
            'history': twinner.history if log_history else None,
        }

        # Save results if a destination path was provided
        if path is not None:
            save_results({**ret, 'rbg_data': rbg_data}, path, save_name, prefix='twin')

        return ret

    def replay(self, rbg_data,
               model: object = None,
               callbacks: list | None = None,
               sensor: object = None,
               continue_sensor: bool = False,
               path: str | None = None, save_name: str | None = None,
               ) -> Dict:
        """Runs ReplayBG replay procedure.

        Replays the recorded inputs through the model, optionally letting
        user-supplied control policies act at every integration minute. Each
        ``callback`` (a :class:`~callbacks.callback.ReplayCallback`) is invoked
        before the model steps and may modify the inputs for the current step via
        the :class:`~callbacks.context.ReplayContext` it receives.

        An optional ``sensor`` (a :class:`~sensors.sensor.Sensor`) observes the model
        output and produces a measurement of it at its own cadence (``sensor.ts``). The
        measurement is exposed to the callbacks via ``ctx.measurement`` (held between
        samples), so closed-loop policies act on the realistic, noisy signal rather than
        the true output. The sensor is output-agnostic: it sees only ``model.output(k)``.
        When no sensor is supplied, ``ctx.measurement`` carries the true output, so
        behaviour is unchanged.

        By default the sensor is reconnected (fresh error realization, seeded with
        ``environment.seed``) at the start of every replay. With
        ``continue_sensor=True`` the sensor carried in from a previous replay keeps
        its error realization, noise memory and age instead, so a multi-day
        recording replayed one segment at a time sees one continuous sensor.

        If ``path`` is provided, the returned dict is pickled to
        ``<path>/replay_<save_name>.pkl``. When ``save_name`` is omitted it
        defaults to ``replay_YYYY_mm_dd.pkl``.

        Parameters
        ----------
        rbg_data : object
            A data object (e.g. ``MultiMealT1DData``) holding the inputs to be
            replayed through the model.
        model : object, optional, default : None
            A model instance implementing the model interface contract
            (``reset(theta0, g0, u0)``, ``step(u, t)``, ``output(t)``).
        callbacks : list or None, optional, default : None
            A list of :class:`~callbacks.callback.ReplayCallback` control policies
            invoked before each model step. Each may modify the current-step
            inputs to implement a closed-loop policy.
        sensor : object, optional, default : None
            An optional :class:`~sensors.sensor.Sensor` that observes the model
            output and produces a (noisy, sub-sampled) measurement at its own
            cadence. When ``None``, callbacks observe the true model output.
        continue_sensor : bool, optional, default : False
            If ``True``, do not reseed the RNG nor reconnect ``sensor``: keep its
            current error realization and noise memory, and keep counting its age
            (``sensor.age(k)``) from where the previous replay left it. Use it to
            replay consecutive segments with the same sensor. Ignored without a
            sensor.
        path : str or None, optional, default : None
            The directory where the results are pickled. If ``None``, results are
            not saved to disk.
        save_name : str or None, optional, default : None
            The file name used when saving the results. If ``None``, it defaults
            to ``replay_YYYY_mm_dd.pkl``.

        Returns
        -------
        dict
            A dictionary with keys:
            ``output`` (predicted interstitial glucose at integration resolution),
            ``input`` (applied inputs at integration resolution, shape
            ``(tsteps, n)``),
            ``data_to_input`` (channel index -> name mapping),
            ``actions`` (flat list of action records logged by callbacks) and,
            only when a sensor is supplied,
            ``measurement`` (sensor samples at sensor cadence) and
            ``measurement_time`` (integration-step index of each sample).
        """
        # TODO: validate the inputs
        # Re-seed the model from the recorded data before replaying: reset() with
        # the model's own theta0 (unchanged) plus the first measured glucose and
        # the true t=0 input row, so the replay starts at the observed glucose
        # (matches the twinning start and the 1.x methodology) instead of the
        # model's construction-time placeholder. See Model.reset() for exactly
        # when g0/u0 take effect (skipped on carry-over segments or an explicit x0).
        if hasattr(model, "reset") and hasattr(model, "theta0") and len(rbg_data.y_idxs) > 0:
            g0 = float(rbg_data.y[rbg_data.y_idxs[0]])
            model.reset(model.theta0, g0, rbg_data.u[0])

        n_ch = rbg_data.u.shape[1]
        out = np.zeros(rbg_data.tsteps, )
        replayed_u = np.zeros((rbg_data.tsteps, n_ch))

        out[0] = model.output(0)
        replayed_u[0] = rbg_data.u[0]

        callbacks = callbacks or []
        for cb in callbacks:
            cb.rbg_data = rbg_data
        ctx = ReplayContext(rbg_data=rbg_data, model=model,
                            output_history=out, input_history=replayed_u)

        use_sensor = sensor is not None
        if use_sensor:
            if not continue_sensor:
                # Seed the global RNG and (re)connect the sensor under that seed so
                # its whole error realization (sampled parameters + per-step noise)
                # is reproducible, regardless of when the sensor object was
                # constructed.
                np.random.seed(self.environment.seed)
                sensor.connect_new(connected_at=0)
            ts = sensor.ts
            # Integration steps per day, to express the sensor's age in days.
            steps_per_day = 24 * 60 / self.environment.ts
            n_samp = (rbg_data.tsteps - 1) // ts + 1
            measurement = np.full(n_samp, np.nan)
            measurement_time = np.zeros(n_samp, dtype=int)
            if sensor.age(0) >= sensor.max_lifetime:
                sensor.connect_new(connected_at=0)
            measurement[0] = sensor.measure(out[0], past_values=out[:0],
                                            t=sensor.age(0) / steps_per_day)
            measurement_time[0] = 0
            # Zero-order-held measurement at integration resolution (for ctx history).
            meas_hold = out.copy()
            meas_hold[0] = measurement[0]
            ctx.measurement_history = meas_hold

        for k in range(1, rbg_data.tsteps):
            ctx._advance(k, rbg_data.u[k].copy())
            # Latest measurement available to a controller acting at step k.
            ctx.measurement = meas_hold[k - 1] if use_sensor else out[k - 1]
            for cb in callbacks:
                ctx._active_cb = cb.name or type(cb).__name__
                cb.action(ctx)
            model.step(ctx.u, k)
            out[k] = model.output(k)
            replayed_u[k] = ctx.u

            if use_sensor:
                if k % ts == 0:
                    if sensor.age(k) >= sensor.max_lifetime:
                        sensor.connect_new(connected_at=k)
                    j = k // ts
                    measurement[j] = sensor.measure(
                        out[k], past_values=out[:k],
                        t=sensor.age(k) / steps_per_day)
                    measurement_time[j] = k
                    meas_hold[k] = measurement[j]
                else:
                    meas_hold[k] = meas_hold[k - 1]

        ret = {
            'output': out,
            'input': replayed_u,
            'data_to_input': rbg_data.data_to_input,
            'actions': ctx._actions,
        }
        if use_sensor:
            ret['measurement'] = measurement
            ret['measurement_time'] = measurement_time
            # Rebase the connection step onto the next run's step frame, so a
            # sensor carried over with continue_sensor=True keeps aging
            # contiguously (the next run's step 0 follows this run's last step).
            sensor.connected_at -= rbg_data.tsteps

        # Save results if a destination path was provided
        if path is not None:
            save_results({**ret}, path, save_name, prefix='replay')

        return ret
