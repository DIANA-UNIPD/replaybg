"""Interval (x0-chained) replay example (multi-meal model).

Loads the per-day twinning results produced by ``twin_multi_meal_intervals.py``
and replays them **one day at a time**, chaining the days together: the final
state of each replayed day is carried into the next as the initial condition
``x0`` (rescaled by that day's parameters ``theta_prev``). No twinning happens
here.

This mirrors the interval twinning workflow on the replay side, so the whole
multi-day simulation is reconstructed from independent per-day models joined by
their carry-over state, then shown as one continuous trace.

All days are observed by **one continuous CGM sensor**: the same
``Vettoretti19CGM`` object is passed to every replay, with
``continue_sensor=True`` from day 2 on, so the sensor keeps its error
realization, noise memory and age across the day boundaries instead of being
replaced by a fresh one each day.
"""

from multiprocessing import freeze_support

import os
import matplotlib.pyplot as plt

from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel
from py_replay_bg import ReplayBG
from py_replay_bg.sensors import Vettoretti19CGM
from py_replay_bg.utils.agata_analysis import analyze_replay
from py_replay_bg.utils.load_results import load_results
from py_replay_bg.utils.numba_dicts import to_typed_f64_dict
from py_replay_bg.utils.plot_replay import plot_replay_intervals

if __name__ == '__main__':
    freeze_support()
    save_folder = os.path.join(os.path.abspath(''), 'results')

    # Create ReplayBg instance
    rbg = ReplayBG()

    # Discover how many days the twinning step produced.
    day_names = []
    n = 1
    while os.path.exists(os.path.join(save_folder, f'twin_multi_meal_intervals_day{n}.pkl')):
        day_names.append(f'multi_meal_intervals_day{n}')
        n += 1
    if not day_names:
        raise FileNotFoundError(
            "No twin_multi_meal_intervals_day<n>.pkl found — run "
            "twin_multi_meal_intervals.py first.")

    # One CGM sensor shared by all days (connected, and seeded, by the day-1 replay).
    sensor = Vettoretti19CGM()

    # Replay each day in turn, carrying the previous day's final state forward.
    replay_list = []
    prev_model = None
    for save_name in day_names:
        twin = load_results(save_folder, save_name, prefix='twin')
        theta_estimated = twin['theta']
        rbg_data = twin['rbg_data']

        # Day 1 is a cold start; later days inherit x0 (carry-over state) and
        # theta_prev (previous-day parameters) from the previous replayed model.
        if prev_model is None:
            model = MultiMealT1DModel(u2ss=rbg_data.u2ss, tsteps=rbg_data.tsteps,
                                      theta0=to_typed_f64_dict(theta_estimated),
                                      t_start=rbg_data.t_start)
        else:
            model = MultiMealT1DModel(u2ss=rbg_data.u2ss, tsteps=rbg_data.tsteps,
                                      theta0=to_typed_f64_dict(theta_estimated),
                                      t_start=rbg_data.t_start,
                                      x0=prev_model.get_final_x0(),
                                      theta_prev=prev_model.get_theta())

        # Day 1 connects a fresh sensor; later days continue the same one.
        out = rbg.replay(rbg_data=rbg_data,
                         model=model,
                         sensor=sensor,
                         continue_sensor=prev_model is not None,
                         path=save_folder, save_name=save_name)

        # Fold the AGATA metrics back into the saved replay pickle.
        analyze_replay(out, ts=5, verbose=rbg.environment.verbose,
                       path=save_folder, save_name=save_name)

        # After replay the model holds this day's final state; keep it to seed
        # the next day.
        prev_model = model
        replay_list.append(out)

        # The sensor's age at the start of the next day (0 = the step after this
        # day's last one), in days: it keeps growing across the chain.
        print(f"{save_name}: sensor age at end of day = "
              f"{sensor.age(0) * rbg.environment.ts / (24 * 60):.3f} days")

    # Continuity check: each replayed day should start where the previous ended.
    print("\nReplay carry-over continuity (IG, mg/dL):")
    for i in range(1, len(replay_list)):
        prev_end = replay_list[i - 1]['output'][-1]
        this_start = replay_list[i]['output'][0]
        print(f"  day{i} end = {prev_end:8.3f}  |  day{i + 1} start = {this_start:8.3f}"
              f"  |  Δ = {abs(this_start - prev_end):.3e}")

    # Plot the whole multi-day replay as one continuous figure. Hide the t_hour channel.
    mask_inputs = [i for i, name in replay_list[0]["data_to_input"].items()
                   if name == 't_hour']
    fig = plot_replay_intervals(replay_list, thresholds=[70, 180],
                                input_groups=[[0, 1, 2, 3, 4], [5], [6]],
                                mask_inputs=mask_inputs)
    fig.show()
    plt.show()
