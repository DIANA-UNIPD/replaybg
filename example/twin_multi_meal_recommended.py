"""Twinning example with the recommended configuration and the prior proxies.

Fits the multi-meal T1D model to one day of data with
``recommended_multi_meal_t1d``: the parameters to estimate, their priors and
prior correlations, and the search settings. With ``PROXIES = True``
it adds the literature-based prior proxies, which keep the twin's response to
a pump suspension, to rescue carbohydrates and to an insulin bolus inside the
ranges observed in people with type 1 diabetes.

The results are saved to ``results/twin_<save_name>.pkl``; point the
``save_name`` of ``replay_multi_meal.py`` to this one to replay the twin.
"""

from multiprocessing import freeze_support

import os
import pandas as pd
import matplotlib.pyplot as plt

from py_replay_bg import ReplayBG
from py_replay_bg.configurations import recommended_multi_meal_t1d
from py_replay_bg.data.multi_meal_t1d_data import MultiMealT1DData
from py_replay_bg.model.multi_meal_t1d import MultiMealT1DModel
from py_replay_bg.utils.agata_analysis import analyze_twin
from py_replay_bg.utils.plot_twinning import plot_twinning

PROXIES = True

if __name__ == '__main__':
    freeze_support()
    df = pd.read_parquet("data_day_1.parquet")
    df['t'] = pd.to_datetime(df['t'])
    # The rescue-carbohydrate proxy needs the real body weight
    body_weight = float(pd.read_parquet("patient_info.parquet")['bw'].iloc[0])
    save_folder = os.path.join(os.path.abspath(''), 'results')
    save_name = 'multi_meal_day_1_recommended'

    # Impute breakfast (clearly missing)
    df.loc[10, 'cho'] = 10
    df.loc[10, 'cho_label'] = 'B'

    # Create ReplayBg instance
    rbg = ReplayBG()

    # Create data in required format
    rbg_data = MultiMealT1DData(data=df, body_weight=body_weight,
                                environment=rbg.environment)

    # Initialize model
    model = MultiMealT1DModel(u2ss=rbg_data.u2ss, tsteps=rbg_data.tsteps, t_start=rbg_data.t_start)

    # The recommended configuration, for the meal types this day contains. It is
    # a plain dict of twin() arguments: inspect it or change any entry before
    # the call, e.g. config['n_starts'] = 64 for a quicker, less reliable search.
    meals = set(df.loc[df['cho'] > 0, 'cho_label'])
    config = recommended_multi_meal_t1d(meals=meals, proxies=PROXIES)

    # Run twinning
    result = rbg.twin(rbg_data=rbg_data,
                      model=model,
                      **config,
                      parallelize=True, n_jobs=-1,
                      path=save_folder, save_name=save_name)

    # The proxies at the estimate: each quantity, its bands and its penalty
    if result['proxies'] is not None:
        print(pd.DataFrame(result['proxies'])[['name', 'value', 'unit', 'pass_band', 'penalty']])

    # Analyze the fit with AGATA and fold the metrics back into the saved file
    analyze_twin(result, rbg_data, model, verbose=rbg.environment.verbose,
                 path=save_folder, save_name=save_name)

    # Plot the twinning fit. Hide the t_hour channel.
    mask_inputs = [i for i, name in rbg_data.data_to_input.items() if name == 't_hour']
    fig = plot_twinning(rbg_data, model, theta=result['theta'], input_groups=[[0, 1, 2, 3, 4], [5], [6]],
                        thresholds=[70, 180], mask_inputs=mask_inputs)
    fig.show()

    plt.show()
