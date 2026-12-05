"""Recommended twinning configuration for the multi-meal T1D blueprint.

Which parameters to estimate, with which prior correlations and how hard to
search follow the identifiability analysis of the ReplayBG multi-meal model.
The priors and their bounds are the ones the literature-based prior proxies of
:mod:`py_replay_bg.proxies` were evaluated with; the proxies themselves are
optional.

It is a plain dictionary of ``ReplayBG.twin`` arguments: build it, change what
you need, and unpack it into the call.
"""

from py_replay_bg.distributions import Gamma, LogNormal, Normal
from py_replay_bg.proxies import (
    GB_MAX,
    KD_MIN,
    SG_MIN,
    HypotreatmentRise,
    InsulinTLate50,
    SuspensionRise,
)

# The insulin-sensitivity windows and the meal labels of MultiMealT1DModel
_SI_WINDOWS = ('B', 'L', 'D')
_MEALS = ('B', 'L', 'D', 'S', 'H')

# Gaussian-copula prior correlations (all-days values over 450 real days)
CORRELATIONS = {
    ('SI_L', 'SI_D'): 0.37,
    ('SI_B', 'SI_L'): 0.32,
    ('SI_B', 'SI_D'): 0.28,
    ('Gb', 'SI_B'): -0.05,
    ('Gb', 'SI_L'): -0.07,
    ('Gb', 'SI_D'): -0.17,
    ('SG', 'f'): -0.08,
}

N_STARTS = 512
N_POLISH = 8


def recommended_multi_meal_t1d(meals=('B', 'L', 'D', 'S'), proxies=False):
    """Builds the recommended twinning configuration for ``MultiMealT1DModel``.

    Twelve parameters are estimated when all four meal types are present: the
    ten core ones (``Gb``, ``SG``, ``f``, ``SI_B``, ``SI_L``, ``SI_D`` and one
    ``kabs`` per meal type), the gastric emptying rate ``kempt`` and the
    insulin absorption rate ``kd``. ``ka2``, ``ke`` and ``p2`` are not
    estimated and keep the model defaults (for ``ka2`` and ``ke``, the medians
    of their priors), and the meal delays stay at 0. Seven prior correlations
    are imposed, and the search uses 512 starts, of which the 8 best distinct
    ones are polished.

    The priors are truncated to: ``Gb`` in [70, 200] mg/dL, ``SG`` in [0, 0.1],
    ``f`` in [0.3, 1.5], ``kd`` in [0, 0.5], ``kempt`` in [0, 0.75], every
    ``SI`` in [0, 0.01] and every ``kabs`` in [0, 0.5].

    Parameters
    ----------
    meals : iterable of str, optional, default : ('B', 'L', 'D', 'S')
        The meal labels present in the data to twin, among ``B``, ``L``,
        ``D``, ``S`` and ``H``. A ``kabs`` is estimated only for these: the
        data cannot inform the absorption of a meal that is not there.
    proxies : bool, optional, default : False
        Whether to add the literature-based prior proxies: the pump-suspension
        rise of each insulin-sensitivity window, the rise after 15 g of rescue
        carbohydrate and the tail of plasma insulin after a bolus. With them,
        three prior bounds are tightened (``SG`` >= 0.002, ``Gb`` <= 185,
        ``kd`` >= 0.004) and ``kabs_H`` is always estimated.

    Returns
    -------
    dict
        The keyword arguments ``unknown_parameters_prior``, ``correlations``,
        ``n_starts``, ``n_polish`` and, with ``proxies=True``, ``proxies``, to
        be unpacked into
        ``ReplayBG.twin``::

            config = recommended_multi_meal_t1d(meals={'B', 'L', 'D'})
            result = rbg.twin(rbg_data=rbg_data, model=model, **config)
    """
    meals = set(meals)
    unknown = meals - set(_MEALS)
    if unknown:
        raise ValueError(f"unknown meal labels: {', '.join(sorted(unknown))}")
    if proxies:
        meals.add('H')

    prior = {
        'Gb': {'prior': Normal(mu=119.13, sigma=12.0), 'min': 70.0, 'max': GB_MAX if proxies else 200.0},
        'SG': {'prior': LogNormal(mu=-3.8, sigma=0.44), 'min': SG_MIN if proxies else 0.0, 'max': 0.1},
        'f': {'prior': Normal(mu=0.9, sigma=0.1), 'min': 0.3, 'max': 1.5},
        'kd': {'prior': LogNormal(mu=-3.5090, sigma=0.6187), 'min': KD_MIN if proxies else 0.0, 'max': 0.5},
        'kempt': {'prior': LogNormal(mu=-1.9646, sigma=0.7069), 'min': 0.0, 'max': 0.75},
    }
    for w in _SI_WINDOWS:
        prior[f'SI_{w}'] = {'prior': Gamma(alpha=3.3, beta=2000.0), 'min': 0.0, 'max': 0.01}
    for m in _MEALS:
        if m in meals:
            prior[f'kabs_{m}'] = {'prior': LogNormal(mu=-3.0, sigma=1.26), 'min': 0.0, 'max': 0.5}

    config = {
        'unknown_parameters_prior': prior,
        'correlations': dict(CORRELATIONS),
        'n_starts': N_STARTS,
        'n_polish': N_POLISH,
    }
    if proxies:
        config['proxies'] = [*(SuspensionRise(si=f'SI_{w}') for w in _SI_WINDOWS),
                             HypotreatmentRise(kabs='kabs_H'),
                             InsulinTLate50()]
    return config
