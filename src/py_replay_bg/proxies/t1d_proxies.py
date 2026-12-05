"""Prior proxies for the T1D models shipped with ReplayBG.

Three literature-based responses, each a short simulation of the part of the
model it concerns, integrated with the model's own Backward-Euler steps at
1-minute resolution (so each costs microseconds):

- :class:`SuspensionRise`: glucose rise after a pump suspension;
- :class:`HypotreatmentRise`: glucose rise after rescue carbohydrates;
- :class:`InsulinTLate50`: time for plasma insulin to fall back to half its
  peak after a bolus.

They read the parameters by name from the model, so they apply to
``SingleMealT1DModel``, ``MultiMealT1DModel`` and
``MultiMealExtendedT1DModel``, which share these subsystems.

The proxies were introduced together with three tightened prior bounds,
exported here as :data:`SG_MIN`, :data:`GB_MAX` and :data:`KD_MIN`; set them in
``unknown_parameters_prior``.
"""

import numpy as np

from py_replay_bg.environment import njit_
from py_replay_bg.proxies.proxy import KAPPA, LAMBDA, Proxy

# Prior bounds that go with the proxies.
# SG >= 0.002 /min: without it the suspension band is met by removing the damping
# of glucose instead of raising insulin sensitivity (T1D measures: 0.005-0.009 /min).
SG_MIN = 0.002
# Gb <= 185 mg/dL: mean + 2 SD of glucose on basal insulin alone in pump users
# during a 24-h fast (119 mg/dL, SD about 34).
GB_MAX = 185.0
# kd >= 0.004 /min: the pass edge of the insulin tail (t_late50 <= 398 min) as a
# hard bound.
KD_MIN = 0.004

# Minutes simulated when looking for the insulin tail (far past its warn edge)
_TLATE_MAX = 2880


@njit_
def _suspension_rise(si, sg, gb, kd, ka2, ke, p2, vi, alpha, u2ss, r1, r2, tau, minutes):
    """IG - Gb after ``minutes`` of pump suspension from the basal steady state.

    No meals, insulin sensitivity held at ``si``: the insulin chain, insulin
    action, glucose with its risk factor (frozen at the previous step, as in
    the model) and the IG filter. The basal input is 0 from t = 0; the model
    uses ``u2ss`` until its insulin delay ``tau`` has passed.
    """
    i1, i2 = u2ss / kd, u2ss / ka2
    ipb = ka2 * i2 / ke
    ip, x, g, ig = ipb, 0.0, gb, gb
    lgb = np.log(gb) ** r2
    l60 = np.log(60.0) ** r2
    for k in range(1, minutes + 1):
        u = u2ss if k < tau else 0.0
        i1 = (i1 + u) / (1.0 + kd)
        i2 = (i2 + kd * i1) / (1.0 + ka2)
        ip = (ip + ka2 * i2) / (1.0 + ke)
        x = (x + p2 * (si / vi) * (ip - ipb)) / (1.0 + p2)
        if g < gb:
            d = (np.log(g) ** r2 if g >= 60.0 else l60) - lgb
            rho = 1.0 + 10.0 * r1 * d * d
        else:
            rho = 1.0
        g = (g + sg * gb) / (1.0 + sg + rho * x)
        ig = (alpha * ig + g) / (1.0 + alpha)
    return ig - gb


@njit_
def _carb_rise(kempt, kabs, f, vg, sg, alpha, bw, grams, minute):
    """IG rise ``minute`` minutes after ``grams`` of carbohydrate in one 5-min row.

    Insulin at basal (X = 0, so the response is linear and does not depend on
    the starting glucose): the two stomach compartments, the gut, plasma
    glucose and the IG filter. Step 0 is the first minute of the row.
    """
    q1 = q2 = qg = dg = ig = 0.0
    k1 = 1.0 / (1.0 + kempt)
    for k in range(minute + 1):
        u = grams * 1000.0 / bw / 5.0 if k < 5 else 0.0
        q1 = (q1 + u) * k1
        q2 = (q2 + kempt * q1) * k1
        qg = (qg + kempt * q2) / (1.0 + kabs)
        dg = (dg + f * kabs * qg / vg) / (1.0 + sg)
        ig = (alpha * ig + dg) / (1.0 + alpha)
    return ig


@njit_
def _insulin_bolus(kd, ka2, ke, tau, minutes):
    """Plasma insulin above basal after one unit spread over a 5-min row.

    The row starts at minute 0 and reaches the subcutaneous depot ``tau``
    minutes later, as in the model.
    """
    out = np.empty(minutes)
    i1 = i2 = ip = 0.0
    for k in range(minutes):
        u = 0.2 if tau <= k < tau + 5 else 0.0
        i1 = (i1 + u) / (1.0 + kd)
        i2 = (i2 + kd * i1) / (1.0 + ka2)
        ip = (ip + ka2 * i2) / (1.0 + ke)
        out[k] = ip
    return out


@njit_
def _insulin_tlate50(kd, ka2, ke, tau, minutes):
    """Minutes from a bolus to when plasma insulin is back to half its peak.

    Interpolated between minutes; ``minutes`` when it has not happened by then.
    """
    c = _insulin_bolus(kd, ka2, ke, tau, minutes)
    i = np.argmax(c)
    half = c[i] / 2.0
    for k in range(i + 1, minutes):
        if c[k] <= half:
            return k - 1 + (c[k - 1] - half) / (c[k - 1] - c[k])
    return float(minutes)


class SuspensionRise(Proxy):
    """Glucose rise after a pump suspension.

    From the basal steady state at ``Gb`` and with no meals, basal insulin is
    stopped and the rise of the model output after ``minutes`` is computed,
    with the insulin sensitivity held at the parameter ``si``. Glucose leaves
    ``Gb`` at a rate that tends to ``Gb * SI * u2ss / (ke * VI)`` and is damped
    by ``SG``, so this is a joint constraint on basal glucose, insulin
    sensitivity, basal insulin and glucose effectiveness.

    The default band is +-2 / +-3 between-subject SD around the 142 mg/dL
    reached after a six-hour nocturnal interruption of the infusion in pump
    users (Castillo et al. 1996).

    Use one proxy per insulin-sensitivity parameter of the model, e.g.
    ``SI_B``, ``SI_L`` and ``SI_D`` for the multi-meal model.
    """

    def __init__(self, si='SI', minutes=360, pass_band=(45.0, 240.0), warn_band=(0.0, 290.0),
                 lam=LAMBDA, kappa=KAPPA, name=None):
        """Constructs all the necessary attributes for the SuspensionRise object.

        Parameters
        ----------
        si : str, optional, default : 'SI'
            The name of the model's insulin-sensitivity parameter held during
            the suspension.
        minutes : int, optional, default : 360
            The duration of the suspension (minutes).
        pass_band, warn_band : tuple, optional
            The bands of the rise (mg/dL).
        lam, kappa : float, optional
            The penalty at the warn edge and its slope beyond it (see
            :class:`~py_replay_bg.proxies.proxy.Proxy`).
        name : str or None, optional, default : None
            The name of the proxy. Defaults to ``'susp_<si>'``.
        """
        super().__init__(pass_band, warn_band, lam=lam, kappa=kappa,
                         name=f'susp_{si}' if name is None else name, unit='mg/dL')
        self.si = si
        self.minutes = minutes

    def value(self, model, rbg_data):
        """The rise of IG (mg/dL) at the end of the suspension."""
        return _suspension_rise(float(getattr(model, self.si)), float(model.SG), float(model.Gb),
                                float(model.kd), float(model.ka2), float(model.ke), float(model.p2),
                                float(model.VI), float(model.alpha), float(model.u2ss),
                                float(model.r1), float(model.r2), int(model.tau), int(self.minutes))


class HypotreatmentRise(Proxy):
    """Glucose rise after rescue carbohydrates.

    The rise of the model output ``minutes`` after ``grams`` of carbohydrate
    taken with insulin at basal, through the stomach (``kempt``) and the gut
    absorption rate ``kabs``. The default is the rule of 15: 15 g, read after
    30 min, with the band of Wiethop and Cryer 1993.

    It needs the body weight, read from ``rbg_data.body_weight``. Estimate
    the ``kabs`` parameter it acts on (``kabs_H``) when using it, also on data
    with no logged hypotreatment: the proxy and the prior then set it.
    """

    def __init__(self, kabs='kabs_H', grams=15.0, minutes=30, pass_band=(25.0, 90.0),
                 warn_band=(10.0, 150.0), lam=LAMBDA, kappa=KAPPA, name='ht_rise'):
        """Constructs all the necessary attributes for the HypotreatmentRise object.

        Parameters
        ----------
        kabs : str, optional, default : 'kabs_H'
            The name of the model's gut-absorption parameter of the treatment.
        grams : float, optional, default : 15.0
            The carbohydrate taken (g).
        minutes : int, optional, default : 30
            When the rise is read (minutes after the treatment starts).
        pass_band, warn_band : tuple, optional
            The bands of the rise (mg/dL).
        lam, kappa : float, optional
            The penalty at the warn edge and its slope beyond it (see
            :class:`~py_replay_bg.proxies.proxy.Proxy`).
        name : str, optional, default : 'ht_rise'
            The name of the proxy.
        """
        super().__init__(pass_band, warn_band, lam=lam, kappa=kappa, name=name, unit='mg/dL')
        self.kabs = kabs
        self.grams = grams
        self.minutes = minutes

    def value(self, model, rbg_data):
        """The rise of IG (mg/dL) after the treatment."""
        return _carb_rise(float(model.kempt), float(getattr(model, self.kabs)), float(model.f),
                          float(model.VG), float(model.SG), float(model.alpha),
                          float(rbg_data.body_weight), float(self.grams), int(self.minutes))


class InsulinTLate50(Proxy):
    """Time for plasma insulin to fall back to half its peak after a bolus.

    Computed on the model's subcutaneous chain (``kd``, ``ka2``), plasma
    clearance (``ke``) and delay (``tau``); the chain is linear, so the dose
    and the body weight cancel. The default band is log-normal around the
    173 min of insulin aspart by pump (Heise et al. 2016), with +-2 / +-3 SD
    of the between- plus within-subject variability of Haidar et al. 2013. It
    keeps the model away from an insulin that lingers for many hours.
    """

    def __init__(self, pass_band=(75.0, 398.0), warn_band=(50.0, 604.0),
                 lam=LAMBDA, kappa=KAPPA, name='ins_tlate50'):
        """Constructs all the necessary attributes for the InsulinTLate50 object.

        Parameters
        ----------
        pass_band, warn_band : tuple, optional
            The bands of the time (min).
        lam, kappa : float, optional
            The penalty at the warn edge and its slope beyond it (see
            :class:`~py_replay_bg.proxies.proxy.Proxy`).
        name : str, optional, default : 'ins_tlate50'
            The name of the proxy.
        """
        super().__init__(pass_band, warn_band, lam=lam, kappa=kappa, name=name, unit='min')

    def value(self, model, rbg_data):
        """The time (min) from the bolus to half of the peak, on the way down."""
        return _insulin_tlate50(float(model.kd), float(model.ka2), float(model.ke),
                                int(model.tau), _TLATE_MAX)
