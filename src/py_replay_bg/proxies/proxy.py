LAMBDA = 115.0
KAPPA = 10.0


def band_distance(value, pass_band, warn_band):
    """Distance of ``value`` past the violated edge of a two-sided band.

    The distance is expressed in units of the gap between the pass edge and
    the warn edge on the violated side: 0 inside the pass band, 1 at the warn
    edge, more than 1 beyond it.

    Parameters
    ----------
    value : float
        The quantity to judge.
    pass_band : tuple
        The pair ``(low, high)`` inside which the quantity is not penalised.
        An edge set to ``None`` leaves that side open.
    warn_band : tuple
        The pair ``(low, high)``, wider than ``pass_band``, at whose edges the
        distance equals 1.

    Returns
    -------
    float
        The distance, 0 when ``value`` is inside the pass band.
    """
    (p_lo, p_hi), (w_lo, w_hi) = pass_band, warn_band
    if p_hi is not None and value > p_hi:
        return (value - p_hi) / (w_hi - p_hi)
    if p_lo is not None and value < p_lo:
        return (p_lo - value) / (p_lo - w_lo)
    return 0.0


def band_penalty(q, lam=LAMBDA, kappa=KAPPA):
    """Penalty, in log-posterior units, of a distance ``q`` past a pass band.

    Zero inside the pass band, quadratic up to the warn edge and linear
    beyond it::

        0                         q <= 0
        lam * q**2                0 < q <= 1
        lam * (1 + kappa*(q-1))   q > 1

    Parameters
    ----------
    q : float
        The distance returned by :func:`band_distance`.
    lam : float, optional, default : 115.0
        The penalty at the warn edge.
    kappa : float, optional, default : 10.0
        The slope beyond the warn edge, in units of ``lam`` per unit of ``q``.

    Returns
    -------
    float
        The non-negative penalty.
    """
    if q <= 0:
        return 0.0
    return lam * q * q if q <= 1 else lam * (1 + kappa * (q - 1))


class Proxy:
    """A prior proxy: a response of the model that the prior keeps in a band.

    A proxy is a quantity ``m(theta)``, typically obtained by a short
    simulation of the model, for which there is knowledge of how the real
    system responds (for example a range reported in the literature). During
    twinning, a model whose quantity falls outside the proxy's pass band is
    penalised in the prior:

        log p(theta) = log p0(theta) - sum_j penalty_j(theta)

    This lets the prior constrain a joint property of several parameters that
    no marginal prior on a single parameter can express.

    The class is model-agnostic. To write a proxy, subclass it and override
    :meth:`value`; everything else (the penalty and the report) comes from the
    bands. The twinner itself only calls :meth:`penalty`, so any object with a
    ``penalty(model, rbg_data)`` method can be passed to
    ``ReplayBG.twin(proxies=[...])``.

    ...
    Attributes
    ----------
    name : str
        The name identifying the proxy in logs and reports.
    unit : str
        The unit of the quantity (reports only).
    pass_band : tuple
        The pair ``(low, high)`` inside which the penalty is zero. An edge set
        to ``None`` leaves that side open.
    warn_band : tuple
        The pair ``(low, high)`` at whose edges the penalty equals ``lam``.
    lam : float
        The penalty at the warn edge, in log-posterior units.
    kappa : float
        The slope of the penalty beyond the warn edge, in units of ``lam``.

    Methods
    -------
    value(model, rbg_data):
        Computes the quantity for the model's current parameters.
    penalty(model, rbg_data):
        Returns the penalty of the quantity, in log-posterior units.
    report(model, rbg_data):
        Returns the quantity, its bands and its penalty as a dictionary.
    """

    def __init__(self, pass_band, warn_band, lam=LAMBDA, kappa=KAPPA, name=None, unit=''):
        """Constructs all the necessary attributes for the Proxy object.

        Parameters
        ----------
        pass_band : tuple
            The pair ``(low, high)`` inside which the penalty is zero.
        warn_band : tuple
            The pair ``(low, high)``, wider than ``pass_band``, at whose edges
            the penalty equals ``lam``.
        lam : float, optional, default : 115.0
            The penalty at the warn edge, in log-posterior units. The default
            is about the log-likelihood lost with one more percentage point of
            relative fit error, for a day fitted at 10 % under a 5 % CV error
            model.
        kappa : float, optional, default : 10.0
            The slope of the penalty beyond the warn edge, in units of ``lam``.
        name : str or None, optional, default : None
            The name of the proxy. Defaults to the class name.
        unit : str, optional, default : ''
            The unit of the quantity.
        """
        self.pass_band = tuple(pass_band)
        self.warn_band = tuple(warn_band)
        self.lam = lam
        self.kappa = kappa
        self.name = type(self).__name__ if name is None else name
        self.unit = unit

    def value(self, model, rbg_data):
        """Computes the quantity for the model's current parameters.

        Called at every evaluation of the twinning objective, right after
        ``model.reset`` has set the candidate parameters, so it must be cheap
        and must read the parameters from ``model``.

        Parameters
        ----------
        model : object
            The model being twinned, holding the candidate parameters.
        rbg_data : object
            The data object being twinned (for data-specific quantities such
            as the body weight).

        Returns
        -------
        float
            The quantity, in the units of the bands.
        """
        raise NotImplementedError

    def penalty(self, model, rbg_data):
        """Returns the penalty of the quantity, in log-posterior units."""
        q = band_distance(self.value(model, rbg_data), self.pass_band, self.warn_band)
        return band_penalty(q, self.lam, self.kappa)

    def report(self, model, rbg_data):
        """Returns the quantity, its bands and its penalty as a dictionary."""
        value = float(self.value(model, rbg_data))
        q = band_distance(value, self.pass_band, self.warn_band)
        return {'name': self.name, 'value': value, 'unit': self.unit,
                'pass_band': self.pass_band, 'warn_band': self.warn_band,
                'lam': self.lam, 'kappa': self.kappa,
                'penalty': band_penalty(q, self.lam, self.kappa)}
