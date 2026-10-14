from abc import ABC, abstractmethod


class Sensor(ABC):
    """Output-agnostic sensor that turns a model output into a measurement.

    A sensor observes the model's output trace during ``replay()`` and produces a
    (typically noisy, sub-sampled) measurement of it. It is deliberately generic:
    it knows nothing about glucose or any specific model. Concrete subclasses (e.g.
    :class:`~sensors.vettoretti19_cgm.Vettoretti19CGM`) implement the actual error
    model in :meth:`measure`.

    ...
    Attributes
    ----------
    ts : int
        Sample time of the sensor, in integration steps. The replay loop takes a
        measurement when ``k % ts == 0``.
    t_offset : int
        Extra age of the current sensor, in integration steps (0 when new). Added
        to the time elapsed since ``connected_at`` to give the sensor's age, e.g.
        to account for a gap between two replay runs that share the sensor.
    max_lifetime : int
        Maximum lifetime of the sensor, in integration steps (10 days at ``ts=1``).
        When the sensor's age reaches it, the replay loop reconnects a fresh
        sensor realization.
    connected_at : int
        Integration step, in the current replay's step frame, at which the current
        sensor was connected. ``replay()`` rebases it at the end of a run (it
        subtracts ``tsteps``), so a sensor carried into the next run with
        ``continue_sensor=True`` keeps aging contiguously. It is negative for a
        sensor connected during an earlier run.

    Methods
    -------
    connect_new(connected_at):
        Connects a fresh sensor by (re)sampling its error realization.
    age(k):
        Age of the current sensor at integration step ``k``, in integration steps.
    measure(value, past_values, t):
        Produces a measurement from the current and past model outputs.
    add_offset(to_add):
        Ages the current sensor by ``to_add`` integration steps.
    """

    def __init__(self):
        """Constructs all the necessary attributes for the Sensor object."""
        self.ts = 5
        self.t_offset = 0

        self.connect_new()

        # Set max lifetime (integration steps): 10 days at ts=1
        self.max_lifetime = 1440 * 10
        self.connected_at = 0

    def connect_new(self, connected_at=0):
        """Connects a fresh sensor by (re)sampling its error realization.

        Parameters
        ----------
        connected_at : int, optional, default : 0
            Integration step at which the sensor is connected.
        """
        # Set the offset
        self.t_offset = 0

        # Set the connection time
        self.connected_at = connected_at

    def age(self, k: int) -> int:
        """Age of the current sensor at integration step ``k``.

        Parameters
        ----------
        k : int
            Integration step, in the current replay's step frame.

        Returns
        -------
        int
            The sensor's age in integration steps:
            ``k - connected_at + t_offset``.
        """
        return k - self.connected_at + self.t_offset

    @abstractmethod
    def measure(self, value: float, past_values, t: float) -> float:
        """Produces a measurement from the current and past model outputs.

        Parameters
        ----------
        value : float
            The current model output. This is the value being measured.
        past_values : numpy.ndarray
            The series of past model outputs (``out[:k]``).
        t : float
            The sensor's age, in days (``t_offset`` included).

        Returns
        -------
        float
            The measurement at the current time.
        """
        pass

    def add_offset(self, to_add: int) -> None:
        """Ages the current sensor by ``to_add`` integration steps.

        Only meaningful for a sensor carried into a replay with
        ``continue_sensor=True`` (a fresh replay reconnects the sensor, which
        resets ``t_offset``). Use it, for example, to account for a gap between
        two replay runs that share the sensor. Back-to-back runs need no offset:
        ``replay()`` already rebases the sensor's age at the end of a run.

        Parameters
        ----------
        to_add : int
            The number of integration steps to add to the sensor's age.
        """
        self.t_offset += to_add
