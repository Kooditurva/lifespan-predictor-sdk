"""DegradationModel: the failure mode each training unit degraded in.

A helper model beside `SurvivalModel`. It learns, from a training frame, how units
degrade and which failure mode each failed unit followed. Its `training_labels` can be
copied into `event` to train one survival model per mode.

The class holds no state of its own: a backend, chosen at creation, does the work
.
"""

import numpy as np

from lifespan_predictor_sdk.survival_model import _check_mode_numbering

_KEYS = (
    "healthy_cycles",
    "condition_columns",
    "n_modes",
    "backend",
    "instance_type",
    "algorithm_arn",
    "bucket",
)


def _make_degradation_backend(name=None):
    """Construct the backend that runs training."""
    from lifespan_predictor_sdk.sagemaker_backend import SageMakerDegradationBackend

    return SageMakerDegradationBackend()


def _is_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_config(config: dict):
    """Refuse unknown keys and unusable values when the model is created."""
    unknown = sorted(set(config) - set(_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown config key(s) {unknown}. A DegradationModel takes "
            f"{', '.join(_KEYS)}."
        )
    cycles = config.get("healthy_cycles")
    if cycles is not None and not (_is_integer(cycles) and cycles >= 2):
        raise ValueError(
            f"healthy_cycles must be an integer of at least 2; got {cycles!r}."
        )
    columns = config.get("condition_columns")
    if columns is not None and not (
        isinstance(columns, list) and all(isinstance(c, str) for c in columns)
    ):
        raise ValueError(
            f"condition_columns must be a list of column names; got {columns!r}."
        )
    n_modes = config.get("n_modes")
    if n_modes is not None and not (_is_integer(n_modes) and n_modes >= 1):
        raise ValueError(f"n_modes must be an integer of at least 1; got {n_modes!r}.")


def _check_training_labels(config: dict, train_df):
    """Refuse labels the model cannot learn from, before any training."""
    if "event" not in train_df or not (train_df["event"] != 0).any():
        raise ValueError(
            "A fleet without failures is not supported in this version: the training "
            "data needs an `event` column with at least one failed unit."
        )
    modes = sorted(int(e) for e in np.unique(np.asarray(train_df["event"])) if e != 0)
    if modes == [1]:
        return
    _check_mode_numbering(modes)
    if config.get("n_modes") is not None:
        raise ValueError(
            "The labels in `event` already fix the number of failure modes; drop "
            "either n_modes or the mode labels."
        )


class DegradationModel:
    """Learns how units degrade, and the failure mode each training unit followed.

    Config keys (all optional):
        healthy_cycles: How many of each unit's first rows describe it healthy
            (default 15).
        condition_columns: Columns describing the operating conditions.
        n_modes: A fixed number of failure modes, when `event` does not name them.
        instance_type: The training instance (default ``ml.m5.large``).
        algorithm_arn: The algorithm to train with, as for `SurvivalModel`.
        bucket: The S3 bucket for the training data, as for `SurvivalModel`.
    """

    def __init__(self, config=None):
        self.config = dict(config or {})
        _check_config(self.config)
        self._backend = _make_degradation_backend(self.config.get("backend"))

    def fit(self, train_df):
        """Learn how the training units degrade, and each failed unit's failure mode.

        Args:
            train_df: Per-cycle data with ``unit``, ``cycles``, ``event`` and the
                sensors. ``event`` is 0 for a censored unit and, for a failed unit,
                1 or the number of its failure mode (1..N).

        Returns:
            The model.
        """
        _check_training_labels(self.config, train_df)
        self._backend.fit(self, train_df)
        return self




    @property
    def training_labels(self):
        """Each training unit's failure mode.

        Returns:
            A Series named ``mode``, indexed by ``unit``: 1..K for a failed unit, 0
            for a censored one, coded as ``event`` is.
        """
        return self._backend.training_labels

