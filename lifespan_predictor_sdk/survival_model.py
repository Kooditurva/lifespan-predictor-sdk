"""
Survival analysis model facade.
Routes to the configured backend via the Strategy pattern.
"""

import copy
import os
import warnings
from dataclasses import dataclass

import numpy as np

from lifespan_predictor_sdk.metrics import capped_labels, score, score_by_mode
from lifespan_predictor_sdk.training_log import EvaluationResult, TrainingLog

# The name every survival-curve frame carries on its time index. One value in
# one place, because the frame is built by three different code paths and the
# only one that used to name it took the name from pycox by inheritance.
SURVIVAL_TIME_INDEX_NAME = "duration"

# The model types with a global and a per-unit analysis: those whose log-hazard is
# linear in their features. Asking another for one is an error.
ANALYSED_MODEL_TYPES = ("coxph",)

# A config naming no model type is a Cox model, the one model the free tier trains
#.
DEFAULT_MODEL_TYPE = "coxph"

# The keys only one offered model type reads. A model refuses another type's keys when
# it is built; training repeats the check with every model type's.
OFFERED_MODEL_KEYS = {
    "coxph": frozenset({"coxph_penalizer", "coxph_l1_ratio"}),
    "deepsurv": frozenset(
        {"epochs", "num_nodes", "dropout", "learning_rate", "batch_size"}
    ),
}


def _refuse_other_model_keys(config: dict, keys_by_model_type: dict) -> None:
    """Refuse keys that only another model type reads.

    `keys_by_model_type` maps each model type to the keys it reads. A key that some
    other type reads and this one does not would be ignored, so it is refused, whatever
    its value. A model type the mapping lacks is not checked.
    """
    model_type = config.get("model_type")
    own = keys_by_model_type.get(model_type)
    if own is None:
        return
    others = set().union(
        *(keys for name, keys in keys_by_model_type.items() if name != model_type)
    )
    unused = sorted((others - set(own)) & set(config))
    if unused:
        listed = ", ".join(f"`{key}`" for key in unused)
        raise ValueError(
            f"Config keys not used by model_type {model_type!r}: {listed}. "
            "Remove them from the config."
        )


# Auto-detect available backends
def _make_backend(name=None):
    """Construct the backend that runs training and inference."""
    from lifespan_predictor_sdk.sagemaker_backend import SageMakerBackend

    return SageMakerBackend()


# ---------------------------------------------------------------------------
# Dataclasses for HPO ranges
# ---------------------------------------------------------------------------


@dataclass
class ContinuousRange:
    """Continuous hyperparameter range for HPO."""

    low: float
    high: float
    log: bool = False


@dataclass
class IntegerRange:
    """Integer hyperparameter range for HPO."""

    low: int
    high: int


@dataclass
class CategoricalRange:
    """Categorical hyperparameter range for HPO."""

    choices: list


def _check_cap_sweep_keys(config: dict):
    """Reject a `decision_horizon` or `cap_metric` that would have no meaning.

    `cap_metric` acts only through the choice among candidate caps, so it needs a
    `CategoricalRange` on `max_rul`. `decision_horizon` also shapes the
    evaluation, so it is allowed with any `max_rul`. Checked in `fit()`
    before any training, so a SageMaker job is never started for a config it
    would reject.
    """
    horizon = config.get("decision_horizon")
    metric = config.get("cap_metric")
    if metric is not None and not isinstance(config.get("max_rul"), CategoricalRange):
        raise ValueError(
            "cap_metric chooses max_rul among candidate caps, so max_rul must be a "
            "CategoricalRange of them, e.g. CategoricalRange([100, 125, 150, None])."
        )
    if horizon is not None:
        is_number = isinstance(horizon, (int, float, np.integer, np.floating))
        if isinstance(horizon, bool) or not is_number or not 0 < horizon < np.inf:
            raise ValueError(
                "decision_horizon must be a positive number, in the same unit as "
                f"duration; got {horizon!r}."
            )
    if metric is not None and metric != "rmse":
        raise ValueError(
            f"cap_metric={metric!r} is not supported in this version. Use 'rmse'."
        )


def _tunes(config: dict) -> bool:
    """Whether a config holds ranges, so `fit()` tunes it."""
    return any(
        isinstance(value, (ContinuousRange, IntegerRange, CategoricalRange))
        for value in config.values()
    )


CROSS_FITTED_MODEL_TYPES = ("coxph", "deepsurv")


def _cross_fits(config: dict) -> bool:
    """Whether a tuned fit of this model calibrates on its tuning folds."""
    return config.get("model_type") in CROSS_FITTED_MODEL_TYPES and _tunes(config)


def _check_validation_data_is_used(config: dict, val_df, val_split):
    """Refuse validation data a fit has no use for.

    A tuned Cox or DeepSurv fit replaces it: the tuned epoch count replaces early
    stopping, and the tuning folds replace it for calibration. A Cox model has no epochs
    to stop early, so without tuning its validation units serve calibration and nothing
    else. Checked in `fit()` before any training, so a SageMaker job is never started.
    """
    if val_df is None and val_split is None:
        return
    if _cross_fits(config):
        raise ValueError(
            "Tuning replaces validation data: the final model trains on every unit, "
            "and calibration uses the tuning folds' held-out units. Drop val_split "
            "and val_df."
        )
    if config.get("model_type") != "coxph" or config.get("calibration"):
        return
    raise ValueError(
        "This model uses validation data (val_split or val_df) only for calibration. "
        "Without calibration, those units would just be left out of training. Drop "
        "val_split and val_df so every unit trains the model, or set "
        "calibration='isotonic'."
    )


def _failure_modes(df):
    """The failure modes a frame's `event` column names, or None for one event type.

    `event` values 1..N name the mode a unit failed from, 0 a censored unit. Shared
    by the facade's checks and the backends, so both read labels the same way.
    """
    if df is None or "event" not in df:
        return None
    modes = sorted(int(e) for e in np.unique(np.asarray(df["event"])) if e != 0)
    return modes if len(modes) > 1 else None


def _test_labels_carry_modes(test_labels_df) -> bool:
    """Whether test labels name failure modes: a nonzero `event` other than 1."""
    if test_labels_df is None or "event" not in test_labels_df:
        return False
    return bool(((test_labels_df["event"] != 0) & (test_labels_df["event"] != 1)).any())


def _check_mode_numbering(modes):
    """Refuse failure modes not numbered 1..N without gaps."""
    if modes != list(range(1, len(modes) + 1)):
        raise ValueError(
            f"Failure modes in `event` must be numbered 1, 2, ... without gaps (0 for "
            f"a censored unit); got {modes}."
        )


def _check_failure_mode_options(config: dict, modes, test_labels_df):
    """Refuse what a model on several failure modes does not support.

    Checked in `fit()` before any training, so a SageMaker job never starts for it.
    Only a Cox model has anything to refuse: a DeepSurv model on several modes
    calibrates as a Cox model does.
    """
    if modes is None or config.get("model_type") != "coxph":
        return
    _check_mode_numbering(modes)
    if _test_labels_carry_modes(test_labels_df):
        unknown = sorted(
            set(int(e) for e in test_labels_df["event"] if e != 0) - set(modes)
        )
        if unknown:
            raise ValueError(
                f"test_labels_df names failure mode(s) {unknown}, which the training "
                f"data does not have (it has {modes})."
            )


# ---------------------------------------------------------------------------
# SurvivalModel facade
# ---------------------------------------------------------------------------


class SurvivalModel:
    """
    A survival model, the Cox model unless the config names another: train it, then
    predict time to failure.

    A model is built from a config dict and trained with `fit()`. Preprocessing
    (scaling and the optional engineered features below) is part of the model, so
    `predict_mean()` and `predict()` take raw feature rows in the same shape as
    the training data.

    ```python
    model = SurvivalModel({
        "model_type": "coxph",
        "algorithm_arn": os.environ["SAGEMAKER_ALGORITHM_ARN"],
        "max_rul": 125,
    })
    model.fit(train_df)
    model.deploy()
    mean_times = model.predict_mean(test_df)
    ```

    ### Hyperparameters

    Every key is optional. A key marked as one model's only, given to the other,
    raises `ValueError`: that model would ignore it. A key marked *Range* may also
    be given as a `ContinuousRange`, `IntegerRange` or `CategoricalRange`, which
    makes `fit()` tune it (see `fit()`).

    | Key | Type | Default | Range | Meaning |
    |-----|------|---------|-------|---------|
    | `model_type` | str | `"coxph"` | no | The model: `"coxph"`, a penalised linear Cox model whose effects can be read directly, for when failures are few, or `"deepsurv"`, a neural network. A `"coxph"` model's `get_global_analysis()` and `get_local_analysis()` explain it. |
    | `coxph_penalizer` | float | `0.1` | yes | `"coxph"` only: the strength of the penalty on the coefficients. Larger values give smaller, more stable effects. |
    | `coxph_l1_ratio` | float | `0.0` | yes | `"coxph"` only: the share of the penalty that is lasso (L1), from `0` (ridge) to `1` (lasso). Lasso sets weak features' effects to exactly zero. |
    | `epochs` | int | `100` | yes | `"deepsurv"` only: maximum training epochs. With validation data, training stops early when the validation loss stops improving. A tuned fit without validation data trains its final model for the tuned epoch count instead (see `fit()`). |
    | `num_nodes` | list of int | `[32, 32]` | yes | `"deepsurv"` only: hidden layer sizes, one entry per layer. |
    | `dropout` | float | `0.1` | yes | `"deepsurv"` only: dropout rate after each hidden layer. |
    | `learning_rate` | float | `0.01` | yes | `"deepsurv"` only: initial learning rate. It is reduced when the validation loss plateaus. |
    | `batch_size` | int | `256` | yes | `"deepsurv"` only: rows per training batch. |
    | `max_rul` | float or None | `None` | `CategoricalRange` only | Caps the training durations at this value, so the model never predicts beyond it; in training, tuning and evaluation alike, a unit whose duration is beyond it counts as censored at it: still running at the cap. Common for turbofan data, where early life carries no wear signal. A `CategoricalRange` of candidate caps is not tuned like other settings: each candidate gets its own `n_trials` trials over the other ranges, so tuning takes `n_trials` times the number of candidates; see **Choosing `max_rul`** under `fit()`. |
    | `use_delta` | bool | `False` | yes | Adds, for each feature, its change from the unit's previous row. |
    | `use_per_unit_normalisation` | bool | `False` | yes | Adds, for each feature, its offset from the unit's first row. |
    | `rolling_means` | list of int or None | `None` | yes | Window sizes; adds, for each feature and window, the unit's rolling mean. |
    | `calibration` | str or None | `None` | yes | `"isotonic"` calibrates the predicted survival curves on the validation data, so `fit()` then needs `val_df` or `val_split`. A tuned `"coxph"` or `"deepsurv"` model is calibrated on its tuning folds instead (see `fit()`). |
    | `n_trials` | int | `2` | no | Tuning only: how many configurations to try. |
    | `hpo_metric` | str | `"c-index"` | no | Tuning only: the score trials are compared by: `"c-index"`, `"ibs"` (integrated Brier score), `"antolini"` (time-dependent C-index) or `"rmse"` (error in predicted remaining life, capped at `max_rul`, of failed units only; lower is better). |
    | `decision_horizon` | float or None | `None` | no | The remaining life within which you act on a forecast, roughly your lead time plus the interval between inspections, in the same unit as `duration`. The evaluation then also reports `rmse_within_horizon`, over the units that failed with at most this much life left. With a `CategoricalRange` on `max_rul`, the candidate caps are compared only on such forecasts. |
    | `cap_metric` | str | `"rmse"` | no | Choosing `max_rul` only: what the candidate caps are compared by. `"rmse"`, against the true remaining life, is the only value in this version. Needs a `CategoricalRange` on `max_rul`. |

    ### SageMaker settings

    Where training runs. They are not hyperparameters and cannot be tuned.

    | Key | Type | If left out | Meaning |
    |-----|------|-------------|---------|
    | `algorithm_arn` | str | `SAGEMAKER_ALGORITHM_ARN` is used; without it, `fit()` raises | The ARN of the algorithm you subscribed to. |
    | `instance_type` | str | `"ml.m5.large"` | The instance type of the training job. |
    | `bucket` | str | `SAGEMAKER_BUCKET` is used; without it, SageMaker's default bucket for your account and region | The S3 bucket for training data and model artifacts. |

    The job's IAM role is read from the `SAGEMAKER_ROLE_ARN` environment variable,
    which must be set.
    """

    def __init__(self, config):
        """
        Create an untrained model.

        Args:
            config: The model's configuration: hyperparameters and SageMaker
                settings, as listed in the tables above. Missing keys take their
                defaults.
        """
        # Minimal shared defaults. The rest depend on the model type, so the
        # backend fills them in.
        defaults = {
            "model_type": DEFAULT_MODEL_TYPE,
            "max_rul": None,
        }

        self.config = {**defaults, **config}
        _refuse_other_model_keys(self.config, OFFERED_MODEL_KEYS)

        # Shared state
        self._is_fitted = False
        self._training_log = None
        self._tuning_trials = None
        self._evaluation_results = None
        self._global_analysis = None
        self._local_analysis = None
        # The failure modes the training labels named, or None.
        self._failure_modes = None
        self.in_features = self.config.get("in_features")

        # Stashed DataFrames from fit() for post-fit conversion methods
        self._fit_train_df = None
        self._fit_val_df = None
        self._fit_test_df = None
        self._fit_test_labels_df = None
        # The config as fit() was given it, ranges included: tuning replaces
        # self.config with the best one, and discovery's retune needs the ranges.
        self._fit_config = None

        # Create backend. The backend reports its own name back into the config,
        # so `get_config()` still answers the question without this file having to
        # spell out which backends exist — that is _make_backend's business.
        self._backend = _make_backend(self.config.get("backend"))
        self.config["backend"] = self._backend.name

        # Let backend merge its defaults and initialize state
        self._backend.init_state(self.config)

    # ------------------------------------------------------------------
    # Property accessors — delegate to backend for test compatibility
    # ------------------------------------------------------------------





    @property
    def _calibrator(self):
        return getattr(self._backend, "_calibrator", None)

    @_calibrator.setter
    def _calibrator(self, value):
        self._backend._calibrator = value

    @property
    def _estimator(self):
        return getattr(self._backend, "_estimator", None)

    @property
    def _model_data(self):
        return getattr(self._backend, "_model_data", None)

    @_model_data.setter
    def _model_data(self, value):
        self._backend._model_data = value

    @property
    def _training_job_name(self):
        return getattr(self._backend, "_training_job_name", None)

    @_training_job_name.setter
    def _training_job_name(self, value):
        self._backend._training_job_name = value

    @property
    def _sagemaker_model_path(self):
        return getattr(self._backend, "_sagemaker_model_path", None)

    @_sagemaker_model_path.setter
    def _sagemaker_model_path(self, value):
        self._backend._sagemaker_model_path = value

    @property
    def _sagemaker_model_name(self):
        return getattr(self._backend, "_sagemaker_model_name", None)

    @_sagemaker_model_name.setter
    def _sagemaker_model_name(self, value):
        self._backend._sagemaker_model_name = value

    @property
    def _sagemaker_model(self):
        return getattr(self._backend, "_sagemaker_model", None)

    @_sagemaker_model.setter
    def _sagemaker_model(self, value):
        self._backend._sagemaker_model = value

    @property
    def _fleet_sub_models(self):
        return getattr(self._backend, "_fleet_sub_models", None)

    @_fleet_sub_models.setter
    def _fleet_sub_models(self, value):
        self._backend._fleet_sub_models = value

    @property
    def _fleet_n_risks(self):
        return getattr(self._backend, "_fleet_n_risks", None)

    @_fleet_n_risks.setter
    def _fleet_n_risks(self, value):
        self._backend._fleet_n_risks = value

    @property
    def _cr_kmeans(self):
        return getattr(self._backend, "_cr_kmeans", None)

    @_cr_kmeans.setter
    def _cr_kmeans(self, value):
        self._backend._cr_kmeans = value

    @property
    def _cr_resid_mean(self):
        return getattr(self._backend, "_cr_resid_mean", None)

    @_cr_resid_mean.setter
    def _cr_resid_mean(self, value):
        self._backend._cr_resid_mean = value

    @property
    def _cr_resid_std(self):
        return getattr(self._backend, "_cr_resid_std", None)

    @_cr_resid_std.setter
    def _cr_resid_std(self, value):
        self._backend._cr_resid_std = value

    @property
    def _cr_feature_scaler(self):
        return getattr(self._backend, "_cr_feature_scaler", None)

    @_cr_feature_scaler.setter
    def _cr_feature_scaler(self, value):
        self._backend._cr_feature_scaler = value

    @property
    def _sagemaker_session(self):
        return getattr(self._backend, "_sagemaker_session", None)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_sdk_version():
        """This package's version, or ``None`` when it cannot be determined.

        Read from the installed distribution's metadata, which is the one place
        that has the answer at the time it is asked: the version is set at build
        time from the release tag, so no file in the source tree carries it.

        ``None`` rather than a placeholder. The container skips its compatibility
        check when no version reaches it, and a parseable stand-in misses that path
        and fails the comparison instead — telling the caller their version does
        not match, on the strength of a number nobody chose.

        Only the installed package has a version. Imported as a top-level module,
        this code is not that package, and the metadata found would describe some
        other distribution.
        """
        if not __package__:
            return None

        import importlib.metadata

        try:
            return importlib.metadata.version("lifespan-predictor")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Core training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_df,
        val_df=None,
        val_split=None,
        test_df=None,
        test_labels_df=None,
    ):
        """
        Train the model, tuning its hyperparameters first if the config asks.

        **Training once.** When every config value is a plain value, `fit()`
        trains one model on `train_df` and returns its training log:

        ```python
        model = SurvivalModel({"model_type": "deepsurv", "epochs": 30})
        log = model.fit(train_df, val_split=0.2)
        print(log.best_epochs)
        ```

        To measure the model, give `fit()` a test set it does not train on, as
        `test_df` and `test_labels_df`, and read `get_evaluation_result()`.
        Validation data is no measure: it decides when training stops, or, for a
        `"coxph"` model, how predictions are calibrated.

        **Tuning.** When any config value is a `ContinuousRange`, `IntegerRange`
        or `CategoricalRange`, `fit()` first searches for the best values:

        1. It splits `train_df` into 5 folds with `stratified_kfold`. The number
           of folds is fixed at 5.
        2. It tries `n_trials` configurations, each drawn from the ranges and
           scored by 5-fold cross-validation: trained on four folds,
           early-stopped on the fifth (a `"coxph"` model does not stop early),
           scored on that fifth fold by `hpo_metric`, and averaged over the five.
           Fold models are not calibrated: `calibration` applies to the final
           training only.
        3. It retrains on the training units left after `val_split` (all of
           `train_df` without it) with the best configuration, and returns that
           model's training log. With validation data, the final training stops
           early on it, as each fold did, with `epochs` the most it trains (a
           tuned `"coxph"` or `"deepsurv"` model refuses validation data).
           Without, a model trained in epochs trains for the tuned epoch count:
           the median, over the best trial's folds, of the epoch whose weights
           each fold kept. Every unit then trains the model, for about as long
           as the folds that chose its settings trained. `best_config["epochs"]`
           is the count the final training used.

        The trials and the best configuration are then available from
        `get_tuning_trials()`. `val_df` and `val_split` do not change how trials
        are scored: each trial is scored on its own folds, and the validation
        data serves the final training only. With `val_split`, the held-out units
        are set aside first, so the folds are made from the rest. A config
        without ranges trains once, with no cross-validation at all.

        **Calibration.** With `calibration="isotonic"`, the final model's survival
        curves are calibrated on units it did not train on: the validation data,
        when given. A tuned `"coxph"` or `"deepsurv"` model refuses validation data
        and is calibrated on its tuning folds instead: each fold is refitted with the
        best configuration, trained as the final model trains, and predicts the
        units it held out, while the final model trains on every unit. A `"coxph"`
        or `"deepsurv"` model without validation data or tuning is not calibrated,
        and `fit()` warns.

        Each fold that scores a trial also decided when that trial stopped
        training, so trial scores lean optimistic. They rank configurations
        against each other; they do not measure the final model, which a test
        set does.

        **Choosing `max_rul`.** A `CategoricalRange` on `max_rul`, such as
        `CategoricalRange([100, 125, 150, None])`, is a set of candidate caps,
        not a range to search. The cap changes the labels a model is scored on,
        so trials at different caps could not be compared. Instead:

        1. With other ranges, each candidate cap gets its own `n_trials` trials
           over them, every trial at that cap, on the same folds. Tuning
           therefore takes `n_trials` times the number of candidates.
        2. Each cap is judged with the best configuration found at that cap: its
           fold models are scored by their RMSE, in cycles, against the true
           remaining life of the held-out training units that failed. Without
           such a unit, `fit()` raises `ValueError`.
        3. The cap with the lowest RMSE wins, and the final model is trained
           with that cap and its best configuration, as in step 3 above. It is
           the model `fit()` returns.

        Every candidate's RMSE, and the configuration it was judged with, is in
        `get_tuning_trials().cap_sweep`. That RMSE is against the true remaining
        life, like the evaluation's `rmse_uncapped`; the evaluation's `rmse`
        compares with remaining life capped at the chosen `max_rul`. Trial scores
        compare only between trials at the same cap. If two caps score nearly
        alike, you can refit with the other one and its configuration.
        `max_rul` may be the only range, in which case only the caps are compared.
        A `ContinuousRange` or `IntegerRange` on `max_rul` raises `ValueError`.

        Forecasts far from failure rarely change what you do today, and there are
        many of them, so by default they dominate the comparison and favour a
        high cap. Give `decision_horizon`, the remaining life within which you act
        on a forecast (roughly your lead time plus the interval between
        inspections, in the unit of `duration`), and step 2 scores each cap only
        on held-out forecasts made with at most that much life left. The best cap
        is then usually near the horizon. `cap_metric` names what step 2 compares
        by; `"rmse"` is the only value in this version, and it needs a
        `CategoricalRange` on `max_rul`. The trials' scores and the final model's
        training are unchanged; the model keeps the horizon, and its evaluation
        also reports `rmse_within_horizon` (see `EvaluationResult`).

        ```python
        model = SurvivalModel({
            "model_type": "deepsurv",
            "learning_rate": ContinuousRange(1e-4, 1e-2, log=True),
            "num_nodes": CategoricalRange([[16], [32, 32]]),
            "n_trials": 20,
        })
        model.fit(train_df)
        print(model.get_tuning_trials().best_config)
        ```

        To search in a way of your own, such as a grid search, see
        `stratified_kfold`.

        **Data.** Each DataFrame has one row per unit and time step. `train_df`
        and `val_df` hold `unit` (the unit's ID), `duration` (the time from that
        row to the unit's failure or censoring), `event` (1 if the unit failed, 0
        if it was censored) and the feature columns, and may hold `cycles` (the
        time step). Every column other than `unit`, `cycles`, `duration`,
        `event` and `group` is a feature.

        **Failure modes.** When units fail in different ways and you know which
        way each failed, `event` can say so: `1`, `2`, ... name the failure mode,
        `0` a censored unit. A `"coxph"` model then fits one Cox model per mode,
        with that mode's failures as the events and every other failure censored
        at the time it happened, so each mode's risk factors are learnt
        separately. Every setting applies to every mode, and ranges are tuned for
        each mode's model on its own: `get_tuning_trials()` then returns one result
        per mode. With a `CategoricalRange` on `max_rul`, each mode's model also
        chooses its own cap, as above, from its own failures. `test_labels_df`
        need not carry the modes: remaining life is scored against any failure,
        and per-mode scores are added only when it does. With `calibration`, the
        model is calibrated on the survival against every mode, counting any
        failure in the validation data; the modes there play no part. The analyses
        are not supported for such a model in this version.

        Args:
            train_df: The training data.
            val_df: Validation data, with the same columns as `train_df`. It
                drives early stopping and the learning-rate reductions, and the
                calibration when `calibration` is set; a `"coxph"` model, which has
                no epochs, uses it only for calibration. So it is not a fair set to
                score the model on. Give either `val_df` or `val_split`, not both.
            val_split: The fraction of `train_df`'s units (0 to 1) to hold out
                as validation data instead, split by unit and balanced on event
                rate and duration.
            test_df: Test samples: rows of feature columns with `unit`, without
                labels. Needs `test_labels_df`.
            test_labels_df: One row per test unit, with `unit`, `duration` (the
                remaining life at the unit's last row in `test_df`) and `event`
                (1 for a failure, or the failure mode; 0 if censored).
                With `test_df`, the model is evaluated after training, and
                `get_evaluation_result()` returns the scores.

        Returns:
            The `TrainingLog` of the model that was trained: of the single
            training, or of the final training after tuning.

        Raises:
            ValueError: If both `val_df` and `val_split` are given, if
                `calibration` is `"isotonic"` and the model can be calibrated
                neither on validation data nor on tuning folds, if a tuned fit
                that calibrates on its tuning folds (see **Calibration**) is given
                validation data, or if a `"coxph"` model is given it without
                `calibration`. With failure modes in `event`: if they are not
                numbered 1, 2, ... without gaps, or if `test_labels_df` names a
                mode the training data does not have.
        """
        _check_cap_sweep_keys(self.config)
        self._fit_config = copy.deepcopy(self.config)

        if val_df is not None and val_split is not None:
            raise ValueError(
                "val_df and val_split are mutually exclusive. "
                "Provide one or the other, not both."
            )

        modes = _failure_modes(train_df)
        _check_failure_mode_options(self.config, modes, test_labels_df)
        _check_validation_data_is_used(self.config, val_df, val_split)
        self._failure_modes = modes

        if val_df is None and val_split is not None:
            from lifespan_predictor_sdk.hpo_io import _stratified_val_split

            train_df, val_df = _stratified_val_split(train_df, val_fraction=val_split)
            print(
                f"val_split={val_split}: {train_df['unit'].nunique()} train units, "
                f"{val_df['unit'].nunique()} val units "
                f"({len(train_df)} train rows, {len(val_df)} val rows)"
            )

        if self.config.get("calibration") == "isotonic" and val_df is None:
            # A tuned Cox or DeepSurv fit calibrates on its tuning folds; an untuned one
            # without validation data cannot calibrate, and says so.
            if self.config.get("model_type") not in CROSS_FITTED_MODEL_TYPES:
                raise ValueError(
                    "calibration='isotonic' requires validation data. "
                    "Provide val_df or val_split to fit()."
                )
            if not _tunes(self.config):
                warnings.warn(
                    "calibration='isotonic' needs validation data or tuning; the model "
                    "is fitted on every unit without calibration. Give val_split or "
                    "val_df, or tune with ranges.",
                    UserWarning,
                    stacklevel=2,
                )

        training_log = self._backend.fit(
            self,
            train_df,
            val_df=val_df,
            test_df=test_df,
            test_labels_df=test_labels_df,
        )

        self._training_log = training_log

        # Whatever a backend does once training has finished is the backend's own
        # business; the facade tells it that fitting is done and asks nothing about
        # what it is.
        self._backend._after_fit(
            self, val_df=val_df, test_df=test_df, test_labels_df=test_labels_df
        )
        # Scoring the test set predicted too; the caller has predicted nothing yet.
        self._local_analysis = None

        return training_log

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_mean(self, X, **kwargs):
        """
        Predict each row's mean time to failure.

        Runs a batch transform job, or uses the real-time endpoint if `deploy()`
        created one.

        Args:
            X: Feature rows, a DataFrame with `unit` and the training data's
                feature columns, and no labels.
            **kwargs: Batch transform options: `model_name` (default: the model
                `deploy()` created), `instance_type` (default `"ml.m5.large"`),
                `instance_count` (default 1), `wait` (default True) and
                `max_payload` in MB (default 6).

        Returns:
            A numpy array of mean times to failure, one per row of `X`. For a
            model trained on several failure modes, the time to failure from any
            of them: the area under `predict()`'s curve.

        Raises:
            ValueError: If the model has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError(
                "Model must be fitted before prediction. Call fit() first."
            )
        return self._backend.predict_mean(self, X, **kwargs)

    def predict(self, X, time_points=None):
        """
        Predict each row's survival curve.

        Runs the same job as `predict_mean()`.

        Args:
            X: Feature rows, as for `predict_mean()`.
            time_points: Times to return the curves at. They select times from
                the model's own time grid; values are not interpolated. Without
                them, the whole grid is returned.

        Returns:
            A DataFrame of survival probabilities, indexed by time under the name
            `duration`, with one column per row of `X`. For a model trained on
            several failure modes, the probability of having failed from none of
            them: the product of the per-mode survivals, `S(t) = S₁(t)·S₂(t)···`.
            `predict_cumulative_incidence()` splits `1 − S(t)` between the modes.
        """
        curves = self._backend.predict(self, X, time_points=time_points)

        # Named here rather than in either backend because this is the one
        # function all of them pass through. Three paths build that frame —
        # pycox for DeepSurv, the Weibull helper for WTTE-RNN, and the batch
        # transform for SageMaker — and only the first named the index, having
        # inherited the name from pycox rather than chosen it. The other two
        # agreed with each other and disagreed with it, which is a difference a
        # caller sees when comparing or concatenating results.
        #
        # Set only when absent, so a backend with a reason to name its own
        # index keeps it.
        if curves is not None and curves.index.name is None:
            curves.index.name = SURVIVAL_TIME_INDEX_NAME
        return curves

    def predict_cumulative_incidence(self, X):
        """
        Predict, for a model trained on several failure modes, each mode's
        probability of having ended each unit by each time.

        Each curve is that mode's cumulative incidence function (CIF): the
        probability that the unit has failed from that mode by time `t`, predicted
        from the end of its history. Where `predict()` says when a unit is likely
        to fail, this says how that probability is shared between the modes.

        How it is computed. The model follows the cause-specific-hazard strategy
        of the competing-risks literature: one single-event model per mode, with
        the other modes' failures censored. Such a model on its own overstates
        its mode's probability: `1 − Sₖ(t)`, from mode k's model alone, assumes
        the unit cannot fail from any other mode first. The CIF corrects for
        survival against every mode: at each step of the time grid, the drop in
        `S(t)`, the survival against every mode that `predict()` returns, is
        shared between the modes in proportion to their hazards, so a unit
        already failed from another mode cannot fail from this one. Hence:

        - the modes' curves sum to `1 − S(t)` at every `t`, so this method and
          `predict()` always agree;
        - without calibration, each mode's curve never exceeds `1 − Sₖ(t)`.

        A calibrated model shares the calibrated survival `predict()` returns, in
        the same proportions. Calibration moves when failures are predicted, not
        which mode they come from, so a mode's curve can exceed `1 − Sₖ(t)` where
        calibration predicts failure sooner than the model.

        What raises a mode's rate of failure need not raise its probability in
        the same way: a feature that raises one mode's hazard can still lower
        that mode's CIF, by raising another mode's hazard more.

        The most likely mode of each unit at a horizon is the one whose curve is
        highest at the last time not after it:

        ```python
        incidence = model.predict_cumulative_incidence(test_df)
        horizon = 50
        at_horizon = pd.DataFrame(
            {mode: cif.loc[:horizon].iloc[-1] for mode, cif in incidence.items()}
        )
        most_likely = at_horizon.idxmax(axis=1)  # one mode per unit
        ```

        With `max_rul`, the grid ends at the cap, so the curves describe
        failures within it, and the modes sum to less than 1 by the survival left
        at the cap. Runs the same job as `predict()`.

        Args:
            X: Feature rows, as for `predict_mean()`.

        Returns:
            A dict keyed by mode, `{1: DataFrame, 2: DataFrame, ...}`. Each frame
            is indexed by time under the name `duration`, with one column per
            unit, exactly as `predict(X)` is.

        Raises:
            ValueError: If the model has not been fitted, or was trained on one
                failure mode.
        """
        if not self._is_fitted:
            raise ValueError(
                "Model must be fitted before prediction. Call fit() first."
            )
        if self._failure_modes is None:
            raise ValueError(
                "predict_cumulative_incidence() needs a model trained on several "
                "failure modes; this model was trained on one failure mode."
            )
        incidence = self._backend.predict_cumulative_incidence(self, X)
        for frame in incidence.values():
            if frame.index.name is None:
                frame.index.name = SURVIVAL_TIME_INDEX_NAME
        return incidence

    # ------------------------------------------------------------------
    # Evaluation (shared logic)
    # ------------------------------------------------------------------

    def evaluate(self, X, durations, events):
        """
        Score the model on labelled data.

        Typically `X` is a test set's last row per unit, and `durations` and
        `events` its labels. Every metric scores every unit. With `max_rul` set,
        a unit whose duration is beyond it counts as censored at `max_rul`, and
        RMSE compares its prediction with `max_rul`. `rmse_uncapped` compares
        it with the true duration instead; see `EvaluationResult` for how each
        metric is scored.

        Args:
            X: Feature rows, as for `predict_mean()`.
            durations: For each row of `X`, the time to failure or censoring.
            events: For each row of `X`, 1 if the unit failed and 0 if it was
                censored. Failure modes may be named instead: `k` for a unit that
                failed from mode k (1, 2, ...). Every metric then counts any
                failure, and the result's `mode_scores` also splits the RMSEs by
                the mode each unit failed from.

        Returns:
            An `EvaluationResult` with the C-index, RMSE (capped and uncapped),
            calibration and integrated Brier score, and with failure modes named,
            the RMSEs per mode.

        Raises:
            ValueError: If the model has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError(
                "Model must be fitted before evaluation. Call fit() first."
            )

        predictions = np.asarray(self.predict_mean(X))
        max_rul, mode_caps = self._scoring_cap()
        horizon = self.config.get("decision_horizon")

        # The backend supplies the predictions; `score` applies every metric to
        # them on one basis, so these figures are the ones its tests check.
        try:
            survival_curves, time_grid, _ = self._backend.get_survival_curves(self, X)
        except Exception as e:
            print(f"  \u26a0\ufe0f  Could not get survival curves: {e}")
            survival_curves, time_grid = None, None
        # Every metric scores "did it fail?": labels naming failure modes count any
        # mode as a failure. The modes themselves are kept for the per-mode split,
        # the competing-risk metrics and the scatter's colours.
        events = np.asarray(events).astype(int)
        scores = score(
            durations,
            (events > 0).astype(int),
            predictions,
            survival_curves,
            time_grid,
            max_rul,
            decision_horizon=horizon,
        )

        # Competing-risk metrics (backend-specific), on the same capped labels.
        durations_scored, events_scored, _ = capped_labels(durations, events, max_rul)
        (
            cr_per_risk_c,
            cr_per_risk_antolini,
            cr_per_risk_predictive,
        ) = self._backend.get_competing_risk_metrics(
            self, X, durations_scored, events_scored
        )

        # Each failure mode's share of the error, when the labels name modes.
        mode_scores = score_by_mode(
            durations, events, predictions, max_rul, decision_horizon=horizon
        )
        scores["events"] = events
        if mode_caps is not None:
            # No single cap to score at, so no capped RMSE.
            scores["rmse"] = None
            for figures in (mode_scores or {}).values():
                figures["rmse"] = None
        return EvaluationResult(
            **scores,
            mode_caps=mode_caps,
            mode_scores=mode_scores,
            competing_risk_per_risk_cause_specific_c_index=cr_per_risk_c,
            competing_risk_per_risk_antolini=cr_per_risk_antolini,
            competing_risk_per_risk_predictive_c_index=cr_per_risk_predictive,
        )

    def _scoring_cap(self):
        """The cap this model is scored at, and each mode's cap when there is none.

        A model trained on several failure modes, each of which chose its own cap,
        is scored at that cap when they all chose the same one. When they differ
        there is no cap to score at: it is scored against the true remaining life,
        and the second value names each mode's cap.

        Returns:
            `(max_rul, None)`, or `(None, {mode: cap})` when the modes' caps differ.
        """
        cap = self.config.get("max_rul")
        if self._failure_modes is None or not isinstance(cap, CategoricalRange):
            return cap, None
        caps = self._backend._mode_caps(self)
        if not caps or len(set(caps.values())) > 1:
            return None, caps or None
        return next(iter(caps.values())), None

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Delegated post-fit analysis methods
    # ------------------------------------------------------------------




    def get_mean_time_to_failure(self, X):
        """
        The same as `predict_mean()`.

        Args:
            X: Feature rows, as for `predict_mean()`.

        Returns:
            A numpy array of mean times to failure, one per row of `X`.
        """
        return self.predict_mean(X)

    def _predict_all_rows(self, df):
        """Uncalibrated survival curves for every row in df (tuning, calibrator fit)."""
        return self._backend._predict_all_rows(self, df)

    def _fit_calibrator_on_df(self, df):
        """Fit isotonic calibrator on df."""
        return self._backend._fit_calibrator_on_df(self, df)

    def _apply_calibrator(self, surv_df):
        """Apply isotonic calibrator to survival curves."""
        return self._backend._apply_calibrator(surv_df)



    # ------------------------------------------------------------------
    # Delegated SageMaker-only methods
    # ------------------------------------------------------------------

    def deploy(self, model_name=None, endpoint_instance_type=None):
        """
        Make the trained model available for prediction on SageMaker.

        By default this creates a SageMaker model that `predict_mean()` and
        `predict()` run batch transform jobs against. With
        `endpoint_instance_type`, it also hosts the model on a real-time endpoint,
        which predictions then use until `delete()`. An endpoint is billed for as
        long as it exists.

        Args:
            model_name: The name of the SageMaker model. Without it, a name is
                derived from the algorithm's.
            endpoint_instance_type: The instance type of a real-time endpoint,
                such as `"ml.m5.large"`. Without it, no endpoint is created.

        Returns:
            The name of the SageMaker model.
        """
        return self._backend.deploy(
            self, model_name=model_name, endpoint_instance_type=endpoint_instance_type
        )

    def delete(self):
        """Delete what `deploy()` created: the SageMaker model, and its endpoint."""
        self._backend.delete(self)

    def print_training_job_summary(self):
        """Print a summary of the model's SageMaker training job."""
        self._backend.print_training_job_summary(self)

    # ------------------------------------------------------------------
    # Shared accessors
    # ------------------------------------------------------------------

    def get_training_log(self):
        """
        The training log of the last `fit()`.

        Returns:
            The same `TrainingLog` `fit()` returned.

        Raises:
            ValueError: If the model has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError(
                "Model must be fitted before accessing training log. Call fit() first."
            )
        if self._training_log is None:
            raise ValueError(
                "No training log available. This should not happen if model was fitted properly."
            )
        return self._training_log

    def get_tuning_trials(self):
        """
        The results of the tuning `fit()` ran.

        Returns:
            A `TuningTrials`, or None if the config had no ranges and `fit()`
            did not tune. A `"coxph"` model trained on several failure modes is
            tuned once, as on the same data with any failure as the event, and
            every mode's model uses its best settings: it returns a
            `TuningTrials` too. A model of another type trained on several
            failure modes, whose modes are tuned one by one, returns a
            `ModeTuningTrials`: a dict of each mode's `TuningTrials`, keyed by
            mode, whose `best_config` is every mode's best config,
            `{1: {...}, 2: {...}}`.
        """
        return getattr(self, "_tuning_trials", None)

    def get_config(self):
        """
        The model's config, with defaults filled in.

        Returns:
            The config dict.
        """
        return self.config

    def print_config(self):
        """Print the model configuration."""
        print("Model Configuration:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")

    def get_evaluation_result(self, pre_calibration=False):
        """
        Get the evaluation result from training.

        Args:
            pre_calibration: If True, return the pre-calibration result.

        Returns:
            EvaluationResult if test data was provided during fit(), otherwise None.
        """
        if pre_calibration:
            if self._evaluation_results is None:
                raise ValueError(
                    "No pre-calibration result available: model has not been calibrated."
                )
            return self._evaluation_results["before"]
        if self._evaluation_results is not None:
            return self._evaluation_results.get("after")
        return None

    def get_global_analysis(self):
        """
        How the fitted model acts on any unit: its coefficients, each raw
        feature's effect, and the proportional-hazards test.

        Only a Cox model, `model_type="coxph"`, has one: its log-hazard is linear
        in its features, so each feature's effect is one number.

        Returns:
            A `GlobalAnalysis`, or None if the model was restored with `load()`:
            the analysis belongs to the fit, as the training log does.

        Raises:
            ValueError: If the model has not been fitted, if its `model_type`
                is not `"coxph"`, or if it was trained on several failure modes.
        """
        if not self._is_fitted:
            raise ValueError(
                "Model must be fitted before accessing its global analysis. "
                "Call fit() first."
            )
        self._require_analysis("get_global_analysis")
        return self._global_analysis

    def get_local_analysis(self):
        """
        What drives each unit's risk in the most recent `predict()` or
        `predict_mean()`.

        Only a Cox model, `model_type="coxph"`, has one: its log-hazard is a sum
        over features, so each unit's risk splits exactly into their parts.

        Returns:
            A `LocalAnalysis`, or None before any prediction.

        Raises:
            ValueError: If the model's `model_type` is not `"coxph"`, or if it
                was trained on several failure modes.
        """
        self._require_analysis("get_local_analysis")
        return self._local_analysis

    def _require_analysis(self, getter):
        """Refuse an analysis for a model type, or a model, that has none."""
        model_type = self.config.get("model_type")
        if model_type not in ANALYSED_MODEL_TYPES:
            raise ValueError(
                f"{getter}() is available only for model_type='coxph'; this model "
                f"is {model_type!r}."
            )
        if self._failure_modes is not None:
            raise ValueError(
                f"{getter}() is not supported for models trained on several failure "
                "modes in this version."
            )

