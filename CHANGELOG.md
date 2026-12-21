# Changelog

## Algorithm 1.4.0

- `DegradationModel`, on the paid product: fit it on units that ran to failure, and `training_labels` holds the failure mode each one followed, ready to put in `event` to train one model per mode.
- A Cox model trained on failure modes tunes once, and every mode's model uses the chosen settings.
- A tuned DeepSurv model trained on failure modes can now be used for prediction.
- A new paid example, `examples/paid/sagemaker_degradation_fd003_demo.ipynb`: FD003's failure modes from `DegradationModel`, then one Cox model per mode compared with one Cox model on the NASA test set.
