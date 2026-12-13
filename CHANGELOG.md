# Changelog

## Algorithm 1.3.0

- Two products: the free tier trains the Cox model, now the default `model_type`; the paid product also trains DeepSurv and has no unit cap.
- Failure modes: put each failure's mode number in `event` (`1`, `2`, and so on; `0` where the unit did not fail) and `fit` trains one model per mode, each tuned on its own. `predict_cumulative_incidence` splits each unit's failure probability between the modes, and the evaluation splits the error by mode.
- A tuned fit with `calibration` calibrates on its tuning folds and trains on every unit, so it no longer takes `val_df` or `val_split`. A tuned DeepSurv model trains for its tuned number of epochs.
- Calibration and the calibration bias score failures relative to `max_rul`, so a capped model's predictions are no longer shortened by its calibrator.
- With `decision_horizon`, the evaluation also reports the RMSE within it, and each candidate `max_rul` is tuned in a study of its own.
- A config key that only another model type reads is refused, not ignored.
- Examples ship per product: `examples/free/` holds the Cox demos, whose FD003 demo now labels the training engines' failure modes from the Cox model's explanations and fits one Cox model per mode; `examples/paid/` holds the DeepSurv demo and one DeepSurv model per FD003 failure mode.
- Fixes: units beyond `max_rul` train and validate as censored at it; early stopping always watches the validation loss; `best_epochs` names the epoch whose weights the model keeps.
- NASA's PHM bucket no longer serves the datasets: `download_nasa_dataset` fetches C-MAPSS from NASA's open data portal instead, checking the archive's SHA-256, and `version='ncmapss'` says N-CMAPSS is unavailable from NASA rather than failing on an error page.
