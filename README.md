# Stable-prefix EEG observation policy

Research implementation of a subject-level stopping policy for retrospective resting-state EEG analysis. The pipeline combines four-second epoch features, a frozen random-feature graph transform, temporal prefix pooling, a fitted logistic readout, temperature scaling, and agreement/confidence/drift checks. It is not a clinical decision system or a prospective acquisition controller.

## Repository contents

| Path | Role |
|---|---|
| `src/eegstudy/data.py` | Reviewed EEG manifests, signal preparation, channel validation, and cache integrity |
| `src/eegstudy/model.py` | Epoch features, frozen spatial and temporal transforms, readout, calibration, and stopping rule |
| `src/eegstudy/experiment.py` | Subject-disjoint evaluation with independent fitting, calibration, policy, and test roles |
| `scripts/audit_existing_predictions.py` | Paired descriptive analysis of saved held-out predictions, including AUC intervals |
| `configs/hbn.json` | HBN release-specific research configuration and sensor IDs |
| `tests/` | Scientific and data-integrity checks |

The published configuration analyses 18 selected electrodes and 12 nonoverlapping four-second epochs following a 20-second lead-in. Checkpoints follow every second epoch. Feature normalisation and the logistic model are fitted on training subjects; temperature and stopping threshold use separate subjects. Spatial and temporal projection matrices remain frozen. The edge prior is calculated from correlations within each observed epoch and is not trained.

The stopping policy requires agreement of adjacent predicted classes, confidence at both checkpoints above a fitted threshold, and an absolute probability change no greater than 0.08. The maximum retained EEG interval is 48 seconds. The comparator policies include fixed first and last checkpoints, confidence-only stopping, and a full-budget spectral readout. Saved predictions permit descriptive paired comparisons without fitting another encoder.

## Evaluation scope

The primary research endpoint is an age band; a questionnaire-derived attention grouping is a negative control. Neither is an ADHD diagnosis. Sensor selection, the age cut, and the questionnaire cut are design choices rather than clinically validated parameters. The repository excludes EEG recordings, participant-level phenotypes, trained checkpoints, and generated results. The retrospective clean-data budget is distinct from real-time device latency, visit duration, and new-cohort generalisation. Empirical thresholds have no conformal or time-uniform risk guarantee.
