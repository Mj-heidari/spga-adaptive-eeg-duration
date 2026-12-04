# Adaptive observation length for pediatric resting-state EEG

A stable-prefix stopping policy that decides, per subject, how much EEG to
record. A frozen graph-attention encoder emits a calibrated probability after
every second four-second epoch, and acquisition halts at the first checkpoint
where the predicted class, the confidence and the inter-checkpoint drift are
all stable. Easy cases stop early; ambiguous ones continue to the full budget.

Requiring two consecutive stable checkpoints is what separates the policy from
a plain confidence threshold: a single excursion above the threshold on a noisy
prefix does not terminate acquisition.

## Design

Evaluation uses subject-disjoint five-fold validation with four mutually
exclusive roles inside every training fold — encoder fitting, temperature
calibration, stopping-threshold selection, and test — so the threshold is never
chosen on the data it is scored on.

Two endpoints are run. The primary one is a developmental age band, chosen
because it is decodable from resting EEG and therefore gives the accuracy axis
of the trade-off a non-degenerate scale. A questionnaire-derived attention
score is carried as a declared negative control: a stopping policy must not
appear to save time on a label that carries no signal, and a single-endpoint
study cannot distinguish the two cases.

## Findings

18 of 129 electrodes, 48 s per subject.

**Primary endpoint — age band, 318 subjects:**

| Policy | BA [95 % CI] | AUC | mean s | early % |
|---|---|---|---|---|
| Full | 0.715 [0.666, 0.764] | 0.787 | 48.0 | 0.0 |
| Stable prefix | 0.712 [0.662, 0.760] | 0.778 | 35.9 | 43.1 |
| Confidence only | 0.709 [0.659, 0.755] | 0.763 | 27.5 | 56.0 |
| First checkpoint | 0.700 [0.651, 0.748] | 0.757 | 8.0 | 100.0 |
| Spectral, full budget | 0.674 [0.621, 0.724] | 0.768 | 48.0 | 0.0 |

The policy reduces mean observed EEG by 25% for a paired BA change of
−0.0034, 95% interval [−0.0110, 0.0000]. AUC changes by −0.0091, with
a descriptive paired interval [−0.0200, −0.0002]; the AUC result does not
support a blanket claim of unchanged predictive performance.

**Negative control — 312 subjects:** every policy sits at chance (balanced
accuracy 0.484–0.522, all intervals covering 0.5). The policy stops early for
0.6 % of subjects here against 43.1 % on the primary endpoint. The mechanism is
visible in the calibration: the fitted temperature reached the upper bound of
its search in three of five folds, against 0.98–1.46 on the primary endpoint.
With no signal the calibrator flattens the probabilities, the confidence
condition never fires, and acquisition runs to the full budget. **The duration
saving is conditional on signal rather than a property of the rule.**

A fixed eight-second protocol nonetheless reaches 0.700, only 0.015 below the
full budget at one sixth of the recording time. Most of the decodable signal is
present in the first two epochs, and this is reported as the principal
limitation of the approach.

## Labels

The distribution used here provides age, sex, handedness and four bifactor
questionnaire scores, and contains no clinical diagnosis. No diagnostic label
is constructed. `--target` selects among what is available: `age`, `attention`
or `sex`.

## Montage

The vertex electrode is the recording reference in this net and is identically
zero in every window of every subject. Carried as a graph node it contributes a
permanently invalid node for the whole cohort, which per-node validity masking
absorbs silently — no error and no warning. It is excluded, leaving 18
positions. Subjects with zero-amplitude segments in the retained interval are
excluded by an amplitude audit before any model is fitted; a further ten
subjects have one or two electrodes flat throughout, which is ordinary
electrode failure and is what the validity mask exists to handle.

## Requirements

Python 3.11 or newer with NumPy, SciPy, scikit-learn and MNE.

```bash
pip install -e ".[io]"
python -m unittest discover -s tests -v
```

## Usage

Set `root` in `configs/hbn.json` to a local copy of the dataset, then:

```bash
python build_hbn_cohort.py --config configs/hbn.json --target age --age-cut 10.0
# review local/manifest.proposed.csv and local/labels.proposed.csv, then copy both into place
python -m eegstudy.cli prepare --config configs/hbn.json
python check_flat.py --config configs/hbn.json
python -m eegstudy.cli run --config configs/hbn.json --out runs/hbn_age
```

For the negative control, rebuild with `--target attention` and copy both the
manifest and the labels, since that cohort is smaller. The analysis is light:
roughly 3,900 windows and seconds of compute.

## Data availability

Recordings come from the Healthy Brain Network EEG distribution (Release 4,
OpenNeuro accession ds005508) and are not redistributed here. Generated caches,
runs, checkpoints and predictions are excluded from version control.

## Reproduction details and interpretation

### Processing and prediction path

```mermaid
flowchart TD
  A[Resting EEG: 20 to 68 s] --> B[12 nonoverlapping 4 s epochs; 18 electrodes]
  B --> C[Seven node features and signal-derived priors]
  C --> D[Frozen spatial graph transform]
  D --> E[Frozen temporal pool of observed prefix]
  E --> F[Trained logistic readout]
  F --> G[Temperature scaling]
  G --> H{Agreement, confidence and drift?}
  H -->|Yes| I[Stop; return class and probability]
  H -->|No| J[Next checkpoint; at 48 s return full-budget output]
  J --> E
```

The first prediction uses 8 s, after two epochs; subsequent checkpoints occur at 16, 24, 32, 40 and 48 s. The clock describes **observed recording duration within the retained 48 s**, excluding the discarded initial 20 s and setup time. Every prefix is encoded from its observed epochs alone. In the released implementation, `Reservoir.prefixes` computes all prefixes from a cached 48 s window; this is a retrospective simulation of streaming inference, not a measured real-time deployment.

### Symbols and fitted quantities

For one epoch, let \(Z\in\mathbb{R}^{C\times7}\) denote standardized node features, \(C=18\), and \(d=24\). The features are log relative power in five bands (1–4, 4–8, 8–13, 13–30 and 30–40 Hz), log RMS and mean absolute first difference divided by RMS. A node is valid when RMS exceeds \(10^{-8}\). For each epoch, \(m\) is the median RMS of valid nodes and \(q_i=\mathbf{1}_{i\text{ valid}}\exp[-|\log((r_i+10^{-8})/(m+10^{-8}))|]\). Thus \(q_i\) is a signal-derived per-electrode quality weight; it is not fitted. Invalid nodes have zero weight and are masked as attention targets.

Let \(A_{ij}=|\operatorname{corr}(x_i,x_j)|\), computed from the **entire observed four-second epoch**. Let \(S_{ij}=\exp[-|\operatorname{corr}(x_i^{(1)},x_j^{(1)})-\operatorname{corr}(x_i^{(2)},x_j^{(2)})|]\), comparing its two halves. The graph prior in the implemented model is \(P_{ij}=A_{ij}S_{ij}+\mathbf{1}_{i=j}\). Its log enters the attention logits as \(\log(P_{ij}+10^{-4})\), alongside \(\log(q_j+\epsilon)\), where \(\epsilon=10^{-8}\). The additive diagonal permits a self-edge even when correlation is zero. These pairwise quantities are computed from each recording, without trainable connectivity parameters; they depend on the signal, so the prior is **not constant across children or epochs**.

The matrices \(W\in\mathbb{R}^{7\times24}\), \(V,F,Q\in\mathbb{R}^{24\times24}\) are Gaussian random projections drawn once per fold from seed 17 and left frozen. \(W\) maps node features to width 24; \(V\) transforms attention messages; \(F\) is a residual node transform; \(Q\) projects epoch vectors for temporal attention. The standardization moments, a `StandardScaler` for the pooled representations, and a logistic regression readout **are fitted on the fit-role subjects only**. The temperature is fitted on the separate calibration role; the stopping threshold is selected on the policy role. Thus “graph attention encoder” describes the structure of a *random-feature* encoder, not an end-to-end trained GAT.

The temporal attention logits are \(\ell_{mn}=((u_mQ)(u_nQ)^\top)/\sqrt{24}-|m-n|/4\), where \(u_m\) is the reliability-weighted node mean for epoch \(m\). The pool averages \(\tanh[u_m+\sum_n\operatorname{softmax}_n(\ell_{mn})u_n]\), then concatenates the mean and standard deviation of the raw pooled node features. Only the epochs in the current prefix enter this calculation.

### Temperature and stopping

For a logistic logit \(z\), the calibrated probability is \(p_T=\sigma(z/T)\). On **all six checkpoints of calibration-role subjects**, the code minimizes mean binary negative log likelihood over \(\log T\in[-2,2]\), using bounded scalar optimization, so \(T\in[e^{-2},e^2]\approx[0.135,7.389]\). The optimizer is continuous within this interval; 7.39 is a rounded upper-bound solution, not an independently established optimal value. \(T>1\) pulls probabilities toward 0.5 while preserving predicted class and ranking; at the boundary, a raw probability 0.90 becomes approximately 0.574 after scaling. This makes a 0.75 confidence threshold much harder to reach. It does **not** establish that the negative-control model is calibrated out of sample: the boundary optimum calls for a calibration diagnostic and a wider-range sensitivity check. Temperature scaling alone cannot change the full-budget BA or AUC, but it can change who stops.

For checkpoint indices \(j=0,\ldots,5\), define predicted label \(c_j=\mathbf{1}[p_j\ge0.5]\) and confidence \(h_j=\max(p_j,1-p_j)\). The algorithm examines \(j=1,2,3,4\) in order, and stops at the first index satisfying all three conditions:

1. Agreement: \(c_j=c_{j-1}\).
2. Confidence: \(\min(h_j,h_{j-1})\ge\tau\).
3. Drift: \(|p_j-p_{j-1}|\le\delta=0.08\).

If none qualifies, it returns the full-budget prediction at \(j=5\), 48 s. An early stable stop cannot occur at 8 s because two observed checkpoints are required; its earliest stop is 16 s. This rule compares **two consecutive checkpoints** and is not a guarantee of lasting stability at later checkpoints. `confidence_only` stops at the first checkpoint with \(h_j\ge\tau\), including 8 s. The threshold candidates are \(\{0.75,0.85,0.90,0.95,0.99,1.01\}\); 1.01 deliberately prevents early stopping. On policy-role subjects, retain candidates whose BA is at least full-budget BA minus 0.02, and minimize mean observed seconds, using lower \(\tau\) to break duration ties. This is a fixed finite search, not risk control.

The 12 epochs set a 48 s retrospective budget with six 8 s spaced checks. The 4 s feature windows support the stated Welch spectra; checking every two windows avoids decisions based on a single new epoch. The fixed drift tolerance of 0.08 and feasibility allowance of 0.02 were design choices; the released evaluation has **not** established their optimality or sensitivity. Comparisons among tolerances and checkpoint schedules must reselect thresholds within the policy role and evaluate on untouched test subjects. The results should be read as conditional on these choices, not as evidence that they are universally appropriate.

### Cohort choices and limitations

The 18 named electrodes in `configs/hbn.json` approximate standard 10–20 coverage: bilateral frontal, temporal, central, parietal and occipital sites plus midline Fz and Pz. They reduce sensor count while retaining broad hemispheric and anterior–posterior coverage. Cz is the recording reference and is flat in these files, so it is excluded. This mapping is a montage-based **design choice**, not a data-driven sensor selection or proof that 18 sites suffice. Sparse sampling removes local spatial detail and may bias the correlation prior; a matched 18-vs-129 montage experiment has not been run. Verify electrode coordinates and channel references against the exact release before making anatomical claims.

Age 10 years was used as a round developmental cut near the observed cohort median (9.75 years) and yielded 147 positive of 318 subjects. This keeps both age groups represented; it is not a physiological transition point. The negative control uses a strict above-cohort-median CBCL attention split (156/156 among 312), which is a convenient balanced label rather than a validated clinical threshold. The **cohort-wide attention median is chosen before the subject splits**, so the label definition uses pooled, unlabeled test-subject score distribution. That does not train the EEG predictor on test EEG, but limits claims about prospective generalization of the threshold. Neither age-cut nor CBCL-cut sensitivity has been measured. Alternative cut points require regenerating labels and repeating subject-level validation. A participant near either threshold can change class from a small cut-point change.

The fixed 8 s baseline attains BA 0.700 versus 0.715 at 48 s, whereas the stable policy uses 35.9 s for BA 0.712. Consequently, these data do not establish that SPGA dominates a fixed short recording on efficiency: the extra 27.9 s beyond 8 s buys 0.012 BA, and a paired interval is required to assess whether that increment is reliable. The main measurable claim is a 12.1 s mean reduction relative to a 48 s protocol for a small observed BA change. It is an acquisition-duration estimate; it does not measure clinician time, setup, artifact rejection, equipment costs, or actual streaming compute. A real-time implementation must buffer the current 4 s epoch, compute its features and graph representation, retain previous epoch vectors, rerun prefix pooling, calibrate the logit and apply the rule at each checkpoint. The current repository does not benchmark latency or memory on acquisition hardware.

A confidence-only rule is already evaluated on exactly the same subjects and predictions. It is a useful simple sequential comparator, although its mean duration differs. A selective prediction system may abstain from labeling an uncertain participant; SPGA instead continues acquiring EEG and eventually labels everyone. Conformal risk control targets calibrated expected loss under explicit assumptions; neither the confidence-only rule nor SPGA has a formal risk guarantee. Any future risk-control comparator should specify its loss, exchangeability assumptions, calibration role, coverage and handling of repeated checkpoints. See [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html), [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) and [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html).

### Paired analysis from saved output, without model refitting

Run the following separately in each completed `runs/hbn_age` or `runs/hbn_attention` folder. This requires all three original output files. It uses test subjects only, resamples subject groups together, and reports paired 95% percentile intervals for BA, AUC and mean seconds. It also evaluates an explicitly retrospective `first_or_full` comparator using each fold's already selected \(\tau\): accept the first prediction when it passes confidence, otherwise use the full-budget prediction. It is *not* an independently tuned or guaranteed selective method.

```bash
python scripts/audit_existing_predictions.py runs/hbn_age --out runs/hbn_age/audit.json
python scripts/audit_existing_predictions.py runs/hbn_attention --out runs/hbn_attention/audit.json
```

These post-hoc intervals quantify uncertainty for **existing** out-of-fold predictions. They do not address label-cut sensitivity, novel calibration fits, 18-vs-129 electrode comparisons, computational latency, or conformal guarantees. Retain the original split manifests and report exact dataset version and folds when preparing a revised manuscript.


### Retrospective audit of the original 318- and 312-subject outputs

The numbers below were recomputed from the original held-out subject
`predictions.csv`, `results.json` and `splits.json` for each endpoint with 2,000
subject-group bootstrap resamples (seed 900). No EEG was reprocessed and no
encoder or classifier was refitted. Intervals describe conditional uncertainty
of these particular out-of-fold predictions. Rounded values are for reporting;
full precision is produced by `scripts/audit_existing_predictions.py`.

| Endpoint / policy | BA | AUC [95% CI] | Mean observed s |
|---|---:|---:|---:|
| Age / full | 0.7154 | 0.7874 [0.7366, 0.8348] | 48.00 |
| Age / fixed 8 s | 0.6997 | 0.7568 [0.7007, 0.8069] | 8.00 |
| Age / stable stop | 0.7120 | 0.7783 [0.7258, 0.8266] | 35.92 |
| Age / confidence only | 0.7090 | 0.7632 [0.7100, 0.8143] | 27.52 |
| Age / first-or-full | 0.7090 | 0.7645 [0.7104, 0.8159] | 30.26 |
| Attention / full | 0.4840 | 0.5029 [0.4412, 0.5682] | 48.00 |
| Attention / stable stop | 0.4840 | 0.5029 [0.4412, 0.5682] | 47.79 |

| Paired age contrast, stable stop minus comparator | Δ BA [95% CI] | Δ AUC [95% CI] |
|---|---:|---:|
| Full | −0.0034 [−0.0110, 0.0000] | −0.0091 [−0.0200, −0.0002] |
| Fixed 8 s | +0.0122 [−0.0314, +0.0566] | +0.0216 [−0.0113, +0.0558] |
| Confidence only | +0.0029 [−0.0078, +0.0156] | +0.0151 [−0.0018, +0.0359] |
| First-or-full | +0.0029 [−0.0078, +0.0156] | +0.0138 [−0.0037, +0.0345] |

The first-or-full comparator uses the stable policy's fold-specific
thresholds; it was not independently selected. Against the 8 s baseline, the
BA and AUC intervals overlap zero, so the incremental benefit of adaptation
has not been established here. Against full 48 s, the AUC interval lies just
below zero; its narrow upper-bound exclusion is conditional on the fitted
models and on this prespecified cohort bootstrap, and should not be read as a
new-population guarantee or a multiplicity-adjusted test. The negative-control
stable policy produces the same predictions as full budget at 312 subjects,
with paired BA and AUC differences exactly zero in these saved outputs.
