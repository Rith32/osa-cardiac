# Methods

This section describes exactly what the code in this repository does. File references point to
the implementation; every number below is the value used in the code.

## 1. Study design and aims

This is a retrospective analysis of open, de-identified polysomnography (PSG) and ECG
recordings. It has three aims:

1. **Nocturnal arrhythmia detection.** Classify every heartbeat as normal (N),
   supraventricular ectopic (S) or ventricular ectopic (V). Detect atrial fibrillation (AF),
   pauses and bradycardia from a single ECG lead.
2. **Apnea-triggered arrhythmia.** Test, within each person, whether ectopic beats are more
   frequent in the 90 s after an obstructive apnea or hypopnea than during apnea-free sleep, and
   whether event characteristics change this. The characteristics tested are cortical arousal on
   the EEG and oxygen desaturation.
3. **Prediction.** From signals recorded *before* an event, predict:
   - (a) the heart-rate response to an apnea;
   - (b) the onset of an apnea in the next 30 s;
   - (c) an ectopic beat in the 90 s after an apnea.

   A secondary model relates the night-time heart-rhythm pattern to that of patients with heart
   failure or sudden cardiac death.

## 2. Data

All datasets are open-access PhysioNet databases; see `docs/OSA-Cardiac_Datasets.pdf` and
`SOURCES.md`. Files were downloaded from PhysioNet's AWS Open Data mirror
(`scripts/prepare_data.py`).

| Role | Dataset | Records used |
|---|---|---|
| Sleep cohort | PhysioNet/CinC Challenge 2018 training set | 994 PSGs |
| External sleep test | MIT-BIH Polysomnographic DB (SLPDB) | 18 records, 16 subjects |
| Format test | Haaglanden Medisch Centrum sleep staging DB | 1 EDF recording |
| Beat classifier | MIT-BIH Arrhythmia DB | 44 non-paced records (DS1 train / DS2 test) |
| AF detector | MIT-BIH AF DB + MIT-BIH Arrhythmia rhythm labels | 25 + 44 records |
| Heart-disease model | NSRDB, NSR2DB (healthy); CHFDB, CHF2DB (heart failure); SDDB (sudden cardiac death) | 72 healthy, 44 heart failure, 22 sudden death |
| Independent beat tests | St Petersburg INCART (lead II); MIT-BIH Supraventricular Arrhythmia DB | 75; 25 |

**Subject identity.** SLPDB records `slpXXa`/`slpXXb` are the same person, and NSRR
`shhs1-N`/`shhs2-N` share subject N. All splits are made by subject.

## 3. Signal processing (`osa_cardiac/signals.py`, `datasets.py`)

Each night is converted once into a dataset-independent cache. Derived signals share a 2-Hz
time grid.

**R-peak detection** is a Pan–Tompkins-style, polarity-independent detector:
1. 5–20 Hz zero-phase Butterworth band-pass (3rd order);
2. squared first derivative;
3. 150-ms moving integration;
4. peaks at least 0.30 s apart whose integrated energy exceeds 30% of the 98th percentile of
   the surrounding 10-s block;
5. each peak refined to the maximum |ECG| within ±75 ms, then a 0.25-s refractory period
   enforced.

Validated against SLPDB's reviewed beat annotations (`scripts/validate_qrs.py`; 150-ms match
tolerance): pooled sensitivity 99.6%, median per-record positive predictive value 99.9%. Event
ΔHR computed from detected versus reference beats agreed at r = 0.999.

**RR cleaning.** An RR interval is kept if it lies in 0.30–2.0 s and deviates by no more than
25% from the median of its 11 neighbours. Instantaneous heart rate is interpolated onto the
2-Hz grid, and grid points more than 3 s from a kept interval are set to missing.

**EEG.** One central lead per night, chosen in the order C4-M1, C3-M2, F4-M1, F3-M2 (or the
equivalent A1/A2 derivations). Processing:
- 0.3–35 Hz band-pass;
- short-time Fourier transform with 4-s Hann windows and a 0.5-s hop;
- absolute power in five bands: delta 0.5–4, theta 4–8, alpha 8–12, sigma 12–15 and beta
  15–30 Hz;
- frames rejected as artefact if total power is more than 10× or less than 10⁻³× the night's
  median.

**SpO2.** Values outside 50–100% are set to missing, then averaged into the 2-Hz grid.

**ECG for beat classification.** The ECG is band-passed at 0.5–40 Hz and resampled to 125 Hz,
the SHHS ECG rate.

**Annotations.** Sleep stages are kept per 30-s epoch (N3 includes AASM/R&K stage 4).
Respiratory events keep their onset and offset times and are labelled obstructive, mixed,
hypopnea, central or other. External files (EDF+, NSRR/Compumedics XML, CSV) are mapped by
keyword (`osa_cardiac/loaders.py`), and unmapped labels are reported. SLPDB events are only
known per 30-s epoch, so consecutive event epochs are merged into episodes with ±30 s timing;
event-locked results on SLPDB are therefore treated as a pilot.

## 4. Arrhythmia detection (`osa_cardiac/arrhythmia.py`, `scripts/train_arrhythmia.py`)

### 4.1 Beat classifier (BeatNet)

**Classes.** AAMI EC57 mapping:
- N = N, L, R, e, j;
- S = A, a, J, S;
- V = V, E plus fusion beats F.

Paced records (102, 104, 107, 217) are excluded.

**Input per beat.**
- **Waveform.** A 2 × 99-sample window (0.35 s before to 0.45 s after the R peak, 125 Hz):
  - Channel 1 is the beat, median-centred and divided by the record's median QRS amplitude.
    The whole record is sign-flipped if its median beat is dominated by a negative deflection.
  - Channel 2 is the beat minus the median beat of its surrounding 256-beat block, i.e. how
    the beat differs from this person's typical beat.
- **RR features (6).** log(pre-RR/local), log(post-RR/local), log(post-RR/pre-RR), local RR,
  pre-RR and post-RR, where local = median of the 21 surrounding RR intervals.

**Architecture.** A 1-D CNN on the waveform:
- conv 32, k7 → conv 32, k7 → max-pool 2 → conv 64, k5 → conv 64, k5 → max-pool 2 →
  conv 64, k3, each conv with batch norm and ReLU;
- global mean and max pooling;
- RR features through a dense layer (32, ReLU);
- head: dense 64, ReLU → dropout 0.3 → 3 outputs.

**Training.**
- **Data.** MIT-BIH DS1 (de Chazal et al., 2004) minus validation records 119, 215 and 220.
- **Optimiser.** AdamW (lr 1e-3, weight decay 1e-4), cosine annealing, 30 epochs, batch 256.
- **Loss.** Cross-entropy weighted by the square root of inverse class frequency.
- **Augmentation.** Amplitude ×0.75–1.25, baseline offset, Gaussian noise, ±2-sample shift.
- **Model selection.** The epoch with the best validation macro-F1 over S and V. Random seed 0.

**Testing.** No test data was used for training or model selection:
- MIT-BIH DS2 (new patients);
- INCART lead II (new hospital and device);
- SLPDB (sleep ECG).

### 4.2 AF detector (AFNet)

**Input.** Windows of 64 consecutive RR intervals (stride 16 beats), as two channels: log(RR /
window median) and log(RR).

**Labels.** AF if at least 90% of the window's beats fall in AFIB or AFL rhythm; non-AF if at
most 10%; windows in between are excluded.

**Architecture.**
- conv 32, k5 → conv 32, k5 → max-pool 2 → conv 64, k3, each with batch norm and ReLU;
- global mean and max pooling;
- dense 32 → dropout 0.3 → 1 output.

**Training.** Binary cross-entropy with positive weight √(negatives/positives); AdamW (lr 1e-3,
weight decay 1e-4); 15 epochs; batch 256.

**Evaluation.**
- 5-fold cross-validation grouped by record (69 records);
- compared with logistic regression on five classic RR-irregularity features;
- false-alarm rate on the 18 healthy NSRDB recordings.

### 4.3 Applying the detectors to a night

1. Detected beats are labelled V if p(V) ≥ 0.5, otherwise S if p(S) ≥ 0.5, otherwise N.
2. **Noise rejection.** A beat is marked unreadable if the high-frequency energy outside its
   QRS exceeds 4× the night's median.
3. **AF convention.** Inside AF windows (p(AF) ≥ 0.5), S calls are relabelled N, and V calls
   need p(V) ≥ 0.9. This follows Holter practice, because irregular conduction alone otherwise
   produces spurious ectopic calls. Against expert labels it raised S precision from 31% to 41%
   (INCART) and from 63% to 76% (MIT-BIH), with ≤1.5 points lower V sensitivity.

### 4.4 Arrhythmia episodes and pauses (`osa_cardiac/clinical.py`)

| Episode | Definition |
|---|---|
| Couplet | exactly 2 consecutive V beats |
| NSVT | ≥3 consecutive V beats at a mean rate >100 bpm |
| SVT run | ≥3 consecutive S beats at >100 bpm |
| Ventricular bigeminy | ≥3 consecutive N–V alternations |
| AF episode | AF windows merged when separated by <60 s; reported if ≥30 s |
| Pause | RR >2 s (≥3 s reported separately) that passes the ECG check below |
| Bradycardia | <40 bpm for ≥10 consecutive beats |

**Pause verification.** A gap is rejected as artefact if any of these holds:
- it is longer than 15 s;
- it contains a deflection ≥40% of the median R-wave height of nearby beats (missed beats);
- its middle half is unnaturally smooth: median sample-to-sample change <10% of the
  surrounding ECG's (signal loss).

### 4.5 Heart-rhythm summary and review flags

**Holter-style metrics** for each night:
- mean heart rate, and minimum and maximum of the 1-minute median heart rate;
- SDNN and RMSSD;
- V and S burden (% of readable beats, and per hour);
- counts of each episode type;
- AF burden;
- longest verified pause;
- the percentage of unreadable beats.

**Rule-based flags** for clinician review, each reported with its rule. The thresholds follow
common clinical conventions:
- NSVT;
- V burden ≥10%, or ≥30 V beats/h;
- AF ≥30 s;
- pause ≥3 s or 2–3 s;
- bradycardia runs;
- SVT runs;
- apnea-linked ectopy (per-patient 95% CI above 1);
- obstructive AHI ≥30 or 15–30;
- ≥10% of sleep with SpO2 <90%;
- heart-disease rhythm score ≥0.5;
- ≥20% unreadable beats.

## 5. Event-level variables (`osa_cardiac/features.py`)

**Target events** are obstructive apneas, mixed apneas and hypopneas lasting 10–120 s, starting
during scored sleep (N1–REM), and at least 60 s after recording start and 30 s before its end.
Unless stated otherwise, the 60 s before onset must contain no other respiratory event.

**Outcomes for each event:**
- **ΔHR**: the maximum of the 3-s-smoothed heart rate in [end − 5 s, end + 25 s], minus the
  mean in [onset − 20 s, onset]. At least 70% of grid points in each window must be valid.
- **HR dip**: the baseline minus the minimum heart rate during the event.
- **Desaturation**: the median SpO2 in [onset − 30 s, onset] minus the minimum SpO2 in
  [onset, end + 30 s].
- **Cortical activation**: log₁₀(alpha + beta power), averaged over [end, end + 15 s] minus
  over [onset − 20 s, onset].
- **Scored arousal**: an arousal starting within [end − 5 s, end + 15 s].

**Pre-event predictors** come from the 60-s window ending at onset; no data after onset is
used. Prefixes keep the feature groups separate (`eeg_`, `ecg_`, `cov_`):

- **EEG**:
  - relative power of each band;
  - log alpha/delta, log beta/alpha, and log (alpha + beta)/(delta + theta);
  - change in relative delta, alpha and beta (last third minus first third of the window);
  - change in log total power;
  - standard deviation of log (alpha + beta) power.

  Absolute total EEG power is excluded from all models because it depends on the recording
  device's units. Between datasets it differed by about 6 orders of magnitude, and including it
  broke decision thresholds on external data.
- **ECG**:
  - mean, standard deviation and 5–95% range of heart rate;
  - heart-rate slope (bpm/min);
  - change in heart rate (last third minus first third);
  - SDNN, RMSSD and pNN50;
  - ratio of slow (3-s-smoothed) to fast heart-rate fluctuation.
- **Context**: sleep stage (one-hot), hours since recording start, apnea count in the previous
  10 min, and time since the last event (capped at 600 s).

**Windows for the forecasting task.** 60-s windows every 10 s during sleep, excluding any window
that overlaps a respiratory event:
- *positive*: a target event starts within the next 30 s;
- *negative*: no event of any kind starts within the next 60 s;
- windows that are neither are dropped;
- negatives are randomly capped at 600 per subject (seed 0).

## 6. Statistical models and evaluation

### 6.1 Apnea models (`osa_cardiac/modeling.py`, `scripts/train_model.py`)

**Models.**
- Logistic regression: median imputation, standardisation, C = 0.5, balanced class weights.
- Gradient boosting: 300 iterations, learning rate 0.05, 15 leaves, 40 samples per leaf,
  L2 = 1.0, balanced.

The final saved models use logistic regression, which matched or beat boosting in every
comparison.

**Cross-validation.** 5-fold GroupKFold by subject. Imputation, scaling and model fitting use
training folds only.

**High heart-rate response** is defined as ΔHR at or above the 66.7th percentile of the
*training fold*.

**Decision threshold.** Chosen to maximise F1 on inner 3-fold subject-grouped out-of-fold
predictions within the training fold. The test fold is never used.

**Reported metrics.** AUROC, AUPRC with prevalence, sensitivity and specificity.

**Uncertainty and comparisons.**
- 95% CIs come from a subject-level bootstrap (1,000 resamples) of the pooled out-of-fold
  predictions.
- Model comparisons (EEG + ECG vs ECG only, and so on) use a paired subject bootstrap of the
  AUROC difference, with two-sided bootstrap p-values.
- Performance is also reported by OSA severity, sleep stage and event type.
- **External test.** Models trained on Challenge 2018 are applied, frozen, to SLPDB.

### 6.2 Apnea-triggered ectopy (`osa_cardiac/apnea_arrhythmia.py`, `scripts/run_cardiac_study.py`)

**Hazard segments**: [event end, min(end + 90 s, next event onset)]. Each must be at least
20 s long with at least 10 readable beats.

**Control segments**: consecutive 90-s blocks of sleep (both ends in N1–REM), at least 120 s
from any respiratory event, with at least 30 readable beats.

**Exclusion**: any segment overlapping an AF window.

**Model.** Poisson GEE with an exchangeable correlation structure clustered by subject. The
offset is log(readable beats). Covariates are REM and N3 indicators. Only subjects with at
least one ectopic beat are included.

- `exposed` gives the within-person rate ratio.
- **Effect modifiers.** Indicators for hazard segments following:
  - cortical activation ≥ the median across hazard segments (EEG arousal);
  - desaturation ≥4%.
- Outcomes are V, S, and any ectopic beats.

**Per-patient rate ratio** (shown in the app): counts per beat after apneas vs apnea-free sleep,
with a Wald CI on the log scale (√(1/a + 1/b)).

### 6.3 EventNet: predicting post-apnea ectopy

**Inputs**: the 90 s up to each event's end on the 2-Hz grid, with 7 channels:
- heart rate;
- log power of the five EEG bands;
- SpO2.

Each channel is expressed relative to its median over the preceding 10 min, then scaled.
Scalar inputs:
- log prior ectopy rate over the previous 10 min;
- REM and N3 indicators;
- event duration;
- desaturation.

**Outcome**: at least one V or S beat in the hazard segment.

**Architecture.** Conv 32, k7 → max-pool 2 → conv 32, k5 → max-pool 2 → conv 32, k5 (each with
batch norm and ReLU) → global mean and max pooling, concatenated with the scalars → dense 32 →
dropout 0.3 → 1 output.

**Training.** AdamW (lr 1e-3, weight decay 1e-3); 15 epochs; batch 128; positive weight
√(negatives/positives).

**Evaluation.**
- 5-fold GroupKFold by subject.
- Compared with:
  - prior ectopy alone (logistic regression);
  - logistic regression on summary features;
  - EventNet without the EEG channels.
- Differences tested with paired subject bootstraps (500 resamples).

### 6.4 Heart-disease rhythm model (`osa_cardiac/heart_risk.py`, `scripts/train_heart_risk.py`)

**Analysis window.** Holters have no sleep scoring, so the 4-h block with the lowest mean heart
rate (searched in 15-min steps) stands in for night-time. The same definition is applied to
sleep-study nights. For sudden-death recordings, data from 2 h before VF onset onward is
excluded.

**Features** (normal-to-normal intervals only):
- mean heart rate, SDNN, RMSSD, pNN50;
- log LF power (0.04–0.15 Hz) and log HF power (0.15–0.4 Hz) by Welch on 4-Hz-resampled RR;
- log LF/HF;
- SD1/SD2;
- DFA α1 (scales 4–16 beats);
- V and S beats per hour.

**Model.** Logistic regression (C = 0.3). It is compared with gradient boosting and an MLP
(16 units, α = 1.0) using 5-fold stratified CV repeated 10 times.

**Confounding checks.**
- Age alone vs age + rhythm features, in subjects with known age.
- A same-source comparison (NSR2DB vs CHF2DB, which share a lab and RR format) to rule out
  recording artefacts.

The score is a similarity measure. It is **not** a validated risk probability, because no
outcome data was available.

## 7. Software and reproducibility

- **Software**: Python 3.13.2, NumPy 2.2.3, SciPy 1.15.2, pandas 2.3.1, scikit-learn 1.7.1,
  PyTorch 2.14.1 (Apple MPS), statsmodels 0.15.0, wfdb 4.3.1, MNE 1.9.0, Streamlit 1.66.1,
  Plotly 7.1.0.
- **Seeds**: random seeds are fixed at 0, or at the fold index for the per-fold networks.
- **Full rebuild**: `python scripts/run_all.py` (`--quick` for a 60-night test run).
- **Tests**: `tests/test_smoke.py` covers:
  - QRS detection, including inverted ECGs;
  - event-outcome computation;
  - pause verification;
  - annotation-label mapping.

## 8. Known limitations

- **Small forward look-ahead in the forecast windows.** Zero-phase filters and centred 4-s
  spectral windows let features at time t see up to ~2 s past t, while the forecast horizon
  starts at t. This makes the apnea-forecast AUROC slightly optimistic. A strictly causal
  version with a 30-s gap is planned, following the OSAForecast protocol. Analyses of what
  happens *after* events (triggering, ΔHR) are not affected.
- **Clean pre-event windows.** Requiring 60 event-free seconds before an event under-samples
  severe OSA, so the sensitivity analysis without this requirement should be reported
  (`--allow_overlap`).
- **Missing covariates.** Challenge 2018 has no age, sex or outcome data. Age may confound the
  link between hypoxia and the heart-rhythm score; the within-person triggering design is
  unaffected.
- **Hypopnea subtype.** Challenge 2018 does not split hypopneas into obstructive and central.
- **SpO2 is pulse oximetry, not arterial saturation.** Oxygen was measured noninvasively by pulse
  oximetry (labelled "SaO2" in Challenge 2018). This estimates arterial hemoglobin saturation
  rather than measuring it by blood-gas co-oximetry, and:
  - is typically accurate only to about ±2–3 points;
  - degrades at low saturations, with motion and with poor perfusion;
  - can overestimate saturation in people with darker skin pigmentation;
  - depends on the device's averaging time, which changes how deep and how frequent
    desaturations look.

  Desaturation (a ≥4% drop) and T90 are therefore treated as within-recording relative
  measures, not exact oxygen values. Device and averaging settings should be reported when new
  data is analysed.
- **Single markers are nonspecific.** Ventricular ectopy and AF each have many causes,
  including age, structural heart disease, electrolytes and medications. They are reported
  alongside apnea, oxygen and heart-rate-variability measures rather than as stand-alone risk
  markers.
- **Supraventricular beats.** Detection of S beats is weak on some datasets (DS2 sensitivity
  28%), so S results are exploratory.
- **Re-run before citing.** The cohort results in `results/cardiac_challenge2018/` were computed
  before the AF convention in §4.3 was added. Re-run `scripts/annotate_arrhythmias.py
  --overwrite` and `scripts/run_cardiac_study.py` before citing numbers.
