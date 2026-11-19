# Methods

*Draft Methods section for the manuscript. Bracketed items `[ ]` need the authors' input. The
full technical specification, with every parameter, is in `docs/METHODS.md`.*

## Methods

This was a retrospective observational study of publicly available, de-identified
polysomnography (PSG) and electrocardiogram (ECG) recordings. It had three aims:

1. Develop and externally validate machine-learning models that detect nocturnal arrhythmias
   from a single ECG lead.
2. Quantify, within each individual, whether obstructive apneas and hypopneas are followed by
   an increase in ectopic heartbeats, and whether oxygen desaturation or cortical (EEG) arousal
   modifies this.
3. Assess whether EEG and ECG signals recorded before an event can predict:
   - the onset of an apnea;
   - the heart-rate response to it;
   - the occurrence of a subsequent ectopic beat.

All analyses were done in Python. The code is available at [repository link].

## Search Strategy: data used

Candidate datasets were identified by searching the PhysioNet repository (physionet.org) for
open-access databases containing overnight PSG or long-term ECG recordings with expert
annotations. The search was carried out in [October 2026]. Search terms included "sleep
apnea", "polysomnography", "arrhythmia", "atrial fibrillation", "heart failure" and "sudden
cardiac death". A database was eligible if it:
- was openly downloadable without a data-use agreement;
- provided raw signal waveforms;
- provided expert or reviewed annotations relevant to at least one study aim (scored sleep
  stages and respiratory events, labelled heartbeats, or rhythm labels).

Twelve databases were included:

| Role | Database | Recordings used |
|---|---|---|
| Primary sleep cohort | PhysioNet/CinC Challenge 2018, training set (Massachusetts General Hospital) | 994 PSGs |
| External sleep validation | MIT-BIH Polysomnographic Database (SLPDB) | 18 PSGs from 16 subjects |
| File-format validation | Haaglanden Medisch Centrum Sleep Staging Database | 1 PSG (EDF) |
| Beat classifier development | MIT-BIH Arrhythmia Database | 44 records (paced records excluded) |
| AF detector development | MIT-BIH Atrial Fibrillation Database (plus MIT-BIH Arrhythmia rhythm labels) | 25 records (+44) |
| Heart-disease rhythm model | MIT-BIH Normal Sinus Rhythm DB; Normal Sinus Rhythm RR Interval DB; BIDMC Congestive Heart Failure DB; Congestive Heart Failure RR Interval DB; Sudden Cardiac Death Holter DB | 72 healthy, 44 heart failure, 22 sudden cardiac death |
| Independent arrhythmia validation | St Petersburg INCART 12-lead Arrhythmia DB (lead II); MIT-BIH Supraventricular Arrhythmia DB | 75 records; first 25 records |

Files were obtained from PhysioNet's AWS Open Data mirror. All recordings are de-identified and
publicly released, so no additional ethical approval was required [confirm with your
institution]. The Sleep Heart Health Study (National Sleep Research Resource) was identified as
a suitable external cohort with cardiovascular outcomes. It requires a data-access application
and was not used in this analysis.

## Inclusion and Exclusion Criteria

**Recordings.**
- *Challenge 2018:* all 994 training recordings were included. The 989 test recordings were
  excluded because their annotations are not public.
- *MIT-BIH Arrhythmia Database:* the four paced records (102, 104, 107, 217) were excluded,
  following the AAMI EC57 convention.
- *Heart-disease rhythm model:* a recording was excluded if its analysis window held fewer than
  500 usable normal-to-normal intervals. This excluded one Sudden Cardiac Death recording.
- *Sudden Cardiac Death recordings:* data from 2 hours before the onset of ventricular
  fibrillation onward were excluded. This ensures the model learns pre-existing rhythm
  characteristics rather than the terminal arrhythmia.

**Respiratory events.** Analyses of individual apneas included obstructive apneas, mixed
apneas and hypopneas that met all of these conditions:
- lasted 10–120 s;
- began during scored sleep (N1, N2, N3 or REM);
- began at least 60 s after the start of the recording and ended at least 30 s before its end.

Central apneas were excluded as targets, but they were still treated as respiratory events
when defining event-free periods. For the analysis of heart-rate response, events were also
required to have:
- no other respiratory event in the preceding 60 s;
- at least 70% valid heart-rate samples in the baseline and response windows;
- usable EEG and ECG for more than half of the preceding 60-s window.

**Beats.** Beats were classified using the AAMI EC57 classes:
- normal (N);
- supraventricular ectopic (S);
- ventricular ectopic (V), which included fusion beats.

Unclassifiable and paced beats (class Q) were excluded. In the sleep cohort, beats whose
surrounding ECG showed excessive high-frequency noise were labelled unreadable and excluded
from all counts.

**Analysis segments for the apnea–arrhythmia analysis.**
- *Exposed segment:* the 90 s after an apnea ended, truncated at the next event's onset. It
  required at least 20 s and at least 10 readable beats.
- *Control segment:* 90 s of sleep at least 120 s from any respiratory event, with at least
  30 readable beats.
- Any segment overlapping detected atrial fibrillation was excluded.
- Subjects with no ectopic beats contribute no information to a within-person comparison and
  were excluded from that model.

**Forecasting windows.**
- *Windows:* 60-s windows taken every 10 s during sleep. Windows that overlapped any
  respiratory event were excluded.
- *Positive:* a target event began within the next 30 s.
- *Negative:* no event of any kind began within the next 60 s.
- *Excluded as ambiguous:* windows that were neither positive nor negative.
- *Sampling:* negative windows were randomly sampled to at most 600 per subject.

After these criteria, the analysis sets contained:

| Analysis | Events or windows | Subjects |
|---|---|---|
| Heart-rate response | 22,229 events | 966 |
| Forecasting | 635,709 windows | 994 |
| Apnea–arrhythmia | — | 857 (with ≥1 ectopic beat) |
| Post-apnea ectopy prediction | 52,668 events | 944 |

[Update these counts after the final re-run.]

## Data Extraction and Synthesis

**Signal extraction.**
- Each night was converted into a common format with derived signals on a 2-Hz grid.
- *R peaks* were detected with a Pan–Tompkins-style algorithm that works regardless of ECG
  polarity. Implausible RR intervals were removed before heart rate was derived.
- *EEG power* was computed in five frequency bands (delta, theta, alpha, sigma, beta) from one
  central lead.
- *Oxygen saturation* outside 50–100% was set to missing.
- *Expert annotations* were mapped to a common scheme: sleep stages, respiratory event types
  with onset and offset, and arousals.

**Event variables.** For each event the following were extracted:
- *heart-rate response:* peak heart rate after the event minus the pre-event baseline;
- *oxygen desaturation;*
- *cortical activation:* the post-event change in alpha + beta EEG power;
- *features of the 60 s before onset:* EEG band powers and their changes, heart rate and
  heart-rate variability, and context (sleep stage, time of night, recent apnea history).

Absolute EEG power was excluded because it depended on the recording device.

**Arrhythmia detection.**
- *Beat classifier:* a one-dimensional convolutional neural network (BeatNet) labelled each
  beat as N, S or V. Its inputs were the beat's waveform, its difference from the patient's
  typical beat, and RR-interval features.
- *AF detector:* a second network (AFNet) detected atrial fibrillation from sequences of 64
  RR intervals.
- *Clinical rules* identified:
  - couplets;
  - non-sustained ventricular tachycardia (≥3 consecutive V beats at >100 bpm);
  - bigeminy;
  - AF episodes (≥30 s);
  - pauses (>2 s, each checked against the ECG to exclude signal loss);
  - bradycardia (<40 bpm for ≥10 beats).

**Synthesis and statistical analysis.**
- *Primary analysis (Aim 2):* a within-person comparison of ectopic beat rates after apneas
  versus apnea-free sleep. It used a Poisson generalized estimating equation:
  - clustered by subject, with an exchangeable correlation structure;
  - with readable beats as the exposure offset;
  - adjusted for REM and N3 sleep.

  Effect modification by desaturation (≥4%) and by EEG arousal (cortical activation at or
  above the median) was tested in the same model. Results are reported as rate ratios with 95%
  confidence intervals.
- *Associations across subjects* were assessed with Spearman correlations between ectopy
  burden, the heart-disease rhythm score, apnea severity and time with SpO2 below 90%.
- *Prediction models* were fitted with 5-fold cross-validation grouped by subject:
  - logistic regression and gradient boosting for heart-rate response and apnea forecasting;
  - a multimodal convolutional network (EventNet) for post-apnea ectopy.

  Performance is reported as AUROC and AUPRC, with 95% confidence intervals from a
  subject-level bootstrap. Models were compared with paired subject-level bootstrap tests. The
  contribution of each signal was assessed by ablation: context only, EEG, ECG, and their
  combinations.

## Quality Assessment

**Annotation quality.**
- Reference labels came from expert scoring released with each database.
- SLPDB marks respiratory events only per 30-s epoch, so event-locked analyses on SLPDB were
  treated as exploratory.
- Challenge 2018 does not classify hypopneas as obstructive or central.

**Signal quality.**
- Beats with excessive noise were labelled unreadable rather than classified.
- EEG frames with implausible power were rejected as artefact.
- Suspected pauses were confirmed against the raw ECG. Gaps showing signal loss, or beats the
  detector had missed, were rejected.

**Validation of measurement tools.**
- *R-peak detector:* compared with reviewed beat annotations in SLPDB. Sensitivity was 99.6%
  and positive predictive value 99.9%. Heart-rate responses calculated from detected and
  reference beats agreed at r = 0.999.
- *Beat classifier:* evaluated on patients and hospitals absent from training. These were
  MIT-BIH DS2, INCART, SLPDB and the Supraventricular Arrhythmia Database.
- *AF detector:* evaluated with record-grouped cross-validation, and for false alarms in
  healthy recordings.

**Risk of bias and leakage.**
- Data were split by subject in every analysis.
- Imputation, scaling, label cut-offs and decision thresholds were fitted only on training data.
- Confidence intervals resampled subjects rather than events.
- The heart-disease rhythm model was checked for confounding by age, and for recording-source
  artefact by comparing healthy and heart-failure groups from the same laboratory.
- Model performance was reported by apnea severity, sleep stage and event type.
- Demographic data (age, sex, race) were unavailable in the primary cohort, so demographic
  subgroup performance could not be assessed.

**Known methodological limitations.**
- Features for the forecasting task could see up to about 2 s past the prediction time, so
  forecasting performance may be slightly optimistic.
- Requiring an event-free pre-event window under-samples severe OSA. A sensitivity analysis
  without this requirement is [reported / planned].

## Use of AI Statement

[Review and edit so that it accurately describes how AI was used in this project.]

Generative AI was used in this work. Claude (Anthropic), accessed through Claude Code, was used
to:
- write and debug the analysis software (data processing, model training, statistical
  analysis and the review application);
- propose analysis designs;
- draft documentation, including an initial draft of this Methods section.

The authors [directed the research question and study design, reviewed the code and outputs,
verified results against the source data, and take full responsibility for the content]. All
reported results were produced by executing the code on the datasets described above; no
results, data or references were generated by the AI without being checked against the data
or the original sources.

Separately, the study itself uses machine-learning models (convolutional neural networks,
logistic regression and gradient boosting) as analytical methods. These are described under
Data Extraction and Synthesis and are distinct from the use of generative AI for writing and
coding.
