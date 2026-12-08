# osa-cardiac

Machine-learning models that connect **obstructive sleep apnea** to **heart health**,
using the EEG + ECG (+ SpO2) recorded during a sleep study.

| Model | Type | What it does |
|---|---|---|
| **BeatNet** | 1-D CNN (neural network) | labels every heartbeat as normal / supraventricular ectopic / ventricular ectopic |
| **AFNet** | 1-D CNN | flags atrial fibrillation from 64-beat RR sequences |
| rules | clinical definitions | pauses (RR > 2 s), bradycardia runs (< 40 bpm for ≥ 10 beats) |
| **EventNet** | multimodal 1-D CNN | from HR, 5 EEG bands and SpO2 in the 90 s up to the end of an apnea, predicts an ectopic beat in the next 90 s |
| **heart_risk** | regularised logistic regression | night-time heart-rhythm signature of heart failure / sudden cardiac death, applied to sleep-study patients |
| cardiac_response | gradient boosting / logistic regression | predicts a large heart-rate surge after an apnea |
| apnea_forecast | gradient boosting / logistic regression | predicts an apnea starting in the next 30 s |

Neural networks are used where they learn from raw waveforms with many labelled examples
(heartbeats, RR sequences, event sequences). Where the data is ~100 people described by
~10–30 numbers (heart_risk), simpler models are more reliable and are compared against an
MLP and gradient boosting.

Plain-language overview and results: [SUMMARY.md](SUMMARY.md). Datasets and references: [SOURCES.md](SOURCES.md). Full methodology: [docs/METHODS.md](docs/METHODS.md).

## The app (for clinicians and reviewers)

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py      # opens http://localhost:8501
```

- **Analyze a recording**: pick one of our nights, upload a sleep-lab EDF (+ XML / CSV / EDF+
  scoring), or a PhysioNet/WFDB ECG. You get rule-based findings for review, a Holter-style
  summary, the apnea–ectopy link for that patient, a whole-night timeline, and clickable ECG
  strips for every arrhythmia episode or apnea.
- **Validate on labelled data**: download any open PhysioNet arrhythmia database by name (or
  point at a local folder) and score the full pipeline against the experts' beat and AF labels.
- **Model performance**: every held-out and external metric in one place.

Everything runs locally; recordings never leave the computer.

## One command / one object

```bash
python scripts/run_all.py            # download, train everything, run all analyses (--quick for a test run)
python scripts/analyze.py tr03-0005  # full report for one night
```

```python
from osa_cardiac.pipeline import OSACardiacModel
report = OSACardiacModel().analyze_record("tr03-0005")
```

## Pipeline (individual steps)

```bash
pip install -r requirements.txt torch

# data (open; downloaded from PhysioNet's AWS mirror)
python scripts/prepare_data.py challenge2018 --n 994 --delete_raw   # 994 sleep studies (EEG, ECG, SpO2, scored apneas)
python scripts/prepare_data.py slpdb                               # second sleep dataset (external test)
python scripts/prepare_data.py cardiac                             # arrhythmia + heart-disease databases

# models
python scripts/train_arrhythmia.py      # BeatNet + AFNet, tested on new patients / hospitals
python scripts/train_heart_risk.py      # heart-disease signature (heart failure, sudden cardiac death vs healthy)
python scripts/annotate_arrhythmias.py  # run BeatNet/AFNet over every sleep study
python scripts/train_model.py           # cardiac_response + apnea_forecast

# analyses
python scripts/run_cardiac_study.py     # apnea -> arrhythmia triggering, EventNet, heart risk vs OSA severity
python scripts/external_test.py --dataset slpdb
python scripts/predict.py tr03-0005     # per-night predictions -> predictions/
```

Speed-up: run `prepare_data.py challenge2018 ... --shard 0/3` (and `1/3`, `2/3`) in parallel.

## Datasets

| Dataset | Content | Use |
|---|---|---|
| PhysioNet/CinC Challenge 2018 | 994 PSGs, exact apnea onsets, SpO2 | main sleep cohort |
| MIT-BIH SLPDB | 16 PSGs with expert beat labels | QRS + BeatNet test on sleep ECG |
| MIT-BIH Arrhythmia (DS1/DS2) | 48 records, every beat labelled | BeatNet train / test on new patients |
| St Petersburg INCART | 75 12-lead records | BeatNet test, new hospital/device |
| MIT-BIH AF + Arrhythmia rhythms | AF episodes | AFNet |
| NSR, NSR2 / CHF, CHF2 / SDDB | healthy, heart failure, sudden cardiac death (Holter) | heart_risk |
| SHHS (NSRR, request access) | 5,800 PSGs with long-term cardiovascular outcomes | the real outcome test (loader included) |

## Safeguards

- Every split is by person: no one is in both training and test.
- Every model is tested on data from a different hospital or database (INCART, SLPDB, nsrdb).
- Arrhythmia triggering is a within-person comparison (each person is their own control).
- Noisy beats are excluded, so movement artefact can't pass as ectopy.
- Segments with AF are dropped from the ectopy counts.
- heart_risk is checked for age confounding and for recording-source artefacts (same-lab comparison).
- Sudden-death Holters are cut 2 h before the arrest.

See `results/` after running for metrics; `legacy/` holds the original SLPDB CNN pipeline.

## Author and contributions

**Project lead:** Rith32

- Defined the research question and its clinical framing: how obstructive sleep apnea affects
  nocturnal heart rhythm, and whether EEG and ECG changes can forecast apnea events.
- Directed the study design and its revisions: the move from apnea forecasting alone to
  apnea-triggered arrhythmia analysis, the choice of open PhysioNet datasets, the requirement
  that every model be tested on data from other hospitals, and a clinician-facing review tool.
- Obtained clinical input from a cardiologist and incorporated it: interpreting ventricular
  ectopy and atrial fibrillation alongside other parameters rather than as stand-alone markers,
  prioritising apnea prediction and future risk, assessing the importance of each parameter, and
  stating the limits of pulse oximetry.
- Initiated a planned integration with OSAForecast, a collaborator's apnea-forecasting project.
- Reviewed the results, the application and the methods documentation.

**Development.** The software, analyses and documentation were developed with the assistance of
Claude (Anthropic), an AI coding assistant, under the author's direction. Commits made with the
assistant are marked as co-authored. All reported results come from running this code on the
public datasets listed in [SOURCES.md](SOURCES.md).
