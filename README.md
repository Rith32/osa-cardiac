# osa-cardiac

Two models that read a night of EEG + ECG (from a sleep study) and predict:

1. **cardiac_response**: for each obstructive apnea/hypopnea, the probability that the heart
   reacts with a *large* heart-rate surge (top third of ΔHR, ≈ ≥ 8 bpm), using only the
   60 s **before** the event starts.
2. **apnea_forecast**: every 10 s during sleep, the probability that an apnea/hypopnea
   starts in the **next 30 s**.

## Run it

```bash
pip install -r requirements.txt
python scripts/prepare_data.py challenge2018 --n 994 --delete_raw  # download + cache (~1.5 h, ~1.5 GB)
python scripts/prepare_data.py slpdb                               # second dataset for external testing
python scripts/train_model.py                                      # trains both models -> models/
python scripts/external_test.py --dataset slpdb                    # test on unseen dataset
python scripts/predict.py tr03-0005                                # predictions/<record>_*.csv
```

Optional: `scripts/run_study.py` runs the full EEG-only vs ECG-only vs EEG+ECG comparison,
`scripts/validate_qrs.py` checks the heartbeat detector against expert annotations,
and `python tests/test_smoke.py` runs the smoke tests.

## How it works

```
raw EEG + ECG (+ SpO2)
  → heartbeat detection → heart-rate series        (osa_cardiac/signals.py)
  → EEG band powers (delta, theta, alpha, sigma, beta)
  → ~30 features from the 60 s window              (osa_cardiac/features.py)
      EEG: relative band power, alpha/delta, beta/alpha, change across the window
      ECG: mean HR, HR slope/range, SDNN, RMSSD, pNN50
      context: sleep stage, time of night, events in the last 10 min
  → gradient-boosted trees (or logistic regression)  (osa_cardiac/modeling.py)
```

Evaluation is split by **subject**, so a person's data is never in both training and test.
Thresholds come only from training folds, and confidence intervals resample subjects.

## Data

| Dataset | Use | Access |
|---|---|---|
| PhysioNet/CinC Challenge 2018 (994 nights) | training | open, auto-downloaded |
| MIT-BIH SLPDB (16 subjects) | external test | open, auto-downloaded |
| SHHS / MESA via NSRR | larger external test (optional) | request at sleepdata.org, then `prepare_data.py nsrr` |

`legacy/` holds the original SLPDB CNN pipeline.
