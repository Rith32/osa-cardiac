# Sleep apnea and the heart: plain-language summary

## What this project does

People with **obstructive sleep apnea (OSA)** stop breathing many times a night. Each
pause lowers blood oxygen and stresses the heart. This project uses AI to read overnight
sleep-study recordings and answer one question:

> **Do apneas trigger abnormal heartbeats during sleep, and does apnea leave a
> heart-disease-like signature on the night-time heart rhythm?**

It reads three signals that a standard sleep study already records:
- **ECG**: the heart's electrical activity
- **EEG**: brain waves, which show when the brain briefly wakes up
- **SpO2**: blood oxygen

## How it measures night-time arrhythmias

1. **Find every heartbeat** in the ECG. This matches cardiologist-marked beats 99.6% of the time.
2. **Classify every beat** with a neural network (BeatNet) as normal, or as an "extra"
   beat from the lower chambers (ventricular) or upper chambers (supraventricular).
3. **Detect atrial fibrillation (AF)**, a chaotic irregular rhythm, with a second neural network (AFNet).
4. **Flag pauses** (no beat for more than 2 seconds) and very slow heart rates.
5. **Line these events up with the apneas.** Compare how often extra beats happen in the
   90 seconds after an apnea with the same person's calm, apnea-free sleep.

## What we found (994 sleep studies)

| Finding | Result | How sure |
|---|---|---|
| Extra beats from the lower chambers are more common right after an apnea | **1.4x** as frequent as in the same person's normal sleep | strong (p < 0.001) |
| Apneas with a large oxygen drop (≥ 4%) are worse | extra **1.2x** | moderate (p = 0.008) |
| Apneas that end with the brain waking up are worse | no difference (1.0x) | no evidence |
| Worse sleep apnea goes with a more heart-disease-like rhythm | score rises from 0.23 (no OSA) to 0.43 (severe) | strong link to low-oxygen time (p ≈ 0.000001) |

**In one sentence:** apneas, especially ones that drop oxygen, trigger extra heartbeats
within about a minute and a half, and people with more night-time oxygen loss have heart
rhythms that look more like those of heart-disease patients.

## How good are the AI models?

Every score comes from **people the model never saw during training**, mostly from
different hospitals.

How to read the scores:
- **AUROC** runs from 0.5 (coin flip) to 1.0 (perfect).
- **Sensitivity**: how many real cases it catches.
- **Precision**: how many of its alarms are real.

| Model | What it does | Score |
|---|---|---|
| BeatNet (neural network) | spots extra beats from the lower chambers | catches 91%, 95% of alarms correct; 88% / 78% on sleep recordings from another hospital |
| AFNet (neural network) | spots atrial fibrillation | AUROC 0.995; false alarms in 0.35% of healthy people's recording |
| Heart-disease rhythm model | heart-failure or sudden-death patients vs. healthy people, from night-time rhythm | AUROC 0.93 |
| Heart-rate surge model | predicts which apneas will make the heart race | AUROC 0.78 (0.70 at a second hospital) |
| Apnea forecast | predicts an apnea in the next 30 seconds | AUROC 0.79 (0.76 at a second hospital) |

Weak spots:
- Extra beats from the *upper* chambers are detected unreliably.
- Predicting *which individual apnea* will trigger an extra beat works no better than
  knowing whether that person tends to have extra beats at all.

## What this does NOT show

- **It doesn't predict heart attacks, heart failure or death.** The sleep-study patients
  have no follow-up records.
- **It doesn't prove cause and effect.** It shows a strong timing link within each person.
- **It doesn't diagnose anyone.** It's a research tool.
- **Age wasn't recorded** in the sleep dataset, so age may explain part of the heart-rhythm link.

## Next steps

1. **Check the AI on these exact recordings.** Have someone with ECG training review a
   random sample of about 200 beats the AI flagged, to confirm the precision on this dataset.
2. **Add validity checks:**
   - a "fake apnea" test: random times with no apnea should show no increase;
   - other time windows (30 / 60 / 120 s);
   - lower-chamber beats only;
   - stricter confidence cut-offs.
3. **Replicate in SHHS** (sleepdata.org, free access request): 5,800 people with age, sex
   and years of follow-up for heart attacks, heart failure and death. That turns
   "heart-disease-like rhythm" into "predicts real heart disease".
4. **Find a mentor** in sleep medicine or cardiology to check the clinical framing.

## How to run it

```bash
python scripts/run_all.py --quick         # test run, ~30 min
python scripts/run_all.py                 # full study, ~3-4 h
python scripts/analyze.py tr03-0005       # report for one night
```

In Python, the whole system is one object:

```python
from osa_cardiac.pipeline import OSACardiacModel
model = OSACardiacModel()
print(model.analyze_record("tr03-0005")["text"])
```
