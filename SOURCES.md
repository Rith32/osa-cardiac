# Sources

All links and DOIs checked on 2026-10-14. PhysioNet asks users to cite both the
dataset's own reference and the PhysioNet platform paper.

## Datasets used

| Dataset | Used for | Link | Reference |
|---|---|---|---|
| PhysioNet/CinC Challenge 2018 ("You Snooze, You Win") | main sleep cohort: 994 PSGs | https://physionet.org/content/challenge-2018/1.0.0/ | Ghassemi MM, et al. You Snooze, You Win: the PhysioNet/Computing in Cardiology Challenge 2018. *Computing in Cardiology* 2018;45. https://doi.org/10.22489/CinC.2018.049 |
| MIT-BIH Polysomnographic Database (SLPDB) | external sleep test set; QRS / beat-classifier validation | https://physionet.org/content/slpdb/1.0.0/ | Ichimaru Y, Moody GB. Development of the polysomnographic database on CD-ROM. *Psychiatry Clin Neurosci* 1999;53(2):175-177. https://doi.org/10.1046/j.1440-1819.1999.00527.x |
| MIT-BIH Arrhythmia Database | BeatNet training (DS1) and testing (DS2); AFNet training | https://physionet.org/content/mitdb/1.0.0/ | Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol Mag* 2001;20(3):45-50. https://doi.org/10.1109/51.932724 |
| St Petersburg INCART 12-lead Arrhythmia Database | BeatNet external test | https://physionet.org/content/incartdb/1.0.0/ | cite the PhysioNet page + Goldberger et al. 2000 |
| MIT-BIH Atrial Fibrillation Database | AFNet training/testing | https://physionet.org/content/afdb/1.0.0/ | Moody GB, Mark RG. A new method for detecting atrial fibrillation using R-R intervals. *Computers in Cardiology* 1983;10:227-230 |
| MIT-BIH Normal Sinus Rhythm Database | healthy controls (heart-risk model); AF false-alarm test | https://physionet.org/content/nsrdb/1.0.0/ | cite the PhysioNet page + Goldberger et al. 2000 |
| Normal Sinus Rhythm RR Interval Database | healthy controls (heart-risk model) | https://physionet.org/content/nsr2db/1.0.0/ | cite the PhysioNet page + Goldberger et al. 2000 |
| BIDMC Congestive Heart Failure Database | heart-failure group (heart-risk model) | https://physionet.org/content/chfdb/1.0.0/ | Baim DS, et al. Survival of patients with severe congestive heart failure treated with oral milrinone. *J Am Coll Cardiol* 1986;7(3):661-670. https://doi.org/10.1016/S0735-1097(86)80478-8 |
| Congestive Heart Failure RR Interval Database | heart-failure group (heart-risk model) | https://physionet.org/content/chf2db/1.0.0/ | cite the PhysioNet page + Goldberger et al. 2000 |
| Sudden Cardiac Death Holter Database | sudden-cardiac-death group (heart-risk model) | https://physionet.org/content/sddb/1.0.0/ | Greenwald SD. *The development and analysis of a ventricular fibrillation detector.* MS thesis, MIT, 1986 |
| PhysioNet (platform for all of the above) | data source | https://physionet.org | Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 2000;101(23):e215-e220. https://doi.org/10.1161/01.CIR.101.23.e215 |
| PhysioNet on the AWS Registry of Open Data | download mirror | https://registry.opendata.aws/physionet/ | — |

## Dataset planned (access request needed)

| Dataset | Link | Reference |
|---|---|---|
| Sleep Heart Health Study (SHHS) via the National Sleep Research Resource | https://sleepdata.org/datasets/shhs | Quan SF, et al. The Sleep Heart Health Study: design, rationale, and methods. *Sleep* 1997;20(12):1077-1085. https://doi.org/10.1093/sleep/20.12.1077 ; Zhang GQ, et al. The National Sleep Research Resource: towards a sleep data commons. *J Am Med Inform Assoc* 2018;25(10):1351-1358. https://doi.org/10.1093/jamia/ocy064 |

## Scientific background

- Monahan K, et al. Triggering of nocturnal arrhythmias by sleep-disordered breathing events. *J Am Coll Cardiol* 2009;54(19):1797-1804. https://doi.org/10.1016/j.jacc.2009.06.038 (the prior SHHS study of apnea-triggered arrhythmias; the closest comparison for our main finding)
- Azarbarzin A, Sands SA, Younes M, et al. The sleep apnea-specific pulse-rate response predicts cardiovascular morbidity and mortality. *Am J Respir Crit Care Med* 2021;203(12):1546-1555. https://doi.org/10.1164/rccm.202010-3900OC
- Azarbarzin A, et al. The hypoxic burden of sleep apnoea predicts cardiovascular disease-related mortality: the Osteoporotic Fractures in Men Study and the Sleep Heart Health Study. *Eur Heart J* 2019;40(14):1149-1157. https://doi.org/10.1093/eurheartj/ehy624

## Methods

- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 2004;51(7):1196-1206. https://doi.org/10.1109/TBME.2004.827359 (the DS1/DS2 inter-patient split and AAMI beat classes)
- Pan J, Tompkins WJ. A real-time QRS detection algorithm. *IEEE Trans Biomed Eng* 1985;BME-32(3):230-236. https://doi.org/10.1109/TBME.1985.325532 (basis of our R-peak detector)
- Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology. Heart rate variability: standards of measurement, physiological interpretation, and clinical use. *Circulation* 1996;93(5):1043-1065. https://doi.org/10.1161/01.CIR.93.5.1043
- Peng CK, Havlin S, Stanley HE, Goldberger AL. Quantification of scaling exponents and crossover phenomena in nonstationary heartbeat time series. *Chaos* 1995;5(1):82-87. https://doi.org/10.1063/1.166141 (DFA α1)
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms (the standard for arrhythmia-algorithm testing; for the clinical-validation stage)

## Software

- WFDB Python (reading PhysioNet records): https://github.com/MIT-LCP/wfdb-python
- Gramfort A, et al. MEG and EEG data analysis with MNE-Python. *Front Neurosci* 2013;7:267. https://doi.org/10.3389/fnins.2013.00267
- Pedregosa F, et al. Scikit-learn: machine learning in Python. *J Mach Learn Res* 2011;12:2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
- Paszke A, et al. PyTorch: an imperative style, high-performance deep learning library. *NeurIPS* 2019. https://arxiv.org/abs/1912.01703
- Seabold S, Perktold J. Statsmodels: econometric and statistical modeling with Python. *Proc 9th Python in Science Conf* 2010. https://doi.org/10.25080/Majora-92bf1922-011
