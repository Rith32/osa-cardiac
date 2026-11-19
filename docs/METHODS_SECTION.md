Methods

Search Strategy
Datasets were identified by searching the PhysioNet repository (physionet.org), a public archive of physiological recordings maintained by MIT and the NIH, for overnight sleep studies (polysomnograms) and long-term ECG recordings with expert annotations. The following key terms were used: "sleep apnea," "polysomnography," "arrhythmia," "atrial fibrillation," "congestive heart failure," and "sudden cardiac death." Twelve open-access databases were selected. The PhysioNet/Computing in Cardiology Challenge 2018 dataset (994 overnight sleep studies from Massachusetts General Hospital) served as the main study group. The MIT-BIH Arrhythmia and Atrial Fibrillation databases were used to train the heartbeat and atrial fibrillation models. Holter recordings of healthy, heart failure, and sudden cardiac death patients were used to build a heart-disease rhythm model, and the MIT-BIH Polysomnographic, St Petersburg INCART, and MIT-BIH Supraventricular Arrhythmia databases were used as independent tests from other hospitals. Background literature on sleep apnea and nocturnal arrhythmias was identified using [Google Scholar and PubMed], with additional references located through the reference lists of key studies such as the Sleep Heart Health Study. The Sleep Heart Health Study dataset was identified as a future source of long-term cardiovascular outcome data, but it requires an access application and was not used in this analysis.

Inclusion and Exclusion Criteria
Inclusion Criteria:
1. Publicly available, de-identified recordings from the PhysioNet repository.
2. Recordings containing raw ECG signals, and for sleep studies, EEG and blood oxygen (SpO2) signals.
3. Recordings with expert annotations: scored sleep stages and breathing events for sleep studies, or labeled heartbeats and heart rhythms for ECG recordings.
4. Obstructive apneas, mixed apneas, and hypopneas lasting 10 to 120 seconds that occurred during sleep.

Exclusion Criteria:
1. Recordings without expert annotations (for example, the unlabeled Challenge 2018 test set).
2. Recordings from patients with pacemakers (four MIT-BIH Arrhythmia records), since paced beats do not reflect natural heart rhythm.
3. Central apneas, which are caused by the brain rather than a blocked airway, were excluded as study events.
4. Heartbeats too noisy to read, and periods of atrial fibrillation, which were excluded from extra-beat counts to avoid false detections.
5. The two hours before cardiac arrest in sudden cardiac death recordings, so the model learned long-term rhythm patterns rather than the arrest itself.

Data Extraction and Synthesis:
From each recording, data were extracted on heart rate, heart rate variability, every individual heartbeat, EEG brain-wave activity, blood oxygen levels, sleep stages, and the start and end time of each breathing event. Each heartbeat was classified by a neural network as normal, supraventricular (an extra beat from the upper chambers of the heart), or ventricular (an extra beat from the lower chambers). Ventricular extra beats are clinically important because frequent beats or runs of three or more can signal serious heart rhythm problems. A second neural network detected atrial fibrillation. For each apnea, the oxygen drop, heart rate surge, and brain arousal were measured. Extra beats in the 90 seconds after each apnea were then compared with the same person's apnea-free sleep, so each patient served as their own control. Results were combined across 994 patients using a statistical model that accounts for repeated measurements within each person, and are reported as rate ratios with 95% confidence intervals and p-values.

Machine learning models were also trained to predict the heart rate response to an apnea, the onset of an apnea 30 seconds ahead, and whether an apnea would be followed by an extra heartbeat. Each was tested on patients it had never seen during training. Findings were synthesized to identify which apnea characteristics (oxygen drop or brain arousal) were most strongly linked to abnormal heartbeats.

Quality Assessment
Quality assessment involved checking the accuracy of each tool and the reliability of each result. The heartbeat detector was compared against expert-labeled beats and agreed 99.6% of the time. The neural networks were tested on patients, hospitals, and countries not used in training. Noisy heartbeats were marked unreadable rather than guessed, and suspected pauses in the heartbeat were confirmed against the raw ECG to rule out lost signal. To prevent biased results, no patient's data appeared in both training and testing, and confidence intervals were calculated by resampling patients rather than individual heartbeats. Model performance was compared across apnea severity levels and sleep stages, and the heart-disease rhythm model was checked for confounding by age and by recording source. Limitations were also noted: the main dataset did not include age, sex, or long-term health outcomes, and detection of supraventricular beats was less reliable than detection of ventricular beats.

Assistive Technology
Assistive technology was used in this project. Claude (Anthropic), an AI assistant, was used through Claude Code to help write and debug the analysis software, suggest analysis methods, verify citations, and draft documentation, including this section. [All results were produced by running the code on the datasets described above, and were reviewed and verified by the authors, who take responsibility for the content.] The neural networks and statistical models described above are part of the study's methods and are separate from this use of AI assistance.
