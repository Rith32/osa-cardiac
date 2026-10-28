"""Build docs/OSA-Cardiac_Datasets.pdf: every dataset used, what it is, what we use it for, where to get it.

    python docs/build_datasets_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = Path(__file__).with_name("OSA-Cardiac_Datasets.pdf")
BLUE, INK, GREY, RULE = colors.HexColor("#2a78d6"), colors.HexColor("#1b1b1b"), colors.HexColor("#5a5a55"), colors.HexColor("#e2e1dc")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24,
                    textColor=INK, alignment=TA_LEFT, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=10, leading=14, textColor=GREY, spaceAfter=14)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16,
                    textColor=BLUE, spaceBefore=14, spaceAfter=6)
NAME = ParagraphStyle("NAME", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                      textColor=INK, spaceBefore=0, spaceAfter=4)
BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontSize=9.3, leading=12.5, textColor=INK)
LBL = ParagraphStyle("LBL", parent=BODY, fontName="Helvetica-Bold", textColor=GREY)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=8.3, leading=11, textColor=GREY)

ROLE_SLEEP = "Sleep studies (apnea + heart)"
ROLE_ARR = "Arrhythmia (heartbeat) models"
ROLE_HEART = "Heart-disease rhythm model"
ROLE_TEST = "Independent tests"

DATASETS = [
    # (group, name, short, what it is, what we use it for, size/access, link, citation)
    (ROLE_SLEEP, "PhysioNet/CinC Challenge 2018 (\"You Snooze, You Win\")", "challenge-2018",
     "Overnight sleep studies (polysomnograms) recorded at Massachusetts General Hospital's sleep lab. "
     "Each night has 13 signals at 200 Hz, including six EEG leads, ECG, blood oxygen (SaO2), airflow "
     "and breathing effort, with expert-scored sleep stages, arousals and breathing events "
     "(obstructive, central and mixed apneas, hypopneas) with exact start and end times.",
     "Main study cohort. Used to train and test the apnea models (heart-rate surge, apnea forecast), "
     "and to run the arrhythmia networks on every night for the apnea-to-arrhythmia analysis "
     "(e.g. 1.4x more ventricular extra beats after apneas).",
     "994 labelled nights (training set). Open access.",
     "https://physionet.org/content/challenge-2018/1.0.0/",
     "Ghassemi MM, et al. Computing in Cardiology 2018;45. doi:10.22489/CinC.2018.049"),
    (ROLE_SLEEP, "MIT-BIH Polysomnographic Database (SLPDB)", "slpdb",
     "Sleep studies from Boston's Beth Israel Hospital sleep laboratory of people evaluated for "
     "obstructive sleep apnea (and its CPAP treatment): ECG, EEG, breathing and (in some records) "
     "oxygen, with sleep stage and apnea annotations for every 30-second epoch and reviewed labels "
     "for every heartbeat.",
     "Second, independent sleep dataset from a different hospital. Used to (1) check our heartbeat "
     "detector against expert beat labels (99.6% agreement), (2) test the arrhythmia network on sleep "
     "ECG, and (3) externally test the apnea models.",
     "18 recordings from 16 people. Open access.",
     "https://physionet.org/content/slpdb/1.0.0/",
     "Ichimaru Y, Moody GB. Psychiatry Clin Neurosci 1999;53(2):175-177. doi:10.1046/j.1440-1819.1999.00527.x"),
    (ROLE_SLEEP, "Haaglanden Medisch Centrum Sleep Staging Database (HMC)", "hmc-sleep-staging",
     "Whole-night sleep studies (2018) of patients referred for a range of sleep disorders at a hospital "
     "sleep centre in the Netherlands, stored as standard EDF "
     "files (EEG, EOG, chin EMG, ECG at 256 Hz) with a separate EDF+ file of expert-scored sleep stages. "
     "No breathing-event scoring.",
     "Real-world format test for the app: confirms that a sleep-lab EDF plus a separate scoring file "
     "loads correctly and that the heart-rhythm analysis runs on a third hospital's data.",
     "151 recordings (one used so far). Open access.",
     "https://physionet.org/content/hmc-sleep-staging/1.1/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
    (ROLE_ARR, "MIT-BIH Arrhythmia Database", "mitdb",
     "The standard benchmark for heartbeat classification: half-hour, two-lead ambulatory ECG "
     "recordings at 360 Hz in which two or more cardiologists labelled every one of about 110,000 beats "
     "(normal, supraventricular, ventricular, fusion, paced) and marked rhythm changes such as atrial "
     "fibrillation.",
     "Trains the heartbeat neural network (BeatNet) on half the patients (DS1) and tests it on the "
     "other half (DS2), the standard inter-patient split. Its rhythm labels also help train the atrial "
     "fibrillation network (AFNet).",
     "48 recordings from 47 people. Open access.",
     "https://physionet.org/content/mitdb/1.0.0/",
     "Moody GB, Mark RG. IEEE Eng Med Biol Mag 2001;20(3):45-50. doi:10.1109/51.932724"),
    (ROLE_ARR, "MIT-BIH Atrial Fibrillation Database", "afdb",
     "Ten-hour, two-lead ECG recordings of people with atrial fibrillation (mostly paroxysmal), with "
     "expert labels marking when the rhythm is AF, atrial flutter or normal.",
     "Trains and tests the atrial fibrillation network (AFNet), which reads sequences of 64 heartbeat "
     "intervals (AUROC 0.995 on held-out patients).",
     "25 recordings. Open access.",
     "https://physionet.org/content/afdb/1.0.0/",
     "Moody GB, Mark RG. Computers in Cardiology 1983;10:227-230."),
    (ROLE_HEART, "MIT-BIH Normal Sinus Rhythm Database", "nsrdb",
     "Long-term (about 24 h) ECG recordings of adults referred to Beth Israel Hospital's arrhythmia "
     "laboratory who were found to have no significant arrhythmias, with labelled heartbeats.",
     "Healthy comparison group for the heart-disease rhythm model, and a false-alarm test for the AF "
     "network (it flags only 0.35% of windows in these healthy people).",
     "18 people. Open access.",
     "https://physionet.org/content/nsrdb/1.0.0/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
    (ROLE_HEART, "Normal Sinus Rhythm RR Interval Database", "nsr2db",
     "Beat-by-beat timing (RR intervals) from 24-hour ECGs of healthy adults in normal sinus rhythm, "
     "with age and sex.",
     "Healthy comparison group for the heart-disease rhythm model; also used in the same-lab check "
     "against the CHF RR database (AUROC 0.88), showing the model detects disease and not recording "
     "differences.",
     "54 people. Open access.",
     "https://physionet.org/content/nsr2db/1.0.0/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
    (ROLE_HEART, "BIDMC Congestive Heart Failure Database", "chfdb",
     "About 20-hour ECG recordings of people with severe congestive heart failure (NYHA class III-IV), "
     "with labelled heartbeats.",
     "Heart-failure group for the heart-disease rhythm model.",
     "15 people. Open access.",
     "https://physionet.org/content/chfdb/1.0.0/",
     "Baim DS, et al. J Am Coll Cardiol 1986;7(3):661-670. doi:10.1016/S0735-1097(86)80478-8"),
    (ROLE_HEART, "Congestive Heart Failure RR Interval Database", "chf2db",
     "Beat-by-beat timing from 24-hour ECGs of people with heart failure (NYHA class I-III), with age "
     "and sex where known.",
     "Heart-failure group for the heart-disease rhythm model and the same-lab check above.",
     "29 people. Open access.",
     "https://physionet.org/content/chf2db/1.0.0/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
    (ROLE_HEART, "Sudden Cardiac Death Holter Database", "sddb",
     "Complete Holter ECG recordings (mostly 1980s, Boston-area hospitals) of people who all had a "
     "sustained ventricular tachyarrhythmia during the recording, most with an actual cardiac arrest; "
     "heartbeat labels and the time ventricular fibrillation began.",
     "Sudden-cardiac-death group for the heart-disease rhythm model. The 2 hours before each arrest "
     "are removed so the model learns long-term risk patterns, not the arrest itself.",
     "23 people. Open access.",
     "https://physionet.org/content/sddb/1.0.0/",
     "Greenwald SD. The development and analysis of a ventricular fibrillation detector. MS thesis, MIT, 1986."),
    (ROLE_TEST, "St Petersburg INCART 12-lead Arrhythmia Database", "incartdb",
     "Half-hour, 12-lead ECG recordings from patients undergoing tests for coronary artery disease, "
     "with about 175,000 labelled heartbeats. A different country, device and lead from the training "
     "data.",
     "Main independent test of the heartbeat network: 81% of ventricular extra beats found with 90% "
     "precision; AF detection AUROC 0.99. Never used for training.",
     "75 recordings. Open access.",
     "https://physionet.org/content/incartdb/1.0.0/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
    (ROLE_TEST, "MIT-BIH Supraventricular Arrhythmia Database", "svdb",
     "Half-hour ECG recordings chosen to add many supraventricular (upper-chamber) extra beats, the "
     "hardest beat type to detect, with labelled heartbeats.",
     "Second independent test, run through the app's Validate page (25 records): 75% of ventricular "
     "extra beats found / 63% precision; 45% / 70% for supraventricular beats. Never used for training.",
     "78 recordings. Open access.",
     "https://physionet.org/content/svdb/1.0.0/",
     "Cite the PhysioNet page and Goldberger et al. 2000."),
]

PLANNED = [
    ("Sleep Heart Health Study (SHHS), via the National Sleep Research Resource",
     "Large multi-centre cohort of adults with home sleep studies (EEG, ECG, SpO2, scored apneas), plus "
     "age, sex and years of follow-up for heart attack, heart failure, stroke and death.",
     "Would let the project test real long-term heart outcomes and check results by age and sex, the "
     "biggest gaps in the current study. The loader is already written.",
     "More than 5,800 sleep studies. Free, but requires a data-access request.",
     "https://sleepdata.org/datasets/shhs",
     "Quan SF, et al. Sleep 1997;20(12):1077-1085. doi:10.1093/sleep/20.12.1077; "
     "Zhang GQ, et al. JAMIA 2018;25(10):1351-1358. doi:10.1093/jamia/ocy064"),
]


def link(url):
    return f'<link href="{url}" color="#2a78d6"><u>{url}</u></link>'


def card(name, what, use, size, url, cite):
    rows = [[Paragraph("What it is", LBL), Paragraph(what, BODY)],
            [Paragraph("What we use it for", LBL), Paragraph(use, BODY)],
            [Paragraph("Size / access", LBL), Paragraph(size, BODY)],
            [Paragraph("Where to find it", LBL), Paragraph(link(url), BODY)],
            [Paragraph("Cite as", LBL), Paragraph(cite, SMALL)]]
    t = Table(rows, colWidths=[1.25 * inch, 5.75 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return KeepTogether([Paragraph(name, NAME), t, Spacer(1, 12)])


def overview():
    head = [Paragraph(h, LBL) for h in ("Dataset", "Group", "Size", "Role in the project")]
    rows = [head]
    short_role = {"challenge-2018": "Main sleep cohort", "slpdb": "External sleep test; beat-detector check",
                  "hmc-sleep-staging": "EDF format test", "mitdb": "Train/test heartbeat network",
                  "afdb": "Train/test AF network", "nsrdb": "Healthy controls; AF false alarms",
                  "nsr2db": "Healthy controls", "chfdb": "Heart failure", "chf2db": "Heart failure",
                  "sddb": "Sudden cardiac death", "incartdb": "Independent heartbeat/AF test",
                  "svdb": "Independent heartbeat test"}
    for grp, name, short, _, _, size, _, _ in DATASETS:
        rows.append([Paragraph(name.split(" (")[0], BODY), Paragraph(grp, SMALL),
                     Paragraph(size.split(".")[0], SMALL), Paragraph(short_role[short], SMALL)])
    t = Table(rows, colWidths=[2.45 * inch, 1.5 * inch, 1.35 * inch, 1.7 * inch], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, GREY),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(0.75 * inch, 0.5 * inch, "OSA-Cardiac · Datasets")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch,
                            title="OSA-Cardiac Datasets", author="OSA-Cardiac project")
    story = [Paragraph("OSA-Cardiac: Datasets", H1),
             Paragraph("Every dataset used to build and test the sleep apnea and nocturnal arrhythmia models: "
                       "what each one contains, what it is used for, and where to get it. All are free; "
                       "all except SHHS can be downloaded without an application. When citing any PhysioNet "
                       "dataset, also cite: Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. "
                       "Circulation 2000;101(23):e215-e220. doi:10.1161/01.CIR.101.23.e215", SUB),
             Paragraph("At a glance", H2), overview()]
    for grp in (ROLE_SLEEP, ROLE_ARR, ROLE_HEART, ROLE_TEST):
        cards = [card(name, what, use, size, url, cite)
                 for g, name, _, what, use, size, url, cite in DATASETS if g == grp]
        story.append(KeepTogether([Paragraph(grp, H2), cards[0]]))   # heading never stranded
        story.extend(cards[1:])
    story.append(KeepTogether([Paragraph("Planned (access request needed)", H2), card(*PLANNED[0])]))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUT)


if __name__ == "__main__":
    build()
