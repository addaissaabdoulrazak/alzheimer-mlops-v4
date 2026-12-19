"""Tables synthétiques au format raw V3, sans exemple provenant d'ADNI."""
from pathlib import Path

import numpy as np
import pandas as pd

from alzheimer_gnn.config import COLS, SEED

FREESURFER = "UCSFFSL_02_01_16_29Oct2026.csv"
ROSTER = "ROSTER_29Oct2026.csv"


def write_synthetic_raw(directory: Path, participants=48):
    directory.mkdir()
    rng = np.random.default_rng(SEED)
    rows = []
    roster = []
    for participant in range(participants):
        roster.append({"RID": participant, "PTID": f"SYNTH-{participant:03}"})
        volumes = rng.uniform(.72, 1.28, len(COLS)) * np.linspace(600, 8000, len(COLS))
        hippocampi = rng.uniform(2700, 3500, 2)
        day = pd.Timestamp("2020-01-01")
        for visit in range(3):
            uid = 10 * participant + visit + 1
            rows.append({"RID": participant, "EXAMDATE": day.date().isoformat(),
                         "STATUS": "complete", "OVERALLQC": "Pass", "FLDSTRENG": 1.5,
                         "LONIUID": uid, "IMAGEUID": uid, **dict(zip(COLS, volumes)),
                         "ST29SV": hippocampi[0], "ST88SV": hippocampi[1]})
            change = rng.normal(-15, 55, len(COLS))
            hippocampi += ([.9, .8] * change[:2]) + rng.normal(0, 8, 2)
            volumes += change
            day += pd.Timedelta(days=int(rng.integers(290, 550)))
    pd.DataFrame(rows).to_csv(directory / FREESURFER, index=False)
    pd.DataFrame(roster).to_csv(directory / ROSTER, index=False)
