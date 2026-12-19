"""Dérive sur les 49 variables, à partir de compteurs agrégés en mémoire."""
import json
from threading import Lock

import numpy as np

from alzheimer_gnn.config import COLS
from alzheimer_gnn.experiment import raw_inputs

VARIABLES = [f"{c}_{t}" for c in COLS for t in ("t0", "t1", "delta")] + ["jours_entre_visites"]
MIN_SAMPLES = 100
THRESHOLD = 0.25


def features(frame):
    volumes, days = raw_inputs(frame)
    return np.column_stack((volumes.reshape(len(frame), -1), days))


def build_reference(frame):
    reference = {}
    for key, column in zip(VARIABLES, features(frame).T):
        cuts = np.unique(np.quantile(column, [0.2, 0.4, 0.6, 0.8]))
        counts = np.bincount(np.searchsorted(cuts, column, side="right"), minlength=len(cuts) + 1)
        reference[key] = {"seuils": cuts.tolist(), "effectifs": counts.tolist()}
    return reference


class DriftMonitor:
    def __init__(self, path=None):
        self.reference = {}
        self.n = 0
        self.lock = Lock()
        if path is not None:
            reference = json.loads(path.read_text(encoding="utf-8"))
            if reference.keys() != set(VARIABLES):
                raise ValueError("La référence doit décrire les 49 variables dans le format V4.")
            for key, spec in reference.items():
                cuts = np.asarray(spec["seuils"], dtype=float)
                counts = np.asarray(spec["effectifs"], dtype=float)
                if (cuts.ndim != 1 or counts.shape != (len(cuts) + 1,)
                        or not np.isfinite(cuts).all() or not np.isfinite(counts).all()
                        or np.any(np.diff(cuts) <= 0) or np.any(counts < 0) or counts.sum() == 0):
                    raise ValueError("Référence de dérive invalide.")
                self.reference[key] = (cuts, counts, np.zeros(len(counts), dtype=np.int64))

    def observe(self, frame):
        if not self.reference:
            return
        matrix = features(frame)
        with self.lock:
            for key, column in zip(VARIABLES, matrix.T):
                cuts, _, observed = self.reference[key]
                observed += np.bincount(np.searchsorted(cuts, column, side="right"), minlength=len(observed))
            self.n += len(matrix)

    def snapshot(self):
        with self.lock:
            if not self.reference or self.n < MIN_SAMPLES:
                return {"etat": "effectif_insuffisant" if self.reference else "desactive",
                        "observations": self.n, "minimum": MIN_SAMPLES}
            values = {}
            for key, (_, reference, observed) in self.reference.items():
                expected = (reference + 0.5) / (reference.sum() + 0.5 * len(reference))
                current = (observed + 0.5) / (observed.sum() + 0.5 * (len(observed)))
                values[key] = float(np.sum((current - expected) * np.log(current / expected)))
            alerts = sorted(key for key, psi in values.items() if psi >= THRESHOLD)
            return {"etat": "alerte" if alerts else "stable", "observations": self.n,
                    "seuil_psi": THRESHOLD, "variables_en_alerte": alerts, "psi": values}
