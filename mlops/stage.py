"""Copie locale d'une liste fermée d'artefacts de service issus de la V3."""
import argparse
from pathlib import Path
from shutil import copyfile, rmtree
from uuid import uuid4

from alzheimer_gnn.config import RESULTS_DIR

HISTORICAL = (
    "normalisation.joblib", "Mediane.joblib", "Ridge.joblib", "RandomForest.joblib", "XGBoost.joblib",
    "MLP.pt", "GNN.pt", "Sans_aretes.pt", "experience.json", "effectifs_split.json",
    "metriques_test.csv", "validation_croisee_resume.csv",
)
SPATIAL = ("GNN_spatial_SYNTHETIQUE.pt", "Sans_aretes_SYNTHETIQUE.pt", "rapport_prototype.json")


def stage(source, out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError("La destination existe. Choisir un nouveau répertoire de service.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Un répertoire voisin hérite des ACL Windows du montage de travail.
    bundle = out.with_name(f".{out.name}-{uuid4().hex}")
    bundle.mkdir()
    try:
        count = {}
        for name, origin, filenames in (("historique", source, HISTORICAL),
                                        ("axe2", source / "axe2_prototype", SPATIAL)):
            destination = bundle / name
            destination.mkdir(parents=True)
            existing = [filename for filename in filenames if (origin / filename).is_file()]
            for filename in existing:
                copyfile(origin / filename, destination / filename)
            count[name] = len(existing)
        bundle.rename(out)
    finally:
        if bundle.is_dir() and bundle.resolve().parent == out.parent:
            rmtree(bundle)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=Path("mlops-runtime/service"))
    args = parser.parse_args()
    try:
        counts = stage(args.source, args.out)
    except FileExistsError:
        parser.exit(2, "La destination existe déjà. Choisissez un nouveau répertoire de service.\n")
    print(f"Artefacts copiés : historique {counts['historique']}/{len(HISTORICAL)}, synthétique 3D {counts['axe2']}/{len(SPATIAL)}.")
