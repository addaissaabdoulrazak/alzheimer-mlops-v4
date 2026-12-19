"""Revue locale des références et matérialisation manuelle d'une version validée."""
import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from alzheimer_gnn.config import MODELS
from alzheimer_gnn.experiment import model_filename, predict_saved
from mlops.contracts import Axis1Input, example_payload
from mlops.pipeline import PipelineError, tracking, write_json


def assess_feedback(path):
    fields = ["modele", "version", "estimation_gauche_mm3", "estimation_droit_mm3",
              "reference_gauche_mm3", "reference_droit_mm3"]
    feedback = pd.read_csv(path, dtype={"version": str})
    if set(feedback.columns) != set(fields):
        raise PipelineError("Le CSV de retour doit contenir exactement les six colonnes du guide.")
    if not feedback.modele.isin(MODELS).all() or not feedback.version.str.fullmatch(r"[a-f0-9]{16}").fillna(False).all():
        raise PipelineError("Modèle ou empreinte de modèle invalide.")
    summary = []
    for (model, version), rows in feedback.groupby(["modele", "version"]):
        measurements = rows[fields[2:]].apply(pd.to_numeric)
        if not np.isfinite(measurements.iloc[:, :2].to_numpy(float)).all() or np.isinf(measurements.to_numpy(float)).any():
            raise PipelineError("Les estimations doivent être renseignées et toutes les valeurs fournies doivent être finies.")
        pairs = measurements.dropna()
        item = {"modele": model, "version": version, "references_completes": len(pairs), "total": len(rows)}
        if len(pairs) >= 20:
            errors = pairs.iloc[:, :2].to_numpy() - pairs.iloc[:, 2:].to_numpy()
            item["MAE_mm3"] = np.abs(errors).mean(axis=0).tolist()
            item["RMSE_mm3"] = np.sqrt((errors**2).mean(axis=0)).tolist()
        summary.append(item)
    return summary


def promote(uri, mode, version, out):
    mlflow = tracking(uri)
    client = mlflow.MlflowClient()
    registry = f"alzheimer-axe1-{mode}"
    record = client.get_model_version(registry, version)
    name = record.tags.get("modele")
    if record.tags.get("gate") != "validation_passed" or record.tags.get("mode") != mode or name not in MODELS:
        raise PipelineError("La version n'a pas franchi la règle de validation de ce mode.")
    model_uri = f"models:/{registry}/{version}"
    with TemporaryDirectory(dir=out.parent) as work:
        folder = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=work))
        info = mlflow.models.Model.load(folder / "MLmodel")
        bundle = (folder / info.flavors["python_function"]["artifacts"]["bundle"]["path"]).resolve()
        if not bundle.is_relative_to(folder.resolve()):
            raise PipelineError("Le bundle doit être contenu dans l'artefact du registre.")
        model = predict_saved(Axis1Input.model_validate(example_payload()).frame(), name, bundle)
        if model.shape != (1, 2) or not np.isfinite(model).all():
            raise PipelineError("Test de chargement du modèle candidat échoué.")
        out.mkdir(exist_ok=False)
        for filename in (model_filename(name), "normalisation.joblib", "service.json", "metriques_validation.csv",
                         "effectifs_split.json", "experience.json", "validation_croisee_resume.csv"):
            if (bundle / filename).is_file():
                copyfile(bundle / filename, out / filename)
        alias = "demo" if mode == "synthetique" else "valide"
        client.set_registered_model_alias(registry, alias, version)
    return {"registre": registry, "version": version, "alias": alias, "modele": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    feedback = sub.add_parser("retours")
    feedback.add_argument("--csv", required=True, type=Path)
    feedback.add_argument("--out", required=True, type=Path)
    approval = sub.add_parser("promouvoir")
    approval.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    approval.add_argument("--mode", required=True, choices=["synthetique", "experimental"])
    approval.add_argument("--version", required=True)
    approval.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Indiquez un nouveau chemin de sortie.")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.action == "retours":
            summary = assess_feedback(args.csv)
            write_json(args.out, summary)
        else:
            print(promote(args.tracking_uri, args.mode, args.version, args.out))
    except PipelineError as exc:
        parser.exit(2, f"{exc}\n")
    except Exception as exc:
        parser.exit(1, f"Revue interrompue ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
