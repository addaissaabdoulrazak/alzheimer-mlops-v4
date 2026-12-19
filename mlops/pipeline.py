"""Exécution locale isolée du pipeline V4 et suivi des expériences."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch

from alzheimer_gnn.config import MODELS, RAW_DIR, RESULTS_DIR, ROOT, SEED, TARGETS
from alzheimer_gnn.data import prepare
from alzheimer_gnn.experiment import (
    NEURAL_PARAMS, TABULAR_PARAMS, cross_validate, fit_models, metrics_table, predict_saved,
    scientific_versions, split_patients,
)
from mlops.drift import build_reference
from mlops.synthetic import FREESURFER, ROSTER, write_synthetic_raw

METRICS = ["MAE_mm3", "RMSE_mm3", "R2"]
EXPERIMENTS = {"synthetique": "Alzheimer V4 – synthétique", "experimental": "Alzheimer V4 – expérimental",
               "historique": "Alzheimer V3 – import historique"}
HYPERPARAMETERS = {**TABULAR_PARAMS, "reseaux": {**NEURAL_PARAMS, "optimiseur": "Adam", "loss": "MSE"}}


class PipelineError(ValueError):
    pass


def local_tracking(uri):
    if uri.startswith("sqlite:///") and "?" not in uri:
        return uri
    address = urlparse(uri)
    if (address.scheme == "http" and address.hostname in {"localhost", "127.0.0.1", "::1"}
            and not address.username and not address.password and address.path in {"", "/"}
            and not address.query and not address.fragment):
        return uri
    raise PipelineError("Le suivi doit utiliser un serveur local ou une base SQLite locale.")


def tracking(uri):
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    import mlflow

    uri = local_tracking(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow


def experiment(mlflow, provenance, artifact_root):
    name = EXPERIMENTS[provenance]
    record = mlflow.get_experiment_by_name(name)
    if record is None:
        location = artifact_root.resolve().as_uri() if mlflow.get_tracking_uri().startswith("sqlite:") else None
        mlflow.create_experiment(name, artifact_location=location)
    return mlflow.set_experiment(name)


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def code_version():
    digest = hashlib.sha256()
    files = sorted(path for folder in (ROOT / "mlops", ROOT / "alzheimer_gnn" / "alzheimer_gnn")
                   for path in folder.rglob("*.py"))
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def partitions(pairs, historical_path=None):
    if historical_path is None:
        groups = split_patients(pairs)
        return dict(zip(("train", "validation", "test"), groups))
    if not historical_path.is_file():
        raise PipelineError("Partition historique requise en mode expérimental.")
    historical = pd.read_csv(historical_path, usecols=["rid", "ensemble"])
    labels = {"train", "validation", "test"}
    if historical.empty or historical.isna().any().any() or historical.rid.duplicated().any() or set(historical.ensemble) != labels:
        raise PipelineError("Partition historique incohérente.")
    assigned = {label: historical.loc[historical.ensemble.eq(label), "rid"].tolist() for label in sorted(labels)}
    assigned["train"] += sorted(set(pairs.rid) - set(historical.rid))
    return assigned


def candidate(metrics):
    if not np.isfinite(metrics[METRICS].to_numpy()).all():
        raise PipelineError("Des métriques de validation ne sont pas finies.")
    mae = metrics.pivot(index="modele", columns="cote", values="MAE_mm3")
    baseline = mae.loc["Mediane"]
    eligible = mae.loc[mae.le(baseline).all(axis=1) & mae.lt(baseline).any(axis=1)]
    return None if eligible.empty else eligible.mean(axis=1).sort_values(kind="stable").index[0]


def log_metrics(mlflow, table, prefix):
    mlflow.log_metrics({f"{prefix}.{row.modele}.{row.cote}.{metric}": float(getattr(row, metric))
                        for row in table.itertuples() for metric in table.columns if metric not in {"modele", "cote"}})


def log_curves(mlflow, directory):
    for name in ("MLP", "GNN", "Sans_aretes"):
        path = directory / f"historique_{name}.csv"
        if path.is_file():
            epochs = pd.read_csv(path)
            for row in epochs.itertuples():
                mlflow.log_metrics({f"{name}.train_mse": row.train_mse_standardisee,
                                    f"{name}.validation_mse": row.validation_mse_standardisee}, step=row.epoch)
            checkpoint = directory / f"{name}.pt"
            if checkpoint.is_file():
                metadata = torch.load(checkpoint, weights_only=True, map_location="cpu")
                mlflow.log_param(f"{name}.best_epoch", metadata["best_epoch"])
            mlflow.log_artifact(str(path), "agregats")


def run_pipeline(mode, out, *, uri=None, epochs=None, folds=None, raw=RAW_DIR,
                 historical=RESULTS_DIR / "split_patients.csv", allow_private_models=False):
    if mode not in {"synthetique", "experimental"}:
        raise PipelineError("Mode inconnu.")
    epochs = (2 if mode == "synthetique" else 60) if epochs is None else epochs
    folds = (3 if mode == "synthetique" else 5) if folds is None else folds
    if epochs < 1 or folds not in {0, 3, 5}:
        raise PipelineError("Utilisez au moins une époque et 0, 3 ou 5 plis.")
    if mode == "experimental" and not all((raw / name).is_file() for name in (ROSTER, FREESURFER)):
        raise PipelineError("Tables sources FreeSurfer et Roster introuvables dans --raw.")
    out.mkdir(parents=True, exist_ok=False)
    if mode == "synthetique":
        raw = out / "synthetic_raw"
        write_synthetic_raw(raw)
    torch.set_num_threads(2)
    pairs = prepare(raw, out / "preparation")
    assignment = partitions(pairs, historical if mode == "experimental" else None)
    groups = {name: pairs.loc[pairs.rid.isin(ids)] for name, ids in assignment.items()}
    if sum(map(len, groups.values())) != len(pairs) or any(group.rid.nunique() < 2 for group in groups.values()):
        raise PipelineError("Chaque paire doit appartenir à un seul ensemble, avec au moins deux participants par ensemble.")
    train, validation = groups["train"], groups["validation"]
    counts = {name: {"patients": int(group.rid.nunique()), "paires": len(group)} for name, group in groups.items()}
    config = {"mode": mode, "seed": SEED, "epochs_max": epochs, "folds": folds, "code_sha256": code_version(),
              "test": "reserve", "partitions": "historique conserve, nouveaux dans train" if mode == "experimental"
              else "split 70/15/15 par participant synthétique", "hyperparametres": HYPERPARAMETERS,
              "versions": scientific_versions()}
    data_digest = hashlib.sha256()
    for file in (raw / ROSTER, raw / FREESURFER):
        with file.open("rb") as stream:
            data_digest.update(hashlib.file_digest(stream, "sha256").digest())
    config["empreinte_sources_sha256"] = data_digest.hexdigest()
    write_json(out / "experience.json", config)
    write_json(out / "effectifs_split.json", counts)
    write_json(out / "service.json", {"mode": mode})
    pd.DataFrame([(rid, name) for name, group in groups.items() for rid in sorted(group.rid.unique())],
                 columns=["rid", "ensemble"]).to_csv(out / "split_patients.csv", index=False)
    train[["jours_entre_visites", *TARGETS]].describe().to_csv(out / "exploration_train.csv")
    write_json(out / "reference_derive_train.json", build_reference(train))
    fit_models(train, validation, None, epochs, SEED, out)
    predictions = {name: predict_saved(validation, name, out) for name in MODELS}
    evaluation = metrics_table(validation, predictions)
    winner = candidate(evaluation)
    evaluation.to_csv(out / "metriques_validation.csv", index=False)
    summary = None
    if folds:
        cv, sizes = cross_validate(pd.concat([train, validation]), folds, epochs)
        cv.to_csv(out / "validation_croisee_detail.csv", index=False)
        sizes.to_csv(out / "validation_croisee_effectifs.csv", index=False)
        summary = cv.groupby(["modele", "cote"], sort=False)[METRICS].agg(["mean", "std"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary = summary.reset_index()
        summary.to_csv(out / "validation_croisee_resume.csv", index=False)
    gate = {"candidat": winner, "critere": "MAE validation ≤ médiane des deux côtés et < sur au moins un",
            "registre": None}
    write_json(out / "validation.json", gate)
    if uri:
        mlflow = tracking(uri)
        record = experiment(mlflow, mode, out.parent / "mlflow-artifacts")
        with mlflow.start_run(experiment_id=record.experiment_id, tags={"provenance": mode}) as run:
            mlflow.log_params({key: value for key, value in config.items() if key != "empreinte_sources_sha256"})
            mlflow.log_params({f"{name}_{key}": value for name, sizes in counts.items() for key, value in sizes.items()})
            mlflow.log_param("modeles", ",".join(MODELS))
            log_metrics(mlflow, evaluation, "validation")
            for filename in ("metriques_validation.csv", "effectifs_split.json", "exploration_train.csv"):
                mlflow.log_artifact(str(out / filename), "agregats")
            if summary is not None:
                log_metrics(mlflow, summary, "cv")
                for filename in ("validation_croisee_detail.csv", "validation_croisee_resume.csv",
                                 "validation_croisee_effectifs.csv"):
                    mlflow.log_artifact(str(out / filename), "agregats")
            log_curves(mlflow, out)
            if winner and (mode == "synthetique" or allow_private_models):
                from mlops.registered import register_candidate

                gate["registre"] = register_candidate(out, winner, mode, run.info.run_id)
            mlflow.log_dict(gate, "agregats/validation.json")
            write_json(out / "validation.json", gate)
    return gate


def import_history(uri, directory):
    mlflow = tracking(uri)
    record = experiment(mlflow, "historique", ROOT / "mlops-runtime" / "artifacts")
    info = json.loads((directory / "experience.json").read_text(encoding="utf-8"))
    with mlflow.start_run(experiment_id=record.experiment_id, run_name="Benchmark livré",
                          tags={"provenance": "import_historique", "entrainement": "non"}) as run:
        for key in ("seed", "epochs_max", "folds", "versions", "hyperparametres"):
            if key in info:
                mlflow.log_param(key, info[key])
        log_metrics(mlflow, pd.read_csv(directory / "metriques_test.csv"), "test_historique")
        cv = directory / "validation_croisee_resume.csv"
        if cv.is_file():
            log_metrics(mlflow, pd.read_csv(cv), "cv")
        for name in ("effectifs_split.json", "metriques_test.csv", "validation_croisee_resume.csv",
                     "validation_croisee_detail.csv", "validation_croisee_effectifs.csv"):
            if (directory / name).is_file():
                mlflow.log_artifact(str(directory / name), "agregats")
        log_curves(mlflow, directory)
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetique", "experimental", "import-historique"], default="synthetique")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--historical-split", type=Path, default=RESULTS_DIR / "split_patients.csv")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--folds", type=int, choices=[0, 3, 5])
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--allow-private-models", action="store_true")
    args = parser.parse_args()
    try:
        if args.tracking_uri:
            local_tracking(args.tracking_uri)
        if args.mode == "import-historique":
            if not args.tracking_uri:
                raise PipelineError("--tracking-uri est nécessaire pour l'import.")
            print(import_history(args.tracking_uri, RESULTS_DIR))
        else:
            if args.out is None or args.out.exists():
                raise PipelineError("Indiquez un nouveau dossier avec --out.")
            summary = run_pipeline(args.mode, args.out, uri=args.tracking_uri, epochs=args.epochs, folds=args.folds,
                                   raw=args.raw, historical=args.historical_split,
                                   allow_private_models=args.allow_private_models)
            print(json.dumps(summary, ensure_ascii=True))
    except PipelineError as exc:
        parser.exit(2, f"{exc}\n")
    except Exception as exc:
        if args.mode != "experimental":
            raise
        parser.exit(1, f"Pipeline expérimental interrompu ({type(exc).__name__}). Consultez les sorties locales protégées.\n")


if __name__ == "__main__":
    main()
