import base64
import hashlib
import io
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

from alzheimer_gnn.config import COLS, MODELS
from alzheimer_gnn.experiment import SavedPredictor, model_filename
from alzheimer_gnn.irm3d.learning import SpatialGNN
from alzheimer_gnn.irm3d.phantom import SPACING, generate
from alzheimer_gnn.irm3d.volumes import apply_shift, dice, graph_features, shift_phantom
from mlops.contracts import Axis1Input, example_payload

logger = logging.getLogger(__name__)


def artifact_version(*paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


class ModelStore:
    def __init__(self, path: Path, axis2_path: Path):
        self.path = path
        self.models = {}
        self.spatial = {}
        self.unavailable = {}
        self.provenance = "inconnue"
        manifest = path / "service.json"
        if manifest.is_file():
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                self.provenance = {"synthetique": "synthetique_v4", "experimental": "experimental_v4"}[
                    metadata["mode"]
                ]
            except (OSError, ValueError, TypeError, KeyError):
                self.provenance = "inconnue"
                logger.warning("Métadonnées de provenance invalides pour l'axe 1.")
        else:
            experience = path / "experience.json"
            if experience.is_file():
                try:
                    if json.loads(experience.read_text(encoding="utf-8")).get("mode") == "retrospectif_T0_T1":
                        self.provenance = "historique_v3"
                except (OSError, ValueError, AttributeError):
                    logger.warning("Provenance historique non déterminée.")
        normalization = path / "normalisation.joblib"
        probe = Axis1Input.model_validate(example_payload()).frame()
        try:
            scales = joblib.load(normalization)
            for key, size in (("features", len(COLS) * 3), ("days", 1), ("targets", 2)):
                if scales[key].n_features_in_ != size:
                    raise ValueError("Dimensions de normalisation incompatibles")
        except Exception as exc:
            scales = None
            logger.warning("Normaliseur axe 1 indisponible (%s).", type(exc).__name__)
        for name in MODELS:
            artifact = path / model_filename(name)
            if scales is None or not artifact.is_file():
                self.unavailable[name] = "Normaliseur absent ou invalide." if scales is None else "Artefact absent."
                continue
            try:
                predictor = SavedPredictor(name, path, scales)
                result = predictor.predict(probe)
                if result.shape != (1, 2) or not np.isfinite(result).all():
                    raise ValueError("Sortie incompatible")
                self.models[name] = (predictor, artifact_version(artifact, normalization))
            except Exception as exc:
                self.unavailable[name] = "Artefact incompatible ou illisible."
                logger.warning("Chargement de %s impossible (%s).", name, type(exc).__name__)

        for name in ("GNN_spatial", "Sans_aretes"):
            artifact = axis2_path / f"{name}_SYNTHETIQUE.pt"
            if not artifact.is_file():
                continue
            try:
                checkpoint = torch.load(artifact, map_location="cpu", weights_only=True)
                if checkpoint["mode"] != "synthetic_only" or checkpoint["with_edges"] != (name == "GNN_spatial"):
                    raise ValueError("Provenance du prototype incompatible")
                for key, shape in (("x_mean", (6,)), ("x_std", (6,)), ("y_mean", (2,)), ("y_std", (2,))):
                    if checkpoint[key].shape != shape or not torch.isfinite(checkpoint[key]).all():
                        raise ValueError("Normalisation spatiale invalide")
                    if key.endswith("_std") and not (checkpoint[key] > 0).all():
                        raise ValueError("Écart-type spatial invalide")
                model = SpatialGNN()
                model.load_state_dict(checkpoint["state_dict"])
                self.spatial[name] = (model.eval(), checkpoint, artifact_version(artifact))
            except Exception as exc:
                logger.warning("Prototype %s indisponible (%s).", name, type(exc).__name__)

    def predict_axis2(self, name, seed, slice_index):
        model, scales, version = self.spatial[name]
        i0, m0, i1, m1, _ = generate(seed)
        shift = shift_phantom(i0 > 0, i1 > 0)
        aligned = apply_shift(i1, shift, order=1)
        features, edges, targets, _ = graph_features(i0, m0, i1, m1, SPACING)
        adjacency = edges if scales["with_edges"] else np.eye(len(features))
        x = (torch.as_tensor(features, dtype=torch.float32) - scales["x_mean"]) / scales["x_std"]
        a = torch.as_tensor(adjacency, dtype=torch.float32)
        with torch.inference_mode():
            result = (model(x[None], a[None])[0] * scales["y_std"] + scales["y_mean"]).tolist()
        images = [np.flipud(img[:, :, slice_index].T) for img in (i0, i1, aligned)]
        pixels = np.clip(np.concatenate(images, axis=1) * (255 / 140), 0, 255).astype(np.uint8)
        png = io.BytesIO()
        Image.fromarray(pixels).resize((720, 240), Image.Resampling.NEAREST).save(png, "PNG")
        return {
            "provenance": "synthetique_uniquement", "modele": name, "version": version,
            "estimation_mm3": result, "reference_synthetique_mm3": targets.tolist(),
            "dice_avant": dice(i0 > 0, i1 > 0), "dice_apres": dice(i0 > 0, aligned > 0),
            "coupe_png_base64": base64.b64encode(png.getvalue()).decode("ascii"),
        }
