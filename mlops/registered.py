from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

from alzheimer_gnn.config import FEATURES, ROOT
from alzheimer_gnn.experiment import SavedPredictor, model_filename


class RegisteredPredictor(PythonModel):
    def __init__(self, name):
        self.name = name

    def load_context(self, context):
        self.predictor = SavedPredictor(self.name, Path(context.artifacts["bundle"]))

    def predict(self, context, model_input):
        frame = model_input[FEATURES + ["jours_entre_visites"]]
        prediction = self.predictor.predict(frame)
        return pd.DataFrame(prediction, columns=["delta_gauche_mm3", "delta_droit_mm3"])


def register_candidate(directory, name, mode, run_id):
    from shutil import copyfile

    registry_name = f"alzheimer-axe1-{mode}"
    with TemporaryDirectory(dir=directory) as work:
        bundle = Path(work)
        for filename in (model_filename(name), "normalisation.joblib", "service.json", "metriques_validation.csv",
                         "effectifs_split.json", "experience.json", "validation_croisee_resume.csv"):
            source = directory / filename
            if source.is_file():
                copyfile(source, bundle / filename)
        info = mlflow.pyfunc.log_model(
            name=name, python_model=RegisteredPredictor(name),
            artifacts={"bundle": str(bundle)},
            code_paths=[str(ROOT / "mlops"), str(ROOT / "alzheimer_gnn" / "alzheimer_gnn")],
            pip_requirements=[
                "mlflow==3.10.1", "numpy==2.3.5", "pandas==2.2.3", "scikit-learn==1.8.0",
                "joblib==1.5.3", "xgboost==3.1.3; platform_system != 'Linux'",
                "xgboost-cpu==3.1.3; platform_system == 'Linux'",
                "--extra-index-url https://download.pytorch.org/whl/cpu",
                "torch==2.10.0+cpu",
            ],
        )
    version = mlflow.register_model(info.model_uri, registry_name, tags={
        "gate": "validation_passed", "mode": mode, "modele": name, "training_run": run_id,
    })
    return {"nom": registry_name, "version": version.version, "modele": name}
