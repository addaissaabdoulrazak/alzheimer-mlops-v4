from enum import Enum
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alzheimer_gnn.config import COLS, FEATURES, MODELS

ModelName = Enum("ModelName", {name: name for name in MODELS}, type=str)
PositiveMeasure = Annotated[float, Field(gt=0, le=1e30, allow_inf_nan=False)]


class Axis1Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    modele: Annotated[ModelName, Field(strict=False)] = ModelName.GNN
    origine: Literal["mesures", "synthetique"] = "mesures"
    unite: Literal["mm3"]
    jours_entre_visites: PositiveMeasure
    t0: dict[str, PositiveMeasure]
    t1: dict[str, PositiveMeasure]

    @model_validator(mode="after")
    def require_regions(self):
        for visit in (self.t0, self.t1):
            if visit.keys() != set(COLS):
                raise ValueError("Chaque visite doit contenir exactement les 16 codes FreeSurfer attendus.")
        return self

    def frame(self):
        return pd.DataFrame(
            [[self.t0[code] if time == "t0" else self.t1[code]
              for code in COLS for time in ("t0", "t1")] + [self.jours_entre_visites]],
            columns=FEATURES + ["jours_entre_visites"],
        )


class Axis1Output(BaseModel):
    modele: str
    version: str
    provenance: str
    unite: Literal["mm3"] = "mm3"
    delta_gauche_mm3: float
    delta_droit_mm3: float
    inference_ms: float


class Axis2Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    modele: Literal["GNN_spatial", "Sans_aretes"] = "GNN_spatial"
    graine: Annotated[int, Field(ge=0, le=2**32-1)] = 3100
    coupe: Annotated[int, Field(ge=0, le=39)] = 19


def example_payload():
    return {
        "unite": "mm3",
        "origine": "synthetique",
        "jours_entre_visites": 370,
        "t0": {code: float(1000 + 230 * i) for i, code in enumerate(COLS)},
        "t1": {code: float(980 + 232 * i) for i, code in enumerate(COLS)},
    }
