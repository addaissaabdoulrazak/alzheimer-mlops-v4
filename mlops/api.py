import json
import logging
import os
from contextlib import asynccontextmanager
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from alzheimer_gnn.config import MODELS, REGIONS, RESULTS_DIR
from mlops.contracts import Axis1Input, Axis1Output, Axis2Input, example_payload
from mlops.drift import DriftMonitor
from mlops.inference import ModelStore

logger = logging.getLogger(__name__)
BUCKETS = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2, 5)
METRIC_FILES = {
    "test_historique": "metriques_test.csv",
    "validation": "metriques_validation.csv",
    "validation_croisee": "validation_croisee_resume.csv",
}


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def aggregates(directory, mode):
    result = {}
    for label, filename in METRIC_FILES.items():
        path = directory / filename
        if not path.is_file() or (label == "test_historique" and mode != "historique_v3"):
            continue
        frame = pd.read_csv(path)
        allowed = {"modele", "cote", "MAE_mm3", "RMSE_mm3", "R2"}
        allowed |= {f"{key}_{agg}" for key in ("MAE_mm3", "RMSE_mm3", "R2") for agg in ("mean", "std")}
        frame = frame.loc[frame.modele.isin(MODELS) & frame.cote.isin(["gauche", "droit"])]
        result[label] = frame[[key for key in frame.columns if key in allowed]].to_dict("records")
    return result


def create_app(model_dir=None, benchmark_dir=None, axis2_dir=None, drift_path=None):
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", RESULTS_DIR))
    benchmark_dir = Path(benchmark_dir or os.environ.get("BENCHMARK_DIR", RESULTS_DIR))
    axis2_dir = Path(axis2_dir or os.environ.get("AXE2_DIR", RESULTS_DIR / "axe2_prototype"))
    drift_path = drift_path or os.environ.get("DRIFT_REFERENCE")

    registry = CollectorRegistry()
    requests = Counter("alzheimer_http_requests", "Requêtes de service", ["method", "route", "status"], registry=registry)
    http_time = Histogram("alzheimer_http_seconds", "Latence HTTP", ["route"], buckets=BUCKETS, registry=registry)
    inference_time = Histogram("alzheimer_inference_seconds", "Latence d'inférence",
                               ["axe", "modele"], buckets=BUCKETS, registry=registry)
    ready = Gauge("alzheimer_ready", "Au moins un modèle axe 1 disponible", registry=registry)
    drift_gauge = Gauge("alzheimer_drift_alert", "Au moins une variable au-dessus du seuil PSI", registry=registry)
    drift_n = Gauge("alzheimer_drift_observations", "Nombre de mesures agrégées pour la dérive", registry=registry)

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(2)
        app.state.store = ModelStore(model_dir, axis2_dir)
        try:
            app.state.drift = DriftMonitor(Path(drift_path) if drift_path else None)
            app.state.drift_error = False
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("Référence de dérive indisponible (%s).", type(exc).__name__)
            app.state.drift = DriftMonitor()
            app.state.drift_error = True
        ready.set(bool(app.state.store.models))
        yield

    app = FastAPI(title="Alzheimer – Longitudinal Brain Analysis", version="4.0.0",
                  description="Estimation rétrospective en mm³ sur deux visites FreeSurfer. Usage de recherche.",
                  lifespan=lifespan, docs_url=None, redoc_url=None)
    swagger_ui_path = distribution("swagger-ui-py").locate_file("swagger_ui/static")
    app.mount("/swagger-assets", StaticFiles(directory=swagger_ui_path), name="swagger-assets")

    @app.get("/docs", include_in_schema=False)
    def swagger():
        return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title,
                                   swagger_js_url="/swagger-assets/swagger-ui-bundle.js",
                                   swagger_css_url="/swagger-assets/swagger-ui.css",
                                   swagger_favicon_url="data:,",
                                   swagger_ui_parameters={"validatorUrl": None})

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        except Exception as exc:
            logger.error("Erreur interne API (%s).", type(exc).__name__)
            return JSONResponse(status_code=500, content={"detail": "Erreur interne du service."})
        finally:
            route = getattr(request.scope.get("route"), "path", "inconnue")
            if route not in {"/health", "/ready", "/metrics", "/monitoring", "/swagger-assets"}:
                method = request.method if request.method in {"GET", "POST", "OPTIONS"} else "AUTRE"
                requests.labels(method, route, str(status)).inc()
                http_time.labels(route).observe(perf_counter() - start)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Le contenu et les clés arbitraires de la requête restent hors des réponses et des logs.
        types = {error["type"] for error in exc.errors()}
        if "value_error" in types:
            message = "Chaque visite doit contenir exactement les 16 codes FreeSurfer attendus."
        elif "extra_forbidden" in types:
            message = "Champs supplémentaires interdits. Retirez les identifiants et les données hors contrat."
        else:
            message = "Entrée invalide. Vérifiez le format JSON, l'unité mm3, les volumes et l'intervalle positifs, ou les paramètres du fantôme."
        return JSONResponse(status_code=422, content={"detail": message})

    @app.get("/health")
    def health():
        return {"etat": "ok", "version": app.version}

    @app.get("/ready")
    def readiness(response: Response):
        store = app.state.store
        if not store.models:
            response.status_code = 503
        return {"pret": bool(store.models), "modeles_axe1": len(store.models),
                "modeles_axe1_attendus": len(MODELS), "modeles_axe2_synthetique": len(store.spatial)}

    @app.get("/models")
    def models():
        store = app.state.store
        return {
            "axe1": [{"nom": name, "version": version, "provenance": store.provenance}
                     for name, (_, version) in store.models.items()],
            "axe2_synthetique": [{"nom": name, "version": version, "provenance": "synthetique_uniquement"}
                                 for name, (_, _, version) in store.spatial.items()],
            "indisponibles_axe1": store.unavailable,
            "regions": [{"code": code, "nom": name} for code, name in REGIONS],
            "exemple_synthetique": example_payload(),
        }

    @app.get("/axes/status")
    def axes():
        return {"axe1": {"disponible": bool(app.state.store.models), "source": "FreeSurfer",
                         "usage": "Estimation rétrospective entre deux visites"},
                "axe2": {"prototype_synthetique": bool(app.state.store.spatial),
                         "irm_reelles": "en_attente", "validation_irm_reelles": False}}

    @app.get("/metrics/experiment")
    def experiment_metrics():
        sources = []
        historical = aggregates(benchmark_dir, "historique_v3")
        if historical:
            sources.append({"provenance": "historique_v3", "mesures": historical,
                            "effectifs": json_file(benchmark_dir / "effectifs_split.json"),
                            "experience": json_file(benchmark_dir / "experience.json")})
        mode = app.state.store.provenance
        if model_dir != benchmark_dir and mode in {"experimental_v4", "synthetique_v4"}:
            current = aggregates(model_dir, mode)
            if current:
                sources.append({"provenance": mode, "mesures": current,
                                "effectifs": json_file(model_dir / "effectifs_split.json"),
                                "experience": json_file(model_dir / "experience.json")})
        return {"sources": sources, "axe2_synthetique": json_file(axis2_dir / "rapport_prototype.json")}

    @app.post("/predict/axe1", response_model=Axis1Output)
    def predict_axis1(payload: Axis1Input):
        store = app.state.store
        name = payload.modele.value
        if name not in store.models:
            raise HTTPException(503, store.unavailable[name])
        predictor, version = store.models[name]
        frame = payload.frame()
        start = perf_counter()
        with inference_time.labels("axe1", name).time():
            result = predictor.predict(frame)
        duration = (perf_counter() - start) * 1000
        if result.shape != (1, 2) or not np.isfinite(result).all():
            raise HTTPException(422, "Le modèle ne peut pas traiter ces valeurs.")
        if payload.origine == os.environ.get("DRIFT_ORIGIN", "mesures"):
            app.state.drift.observe(frame)
        return Axis1Output(modele=name, version=version, provenance=store.provenance, inference_ms=duration,
                           delta_gauche_mm3=result[0, 0], delta_droit_mm3=result[0, 1])

    @app.post("/predict/axe2/synthetic")
    def predict_axis2(payload: Axis2Input):
        store = app.state.store
        if payload.modele not in store.spatial:
            raise HTTPException(503, "Poids du prototype synthétique indisponibles.")
        start = perf_counter()
        with inference_time.labels("axe2_synthetique", payload.modele).time():
            result = store.predict_axis2(payload.modele, payload.graine, payload.coupe)
        return {**result, "inference_ms": (perf_counter() - start) * 1000}

    @app.get("/monitoring")
    def monitoring():
        samples = [sample for metric in requests.collect() for sample in metric.samples
                   if sample.name.endswith("_total")]
        total = sum(sample.value for sample in samples)
        errors = sum(sample.value for sample in samples if int(sample.labels["status"]) >= 400)
        latencies = [sample for metric in inference_time.collect() for sample in metric.samples]
        elapsed = sum(sample.value for sample in latencies if sample.name.endswith("_sum"))
        count = sum(sample.value for sample in latencies if sample.name.endswith("_count"))
        drift = app.state.drift.snapshot()
        if app.state.drift_error:
            drift["etat"] = "reference_invalide"
        return {"requetes": total, "erreurs": errors, "taux_erreur": errors / total if total else 0,
                "inference_moyenne_ms": elapsed / count * 1000 if count else None,
                "pret": bool(app.state.store.models), "derive": drift,
                "modeles": [{"nom": name, "version": version} for name, (_, version) in app.state.store.models.items()]}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        drift = app.state.drift.snapshot()
        drift_gauge.set(drift["etat"] == "alerte")
        drift_n.set(drift["observations"])
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    return app


app = create_app()
