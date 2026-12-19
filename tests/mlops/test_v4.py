import base64
import json
import runpy
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import requests
import torch
import yaml
from fastapi.testclient import TestClient

from alzheimer_gnn.config import COLS, FEATURES, MODELS, RESULTS_DIR, ROOT
from alzheimer_gnn.data import load_pairs
from alzheimer_gnn.experiment import predict_saved, raw_inputs, transform
from alzheimer_gnn.irm3d.learning import fit
from alzheimer_gnn.irm3d.phantom import SPACING, generate
from alzheimer_gnn.irm3d.volumes import graph_features
from mlops.api import create_app
from mlops.contracts import Axis1Input, example_payload
from mlops.drift import DriftMonitor, MIN_SAMPLES, VARIABLES, build_reference
from mlops.pipeline import candidate, local_tracking, partitions, run_pipeline, tracking
from mlops.review import assess_feedback, promote
from mlops.stage import stage

EXAMPLE = example_payload()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-v4")
    uri = f"sqlite:///{(root / 'tracking.db').as_posix()}"
    out = root / "training"
    result = run_pipeline("synthetique", out, uri=uri, epochs=2, folds=3)
    return out, uri, result


@pytest.fixture(scope="module")
def prototype(tmp_path_factory):
    directory = tmp_path_factory.mktemp("fantomes")
    triples = [graph_features(*generate(1550 + i)[:4], SPACING)[:3] for i in range(12)]
    x, a, y = map(np.array, zip(*triples))
    for model, edges in (("GNN_spatial", True), ("Sans_aretes", False)):
        _, state, _, _ = fit(x, a, y, range(8), range(8, 10), range(10, 12), with_edges=edges, epochs=2)
        torch.save(state, directory / f"{model}_SYNTHETIQUE.pt")
    return directory


@pytest.fixture(scope="module")
def service(trained, prototype, tmp_path_factory):
    folder, _, _ = trained
    absent = tmp_path_factory.mktemp("absent")
    with TestClient(create_app(folder, absent, prototype)) as client:
        yield client


@pytest.mark.parametrize("model", MODELS)
def test_real_inference_on_synthetic_training(service, trained, model):
    frame = Axis1Input.model_validate(EXAMPLE).frame()
    expected = predict_saved(frame, model, trained[0])[0]
    data = service.post("/predict/axe1", json={**EXAMPLE, "modele": model}).json()
    assert data["modele"] == model and len(data["version"]) == 16 and data["inference_ms"] > 0
    np.testing.assert_allclose([data["delta_gauche_mm3"], data["delta_droit_mm3"]], expected)


def test_feature_order_and_normalization(trained):
    payload = {**EXAMPLE, "t0": dict(reversed(list(EXAMPLE["t0"].items())))}
    pairs = Axis1Input.model_validate(payload).frame()
    assert list(pairs.columns) == [*FEATURES, "jours_entre_visites"]
    raw, days = raw_inputs(pairs)
    assert raw.shape == (1, 16, 3) and days.shape == (1, 1)
    for index, code in enumerate(COLS):
        x, y = EXAMPLE["t0"][code], EXAMPLE["t1"][code]
        np.testing.assert_array_equal(raw[0, index], [x, y, y - x])
    scales = joblib.load(trained[0] / "normalisation.joblib")
    tab, graph, normalized_days = transform(pairs, scales)
    assert (tab.shape, tuple(graph.shape), tuple(normalized_days.shape)) == ((1, 49), (1, 16, 19), (1, 1))
    np.testing.assert_allclose(tab[0, :48], (raw.ravel() - scales["features"].mean_) / scales["features"].scale_,
                               atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(graph[0, :, 3:], np.eye(16))
    np.testing.assert_allclose(tab[:, 48:], scales["days"].transform(days))


@pytest.mark.parametrize("change", [
    {"unite": "cm3"}, {"jours_entre_visites": 0}, {"jours_entre_visites": True},
    {"t0": {}}, {"t0": {**EXAMPLE["t0"], "identifiant_prive": 15}}, {"modele": "../secret"},
    {"t0": {**EXAMPLE["t0"], COLS[0]: -1}}, {"t1": {**EXAMPLE["t1"], COLS[0]: "100"}},
    {"identifiant_prive": "valeur_privee"}, {"t1": {**EXAMPLE["t1"], COLS[0]: 1e38}},
])
def test_validation_never_echoes_request(service, change):
    response = service.post("/predict/axe1", json={**EXAMPLE, **change})
    assert response.status_code == 422
    assert "identifiant_prive" not in response.text and "valeur_privee" not in response.text


def test_endpoints_and_monitoring(service):
    assert service.get("/health").json()["etat"] == "ok"
    assert service.get("/ready").json()["modeles_axe1"] == 7
    assert service.get("/axes/status").json()["axe2"]["validation_irm_reelles"] is False
    assert len(service.get("/models").json()["axe1"]) == 7
    sources = service.get("/metrics/experiment").json()["sources"]
    assert len(sources) == 1 and sources[0]["provenance"] == "synthetique_v4"
    assert len(sources[0]["mesures"]["validation"]) == 14
    assert len(sources[0]["mesures"]["validation_croisee"]) == 14
    assert service.get("/docs").status_code == 200
    assert service.get("/openapi.json").json()["openapi"] == "3.1.0"
    swagger_bundle = service.get("/swagger-assets/swagger-ui-bundle.js")
    assert swagger_bundle.status_code == 200
    assert b"isOAS31" in swagger_bundle.content
    assert service.post("/predict/axe1", json=EXAMPLE).is_success
    assert service.post("/predict/axe1", json={}).status_code == 422
    assert service.get("/url-a-ne-pas-collecter").status_code == 404
    metrics = service.get("/metrics")
    assert metrics.is_success and "alzheimer_http_requests_total" in metrics.text
    assert "alzheimer_inference_seconds_bucket" in metrics.text and 'status="422"' in metrics.text
    assert "url-a-ne-pas-collecter" not in metrics.text
    assert service.get("/monitoring").json()["requetes"] > 0


def test_missing_and_corrupt_models(tmp_path, trained):
    (tmp_path / "GNN.pt").write_bytes(b"checkpoint invalid")
    (tmp_path / "normalisation.joblib").write_bytes((trained[0] / "normalisation.joblib").read_bytes())
    with TestClient(create_app(tmp_path, tmp_path, tmp_path)) as client:
        assert client.get("/health").is_success
        assert client.get("/ready").status_code == 503
        errors = client.get("/models").json()["indisponibles_axe1"]
        assert errors["GNN"] != errors["Ridge"]
        assert client.post("/predict/axe1", json=EXAMPLE).status_code == 503
        assert client.post("/predict/axe2/synthetic", json={}).status_code == 503


def test_axis2_synthetic(service):
    for name in ("GNN_spatial", "Sans_aretes"):
        response = service.post("/predict/axe2/synthetic", json={"graine": 1700, "modele": name})
        assert response.is_success
        data = response.json()
        assert data["provenance"] == "synthetique_uniquement" and data["modele"] == name
        assert len(data["estimation_mm3"]) == 2 and np.isfinite(data["estimation_mm3"]).all()
        assert base64.b64decode(data["coupe_png_base64"]).startswith(b"\x89PNG")


def test_drift_uses_aggregates(trained, tmp_path, monkeypatch):
    folder = trained[0]
    ref = folder / "reference_derive_train.json"
    frame = pd.read_csv(folder / "preparation" / "cleaned" / "paires_ml.csv")
    participants = pd.read_csv(folder / "split_patients.csv")
    train = frame[frame.rid.isin(participants.loc[participants.ensemble.eq("train"), "rid"])]
    assert json.loads(ref.read_text(encoding="utf-8")) == build_reference(train)
    assert len(VARIABLES) == 49
    stable = DriftMonitor(ref)
    assert stable.snapshot()["etat"] == "effectif_insuffisant"
    stable.observe(pd.concat([train] * 4))
    assert stable.snapshot()["etat"] == "stable"
    shifted = DriftMonitor(ref)
    atypical = train.assign(**{f"{COLS[0]}_t0": 100000})
    shifted.observe(pd.concat([atypical] * 4))
    snapshot = shifted.snapshot()
    assert snapshot["etat"] == "alerte" and snapshot["observations"] >= MIN_SAMPLES
    assert f"{COLS[0]}_t0" in snapshot["variables_en_alerte"]
    monkeypatch.setenv("DRIFT_ORIGIN", "mesures")
    with TestClient(create_app(folder, tmp_path, tmp_path, ref)) as client:
        assert client.post("/predict/axe1", json=EXAMPLE).is_success
        assert client.get("/monitoring").json()["derive"]["observations"] == 0
        assert client.post("/predict/axe1", json={**EXAMPLE, "origine": "mesures"}).is_success
        assert client.get("/monitoring").json()["derive"]["observations"] == 1


def test_groups_gate_and_local_registrar(trained, tmp_path):
    output, uri, result = trained
    assigned = pd.read_csv(output / "split_patients.csv")
    assert assigned.rid.is_unique
    assert not (output / "metriques_test.csv").exists()
    assert not (output / "predictions_test.csv").exists()
    assert result["candidat"] == candidate(pd.read_csv(output / "metriques_validation.csv"))
    assert result["registre"] is not None
    session = tracking(uri)
    version = result["registre"]
    registered = session.pyfunc.load_model(f"models:/{version['nom']}/{version['version']}")
    frame = Axis1Input.model_validate(EXAMPLE).frame()
    np.testing.assert_allclose(registered.predict(frame).to_numpy(), predict_saved(frame, version["modele"], output))
    release = tmp_path / "release"
    promotion = promote(uri, "synthetique", version["version"], release)
    assert promotion["alias"] == "demo"
    assert (release / "normalisation.joblib").is_file()
    assert not (release / "split_patients.csv").exists()
    historical = pd.DataFrame({"rid": [1, 2, 3], "ensemble": ["train", "validation", "test"]})
    split = tmp_path / "test_split.csv"
    historical.to_csv(split, index=False)
    assert partitions(pd.DataFrame({"rid": [1, 2, 3, 4]}), split) == {
        "train": [1, 4], "validation": [2], "test": [3],
    }
    with pytest.raises(ValueError):
        local_tracking("https://external.example")


def test_ui_real_fastapi_routes(service, monkeypatch):
    from streamlit.testing.v1 import AppTest

    calls = []

    def request(session, method, url, json=None, **options):
        assert session.trust_env is False
        path = url.split("127.0.0.1:8000", 1)[-1]
        if not path.startswith("/"):
            raise requests.ConnectionError()
        calls.append((method, path))
        actual = service.request(method, path, json=json)
        response = requests.Response()
        response.status_code = actual.status_code
        response._content = actual.content
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    app = AppTest.from_file(str(ROOT / "mlops" / "ui.py"), default_timeout=20).run()
    assert not app.exception
    for page in ("Comparaison", "Expériences MLOps", "Monitoring", "Axe 1 · Estimation"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
    app.button[0].click().run()
    assert not app.exception and ("POST", "/predict/axe1") in calls
    assert app.metric[0].label == "Hippocampe gauche"
    app.sidebar.radio[0].set_value("Axe 2 · IRM 3D").run()
    app.button[0].click().run()
    assert not app.exception and ("POST", "/predict/axe2/synthetic") in calls


def test_compose_and_stage(trained, tmp_path):
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert set(compose["services"]) == {"api", "streamlit", "mlflow", "prometheus", "grafana"}
    for service in compose["services"].values():
        assert service["ports"][0].startswith("127.0.0.1:")
        assert "healthcheck" in service
    assert all(mount["read_only"] for mount in compose["services"]["api"]["volumes"])
    assert (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()[0] == "**"
    bundle = tmp_path / "service"
    stage(trained[0], bundle)
    assert (bundle / "historique" / "GNN.pt").is_file()
    assert not (bundle / "historique" / "split_patients.csv").exists()
    with pytest.raises(FileExistsError):
        stage(trained[0], bundle)


def test_feedback_requires_matching_references(tmp_path):
    path = tmp_path / "retours.csv"
    frame = pd.DataFrame({"modele": ["GNN"] * 20, "version": ["0123456789abcdef"] * 20,
                          "estimation_gauche_mm3": -40, "estimation_droit_mm3": -30,
                          "reference_gauche_mm3": -50, "reference_droit_mm3": -35})
    frame.to_csv(path, index=False)
    assert assess_feedback(path)[0]["MAE_mm3"] == [10, 5]
    frame["reference_droit_mm3"] = np.nan
    frame.to_csv(path, index=False)
    assert "MAE_mm3" not in assess_feedback(path)[0]


@pytest.mark.private
def test_historical_api_and_original_demonstration(monkeypatch, capsys):
    original = pd.read_csv(RESULTS_DIR / "predictions_test.csv").iloc[0]
    pairs = load_pairs()
    pair = pairs[(pairs.rid == original.rid) & (pairs.date_t0 == original.date_t0) & (pairs.date_t1 == original.date_t1)]
    row = pair.iloc[0]
    payload = {"unite": "mm3", "jours_entre_visites": int(row.jours_entre_visites),
               **{visit: {code: float(row[f"{code}_{visit}"]) for code in COLS} for visit in ("t0", "t1")}}
    with TestClient(create_app()) as client:
        assert client.get("/ready").json()["modeles_axe1"] == 7
        for model in MODELS:
            response = client.post("/predict/axe1", json={**payload, "modele": model})
            assert response.is_success
            result = response.json()
            estimated = [result["delta_gauche_mm3"], result["delta_droit_mm3"]]
            expected = [original[f"{model}_gauche"], original[f"{model}_droit"]]
            assert np.allclose(estimated, expected, atol=.02, rtol=.0001), f"Écart du modèle {model}"
    script = ROOT / "scripts" / "04_demonstration.py"
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(sys, "argv", [str(script), "--case", "1", "--model", "GNN"])
    try:
        runpy.run_path(str(script), run_name="__main__")
    except Exception as exc:
        pytest.fail(f"Script V3 interrompu ({type(exc).__name__})", pytrace=False)
    finally:
        captured = capsys.readouterr()
    assert "predictions sauvegardees : OK" in captured.out
