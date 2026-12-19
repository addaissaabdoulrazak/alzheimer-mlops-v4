import base64
import os
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MLFLOW_URI = os.getenv("MLFLOW_UI_API", "http://127.0.0.1:5000")
MLFLOW_LINK = os.getenv("MLFLOW_LINK", "http://127.0.0.1:5000")
GRAFANA_LINK = os.getenv("GRAFANA_LINK", "http://127.0.0.1:3000")
GRAFANA_API = os.getenv("GRAFANA_UI_API", GRAFANA_LINK)
PROMETHEUS_API = os.getenv("PROMETHEUS_UI_API", "http://127.0.0.1:9090")
LABELS = {"Mediane": "Médiane", "RandomForest": "Random Forest", "Sans_aretes": "Sans arêtes",
          "GNN_spatial": "GNN spatial"}
LIMIT = "Estimation rétrospective entre deux visites FreeSurfer. Usage de recherche, sans validation clinique."


def request_json(base, path, *, payload=None, allowed):
    address = urlparse(base)
    if (address.scheme != "http" or address.hostname not in allowed or address.username or address.password
            or address.path not in ("", "/") or address.query or address.fragment):
        return None, "Adresse du service local invalide."
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.request("GET" if payload is None else "POST", base.rstrip("/") + path,
                                       json=payload, timeout=15, allow_redirects=False)
            body = response.json()
            if response.ok:
                return body, None
            detail = body.get("detail")
            return None, detail if isinstance(detail, str) else f"Service indisponible (HTTP {response.status_code})."
    except (requests.RequestException, ValueError):
        return None, "Service local indisponible."


def api(path, payload=None):
    return request_json(API_URL, path, payload=payload, allowed={"127.0.0.1", "localhost", "::1", "api"})


def mlflow(path, payload=None):
    return request_json(MLFLOW_URI, f"/api/2.0/mlflow/{path}", payload=payload,
                        allowed={"127.0.0.1", "localhost", "::1", "mlflow"})


def display_name(name):
    return LABELS.get(name, name)


def report_services(states):
    for label, good in states:
        st.write(f"**{label}** · {'Disponible' if good else 'Indisponible'}")


def monitoring_services():
    local_hosts = {"127.0.0.1", "localhost", "::1"}
    prometheus, _ = request_json(PROMETHEUS_API, "/api/v1/status/runtimeinfo", allowed={*local_hosts, "prometheus"})
    grafana, _ = request_json(GRAFANA_API, "/api/health", allowed={*local_hosts, "grafana"})
    return [("MLflow", bool(mlflow("experiments/search", {"max_results": 1})[0])),
            ("Prometheus", bool(prometheus and prometheus.get("status") == "success")),
            ("Grafana", bool(grafana and grafana.get("database") == "ok"))]


def home():
    axes, _ = api("/axes/status")
    metrics, _ = api("/metrics/experiment")
    historical = next((record for record in (metrics or {}).get("sources", [])
                       if record["provenance"] == "historique_v3"), {})
    counts = historical.get("effectifs", {})
    if counts:
        participants = sum(group["patients"] for group in counts.values())
        pairs = sum(group["paires"] for group in counts.values())
        first, second, third = st.columns(3)
        first.metric("Participants", f"{participants:,}".replace(",", " "))
        second.metric("Paires longitudinales", f"{pairs:,}".replace(",", " "))
        third.metric("Régions explicatives", 16)
    st.subheader("Deux visites, deux variations hippocampiques")
    st.write("L’axe 1 estime les différences T1−T0 pour les hippocampes gauche et droit à partir des mesures FreeSurfer "
             "de 16 autres régions. Les hippocampes servent de cibles et sont exclus des entrées.")
    st.subheader("Des fantômes au graphe spatial")
    st.write("L’axe 2 teste le recalage, l’extraction régionale et le graphe 3D sur des volumes synthétiques.")
    st.caption("IRM réelles : acquisition et validation en attente.")
    st.subheader("État des services")
    report_services([("FastAPI", bool(axes)),
                     ("Modèles axe 1", bool(axes and axes["axe1"]["disponible"])),
                     ("Prototype 3D", bool(axes and axes["axe2"]["prototype_synthetique"])),
                     *monitoring_services()])
    st.info(LIMIT)


def csv_volumes(frame, region_codes):
    if set(frame.columns) != {"code", "t0", "t1"} or len(frame) != len(region_codes):
        raise ValueError("Le CSV doit contenir 16 lignes et les colonnes code,t0,t1.")
    if frame.code.duplicated().any() or set(frame.code) != set(region_codes):
        raise ValueError("Le CSV doit contenir une ligne par code FreeSurfer attendu.")
    return {visit: {str(code): float(value) for code, value in zip(frame.code, frame[visit])}
            for visit in ("t0", "t1")}


def axis1():
    st.header("Axe 1 · Estimation")
    st.info(LIMIT)
    catalogue, error = api("/models")
    if error or not catalogue["axe1"]:
        st.warning(error or "Aucun modèle axe 1 est disponible. Vérifiez le montage des artefacts.")
        return
    available = {model["nom"]: model for model in catalogue["axe1"]}
    selected = st.selectbox("Modèle", available, index=list(available).index("GNN") if "GNN" in available else 0,
                            format_func=display_name)
    st.caption(f"Version {available[selected]['version']} · {available[selected]['provenance']}")
    mode = st.radio("Origine des mesures", ["Exemple synthétique", "Importer un CSV"], horizontal=True)
    sample = catalogue["exemple_synthetique"]
    codes = [item["code"] for item in catalogue["regions"]]
    template = pd.DataFrame({"code": codes, **{visit: [sample[visit][code] for code in codes] for visit in ("t0", "t1")}})
    if mode == "Importer un CSV":
        st.caption("Fichier UTF-8, séparateur virgule, décimales avec un point. Une ligne par région. Volumes en mm³.")
        st.download_button("Télécharger l’exemple CSV", template.to_csv(index=False), "visites_synthetiques.csv", "text/csv")
        upload = st.file_uploader("Mesures des deux visites", type=["csv"])
        if upload is None:
            return
        try:
            measurements = csv_volumes(pd.read_csv(upload, nrows=17), codes)
        except (ValueError, TypeError):
            st.error("CSV invalide. Vérifiez les 16 codes et les colonnes code,t0,t1.")
            return
    else:
        measurements = {"t0": sample["t0"], "t1": sample["t1"]}
        with st.expander("Voir les volumes synthétiques"):
            st.dataframe(template, hide_index=True)
    days = st.number_input("Intervalle entre les visites (jours)", min_value=1, value=int(sample["jours_entre_visites"]))
    if st.button("Estimer les variations", type="primary"):
        origin = "synthetique" if mode == "Exemple synthétique" else "mesures"
        result, error = api("/predict/axe1", {"modele": selected, "unite": "mm3", "origine": origin,
                                             "jours_entre_visites": days, **measurements})
        if error:
            st.error(error)
            return
        if mode == "Exemple synthétique":
            st.caption("Résultat calculé sur l’exemple synthétique.")
        values = [result["delta_gauche_mm3"], result["delta_droit_mm3"]]
        left, right = st.columns(2)
        left.metric("Hippocampe gauche", f"{values[0]:+.2f} mm³")
        right.metric("Hippocampe droit", f"{values[1]:+.2f} mm³")
        st.bar_chart(pd.DataFrame({"Côté": ["Gauche", "Droit"], "Variation T1−T0 (mm³)": values}),
                     x="Côté", y="Variation T1−T0 (mm³)")
        st.caption(f"{display_name(result['modele'])} · {result['version']} · {result['inference_ms']:.2f} ms. "
                   "Une valeur négative correspond à un volume estimé plus faible à T1.")


def comparison():
    st.header("Comparaison des modèles")
    data, error = api("/metrics/experiment")
    if error or not data["sources"]:
        st.warning(error or "Aucun résultat agrégé disponible.")
        return
    sources = {item["provenance"]: item for item in data["sources"]}
    names = {"historique_v3": "Benchmark historique V3", "synthetique_v4": "Exécution synthétique V4",
             "experimental_v4": "Exécution expérimentale V4"}
    provenance = st.selectbox("Provenance", sources, format_func=names.get)
    measures = sources[provenance]["mesures"]
    labels = {"test_historique": "Test historique", "validation": "Validation",
              "validation_croisee": "Validation croisée par participant"}
    split = st.selectbox("Évaluation", measures, format_func=labels.get)
    values = pd.DataFrame(measures[split])
    values["modele"] = values["modele"].map(display_name)
    tab, graph = st.tabs(["Métriques", "Graphique"])
    tab.dataframe(values, hide_index=True)
    metric = graph.selectbox("Métrique", [column for column in values.columns
                                         if column not in {"modele", "cote"} and not column.endswith("_std")])
    graph.bar_chart(values, x="modele", y=metric, color="cote", stack=False)
    st.subheader("Ablation des arêtes")
    st.dataframe(values[values.modele.isin(["GNN", "Sans arêtes"])], hide_index=True)
    st.caption("MAE et RMSE en mm³. R² est sans unité. La validation croisée V3 ne confirme pas une supériorité du GNN.")


def axis2():
    st.header("Axe 2 · IRM 3D")
    st.warning("Prototype sur des fantômes synthétiques. Validation sur IRM réelles en attente.")
    st.write("Le prototype aligne le fantôme par translation, extrait les descripteurs de 16 régions simulées et relie "
             "leurs centres par proximité. Les volumes sont calculés dans la grille d’origine.")
    catalogue, error = api("/models")
    if error or not catalogue["axe2_synthetique"]:
        st.warning(error or "Poids synthétiques indisponibles.")
    else:
        names = [item["nom"] for item in catalogue["axe2_synthetique"]]
        model = st.selectbox("Modèle spatial", names, format_func=display_name)
        slice_index = st.slider("Coupe axiale", 0, 39, 19)
        seed = st.number_input("Graine du fantôme", min_value=0, max_value=2**32-1, value=3100)
        if st.button("Générer le fantôme et estimer", type="primary"):
            result, error = api("/predict/axe2/synthetic", {"modele": model, "graine": seed, "coupe": slice_index})
            if error:
                st.error(error)
            else:
                st.image(base64.b64decode(result["coupe_png_base64"]), caption="T0 · T1 décalé · T1 aligné")
                st.caption(f"Dice du support synthétique · {result['dice_avant']:.3f} → {result['dice_apres']:.3f}")
                st.dataframe(pd.DataFrame({"Côté": ["Gauche", "Droit"],
                                           "Estimation (mm³)": result["estimation_mm3"],
                                           "Référence synthétique (mm³)": result["reference_synthetique_mm3"]}), hide_index=True)
    benchmark, _ = api("/metrics/experiment")
    report = (benchmark or {}).get("axe2_synthetique", {})
    if "models" in report:
        with st.expander("Benchmark synthétique livré"):
            st.dataframe(pd.DataFrame([{"Modèle": display_name(name), "MAE gauche (mm³)": row["mae_mm3"][0],
                                        "MAE droite (mm³)": row["mae_mm3"][1]}
                                       for name, row in report["models"].items()]), hide_index=True)
    st.subheader("Étapes pour les futures données NIfTI")
    st.write("Vérifier l’orientation et l’espacement, valider le recalage physique et la segmentation, puis "
             "réentraîner et évaluer sur des partitions par participant.")


def experiments():
    st.header("Expériences MLOps")
    st.link_button("Ouvrir MLflow", MLFLOW_LINK)
    result, error = mlflow("experiments/search", {"max_results": 30})
    if error:
        st.warning(error)
        return
    choices = {item["name"]: item["experiment_id"] for item in result.get("experiments", [])
               if item["name"].startswith("Alzheimer ")}
    if not choices:
        st.info("Aucune expérience Alzheimer enregistrée. Importez le benchmark ou lancez le pipeline.")
        return
    choice = st.selectbox("Expérience", choices)
    runs, error = mlflow("runs/search", {"experiment_ids": [choices[choice]], "max_results": 30})
    if error:
        st.warning(error)
        return
    for run in runs.get("runs", []):
        info, data = run["info"], run["data"]
        provenance = next((tag["value"] for tag in data.get("tags", []) if tag["key"] == "provenance"), "")
        with st.expander(f"{info.get('run_name', info['run_id'])} · {info['status']} · {provenance}"):
            st.write("Hyperparamètres")
            st.dataframe(data.get("params", []), hide_index=True)
            st.write("Métriques")
            st.dataframe(data.get("metrics", []), hide_index=True)
    versions, _ = mlflow("model-versions/search?max_results=30")
    registered = [{"Registre": row["name"], "Version": row["version"], "État": row["status"]}
                  for row in (versions or {}).get("model_versions", []) if row["name"].startswith("alzheimer-axe1-")]
    if registered:
        st.subheader("Versions enregistrées")
        st.dataframe(registered, hide_index=True)


def monitoring():
    st.header("Monitoring")
    st.link_button("Ouvrir Grafana", GRAFANA_LINK)
    st.button("Actualiser")
    report_services(monitoring_services())
    stats, error = api("/monitoring")
    if error:
        st.error(error)
        return
    st.write(f"**FastAPI** · {'Prêt' if stats['pret'] else 'Modèles indisponibles'}")
    columns = st.columns(3)
    columns[0].metric("Requêtes suivies", int(stats["requetes"]))
    columns[1].metric("Taux d’erreur HTTP", f"{stats['taux_erreur']:.1%}")
    latency = stats["inference_moyenne_ms"]
    columns[2].metric("Inférence moyenne", f"{latency:.2f} ms" if latency is not None else "—")
    st.subheader("Versions servies")
    st.dataframe(stats["modeles"], hide_index=True)
    if stats["erreurs"]:
        st.warning(f"{int(stats['erreurs'])} réponses HTTP 4xx ou 5xx depuis le démarrage.")
    st.subheader("Dérive des variables")
    drift = stats["derive"]
    states = {"desactive": "Désactivée", "reference_invalide": "Référence invalide",
              "effectif_insuffisant": "Effectif insuffisant", "alerte": "Alerte PSI", "stable": "Sous le seuil PSI"}
    st.write(f"{states[drift['etat']]} · {drift['observations']} observations")
    if drift.get("variables_en_alerte"):
        st.warning(", ".join(drift["variables_en_alerte"]))
    st.caption("La MAE de nouvelles estimations exige des variations de référence appariées.")


def main():
    st.set_page_config(page_title="Alzheimer - Longitudinal Brain Analysis", layout="wide")
    st.title("Alzheimer - Longitudinal Brain Analysis")
    pages = {"Accueil": home, "Axe 1 · Estimation": axis1, "Comparaison": comparison,
             "Axe 2 · IRM 3D": axis2, "Expériences MLOps": experiments, "Monitoring": monitoring}
    selected = st.sidebar.radio("Navigation", pages)
    pages[selected]()


if __name__ == "__main__":
    main()
