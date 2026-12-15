from pathlib import Path
from urllib.parse import urlparse, unquote

import pandas as pd
import streamlit as st
from PIL import Image

from data_reader import read_predictions, read_metrics
from image_upload import image_upload_panel


st.set_page_config(
    page_title="FastFood — Classification",
    page_icon="🍔",
    layout="wide",
)

CLASSES = ["Burger", "Donut", "Hot Dog", "Pizza", "Taco"]


def format_duration(value):
    """Affiche une durée disponible, sans inventer de valeur manquante."""
    if pd.notna(value) and 0 <= float(value) < float("inf"):
        return f"{float(value):.3f} ms"
    return "Indisponible"


@st.fragment(run_every="5s")
def dashboard():

    st.title("Classification d’images de fast-food")
    st.caption("Burger · Donut · Hot Dog · Pizza · Taco")
    st.caption("Actualisation automatique toutes les 5 secondes.")

    if st.button("Actualiser les résultats"):
        st.rerun(scope="fragment")

    try:
        predictions = read_predictions()
    except Exception as error:
        st.error("Impossible de lire les résultats du Consumer.")
        st.exception(error)
        return

    if predictions.empty:
        st.info("En attente des premiers résultats du Consumer.")
        return

    predictions = predictions.copy()

    # Les anciens résultats peuvent ne pas avoir cette mesure.
    if "processing_ms" not in predictions.columns:
        predictions["processing_ms"] = float("nan")

    predictions["processing_ms"] = pd.to_numeric(
        predictions["processing_ms"],
        errors="coerce",
    )

    successes = predictions[predictions["status"] == "ok"]
    failures = predictions[predictions["status"] == "error"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Fichiers traités", len(predictions))
    col2.metric("Prédictions exécutées", len(successes))
    col3.metric("Échecs de traitement", len(failures))

    st.caption(
        "Le statut ok indique une réussite technique, pas forcément "
        "une bonne classe. Plusieurs fichiers peuvent contenir "
        "la même photo envoyée plusieurs fois."
    )

    # 1. Durées mesurées individuellement.
    st.subheader("Durée de traitement par image")

    st.caption(
        "Chaque durée couvre la préparation des pixels et la prédiction "
        "ONNX. Elle exclut l’attente avant traitement, la lecture initiale "
        "du fichier par Spark, le chargement du modèle par partition "
        "et l’écriture du résultat en Parquet."
    )

    durations = successes["processing_ms"].dropna()
    durations = durations[
        (durations >= 0) & (durations < float("inf"))
    ]

    if durations.empty:
        st.info("Aucune durée individuelle disponible.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Durée moyenne par image",
            format_duration(durations.mean()),
        )
        col2.metric(
            "Durée médiane par image",
            format_duration(durations.median()),
        )
        col3.metric(
            "Durée maximale par image",
            format_duration(durations.max()),
        )

        st.caption(
            f"Statistiques calculées sur {len(durations)} "
            "prédictions exécutées avec une durée disponible. "
            "1 000 ms = 1 seconde."
        )

    # 2. Tableau des derniers résultats.
    st.subheader("Derniers résultats et durées individuelles")

    latest = predictions.sort_values(
        "processed_at",
        ascending=False,
    ).head(50)

    table = latest[
        [
            "processed_at",
            "predicted_class",
            "score",
            "processing_ms",
            "status",
            "path",
        ]
    ].rename(columns={
        "processed_at": "Date de traitement",
        "predicted_class": "Classe prédite",
        "score": "Score",
        "processing_ms": "Préparation et prédiction (ms)",
        "status": "Statut",
        "path": "Chemin",
    })

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Préparation et prédiction (ms)": st.column_config.NumberColumn(
                format="%.3f"
            ),
            "Score": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.caption(
        "Le score est compris entre 0 et 1 : 0,73 correspond à 73 %. "
        "Il ne garantit pas que la classe soit correcte."
    )

    # 3. Galerie des dernières images.
    st.subheader("Dernières images classées")

    recent_images = successes.sort_values(
        "processed_at",
        ascending=False,
    ).head(6)

    if recent_images.empty:
        st.info("Aucune image classée à afficher.")
    else:
        columns = st.columns(3)

        for index, (_, row) in enumerate(recent_images.iterrows()):
            image_path = Path(
                unquote(urlparse(row["path"]).path)
            )

            with columns[index % 3]:
                if image_path.is_file():
                    try:
                        with Image.open(image_path) as image:
                            st.image(image.convert("RGB"), width=220)
                    except Exception:
                        st.warning("Impossible d’afficher cette image.")
                else:
                    st.warning("Fichier image introuvable.")

                st.write(f"**Prédiction : {row['predicted_class']}**")
                st.write(f"Score : {row['score']:.1%}")
                st.write(
                    "Préparation et prédiction : "
                    + format_duration(row["processing_ms"])
                )
                st.caption(str(row["processed_at"]))

    # 4. Répartition des prédictions.
    st.subheader("Répartition des classes prédites")

    if successes.empty:
        st.info("Aucune prédiction disponible.")
    else:
        counts = (
            successes["predicted_class"]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
            .rename_axis("Classe")
            .rename("Nombre de fichiers")
        )
        st.bar_chart(counts)

    # 5. Mesures par micro-lot, distinctes des durées individuelles.
    st.subheader("Performances par micro-lot")

    st.caption(
        "Ces mesures couvrent le traitement et l’écriture en Parquet "
        "d’un groupe d’images. Elles sont distinctes des durées "
        "individuelles affichées au-dessus."
    )

    try:
        metrics = read_metrics()
    except Exception as error:
        st.warning("Impossible de lire les mesures des micro-lots.")
        st.exception(error)
        metrics = None

    if metrics is not None and not metrics.empty:
        last_batch = metrics.iloc[-1]
        duration = last_batch["processing_write_ms"]
        rate = last_batch["processing_write_images_per_second"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Fichiers couverts par les mesures",
            int(metrics["images"].sum()),
        )
        col2.metric(
            "Dernier micro-lot : traitement et écriture",
            f"{float(duration) / 1000:.3f} s"
            if pd.notna(duration) and duration > 0
            else "Indisponible",
        )
        col3.metric(
            "Dernier micro-lot : débit sur cette étape",
            f"{float(rate):.2f} images/s"
            if pd.notna(rate) and 0 <= rate < float("inf")
            else "Indisponible",
        )

        st.caption(
            "Ce débit décrit le micro-lot mesuré. "
            "Il ne représente pas une capacité maximale garantie. "
            "La mise à jour des métriques peut suivre celle des résultats."
        )

        with st.expander("Mesures par micro-lot"):
            st.dataframe(
                metrics,
                hide_index=True,
                use_container_width=True,
            )

    elif metrics is not None:
        st.info("En attente des mesures des micro-lots.")

    # 6. Erreurs éventuelles.
    if not failures.empty:
        with st.expander("Détails des erreurs"):
            st.dataframe(
                failures[
                    ["path", "error_message", "processing_ms"]
                ],
                hide_index=True,
                use_container_width=True,
            )


image_upload_panel()
st.divider()
dashboard()
