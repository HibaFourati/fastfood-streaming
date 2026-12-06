from pathlib import Path
from urllib.parse import urlparse, unquote

import streamlit as st
from PIL import Image

from data_reader import read_predictions, read_metrics


# Configuration générale de la page.
st.set_page_config(
    page_title="FastFood — Classification",
    page_icon="🍔",
    layout="wide"
)


# Actualise les résultats toutes les cinq secondes.
@st.fragment(run_every="5s")
def dashboard():

    st.title("Classification d’images de fast-food")

    st.caption(
        "Résultats du Consumer Spark : "
        "Burger · Donut · Hot Dog · Pizza · Taco"
    )

    st.caption("Actualisation automatique toutes les 5 secondes.")

    # Permet également une actualisation manuelle.
    if st.button("Actualiser les résultats"):
        st.rerun(scope="fragment")

    # 1. Lit les prédictions validées par Spark.
    try:
        predictions = read_predictions()

    except Exception as error:
        st.error("Impossible de lire les résultats.")
        st.exception(error)
        return

    if predictions.empty:
        st.info("En attente des premiers résultats du Consumer.")
        return

    # 2. Sépare les réussites techniques des erreurs.
    successes = predictions[predictions["status"] == "ok"]
    failures = predictions[predictions["status"] == "error"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Fichiers traités", len(predictions))
    col2.metric("Prédictions exécutées", len(successes))
    col3.metric("Échecs de traitement", len(failures))

    st.caption(
        "Une prédiction exécutée signifie que le traitement a fonctionné. "
        "Cela ne garantit pas que la classe prédite soit correcte. "
        "Plusieurs fichiers peuvent être des copies de la même image."
    )

    st.subheader("Performances du traitement")

    st.caption(
        "Mesures Spark de l’étape de traitement et d’écriture en Parquet. "
        "Elles excluent notamment l’attente entre les arrivées. "
        "Le chronométrage indépendant sera ajouté aux tests de charge."
    )

    try:
        metrics = read_metrics()

    except Exception as error:
        st.warning("Impossible de lire les mesures de performance.")
        st.exception(error)
        metrics = None

    if metrics is not None and not metrics.empty:

        last_batch = metrics.iloc[-1]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Images couvertes par les mesures",
            int(metrics["images"].sum())
        )

        duration = last_batch["processing_write_ms"]
        rate = last_batch["processing_write_images_per_second"]

        col2.metric(
            "Dernier lot : traitement / écriture",
            f"{duration / 1000:.2f} s"
            if duration is not None and duration > 0
            else "Indisponible"
        )

        col3.metric(
            "Dernier lot : débit sur cette étape",
            f"{rate:.2f} images/s"
            if rate is not None and rate == rate
            else "Indisponible"
        )

        st.caption(
            "Le suivi a été activé après les premiers traitements : "
            "il peut couvrir moins de fichiers que le compteur général."
        )

        with st.expander("Mesures par micro-lot"):
            st.dataframe(
                metrics[
                    [
                        "batch_id",
                        "timestamp",
                        "images",
                        "processing_write_ms",
                        "processing_write_images_per_second"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

    elif metrics is not None:
        st.info("En attente des premières mesures de traitement.")
    # 3. Affiche la répartition des classes prédites.
    st.subheader("Répartition des classes prédites")

    if not successes.empty:
        counts = (
            successes["predicted_class"]
            .value_counts()
            .reindex(
                ["Burger", "Donut", "Hot Dog", "Pizza", "Taco"],
                fill_value=0
            )
            .rename_axis("Classe")
            .rename("Nombre de fichiers")
        )

        st.bar_chart(counts)

    else:
        st.info("Aucune prédiction disponible.")

    # 4. Affiche les cinquante derniers résultats.
    st.subheader("Derniers résultats")

    latest = predictions.sort_values(
        "processed_at",
        ascending=False
    ).head(50)

    st.dataframe(
        latest[
            [
                "processed_at",
                "predicted_class",
                "score",
                "status",
                "path"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Dans le tableau, le score est compris entre 0 et 1 : "
        "0,73 correspond à 73 %. Ce n’est pas une garantie de justesse."
    )

    # 5. Affiche les erreurs éventuelles.
    if not failures.empty:
        with st.expander("Détails des erreurs"):
            st.dataframe(
                failures[["path", "error_message"]],
                hide_index=True,
                use_container_width=True
            )

    # 6. Affiche les six dernières images classées.
    st.subheader("Dernières images classées")

    recent_images = successes.sort_values(
        "processed_at",
        ascending=False
    ).head(6)

    if recent_images.empty:
        st.info("Aucune image classée à afficher.")

    else:
        columns = st.columns(3)

        for index, (_, row) in enumerate(recent_images.iterrows()):

            # Transforme le chemin Spark en chemin local.
            image_path = Path(
                unquote(urlparse(row["path"]).path)
            )

            with columns[index % 3]:

                if image_path.is_file():
                    try:
                        with Image.open(image_path) as image:
                            st.image(
                                image.convert("RGB"),
                                width=220
                            )

                    except Exception:
                        st.warning(
                            "Impossible d’afficher cette image."
                        )

                else:
                    st.warning("Fichier image introuvable.")

                st.write(
                    f"**Prédiction : {row['predicted_class']}**"
                )

                st.write(f"Score : {row['score']:.1%}")
                st.caption(str(row["processed_at"]))


# Lance l'affichage du tableau de bord.
dashboard()