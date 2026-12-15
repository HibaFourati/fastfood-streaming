from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse, unquote
import json
import os
import uuid

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from data_reader import PROJECT_ROOT, read_predictions


def publish_image(uploaded):
    """Publie une image complète dans l'entrée du Consumer actif."""
    manifest = PROJECT_ROOT / "data/classification/current.json"
    settings = json.loads(manifest.read_text(encoding="utf-8"))

    input_dir = (PROJECT_ROOT / settings["input"]).resolve()
    output_dir = (PROJECT_ROOT / settings["output"]).resolve()
    staging_dir = input_dir.parent / "staging_uploads"

    input_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Vérifie que le contenu est une image lisible.
    # Enregistre une copie PNG sans modifier l'image originale.
    with Image.open(BytesIO(uploaded.getvalue())) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        content = buffer.getvalue()

    filename = f"upload_{uuid.uuid4().hex}.png"
    temporary = staging_dir / filename
    destination = input_dir / filename

    try:
        # Termine l'écriture avant de publier le fichier.
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        # Le Consumer voit uniquement le fichier complet.
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "path": str(destination),
        "output": str(output_dir),
        "original_name": uploaded.name,
    }


def local_path(value):
    """Convertit un chemin Spark en chemin local comparable."""
    return Path(unquote(urlparse(str(value)).path)).resolve()


@st.fragment(run_every="5s")
def image_upload_panel():
    st.subheader("Tester une nouvelle image")

    uploaded = st.file_uploader(
        "Choisir une image depuis votre ordinateur",
        type=["jpg", "jpeg", "png", "webp"],
        key="external_image_file",
    )

    if st.button(
        "Envoyer au Consumer",
        disabled=uploaded is None,
        key="publish_external_image",
    ):
        try:
            request = publish_image(uploaded)
            st.session_state["external_image_request"] = request
        except Exception as error:
            st.error(f"Impossible d’envoyer cette image : {error}")

    request = st.session_state.get("external_image_request")

    if request is None:
        st.caption(
            "Le Consumer doit être lancé. "
            "Sélectionnez une image puis cliquez sur Envoyer au Consumer."
        )
        return

    st.caption(f"Image envoyée : {request['original_name']}")

    left, right = st.columns(2)

    with left:
        try:
            with Image.open(request["path"]) as image:
                st.image(image.convert("RGB"), width=300)
        except Exception as error:
            st.warning(f"Aperçu indisponible : {error}")

    with right:
        try:
            # Garde l'Output associé à cet envoi,
            # même si le manifeste change ensuite.
            predictions = read_predictions(request["output"])

            if predictions.empty:
                current = predictions
            else:
                target = Path(request["path"]).resolve()
                current = predictions[
                    predictions["path"].map(local_path) == target
                ]
        except Exception as error:
            st.warning(f"Lecture du résultat impossible : {error}")
            return

        if current.empty:
            st.info(
                "Image publiée. En attente du résultat du Consumer… "
                "L’affichage se met à jour toutes les 5 secondes. "
                "Si l’attente continue, vérifiez le terminal du Consumer."
            )
            return

        row = current.sort_values("processed_at").iloc[-1]

        if row["status"] != "ok":
            st.error("Le Consumer n’a pas pu traiter cette image.")
            message = row.get("error_message")
            if pd.notna(message):
                st.write(str(message))
        else:
            st.success("Traitement terminé")
            st.metric("Classe prédite", str(row["predicted_class"]))

            score = pd.to_numeric(row.get("score"), errors="coerce")
            if pd.notna(score):
                st.metric("Score du modèle", f"{score:.1%}")

        duration = pd.to_numeric(
            row.get("processing_ms"),
            errors="coerce",
        )

        if pd.notna(duration) and 0 <= duration < float("inf"):
            st.metric(
                "Préparation et prédiction",
                f"{duration:.3f} ms",
            )
        else:
            st.caption("Durée individuelle indisponible.")

        st.caption(
            "Cette durée mesure la préparation des pixels et la "
            "prédiction. Elle exclut l’import, l’attente, le chargement "
            "du modèle et l’écriture en Parquet."
        )

        st.caption(
            "Le modèle choisit parmi Burger, Donut, Hot Dog, Pizza "
            "et Taco. Le score ne garantit pas une bonne réponse."
        )
