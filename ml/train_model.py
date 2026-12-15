from pathlib import Path
from datetime import datetime
from time import perf_counter
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import onnxruntime as ort

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Burger", "Donut", "Hot Dog", "Pizza", "Taco"]
IMAGE_SIZE = 32
FEATURE_COUNT = IMAGE_SIZE * IMAGE_SIZE * 3

EXPECTED_COUNTS = {
    "Train": dict.fromkeys(CLASSES, 1500),
    "Valid": {
        "Burger": 300,
        "Donut": 300,
        "Hot Dog": 300,
        "Pizza": 300,
        "Taco": 400,
    },
}


def load_prepared_dataset(manifest, split):
    """Lit les caractéristiques et étiquettes produites par Scala."""
    folder = ROOT / manifest["datasets"][split]["output"]
    files = sorted(folder.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(f"Aucun Parquet dans {folder}")

    df = pd.concat(
        [pd.read_parquet(path) for path in files],
        ignore_index=True,
    )

    required = {
        "path", "source_name", "dataset_split",
        "label", "features", "status",
    }

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Colonnes absentes : {sorted(missing)}")

    if not df["status"].eq("ok").all():
        raise ValueError(f"{split} contient des erreurs de préparation.")

    if not df["dataset_split"].eq(split).all():
        raise ValueError(f"Mélange d'ensembles dans {folder}")

    expected = EXPECTED_COUNTS[split]
    actual = df["label"].value_counts().to_dict()

    if actual != expected:
        raise ValueError(
            f"Effectifs incorrects pour {split} : {actual}"
        )

    if df["path"].duplicated().any():
        raise ValueError(f"Chemins répétés dans {split}")

    if df.duplicated(["label", "source_name"]).any():
        raise ValueError(f"Fichiers sources répétés dans {split}")

    # Fixe l'ordre des exemples pour rendre l'essai reproductible.
    df = df.sort_values(
        ["label", "source_name"],
        kind="stable",
    ).reset_index(drop=True)

    x = np.stack(df["features"].to_numpy()).astype(
        np.float32, copy=False
    )
    y = df["label"].to_numpy(dtype=str)

    if x.shape != (sum(expected.values()), FEATURE_COUNT):
        raise ValueError(f"Dimensions incorrectes : {x.shape}")

    if not np.isfinite(x).all():
        raise ValueError("Caractéristiques numériques invalides.")

    if not ((x >= 0) & (x <= 1)).all():
        raise ValueError("Caractéristiques hors de [0, 1].")

    print(f"\n{split} lu depuis : {folder}")
    print("Dimensions :", x.shape)
    print(df["label"].value_counts().to_string())

    return x, y


def main():
    manifest_path = ROOT / "data/preparation/current.json"
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    print("Lecture des données préparées par le Consumer...")
    x_train, y_train = load_prepared_dataset(manifest, "Train")
    x_valid, y_valid = load_prepared_dataset(manifest, "Valid")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    print("\nEntraînement sur Train...")
    start = perf_counter()
    model.fit(x_train, y_train)
    training_seconds = perf_counter() - start

    predictions = model.predict(x_valid)
    python_scores = model.predict_proba(x_valid)
    python_accuracy = accuracy_score(y_valid, predictions)

    print(f"Durée d'entraînement : {training_seconds:.2f} s")
    print(f"Accuracy Python sur Valid : {python_accuracy:.2%}")

    print(classification_report(
        y_valid,
        predictions,
        labels=CLASSES,
        zero_division=0,
    ))

    print("Conversion et vérification ONNX...")

    onnx_model = convert_sklearn(
        model,
        initial_types=[
            ("features", FloatTensorType([None, FEATURE_COUNT]))
        ],
        options={id(model): {"zipmap": False}},
        target_opset=17,
    )

    model_bytes = onnx_model.SerializeToString()

    session = ort.InferenceSession(
        model_bytes,
        providers=["CPUExecutionProvider"],
    )

    values = session.run(None, {"features": x_valid})
    outputs = {
        info.name: value
        for info, value in zip(session.get_outputs(), values)
    }

    onnx_labels = np.asarray(outputs["label"]).reshape(-1).astype(str)
    onnx_scores = np.asarray(outputs["probabilities"])

    if onnx_scores.shape != python_scores.shape:
        raise ValueError("Dimensions des scores ONNX incorrectes.")

    if not np.allclose(
        python_scores,
        onnx_scores,
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("Les scores diffèrent après export ONNX.")

    # Les petits écarts numériques peuvent départager autrement
    # deux classes dont les scores sont presque égaux.
    differences = np.flatnonzero(predictions != onnx_labels)
    class_indices = {
        label: index
        for index, label in enumerate(model.classes_)
    }

    for index in differences:
        python_index = class_indices[predictions[index]]
        onnx_index = class_indices[onnx_labels[index]]

        python_gap = (
            python_scores[index].max()
            - python_scores[index, onnx_index]
        )
        onnx_gap = (
            onnx_scores[index].max()
            - onnx_scores[index, python_index]
        )

        if python_gap > 1e-6 or onnx_gap > 1e-6:
            raise ValueError(
                f"Différence de classe hors quasi-égalité : {index}"
            )

    onnx_accuracy = accuracy_score(y_valid, onnx_labels)

    print("Scores Python / ONNX équivalents : oui")
    print("Classes différentes :", len(differences))
    print("Différences hors quasi-égalités : 0")
    print(f"Accuracy ONNX sur Valid : {onnx_accuracy:.2%}")

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "fastfood_model.onnx"
    metadata_path = models_dir / "fastfood_metadata.json"

    # Sauvegarde le modèle précédent après réussite des contrôles.
    existing = [
        path for path in [model_path, metadata_path]
        if path.is_file()
    ]

    if existing:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_dir = models_dir / "history" / stamp
        backup_dir.mkdir(parents=True, exist_ok=False)

        for path in existing:
            shutil.copy2(path, backup_dir / path.name)

        print("Ancien modèle conservé :", backup_dir)

    metadata = {
        "classes": model.classes_.tolist(),
        "image_size": IMAGE_SIZE,
        "color_mode": "RGB",
        "resize_method": "NEAREST",
        "normalization": "divide_by_255",
        "feature_order": "HWC",
        "model_type": "RandomForestClassifier",
        "n_estimators": 200,
        "training_seconds": training_seconds,
        "validation_accuracy": float(python_accuracy),
        "onnx_validation_accuracy": float(onnx_accuracy),
        "onnx_label_differences": int(len(differences)),
        "training_data_source": "consumer_output_parquet",
        "preparation_run_id": manifest["run_id"],
        "train_output": manifest["datasets"]["Train"]["output"],
        "valid_output": manifest["datasets"]["Valid"]["output"],
        "train_images": len(y_train),
        "valid_images": len(y_valid),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }

    model_path.write_bytes(model_bytes)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_dir = ROOT / "docs/training"
    report_dir.mkdir(parents=True, exist_ok=True)

    report = report_dir / f'{manifest["run_id"]}.json'
    report.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nModèle exporté :", model_path)
    print("Métadonnées :", metadata_path)
    print("Compte rendu :", report)
    print("Entraînement depuis Output et export ONNX : OK")


if __name__ == "__main__":
    main()
