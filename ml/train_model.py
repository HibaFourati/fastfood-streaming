from pathlib import Path
import numpy as np

from preprocessing import prepare_image
from time import perf_counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import json

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Les cinq catégories que le modèle devra reconnaître.
CLASSES = ["Burger", "Donut", "Hot Dog", "Pizza", "Taco"]

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_dataset(split):
    # X contiendra les images transformées en nombres.
    features = []

    # y contiendra la bonne réponse pour chaque image.
    labels = []

    for class_name in CLASSES:
        folder = Path("data/Source") / split / class_name

        if not folder.is_dir():
            raise FileNotFoundError(f"Dossier absent : {folder}")

        paths = [
            path for path in sorted(folder.rglob("*"))
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ]

        if not paths:
            raise ValueError(f"Aucune image dans {folder}")

        for path in paths:
            try:
                # Réutilise notre préparation déjà vérifiée.
                features.append(prepare_image(path))
                labels.append(class_name)

            except Exception as error:
                # Signale précisément une image qui pose problème.
                raise RuntimeError(
                    f"Impossible de préparer l'image : {path}"
                ) from error

        print(f"{split} / {class_name} : {len(paths)} images")

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels)
    )


if __name__ == "__main__":

    print("Chargement des images d'entraînement...")
    x_train, y_train = load_dataset("Train")

    print("\nChargement des images de validation...")
    x_valid, y_valid = load_dataset("Valid")

    print("\nChargement terminé.")
    print("Dimensions de x_train :", x_train.shape)
    print("Dimensions de x_valid :", x_valid.shape)
    print("Première étiquette :", y_train[0])

        # Le modèle apprend à partir des images et de leurs étiquettes.
    # Une forêt aléatoire combine les décisions de plusieurs arbres.
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    print("\nEntraînement en cours...")
    start = perf_counter()

    model.fit(x_train, y_train)

# on calcule le temps écoulé depuis le départ 
    training_seconds = perf_counter() - start
    print(f"Durée d'entraînement : {training_seconds:.2f} secondes")

    # Présente au modèle les images de validation,
    # sans lui donner leurs bonnes réponses.
    predictions = model.predict(x_valid)

    # Compare ensuite ses prédictions aux vraies étiquettes.
    accuracy = accuracy_score(y_valid, predictions)

    print(f"\nAccuracy de validation : {accuracy:.2%}")

    print("\nRésultats par classe :")
    print(
        classification_report(
            y_valid,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )
        # Exporte le modèle entraîné pour son utilisation en Scala.
    onnx_model = convert_sklearn(
        model,
        initial_types=[
            ("features", FloatTensorType([None, 3072]))
        ],
        # Envoyer les scores sous forme de tableau , c'est plus simple à lire en Scala
        options={id(model): {"zipmap": False}},
        target_opset=17
    )

    model_path = Path("models/fastfood_model.onnx")
    model_path.write_bytes(onnx_model.SerializeToString())

    # Enregistre l'ordre réel des classes dans les scores du modèle.
    # Scala utilisera ces informations pour interpréter ses sorties.
    metadata = {
        "classes": model.classes_.tolist(),
        "image_size": 32,
        "color_mode": "RGB",
        "resize_method": "NEAREST",
        "normalization": "divide_by_255",
        "feature_order": "HWC",
        "validation_accuracy": float(accuracy),
        "training_seconds": training_seconds,
        "model_type": "RandomForestClassifier",
        "n_estimators": 200
    }

    Path("models/fastfood_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nModèle exporté : {model_path}")
    print("Informations exportées : models/fastfood_metadata.json")