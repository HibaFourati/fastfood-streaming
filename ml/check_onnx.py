from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.ensemble import RandomForestClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from preprocessing import prepare_image


# Les cinq classes de notre projet.
CLASSES = ["Burger", "Donut", "Hot Dog", "Pizza", "Taco"]

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_examples(split, limit_per_class):
    features = []
    labels = []

    for class_name in CLASSES:
        folder = Path("data/Source") / split / class_name

        # On prend peu d'images : c'est un test technique rapide.
        paths = [
            path for path in sorted(folder.iterdir())
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ][:limit_per_class]

        if not paths:
            raise ValueError(f"Aucune image dans {folder}")

        for path in paths:
            features.append(prepare_image(path))
            labels.append(class_name)

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels)
    )


# 1. Charge 20 images par classe pour apprendre.
x_train, y_train = load_examples("Train", 20)

# Et 3 images par classe pour comparer les prédictions.
# Le jeu Test reste inutilisé à cette étape.
x_valid, _ = load_examples("Valid", 3)

print(f"Images pour apprendre : {len(x_train)}")
print(f"Images pour vérifier : {len(x_valid)}")


# 2. Entraîne un petit modèle reproductible.
model = RandomForestClassifier(
    n_estimators=20,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)

model.fit(x_train, y_train)


# 3. Convertit le modèle Python en ONNX.
# Chaque image est représentée par 3 072 nombres.
onnx_model = convert_sklearn(
    model,
    initial_types=[
        ("features", FloatTensorType([None, 3072]))
    ],
    options={id(model): {"zipmap": False}},
    target_opset=17
)

output_path = Path("models/check_model.onnx")
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_bytes(onnx_model.SerializeToString())

print(f"Modèle de test exporté : {output_path}")


# 4. Charge le modèle ONNX sur le processeur.
session = ort.InferenceSession(
    str(output_path),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

onnx_labels, onnx_scores = session.run(
    None,
    {input_name: x_valid}
)


# 5. Compare les résultats Python et ONNX.
python_labels = model.predict(x_valid)
python_scores = model.predict_proba(x_valid)

same_labels = np.array_equal(python_labels, onnx_labels)

close_scores = np.allclose(
    python_scores,
    onnx_scores,
    atol=1e-5,
    rtol=1e-5
)

print("Mêmes classes prédites :", same_labels)
print("Scores équivalents :", close_scores)

if not same_labels or not close_scores:
    raise RuntimeError("Les résultats Python et ONNX diffèrent.")

print("Test Python → ONNX : OK")