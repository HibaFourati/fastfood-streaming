from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocessing import prepare_image


# Choisit une image de validation.
folder = Path("data/Source/Valid/Burger")

image_path = next(
    path for path in sorted(folder.iterdir())
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

# Prépare une image : une ligne de 3 072 nombres.
features = prepare_image(image_path).reshape(1, -1)

# Charge notre modèle de test.
session = ort.InferenceSession(
    "models/check_model.onnx",
    providers=["CPUExecutionProvider"]
)

# Calcule la prédiction de référence en Python.
labels, scores = session.run(
    None,
    {"features": features}
)

# Enregistre les mêmes nombres pour les transmettre à Scala.
np.savetxt(
    "models/check_input.csv",
    features,
    delimiter=",",
    fmt="%.9g"
)

# Enregistre les résultats attendus pour la comparaison.
Path("models/check_expected_label.txt").write_text(
    str(labels[0]),
    encoding="utf-8"
)

np.savetxt(
    "models/check_expected_scores.csv",
    scores,
    delimiter=",",
    fmt="%.9g"
)

print("Image utilisée :", image_path)
print("Classe prédite en Python :", labels[0])
print("Scores :", scores[0])
print("Fichiers de comparaison enregistrés dans models/")