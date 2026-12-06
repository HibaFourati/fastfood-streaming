from pathlib import Path

import numpy as np
from PIL import Image

# Toutes les images auront les mêmes dimensions.
IMAGE_SIZE = 32


def prepare_image(path):
    # Ouvre l'image et libère le fichier à la fin du bloc.
    with Image.open(path) as image:

        # Utilise toujours trois canaux : rouge, vert et bleu.
        image = image.convert("RGB")

        # Ramène toutes les images à 32 × 32 pixels.
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.NEAREST
        )

        # Transforme les pixels en nombres décimaux.
        pixels = np.asarray(image, dtype=np.float32)

        # Les valeurs passent de [0, 255] à [0, 1].
        pixels = pixels / np.float32(255.0)

        # Transforme le tableau de pixels en une seule liste.
        return pixels.reshape(-1)


# Ce bloc s'exécute seulement si on lance ce fichier directement.
if __name__ == "__main__":
    folder = Path("data/Source/Train/Burger")

    # Choisit une image pour tester la préparation.
    image_path = next(
        path for path in sorted(folder.iterdir())
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    features = prepare_image(image_path)

    print("Image :", image_path.name)
    print("Nombre de valeurs :", features.size)
    print("Type :", features.dtype)
    print("Minimum :", features.min())
    print("Maximum :", features.max())