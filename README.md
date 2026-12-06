# Classification d’images de fast-food avec Spark

## Objectif

Construire un pipeline de classification d’images comprenant :

- un Producer Scala / Spark Core qui simule les arrivées par lots ;
- un Consumer Scala / Spark Structured Streaming qui classe les images ;
- un modèle entraîné en Python et exporté en ONNX ;
- des résultats enregistrés en Parquet ;
- un tableau de bord Streamlit actualisé périodiquement.

## Architecture

[Consulter le schéma d’architecture](docs/architecture.pdf)

### Préparation du modèle

Images Train → préparation Python → entraînement et validation
→ export du modèle ONNX et des métadonnées.

### Traitement des images

Images Test → Producer → dossier destination → Consumer
→ préparation des pixels → prédiction ONNX → résultats Parquet
→ affichage dans Streamlit.

Le Consumer charge un modèle pour chaque partition non vide et le
réutilise pour les images de cette partition. Il libère ce modèle
à la fin de la tâche.

Les mesures de performance sont enregistrées séparément.
Le checkpoint conserve la progression de la requête pour sa reprise.

## Organisation

| Dossier | Rôle |
|---|---|
| producer/ | Module Scala du Producer |
| consumer/ | Module Scala du Consumer et classification ONNX |
| ml/ | Préparation, entraînement, notebook et tests Python |
| models/ | Modèles générés et métadonnées |
| visualization/ | Lecture des résultats et application Streamlit |
| data/ | Images, résultats, mesures et checkpoints |
| docs/benchmarks/ | Rapports des essais de performance |

Les dossiers data/ et models/ sont exclus de Git.
Ils doivent être alimentés ou générés lors de l’installation.

## Données

Dataset :
https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset

Classes retenues : Burger, Donut, Hot Dog, Pizza, Taco.

| Ensemble | Nombre d’images | Utilisation |
|---|---:|---|
| Train | 7 500 | Entraînement |
| Valid | 1 600 | Validation |
| Test | 900 | Évaluation finale et essais du pipeline |

Placer les images dans data/Source/ en conservant les sous-dossiers
Train, Valid et Test, puis un dossier par classe dans chaque ensemble.
Le dossier de la classe Hot Dog conserve son espace.

Test n’est pas utilisé pour entraîner le modèle.

## Prérequis

Environnement utilisé : Ubuntu sous WSL2.

- Java 17
- Python 3.10
- lanceur sbt
- sbt 1.10.7, fixé dans project/build.properties
- Scala 2.12.18 et Spark 3.5.5, déclarés dans build.sbt

Toutes les commandes suivantes sont à exécuter dans Ubuntu,
depuis la racine du projet.

## Installation

```bash
git clone https://github.com/HibaFourati/fastfood-streaming.git
cd fastfood-streaming

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p models data/destination data/staging
mkdir -p data/output data/metrics data/checkpoint

sbt compile
```

Télécharger et organiser le dataset avant de lancer l’entraînement.

## Entraînement et export

```bash
source .venv/bin/activate
python ml/train_model.py
```

Fichiers produits :

- models/fastfood_model.onnx
- models/fastfood_metadata.json

Préparation : RGB, 32 × 32 pixels, redimensionnement NEAREST,
normalisation par 255 et aplatissement dans l’ordre HWC.

Modèle : RandomForestClassifier, 200 arbres, random_state=42.

### Notebook

Le notebook exécuté ml/training.ipynb contient la démarche,
les résultats par classe et la vérification de l’export ONNX.

Il utilise les fonctions Python du projet.
Ses exports sont placés dans models/notebook/ pour conserver
le modèle utilisé par le Consumer.

Pour l’exécuter depuis le terminal :

```bash
python -m ipykernel install --user \
  --name fastfood-streaming \
  --display-name "Python (fastfood-streaming)"

python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path.cwd()
path = root / "ml/training.ipynb"
notebook = nbformat.read(path, as_version=4)

client = NotebookClient(
    notebook,
    timeout=600,
    kernel_name="fastfood-streaming",
    resources={"metadata": {"path": str(root)}}
)

try:
    client.execute()
finally:
    nbformat.write(notebook, path)
PY
```

### Résultats de validation observés

- Accuracy scikit-learn : 46,56 %.
- Accuracy ONNX : 46,69 %.
- Scores numériquement équivalents sur 1 600 images.
- 18 désaccords de classe, tous associés à des quasi-égalités.
- Aucun désaccord hors de la tolérance de départage vérifiée.

Ces résultats montrent les limites du modèle.
Un score de prédiction n’est pas une garantie de justesse.

## Démonstration en streaming

### Terminal 1 : Consumer

```bash
sbt "consumer/runMain consumer.StructuredStreamingConsumer"
```

Le Consumer utilise consumer/src/main/resources/application.conf.

Il surveille data/destination et écrit dans data/output.

### Terminal 2 : Streamlit

```bash
source .venv/bin/activate
python -m streamlit run visualization/app.py
```

Ouvrir http://localhost:8501 et garder le terminal actif.

Le tableau de bord affiche les résultats, les images, les scores
et les mesures disponibles. Il se rafraîchit toutes les cinq secondes.

### Terminal 3 : Producer

```bash
sbt "producer/runMain producer.FileProducer"
```

Le Producer utilise producer/src/main/resources/application.conf.

Réglages de démonstration :

- batch-size = 2
- interval = "2 seconds"
- max-images = 10

max-images = 0 permet d’envoyer toutes les images.

Les images sont copiées dans staging, puis publiées par renommage
dans destination, sur le même système de fichiers local.

Chaque exécution ajoute un identifiant aux noms des fichiers.
Un nouvel envoi peut donc contenir des copies des mêmes images.
Les compteurs du dashboard représentent des fichiers traités,
pas nécessairement des images sources distinctes.

## Résultats et reprise

Le Parquet contient :

- path
- size_bytes
- predicted_class
- score
- status
- error_message
- processed_at

status = ok signifie que la prédiction a été exécutée.
Cela ne signifie pas que la classe est correcte.

Une image illisible produit une ligne avec status = error.

Le dashboard lit les fichiers déclarés comme validés dans
le journal _spark_metadata du sink Parquet.

Conserver le checkpoint et le dossier de sortie pour une reprise.
Ne pas lancer deux Consumers avec le même checkpoint.
Pour un nouvel essai indépendant, choisir de nouveaux dossiers
d’entrée, de sortie, de mesures et de checkpoint.

## Traitement en masse

Le mode available-now traite les fichiers disponibles puis termine.

La configuration consumer-benchmark.conf utilise des dossiers
distincts de ceux de la démonstration. Les données préparatoires
de l’essai ne sont pas incluses dans Git.

Pour préparer un nouvel essai sur les 900 images :

```bash
python - <<'PY'
from pathlib import Path
import shutil
import uuid

images = sorted(
    path for path in Path("data/Source/Test").rglob("*")
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)
assert len(images) == 900

run = Path("data/benchmarks") / f"900_{uuid.uuid4().hex[:12]}"
source = run / "input"
source.mkdir(parents=True, exist_ok=False)

for image in images:
    shutil.copy2(image, source / f"{image.parent.name}__{image.name}")

Path("consumer/src/main/resources/consumer-benchmark.conf").write_text(
    f'''include "application.conf"
consumer {{
  input-dir = "{source.as_posix()}"
  output-dir = "{run.as_posix()}/output"
  checkpoint-dir = "{run.as_posix()}/checkpoint"
  metrics-dir = "{run.as_posix()}/metrics"
  trigger-mode = "available-now"
  max-files-per-trigger = 900
}}
''',
    encoding="utf-8"
)
print("Dossier de cet essai :", run)
PY
```

Arrêter la démonstration et Streamlit avant le benchmark,
puis lancer une seule fois :

```bash
sbt "consumer/runMain consumer.StructuredStreamingConsumer consumer-benchmark"
```

Pour répéter l’essai complet, préparer de nouveaux dossiers :
réutiliser le checkpoint précédent ne retraitera pas les mêmes fichiers.

### Premier essai observé

Rapport : docs/benchmarks/900_216089dec89f.json

- 900 fichiers d’entrée.
- 900 résultats distincts.
- Aucun fichier manquant ou inattendu.
- Aucun échec technique.
- Durée de la requête : 38,242 secondes.
- Débit correspondant : environ 23,53 images/seconde.

Chronométrage avec System.nanoTime, depuis juste avant le démarrage
de la requête jusqu’à sa terminaison.

Inclus : démarrage de la requête, découverte, lecture, préparation,
chargements du modèle dans les tâches, prédictions et écriture Parquet.

Exclus : copie préalable, initialisation de Spark,
vérification initiale du modèle et affichage Streamlit.

C’est un premier essai sur cette machine, pas une capacité maximale
ni une moyenne issue de plusieurs répétitions.

### Mesures Spark

Les JSON conservent les mesures brutes de chaque micro-lot.
Certaines durées triggerExecution ont été nulles alors que
addBatch était positif. Le débit global fourni par Spark
n’est donc pas utilisé dans le dashboard.

Le dashboard affiche un indicateur séparé basé sur addBatch,
limité au traitement et à l’écriture. Il ne faut pas le confondre
avec le chronométrage indépendant de la requête complète.
