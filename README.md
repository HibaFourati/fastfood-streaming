# Classification d’images de fast-food avec Spark

## Fonctionnement

Le projet utilise Scala 2.12.18, Spark 3.5.5 et un modèle RandomForest
entraîné en Python, puis exporté au format ONNX.

Deux étapes Consumer sont distinctes :

1. `PreparationConsumer` prépare Train et Valid, sans modèle. Il écrit les
   caractéristiques et les vraies étiquettes en Parquet dans Output.
2. `ml/train_model.py`, lancé manuellement, lit ces données, entraîne et
   évalue le modèle, puis exporte ONNX et ses métadonnées.
3. `StructuredStreamingConsumer` utilise le modèle entraîné pour classer les
   nouveaux fichiers. Streamlit affiche les résultats Parquet et les durées.

Une nouvelle image ne déclenche pas de réentraînement.

## Installation depuis une copie neuve

Prérequis : Ubuntu/WSL2, Java 17, Python 3.10 avec venv et un lanceur sbt.
La version sbt 1.10.7 est fixée dans `project/build.properties`.
Exécuter les commandes depuis la racine du projet.

```bash
git clone https://github.com/HibaFourati/fastfood-streaming.git
cd fastfood-streaming
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/init_project.py
sbt "producer/compile" "consumer/compile"
```

Le modèle `models/fastfood_model.onnx` et ses métadonnées sont inclus dans Git.
L’entraînement n’est donc pas nécessaire pour tester une image extérieure.
Les images, Parquet, métriques, checkpoints et manifestes locaux de `data/`
sont exclus de Git. Le script d’initialisation recrée les dossiers et les
manifestes à partir des configurations versionnées, sans supprimer les essais
existants. Si un manifeste existant ne correspond pas aux configurations,
il s’arrête pour éviter d’écraser cet essai.

Si les fichiers de configuration changent, vérifier leur cohérence avec les
manifestes avant de relancer. Les identifiants présents dans les configurations
nomment les dossiers de l’essai, pas des ressources sur un serveur externe.

## Démonstration avec une image extérieure

Après l’installation, lancer ces deux programmes dans des terminaux séparés.

### Terminal 1 : Consumer

```bash
sbt "consumer/runMain consumer.StructuredStreamingConsumer consumer-demo"
```

Attendre le message de surveillance du dossier d’entrée. Le dossier exact est
indiqué dans `consumer/src/main/resources/consumer-demo.conf` et dans le
manifeste généré `data/classification/current.json`.

### Terminal 2 : Streamlit

```bash
source .venv/bin/activate
python -m streamlit run visualization/app.py
```

Ouvrir http://localhost:8501, choisir une image JPG, PNG ou WebP, puis cliquer
sur « Envoyer au Consumer ». L’application publie une copie PNG complète via
staging dans l’entrée surveillée. Le Consumer traite cette image et Streamlit
retrouve le résultat correspondant. Le dataset n’est pas requis pour cet essai.

On peut aussi copier une nouvelle image JPG/JPEG/PNG dans le dossier d’entrée
indiqué par le Consumer. Elle apparaîtra dans le tableau et la galerie après
validation du résultat. Donner un nouveau nom au fichier pour un nouvel envoi.
Le passage par staging puis un déplacement sur le même système de fichiers
évite la lecture d’une copie incomplète.

## Dataset et Producer

Source : https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset

Télécharger le dataset séparément et organiser les fichiers ainsi :

```text
data/Source/
  Train/{Burger,Donut,Hot Dog,Pizza,Taco}/
  Valid/{Burger,Donut,Hot Dog,Pizza,Taco}/
  Test/{Burger,Donut,Hot Dog,Pizza,Taco}/
```

| Ensemble | Effectifs utilisés |
|---|---|
| Train | 7 500, soit 1 500 par classe |
| Valid | 1 600, soit 300 par classe sauf Taco : 400 |
| Test | 900, soit 200 par classe sauf Taco : 100 |

Avec le Consumer et Streamlit actifs, lancer dans un troisième terminal :

```bash
sbt "producer/runMain producer.FileProducer producer-demo"
```

Cette commande utilise `producer-demo.conf`, qui publie vers la même entrée
que `consumer-demo.conf`. Le Producer envoie le nombre configuré dans
`max-images`, puis s’arrête. Zéro signifie toutes les images. `batch-size`
et `interval` règlent la taille des envois et la pause entre deux lots.
Le renommage utilise un UUID par lancement. Plusieurs envois peuvent donc
contenir les mêmes photos avec des chemins différents.

Les configurations `application.conf` restent disponibles pour le parcours
historique `data/destination` vers `data/output`. Ne pas les mélanger avec les
configurations `*-demo` et le manifeste actif du dashboard.

## Refaire la préparation et l’entraînement

Cette étape nécessite les ensembles Train et Valid complets.
Les commandes ci-dessous sont successives : attendre la fin de chacune.
Pour un premier essai, après `python scripts/init_project.py` :

```bash
sbt "producer/runMain producer.FileProducer producer-prepare-train"
sbt "consumer/runMain consumer.PreparationConsumer consumer-prepare-train"
sbt "producer/runMain producer.FileProducer producer-prepare-valid"
sbt "consumer/runMain consumer.PreparationConsumer consumer-prepare-valid"
source .venv/bin/activate
python ml/train_model.py
```

Le script Python lit `data/preparation/current.json`, contrôle les effectifs,
les étiquettes, les dimensions et les erreurs avant d’entraîner. Il remplace
le modèle principal après vérification ONNX et archive les anciens fichiers
dans `models/history/`. Redémarrer le Consumer de classification après un
changement de modèle.

Ne pas relancer les Producers de préparation sur le même essai pour refaire
un apprentissage : leurs nouveaux UUID ajouteraient des copies. Conserver les
résultats et checkpoints pour une reprise, ou choisir de nouveaux chemins
cohérents pour un essai indépendant. Ne pas supprimer un checkpoint seul.

Les fichiers Python de contrôle et `ml/training.ipynb` conservent des essais
historiques avec préparation Python. Ils ne constituent pas le parcours actuel
d’entraînement depuis les Parquet du Consumer.

## Mesures et résultats

La préparation est RGB, 32 × 32, au plus proche voisin, divisée par 255,
avec 3 072 valeurs dans l’ordre HWC. Le modèle est une forêt de 200 arbres.

Résultats de l’essai `docs/training/2aa8f6f27443.json` :

- Accuracy Python sur Valid : 48,75 %.
- Accuracy ONNX sur Valid : 48,88 %.
- Scores équivalents à la tolérance testée.
- 11 différences de classe, toutes liées à des quasi-égalités.

Chaque résultat de classification contient `path`, `size_bytes`,
`predicted_class`, `score`, `status`, `error_message`, `processed_at`
et `processing_ms`. Le statut `ok` indique une prédiction exécutée,
pas forcément correcte.

`processing_ms` mesure la préparation des pixels et la prédiction. Il exclut
l’attente, la lecture initiale Spark, le chargement du modèle par partition
et l’écriture Parquet. Les JSON de métriques conservent séparément les mesures
Spark des micro-lots. Le débit affiché pour cette étape utilise `addBatch`.

Le Consumer traite au maximum le nombre de nouveaux fichiers configuré par
micro-lot. Le mode nommé `continuous` utilise `Trigger.ProcessingTime`, pas
le moteur Continuous Processing de Spark. Une cadence de deux secondes ne
garantit pas un résultat en deux secondes. Streamlit se rafraîchit toutes
les cinq secondes et lit les fichiers validés dans `_spark_metadata`.

## Benchmark historique

`docs/benchmarks/900_216089dec89f.json` décrit un ancien essai :
900 résultats sans échec, requête de 38,242 secondes, environ 23,53 images/s.
Ces chiffres ne sont pas un benchmark de la nouvelle version du modèle.

`consumer-benchmark.conf` conserve les chemins de cet ancien essai.
Pour un nouveau benchmark, préparer des dossiers distincts, y publier les
images, adapter entrée/sortie/checkpoint/métriques, choisir `available-now`
et lancer :

```bash
sbt "consumer/runMain consumer.StructuredStreamingConsumer consumer-benchmark"
```

Vérifier le nombre de résultats et les erreurs avant d’interpréter le débit.
Le chronomètre global commence avant le démarrage de la requête et s’arrête
à sa terminaison. Il exclut la copie préalable et l’initialisation de Spark.

## Reprise

Conserver ensemble Output et checkpoint. Ne pas lancer deux Consumers avec
le même checkpoint. Les checkpoints et données générées ne sont pas livrés
sur GitHub. Les essais de lecture de fichiers précis nécessitent les images
ou références de test locales correspondantes.
