# Classification d’images de fast-food en streaming

Projet réalisé avec Scala, Spark, Python, ONNX et Streamlit.

Le Producer publie les images par lots. Le Consumer les classe avec
un modèle ONNX et enregistre les résultats en Parquet.
Streamlit affiche les prédictions, les scores et les durées de traitement.

Catégories : Burger, Donut, Hot Dog, Pizza et Taco.

## Données

[Dataset Fast Food Classification sur Kaggle](https://www.kaggle.com/datasets/utkarshsaxenadn/fast-food-classification-dataset)

Le modèle ONNX est inclus dans le dépôt.
Les images du dataset et les données générées ne sont pas incluses.

## Prérequis

Ubuntu/WSL2, Java 17, Python 3.10 et sbt.

## Initialisation

Après installation des dépendances Python de `requirements.txt` :

```bash
python scripts/init_project.py
```
