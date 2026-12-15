from pathlib import Path
from urllib.parse import urlparse, unquote
import json

import pandas as pd


# Retrouve la racine du projet à partir de ce fichier.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_COLUMNS = [
    "path",
    "size_bytes",
    "predicted_class",
    "score",
    "status",
    "error_message",
    "processed_at",
    "processing_ms",
]



def get_active_paths():
    """Retrouve les dossiers du dernier essai de classification."""
    manifest = PROJECT_ROOT / "data/classification/current.json"

    if manifest.is_file():
        settings = json.loads(manifest.read_text(encoding="utf-8"))
        return {
            "output": settings["output"],
            "metrics": settings["metrics"],
        }

    return {
        "output": "data/output",
        "metrics": "data/metrics",
    }


# Récupère les résultats de classification enregistrés par le Consumer.
def read_predictions(output_dir=None):
    if output_dir is None:
        output_dir = get_active_paths()["output"]

    output = PROJECT_ROOT / output_dir
    logs = output / "_spark_metadata"

    # Le dashboard pourra démarrer avant les premiers résultats.
    if not logs.is_dir():
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Ignore les fichiers temporaires et les fichiers de contrôle.
    entries = [
        path for path in logs.iterdir()
        if path.is_file()
        and (
            path.name.isdigit()
            or (
                path.name.endswith(".compact")
                and path.name[:-8].isdigit()
            )
        )
    ]

    entries.sort(
        key=lambda path: (
            int(path.name.split(".")[0]),
            path.name.endswith(".compact")
        )
    )

    committed = {}

    for log in entries:

        # Un fichier compact contient un historique regroupé.
        if log.name.endswith(".compact"):
            committed.clear()

        # La première ligne indique la version du journal.
        for line in log.read_text(encoding="utf-8").splitlines()[1:]:
            item = json.loads(line)

            if item.get("action") == "add":
                committed[item["path"]] = item["path"]

            elif item.get("action") == "delete":
                committed.pop(item["path"], None)

    if not committed:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Convertit les chemins file:/... en chemins locaux.
    files = [
        unquote(urlparse(path).path)
        for path in committed
    ]

    return pd.concat(
        [pd.read_parquet(path) for path in files],
        ignore_index=True
    )

def read_metrics(metrics_dir=None):
    if metrics_dir is None:
        metrics_dir = get_active_paths()["metrics"]

    folder = PROJECT_ROOT / metrics_dir

    columns = [
        "query_id",
        "batch_id",
        "timestamp",
        "images",
        "processing_write_ms",
        "processing_write_images_per_second",
    ]

    rows = []

    for path in sorted(folder.glob("*.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))

        count = metrics.get("numInputRows", 0)

        # Utilise uniquement la durée de traitement/écriture.
        # Le débit global fourni par Spark était incohérent
        # dans nos premiers essais.
        duration = metrics.get("durationMs", {}).get("addBatch")

        rate = None

        if duration is not None and duration > 0:
            rate = count * 1000.0 / duration

        rows.append({
            "query_id": metrics["id"],
            "batch_id": metrics["batchId"],
            "timestamp": metrics["timestamp"],
            "images": count,
            "processing_write_ms": duration,
            "processing_write_images_per_second": rate,
        })

    result = pd.DataFrame(rows, columns=columns)

    if not result.empty:
        result = (
            result.drop_duplicates(["query_id", "batch_id"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    return result
if __name__ == "__main__":
    predictions = read_predictions()

    print("Nombre de résultats :", len(predictions))

    if not predictions.empty:
        print("\nStatuts :")
        print(predictions["status"].value_counts().to_string())

        print("\nDerniers résultats :")
        print(
            predictions.sort_values("processed_at")
            [["predicted_class", "score", "status"]]
            .tail(5)
            .to_string(index=False)
        )