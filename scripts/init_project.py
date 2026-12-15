from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def setting(file, key):
    text = (ROOT / file).read_text(encoding="utf-8")
    match = re.search(r'^\s*' + re.escape(key) + r'\s*=\s*"([^"\n]+)"', text, re.M)
    if not match:
        raise ValueError(f"Réglage {key} absent de {file}")
    return match.group(1)


def check_pair(producer, consumer):
    source = setting(producer, "destination-dir")
    target = setting(consumer, "input-dir")
    if (ROOT / source).resolve() != (ROOT / target).resolve():
        raise ValueError(f"Dossiers Producer/Consumer différents : {producer}")


def save_manifest(relative, expected):
    path = ROOT / relative
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if key != "model_sha256" and existing.get(key) != value:
                raise ValueError(f"{relative} ne correspond pas aux configurations. Fichier conservé.")
        print("Manifeste existant conservé :", relative)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
    print("Manifeste créé :", relative)


def main():
    consumer = "consumer/src/main/resources/consumer-demo.conf"
    producer = "producer/src/main/resources/producer-demo.conf"
    check_pair(producer, consumer)
    model = ROOT / setting(consumer, "model-path")
    metadata_file = ROOT / setting(consumer, "metadata-path")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if metadata.get("model_sha256") != digest:
        raise ValueError("Le modèle ONNX ne correspond pas à ses métadonnées.")

    classification = {
        "run_id": Path(setting(consumer, "input-dir")).parent.name,
        **{key: setting(consumer, conf) for key, conf in {
            "input": "input-dir", "output": "output-dir",
            "metrics": "metrics-dir", "checkpoint": "checkpoint-dir",
        }.items()},
        "model_sha256": digest,
    }

    datasets = {}
    directories = [classification[key] for key in ["input", "output", "metrics", "checkpoint"]]
    directories.append(setting(producer, "staging-dir"))
    for split in ["Train", "Valid"]:
        suffix = split.lower()
        c = f"consumer/src/main/resources/consumer-prepare-{suffix}.conf"
        p = f"producer/src/main/resources/producer-prepare-{suffix}.conf"
        check_pair(p, c)
        datasets[split] = {
            "input": setting(c, "input-dir"),
            "output": setting(c, "output-dir"),
        }
        directories.extend(datasets[split].values())
        directories.extend(setting(c, key) for key in ["metrics-dir", "checkpoint-dir"])
        directories.append(setting(p, "staging-dir"))

    output_root = Path(datasets["Train"]["output"]).parent
    if Path(datasets["Valid"]["output"]).parent != output_root:
        raise ValueError("Train et Valid doivent partager la racine de préparation.")
    preparation = {"run_id": output_root.name, "output_root": output_root.as_posix(), "datasets": datasets}

    # Vérifie les manifestes existants avant de créer des fichiers.
    for relative, expected in [
        ("data/classification/current.json", classification),
        ("data/preparation/current.json", preparation),
    ]:
        path = ROOT / relative
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if any(existing.get(k) != v for k, v in expected.items() if k != "model_sha256"):
                raise ValueError(f"{relative} ne correspond pas aux configurations. Aucun manifeste modifié.")

    for directory in directories:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    save_manifest("data/classification/current.json", classification)
    save_manifest("data/preparation/current.json", preparation)
    print("Initialisation terminée. Aucun résultat ni checkpoint supprimé.")
    print("Les images du dataset restent à télécharger séparément.")


if __name__ == "__main__":
    main()
