import os
import argparse
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset
from huggingface_hub import snapshot_download

# ── Modèles fine-tunés hébergés sur Hugging Face Hub ────────────────────────
HF_USERNAME = os.environ.get("HF_USERNAME", "erichogging")

FINETUNED_MODELS = [
    {
        "repo_id": f"{HF_USERNAME}/barthez-finetuned-v2-synthex",
        "local_dir": "models/barthez-finetuned-v2",
        "description": "BARThez fine-tuné v2 (recommandé)",
    },
    {
        "repo_id": f"{HF_USERNAME}/barthez-finetuned-synthex",
        "local_dir": "models/barthez-finetuned",
        "description": "BARThez fine-tuné v1",
    },
]


def download_finetuned_models(only_best: bool = True):
    """Télécharge les modèles fine-tunés depuis Hugging Face Hub.

    Args:
        only_best: Si True, ne télécharge que le meilleur modèle (v2).
                   Si False, télécharge toutes les versions.
    """
    models_to_download = FINETUNED_MODELS[:1] if only_best else FINETUNED_MODELS

    for model in models_to_download:
        local_dir = model["local_dir"]
        repo_id = model["repo_id"]

        if os.path.isdir(local_dir) and any(
            f.endswith((".safetensors", ".bin"))
            for f in os.listdir(local_dir)
        ):
            print(f"[OK] {model['description']} deja present dans {local_dir}")
            continue

        print(f"\n--- Téléchargement de {model['description']} ---")
        print(f"    Depuis : https://huggingface.co/{repo_id}")
        try:
            os.makedirs(local_dir, exist_ok=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir
            )
            print(f"[OK] Telecharge dans {local_dir}")
        except Exception as e:
            print(f"[Attention] Erreur lors du telechargement de {repo_id} : {e}")
            print(f"   Vous pouvez fine-tuner manuellement avec : python scripts/fine_tune.py")


def download_all(skip_finetuned: bool = False, only_best: bool = True):
    # DATA_PATH peut être redirigé vers Google Drive via variable d'environnement
    MLSUM_PATH = os.environ.get("DATA_PATH", "./data/mlsum")

    # 1. Création des dossiers
    os.makedirs("models/barthez", exist_ok=True)
    os.makedirs(MLSUM_PATH, exist_ok=True)

    print("--- Téléchargement du modèle BARThez (Snapshot) ---")
    model_name = "moussaKam/barthez"
    
    # Téléchargement complet du dépôt pour éviter les erreurs de fichiers manquants
    snapshot_download(repo_id=model_name, local_dir="models/barthez")
    print("Dépôt BARThez téléchargé dans ./models/barthez")

    # 2. Téléchargement des modèles fine-tunés depuis Hugging Face Hub
    if not skip_finetuned:
        download_finetuned_models(only_best=only_best)

    print("\n--- Téléchargement du dataset MLSUM (FR) ---")
    try:
        from huggingface_hub import list_repo_files, hf_hub_download
        
        # 1. Lister les fichiers dans la branche parquet
        repo_id = "reciTAL/mlsum" # Utilisation du repo reciTAL
        files = list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet")
        
        # 2. Filtrer pour ne prendre que le français
        fr_files = [f for f in files if f.startswith("fr/")]
        
        print(f"Téléchargement de {len(fr_files)} fichiers parquet pour MLSUM FR...")
        local_fr_paths = []
        for f in fr_files:
            dest = hf_hub_download(
                repo_id=repo_id, 
                filename=f, 
                repo_type="dataset", 
                revision="refs/convert/parquet",
                local_dir="data/mlsum_parquet"
            )
            local_fr_paths.append(dest)
        
        # 3. Charger et sauvegarder au format Datasets
        from datasets import load_dataset
        # On organise par split
        data_files = {
            "train": "data/mlsum_parquet/fr/train/*.parquet",
            "test": "data/mlsum_parquet/fr/test/*.parquet",
            "validation": "data/mlsum_parquet/fr/validation/*.parquet"
        }
        dataset = load_dataset("parquet", data_files=data_files)
        dataset.save_to_disk(MLSUM_PATH)
        print(f"Dataset MLSUM FR sauvegardé dans {MLSUM_PATH}")
    except Exception as e:
        print(f"Erreur lors du téléchargement du dataset : {e}")

    print("\n--- Téléchargement du dataset Allociné ---")
    try:
        os.makedirs("data/allocine", exist_ok=True)
        # Dataset de critiques de films en français
        dataset_allocine = load_dataset("allocine")
        dataset_allocine.save_to_disk("data/allocine")
        print("Dataset Allociné sauvegardé localement dans ./data/allocine")
    except Exception as e:
        print(f"Erreur lors du téléchargement d'Allociné : {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Téléchargement des assets du projet Synthex")
    parser.add_argument(
        "--skip-finetuned", action="store_true",
        help="Ne pas télécharger les modèles fine-tunés (si vous comptez fine-tuner vous-même)"
    )
    parser.add_argument(
        "--all-versions", action="store_true",
        help="Télécharger toutes les versions fine-tunées (v1 + v2), pas seulement la meilleure"
    )
    args = parser.parse_args()
    download_all(skip_finetuned=args.skip_finetuned, only_best=not args.all_versions)
