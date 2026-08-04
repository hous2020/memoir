import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset
from huggingface_hub import snapshot_download

def download_all():
    # DATA_PATH peut être redirigé vers Google Drive via variable d'environnement
    MLSUM_PATH = os.environ.get("DATA_PATH", "./data/mlsum")

    # 1. Création des dossiers
    os.makedirs("models/barthez", exist_ok=True)
    os.makedirs(MLSUM_PATH, exist_ok=True)

    print("--- Téléchargement du modèle BARThez (Snapshot) ---")
    model_name = "moussaKam/barthez"
    
    # Téléchargement complet du dépôt pour éviter les erreurs de fichiers manquants
    snapshot_download(repo_id=model_name, local_dir="models/barthez", local_dir_use_symlinks=False)
    print("Dépôt BARThez téléchargé dans ./models/barthez")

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
                local_dir="data/mlsum_parquet",
                local_dir_use_symlinks=False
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
    download_all()
