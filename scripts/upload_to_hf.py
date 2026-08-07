"""
Upload des modèles BARThez fine-tunés sur Hugging Face Hub.

Usage :
    1. huggingface-cli login          # coller votre token Write
    2. python scripts/upload_to_hf.py
"""

import os
import argparse
from huggingface_hub import HfApi, create_repo

# ── Configuration ───────────────────────────────────────────────────────────

HF_USERNAME = os.environ.get("HF_USERNAME", "erichogging")

MODELS = [
    {
        "local_dir": "models/barthez-finetuned",
        "repo_suffix": "barthez-finetuned-synthex",
        "description": (
            "BARThez fine-tuné (v1) pour le résumé automatique d'articles en français. "
            "Entraîné sur MLSUM-FR + XL-Sum."
        ),
    },
    {
        "local_dir": "models/barthez-finetuned-v2",
        "repo_suffix": "barthez-finetuned-v2-synthex",
        "description": (
            "BARThez fine-tuné (v2) pour le résumé automatique d'articles en français. "
            "Entraîné sur MLSUM-FR + XL-Sum avec des hyper-paramètres optimisés."
        ),
    },
]

# Fichiers et dossiers à exclure de l'upload (checkpoints, caches)
IGNORE_PATTERNS = [
    "checkpoint-*",
    ".cache",
    "*.bin",       # on ne garde que les safetensors pour les fine-tunés
]

MODEL_CARD_TEMPLATE = """\
---
language:
  - fr
license: apache-2.0
tags:
  - summarization
  - barthez
  - french
  - seq2seq
datasets:
  - reciTAL/mlsum
  - GEM/xlsum
base_model: moussaKam/barthez
pipeline_tag: summarization
---

# {repo_id}

{description}

## Utilisation

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForSeq2SeqLM.from_pretrained("{repo_id}")

text = "Votre article en français à résumer..."
inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(**inputs, max_new_tokens=128, num_beams=4)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(summary)
```

## Projet

Ce modèle fait partie du projet **Synthex** — une application de résumé
automatique de textes en français.

- 🔗 Dépôt GitHub : [hous2020/memoir](https://github.com/hous2020/memoir)
- 🏗️ Modèle de base : [moussaKam/barthez](https://huggingface.co/moussaKam/barthez)
"""


def upload_model(api: HfApi, model_cfg: dict, username: str, private: bool):
    """Crée le repo HF et uploade le dossier du modèle."""
    repo_id = f"{username}/{model_cfg['repo_suffix']}"
    local_dir = model_cfg["local_dir"]

    if not os.path.isdir(local_dir):
        print(f"⚠️  Dossier introuvable : {local_dir} — ignoré")
        return

    # 1. Créer le repo (ou réutiliser s'il existe)
    print(f"\n{'='*60}")
    print(f"📦 Modèle : {repo_id}")
    print(f"   Source : {local_dir}")
    print(f"{'='*60}")

    create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"✅ Repo créé/existant : https://huggingface.co/{repo_id}")

    # 2. Générer la Model Card
    model_card = MODEL_CARD_TEMPLATE.format(
        repo_id=repo_id,
        description=model_cfg["description"],
    )
    readme_path = os.path.join(local_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(model_card)
    print("📝 Model Card générée")

    # 3. Upload du dossier (hors checkpoints et caches)
    print("⬆️  Upload en cours (cela peut prendre plusieurs minutes)...")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message=f"Upload {model_cfg['repo_suffix']} depuis Synthex",
    )
    print(f"🎉 Upload terminé : https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Upload des modèles BARThez fine-tunés sur Hugging Face Hub"
    )
    parser.add_argument(
        "--private", action="store_true",
        help="Créer les repos en mode privé (par défaut : public)"
    )
    parser.add_argument(
        "--username", default=HF_USERNAME,
        help=f"Nom d'utilisateur HF (défaut : {HF_USERNAME})"
    )
    parser.add_argument(
        "--include-checkpoints", action="store_true",
        help="Inclure les checkpoints d'entraînement dans l'upload"
    )
    args = parser.parse_args()

    if args.include_checkpoints:
        # Retirer le pattern qui exclut les checkpoints
        if "checkpoint-*" in IGNORE_PATTERNS:
            IGNORE_PATTERNS.remove("checkpoint-*")

    api = HfApi()

    # Vérifier l'authentification
    try:
        user_info = api.whoami()
        print(f"🔑 Connecté en tant que : {user_info['name']}")
    except Exception:
        print("❌ Vous n'êtes pas connecté à Hugging Face.")
        print("   Exécutez d'abord : huggingface-cli login")
        return

    for model_cfg in MODELS:
        upload_model(api, model_cfg, args.username, args.private)

    print(f"\n{'='*60}")
    print("✅ Tous les modèles ont été uploadés avec succès !")
    print(f"   👉 https://huggingface.co/{args.username}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
