"""Mesure les deux exigences de la section 3.1 du mémoire, sans rien estimer :
  1. démarrage de l'API, chargement du modèle inclus (objectif : < 30 s) ;
  2. génération d'un résumé pour un article d'au moins 1 024 tokens (objectif : < 10 s sur GPU).

Lancer depuis la racine du projet :  python scripts/mesure_temps.py
Variables : N_ARTICLES (20), N_DEMARRAGES (3), PORT (8123)."""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
N_ARTICLES = int(os.environ.get("N_ARTICLES", "20"))
N_DEMARRAGES = int(os.environ.get("N_DEMARRAGES", "3"))
PORT = os.environ.get("PORT", "8123")


def resume_stats(v):
    v = sorted(v)
    return {"n": len(v), "mediane_s": round(statistics.median(v), 2), "min_s": round(v[0], 2),
            "max_s": round(v[-1], 2), "valeurs_s": [round(x, 3) for x in v]}


def mesurer_demarrage():
    """Temps entre le lancement d'uvicorn et la première réponse de /health."""
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", PORT], cwd=RACINE)
    try:
        while time.perf_counter() - t0 < 300:
            if p.poll() is not None:
                raise RuntimeError("L'API s'est arrêtée au démarrage : voir le message ci-dessus.")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                    if json.load(r).get("status") == "ok":
                        return time.perf_counter() - t0
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("L'API n'a pas répondu en 300 s.")
    finally:
        p.terminate()
        p.wait()


def charger_articles(tokenizer):
    """Premiers articles du test MLSUM (ordre mélangé, graine 42) d'au moins 1 024 tokens."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("reciTAL/mlsum", "fr/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    ds = load_dataset("parquet", data_files=f, split="train").shuffle(seed=42)
    choisis = []
    for ex in ds:
        if len(tokenizer(ex["text"])["input_ids"]) >= 1024:
            choisis.append(ex["text"])
            if len(choisis) == N_ARTICLES:
                break
    return choisis


def main():
    demarrages = [mesurer_demarrage() for _ in range(N_DEMARRAGES)]

    import torch
    import transformers
    from api.main import ModeleBARThez, ServiceDeResume, _select_model_path
    modele = ModeleBARThez(_select_model_path())
    modele.load()
    service = ServiceDeResume(modele)
    articles = charger_articles(modele.tokenizer)

    # (min, max) en tokens : réglage évalué dans le mémoire, puis celui que l'interface demande
    # pour un article long (curseur à 30 % par défaut, plafonné à 256 tokens par l'API)
    reglages = {"25-128 (memoire)": (25, 128), "128-256 (interface, article long)": (128, 256)}
    service.generate_resume(articles[0], 128, 25)  # tour de chauffe, non compté
    generation = {}
    for nom, (mini, maxi) in reglages.items():
        temps = []
        for a in articles:
            t0 = time.perf_counter()
            service.generate_resume(a, maxi, mini)
            temps.append(time.perf_counter() - t0)
        generation[nom] = resume_stats(temps)

    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "appareil": modele.device,
           "gpu": torch.cuda.get_device_name(0) if modele.device == "cuda" else None,
           "processeurs": os.cpu_count(), "python": platform.python_version(),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "modele": os.path.basename(modele.model_path),
           "demarrage_api": resume_stats(demarrages), "generation": generation}
    os.makedirs(os.path.join(RACINE, "resultats"), exist_ok=True)
    nom = os.path.join(RACINE, "resultats", f"temps_{modele.device}.json")
    with open(nom, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("=== FIN ===")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("Enregistré dans", nom)


if __name__ == "__main__":
    main()
