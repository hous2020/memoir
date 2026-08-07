# Synthex — Synthèse automatique d'articles en français

Application de **résumé automatique de textes en français** basée sur
[BARThez](https://huggingface.co/moussaKam/barthez), un modèle BART pré-entraîné
sur le français, **fine-tuné sur des corpus de résumés** (MLSUM-FR, XL-Sum,
OrangeSum optionnel).

Le projet comprend :

- une **API REST** ([FastAPI](https://fastapi.tiangolo.com/)) qui fait l'inférence
  BARThez et fournit l'extraction de texte (URL, fichiers) ;
- une **interface web** ([Next.js](https://nextjs.org/) 16 + React 19 +
  shadcn/ui + Tailwind CSS) qui propose le résumé de texte saisi, d'une URL ou
  d'un fichier ;
- des **scripts d'entraînement et d'évaluation** du modèle (fine-tuning,
  métriques ROUGE/BERTScore, TextRank de référence).

---

## Architecture

```
                        ┌────────────────────────────┐
   Navigateur  ───────► │  Frontend Next.js :3000     │
                        │  (composants + routes /api/*)│
                        └──────────────┬─────────────┘
                                       │  BACKEND_URL=http://api:8000
                                       ▼
                        ┌────────────────────────────┐
                        │  API FastAPI :8000          │
                        │  /summarize  /extract-url   │
                        │  /extract-file  /health     │
                        └──────────────┬─────────────┘
                                       │  BARThez fine-tuné (CPU/CUDA)
                                       ▼
                        ┌────────────────────────────┐
                        │  Modèles (mounted)          │
                        │  models/barthez-finetuned-v2│
                        └────────────────────────────┘
```

Le frontend **n'appelle jamais l'API directement depuis le navigateur** : il
passe par ses propres routes serveur `/api/summarize`, `/api/extraire-url` et
`/api/extract-file` (Next.js `route.ts`), qui relaient les requêtes vers le
backend. Cela évite tout problème de CORS côté navigateur.

---

## Fonctionnalités

| Endpoint | Méthode | Description | Limite de débit |
|---|---|---|---|
| `/summarize` | POST | Résume un texte saisi directement | 5 requêtes/min |
| `/extract-url` | POST | Extrait le texte d'une page web puis le renvoie | 10 requêtes/min |
| `/extract-file` | POST | Extrait le texte d'un fichier `.txt`, `.pdf` ou `.docx` | — |
| `/health` | GET | Vérifie l'état du service (modèle chargé, device) | — |

### `/summarize`

Corps de la requête (JSON) :

| Champ | Type | Défaut | Description |
|---|---|---|---|
| `text` | `string` | requis (≤ 200 000 car.) | Texte de l'article à résumer |
| `ratio` | `float` (0.05–0.9) | `null` | Longueur du résumé en proportion du texte (prioritaire) |
| `max_length` | `int` (1–256) | `100` | Nb max de nouveaux tokens (fallback) |
| `min_length` | `int` (1–256) | `20` | Nb min de nouveaux tokens (fallback) |

Réponse :

```json
{
  "summary": "Le résumé généré par BARThez.",
  "model_used": "/app/models/barthez-finetuned-v2"
}
```

Exemple avec `curl` :

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Votre article suffisamment long à résumer (au moins ~30 tokens)...", "ratio": 0.3}'
```

Un post-traitement filtre les phrases contenant des faits inventés (chiffres,
dates, noms propres absents de la source) et calque la ponctuation française.

---

## Prérequis

- [Docker](https://www.docker.com/) + Docker Compose (déploiement recommandé)
- **ou** Python 3.10+ et Node.js 20+ (développement local)
- Le(s) modèle(s) BARThez fine-tuné(s) dans `models/` (voir ci-dessous)

---

## ⚠️ Préparation du modèle (obligatoire avant tout lancement)

L'application **ne fonctionne pas sans modèle dans `models/`**. Le dossier
`models/` est exclu de Git et de l'image Docker : vous devez **récupérer BARThez
depuis Hugging Face** puis, idéalement, **le fine-tuner** (ou télécharger
directement notre version fine-tunée), avant de lancer le service.

> En résumé : sans `models/` → l'API ne trouve aucun poids et échoue au démarrage.
> Avec le **modèle de base seul**, le service démarre mais les résumés sont bruts.
> Avec un **modèle fine-tuné**, les résumés sont beaucoup plus pertinents.

### Option A — Télécharger le modèle fine-tuné prêt à l'emploi (recommandé)

Le modèle fine-tuné est hébergé sur Hugging Face Hub :
- 🤗 [erichogging/barthez-finetuned-v2-synthex](https://huggingface.co/erichogging/barthez-finetuned-v2-synthex) — **v2 (recommandé)**
- 🤗 [erichogging/barthez-finetuned-synthex](https://huggingface.co/erichogging/barthez-finetuned-synthex) — v1

**Script fourni** (télécharge le modèle fine-tuné + le modèle de base + les datasets) :

```bash
pip install -r requirements.txt
python scripts/download_assets.py
# → crée models/barthez/ + models/barthez-finetuned-v2/ + data/
```

**Téléchargement direct du modèle fine-tuné uniquement** :

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='erichogging/barthez-finetuned-v2-synthex', local_dir='models/barthez-finetuned-v2')"
```

### Option B — Récupérer le modèle de base et fine-tuner vous-même

#### Étape 1 — Récupérer le modèle BARThez officiel depuis Hugging Face

Le modèle de base est publié sous `moussaKam/barthez`.

```bash
pip install -r requirements.txt
python scripts/download_assets.py --skip-finetuned
# → crée models/barthez/ (poids de base) + data/mlsum_parquet/ + data/mlsum/
```

Ou téléchargement direct :

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='moussaKam/barthez', local_dir='models/barthez')"
```

#### Étape 2 — Fine-tuner BARThez sur des corpus français

Avec le dataset téléchargé, lancez le fine-tuning (GPU vivement recommandé ;
l'entraînement prend plusieurs heures sur CPU) :

```bash
python scripts/fine_tune.py
```

Le modèle fine-tuné est enregistré directement dans **`models/barthez-finetuned-v2`**
(`model.safetensors`, `config.json`, tokenizer et configuration de génération),
le dossier **prioritaire** de l'API. Variables utiles : `NUM_EPOCHS`,
`TRAIN_SAMPLES`, `EVAL_SAMPLES`, `EXTRA_DATASETS` (voir section Fine-tuning
ci-dessous).

Au démarrage, l'API sélectionne automatiquement, dans cet ordre :
`barthez-finetuned-v2` → `barthez-finetuned` → `barthez` (le premier dossier
contenant des poids valides).

### Vérification

```bash
# Après installation des dépendances : le modèle se charge puis répond sur /health
curl http://localhost:8000/health
# → {"status":"ok","device":"cpu","model":"/app/models/barthez-finetuned-v2"}
```

Une fois le modèle en place et testé, vous pouvez lancer l'application :

## Démarrage rapide avec Docker

```bash
# 1. Vérifier que ./models/ contient bien un modèle valide (voir section ci-dessus)

# 2. Construire et lancer les deux services
docker compose up --build -d

# 3. Vérifier l'état
docker compose ps
curl http://localhost:8000/health
```

- Frontend : <http://localhost:3000>
- API : <http://localhost:8000> — docs Swagger : <http://localhost:8000/docs>

Le modèle est **monté** depuis l'hôte (`./models:/app/models:ro`) : l'image de
l'API reste légère et n'embarque pas les poids.

### Variables d'environnement (`docker-compose.yml`)

| Variable | Service | Défaut | Description |
|---|---|---|---|
| `ALLOWED_ORIGINS` | api | `http://localhost:3000` | Origines CORS autorisées (séparées par des virgules) |
| `ALLOWED_DOMAINS` | api | *(vide)* | Liste blanche de domaines pour `/extract-url` |
| `BACKEND_URL` | frontend | — | URL interne de l'API vue par le serveur Next.js |

---

## Développement local

### Backend (API)

```bash
cd api
python -m venv .venv
# Windows : .venv\Scripts\activate  |  Linux/macOS : source .venv/bin/activate
pip install -r ../requirements.api.txt

# Modèles attendus dans ../models (sélection automatique, voir api/main.py)
uvicorn main:app --reload --port 8000
```

### Frontend (Next.js)

```bash
cd frontend/article-summarization-main
npm install
npm run dev
```

Ouvrir <http://localhost:3000>. Pour pointer vers une API distante, définir
`BACKEND_URL` avant le lancement :

```bash
# Windows (PowerShell)
$env:BACKEND_URL = "http://localhost:8000"; npm run dev
```

---

## Fine-tuning du modèle

Script principal : `scripts/fine_tune.py` — fine-tuning de
`moussaKam/barthez` sur un corpus français combiné (MLSUM-FR + XL-Sum +
OrangeSum optionnel).

```bash
python scripts/fine_tune.py
```

Variables d'environnement supportées :

| Variable | Défaut | Description |
|---|---|---|
| `MODEL_PATH` | `moussaKam/barthez` | Modèle de départ (local ou HF id) |
| `OUTPUT_DIR` | — | Dossier de sauvegarde du modèle fine-tuné |
| `TRAIN_SAMPLES` | `0` (tout) | Exemples d'entraînement par dataset |
| `EVAL_SAMPLES` | `2000` | Taille de la validation |
| `NUM_EPOCHS` | `2` | Nombre d'époques |
| `EXTRA_DATASETS` | `xlsum` | `orangesum`, `xlsum` ou `""` (désactivé) |

Les checkpoints intermédiaires et résultats sont conservés dans `scripts/`
(`checkpoint_fine-tune*.json`, `results_finetuned.json`).

---

## Évaluation

`scripts/evaluate_model.py` évalue le modèle fine-tuné sur le split de test de
MLSUM-FR avec les métriques **ROUGE** et **BERTScore**, et compare éventuellement
au modèle de base et à un résumé **TextRank** (`summa`).

```bash
python scripts/evaluate_model.py
```

Variables : `MODEL_PATH`, `BASELINE_PATH`, `SAMPLE_SIZE` (défaut 1000),
`COMPARE_BASE` (`1` pour activer la comparaison).

---

## Structure du projet

```
├── api/                        # Backend FastAPI (BARThez)
│   └── main.py                 # Routes, service de résumé, post-traitement
├── frontend/
│   └── article-summarization-main/
│       ├── app/                # Pages et routes API Next.js (/api/*)
│       └── components/         # Composants React (shadcn/ui)
├── scripts/                    # Entraînement, évaluation, génération d'exemples
│   ├── fine_tune.py
│   ├── evaluate_model.py
│   ├── generate_examples.py
│   └── download_assets.py
├── data/                       # Datasets (MLSUM parquet) — non versionné
├── models/                     # Poids BARThez (base + fine-tunés) — non versionné
├── Dockerfile.api              # Image de l'API (python:3.10-slim, torch CPU)
├── Dockerfile.frontend         # Image Next.js (build standalone → runner)
├── docker-compose.yml          # Orchestration API + frontend
├── requirements.api.txt        # Dépendances de production (API Docker)
└── requirements.txt            # Dépendances complètes (entraînement inclus)
```

## Notes

- **`data/`, `models/` et `memoire/`** sont exclus du dépôt Git (`data/` pèse
  plusieurs Go, `models/` ~8 Go) et exclus du contexte de build Docker
  (`.dockerignore`). Ils sont montés à l'exécution.
- La sélection du modèle se fait automatiquement dans `api/main.py` : le plus
  récent des trois (`barthez-finetuned-v2` → `barthez-finetuned` → `barthez`) qui
  contient des poids valides (`model.safetensors` ou `pytorch_model.bin`).
- Le résumé est borné à **256 nouveaux tokens** maximum ; l'entrée est tronquée à
  **1024 tokens** (capacité du tokeniseur BARThez).
- Taille maximale d'upload : **10 Mo** par fichier, **5 Mo** par page web
  extraite.
