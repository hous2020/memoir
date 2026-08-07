"""
Fine-tuning BARThez sur corpus francais combines (MLSUM + XL-Sum + OrangeSum optionnel).

Variables d'environnement supportees:
  MODEL_PATH      : chemin du modele (local ou HF id, defaut "moussaKam/barthez")
  OUTPUT_DIR      : ou sauvegarder le modele fine-tune
  TRAIN_SAMPLES   : exemples d'entrainement par dataset (0 = corpus complet)
  EVAL_SAMPLES    : exemples de validation (defaut 2000)
  NUM_EPOCHS      : nombre d'epoques (defaut 2)
  EXTRA_DATASETS  : datasets supplementaires separes par virgule
                    valeurs possibles : orangesum, xlsum  (defaut : "xlsum")
                    mettre "" pour desactiver
"""

import os
import re
import glob
import shutil
import logging
import torch
import numpy as np
from datasets import load_dataset, concatenate_datasets, enable_progress_bar
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
    GenerationConfig,
    logging as hf_logging,
)
from transformers.trainer_utils import get_last_checkpoint

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
enable_progress_bar()

import sys as _sys
# Force l'affichage immediat dans Jupyter (pas de mise en tampon)
_sys.stdout.reconfigure(line_buffering=True) if hasattr(_sys.stdout, "reconfigure") else None

hf_logging.set_verbosity_info()
logging.basicConfig(
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# PyTorch 2.6+ : autoriser les types numpy dans les checkpoints anciens
try:
    import numpy.dtypes as _np_dtypes
    _safe_globals = [np.core.multiarray._reconstruct, np.ndarray, np.dtype]
    _safe_globals += [v for v in vars(_np_dtypes).values() if isinstance(v, type)]
    torch.serialization.add_safe_globals(_safe_globals)
except (AttributeError, ImportError):
    pass

def _load_dataset_safe(path, *args, **kwargs):
    """load_dataset avec nettoyage automatique du cache incomplet (.incomplete dirs)."""
    try:
        return load_dataset(path, *args, **kwargs)
    except FileNotFoundError as exc:
        if ".incomplete" not in str(exc):
            raise
        # Cache corrompu par une interruption precedente : supprimer les .incomplete
        _cache_root = os.environ.get(
            "HF_DATASETS_CACHE",
            os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "datasets"),
        )
        _removed = 0
        for _d in glob.glob(os.path.join(_cache_root, "**", "*.incomplete"), recursive=True):
            if os.path.isdir(_d):
                shutil.rmtree(_d)
                _removed += 1
        print(f"  Cache incomplet nettoye ({_removed} dossier(s)) → nouveau telechargement...")
        return load_dataset(path, *args, download_mode="force_redownload", **kwargs)


# datasets>=3.0.0 bloque les scripts .py des datasets HuggingFace (mlsum.py → RuntimeError).
# Ordre de priorité : (1) Parquet local → (2) Arrow local → (3) HF Hub Parquet.
def _load_mlsum(splits=("train", "validation")):
    """Charge MLSUM : fichiers locaux d'abord, HF Hub ensuite."""
    from datasets import load_from_disk, DatasetDict

    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _local_parquet = os.path.join(_root, "data", "mlsum_parquet", "fr")
    _local_arrow   = os.path.join(_root, "data", "mlsum")

    # ── 1. Parquet local ─────────────────────────────────────────────────────
    if os.path.isdir(_local_parquet):
        print(f"  MLSUM : Parquet local detecte ({_local_parquet})", flush=True)
        try:
            _data_files = {}
            for sp in splits:
                _files = glob.glob(os.path.join(_local_parquet, sp, "*.parquet"))
                if _files:
                    _data_files[sp] = sorted(_files)
            if set(_data_files.keys()) == set(splits):
                ds = _load_dataset_safe("parquet", data_files=_data_files)
                print(f"  MLSUM OK (Parquet local, {sum(len(v) for v in _data_files.values())} fichier(s))", flush=True)
                return ds
            else:
                print(f"  Parquet local incomplet : {set(_data_files.keys())} vs {set(splits)}", flush=True)
        except Exception as exc:
            print(f"  Parquet local echec : {exc}", flush=True)

    # ── 2. Arrow local (load_from_disk) ──────────────────────────────────────
    if os.path.isdir(_local_arrow) and os.path.isfile(os.path.join(_local_arrow, "dataset_dict.json")):
        print(f"  MLSUM : Arrow local detecte ({_local_arrow})", flush=True)
        try:
            _ds_full = load_from_disk(_local_arrow)
            _ds = DatasetDict({sp: _ds_full[sp] for sp in splits if sp in _ds_full})
            if set(_ds.keys()) == set(splits):
                print(f"  MLSUM OK (Arrow local, train={len(_ds['train']):,})", flush=True)
                return _ds
            else:
                print(f"  Arrow local incomplet : splits disponibles = {list(_ds_full.keys())}", flush=True)
        except Exception as exc:
            print(f"  Arrow local echec : {exc}", flush=True)

    # ── 3. HF Hub (Parquet uniquement, pas de scripts Python) ────────────────
    _token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    _kw = {"token": _token} if _token else {}

    _parquet_paths = [
        "hf://datasets/reciTAL/mlsum@refs~convert~parquet/fr",
        "hf://datasets/reciTAL/mlsum/data/fr",
        "hf://datasets/reciTAL/mlsum/fr",
    ]

    for base in _parquet_paths:
        print(f"  MLSUM HF Hub essai : {base}", flush=True)
        try:
            ds = _load_dataset_safe("parquet",
                data_files={sp: f"{base}/{sp}-*.parquet" for sp in splits}, **_kw)
            print(f"  MLSUM OK (HF Hub : {base})", flush=True)
            return ds
        except Exception as exc:
            print(f"  MLSUM HF Hub echec : {exc}", flush=True)

    raise RuntimeError(
        "Impossible de charger MLSUM.\n"
        f"  Parquet local attendu dans : {_local_parquet}/train/*.parquet\n"
        f"  Arrow local attendu dans   : {_local_arrow}/\n"
        "  HF Hub : aucun fichier Parquet accessible."
    )


# Catalogue : chemins Parquet par ordre de priorite (pas de scripts Python)
_EXTRA_CATALOG = {
    "orangesum": {
        "col_text": "text", "col_summary": "summary",
        "parquet_paths": [
            {"train": "hf://datasets/orange_sum/data/abstract/train-*.parquet",
             "validation": "hf://datasets/orange_sum/data/abstract/validation-*.parquet"},
            {"train": "hf://datasets/orange_sum@refs~convert~parquet/abstract/train-*.parquet",
             "validation": "hf://datasets/orange_sum@refs~convert~parquet/abstract/validation-*.parquet"},
        ],
    },
    "xlsum": {
        "col_text": "text", "col_summary": "summary",
        "parquet_paths": [
            {"train": "hf://datasets/csebuetnlp/xlsum/data/french/train-*.parquet",
             "validation": "hf://datasets/csebuetnlp/xlsum/data/french/validation-*.parquet"},
            {"train": "hf://datasets/csebuetnlp/xlsum/french/train-*.parquet",
             "validation": "hf://datasets/csebuetnlp/xlsum/french/validation-*.parquet"},
            {"train": "hf://datasets/csebuetnlp/xlsum@refs~convert~parquet/french/train-*.parquet",
             "validation": "hf://datasets/csebuetnlp/xlsum@refs~convert~parquet/french/validation-*.parquet"},
        ],
    },
}


def _load_extra(name):
    """Charge un dataset via Parquet uniquement — pas de scripts Python."""
    if name not in _EXTRA_CATALOG:
        print(f"  [WARN] Dataset inconnu : '{name}' — ignore.")
        return None, None

    cfg = _EXTRA_CATALOG[name]
    col_text, col_summary = cfg["col_text"], cfg["col_summary"]
    _token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    _kw = {"token": _token} if _token else {}
    print(f"  Chargement {name}...", flush=True)

    ds = None
    for paths in cfg["parquet_paths"]:
        first_path = list(paths.values())[0]
        print(f"    essai : {first_path}", flush=True)
        try:
            ds = _load_dataset_safe("parquet", data_files=paths, **_kw)
            print(f"    OK", flush=True)
            break
        except Exception as exc:
            print(f"    echec : {exc}", flush=True)

    if ds is None:
        print(f"  [WARN] '{name}' ignore — aucun fichier Parquet accessible.", flush=True)
        return None, None

    try:
        def _rename(batch):
            return {"text": batch[col_text], "summary": batch[col_summary]}
        if col_text not in ds["train"].column_names:
            col_text, col_summary = ds["train"].column_names[:2]
            print(f"  Colonnes detectees : text='{col_text}' summary='{col_summary}'")
        train = ds["train"].map(_rename, batched=True, num_proc=1,
                                remove_columns=ds["train"].column_names)
        val   = ds["validation"].map(_rename, batched=True, num_proc=1,
                                     remove_columns=ds["validation"].column_names)
        print(f"    train={len(train):,} | val={len(val):,}")
        return train, val
    except Exception as exc:
        print(f"  [WARN] Erreur normalisation '{name}' : {exc}")
        return None, None


# Patterns de boilerplate journalistique appris depuis MLSUM (Le Monde/Le Figaro).
# Les résumés qui contiennent ces motifs sont exclus de la phase 2 d'entraînement.
_BOILERPLATE_RE = re.compile(
    r"https?://"                  # URLs
    r"|www\."                     # domaines web
    r"|\.fr/"                     # chemins French
    r"|[Dd]écryptage"             # rubrique Le Monde
    r"|Le Monde\.fr"              # attribution source
    r"|[Aa]ctualité\s+du\s+jour"  # formule générique
    r"|informations principales"  # formule générique
    r"|[Ee]n bref\s*:"            # chapeau court
    r"|[Tt]out\s+savoir\s+sur",   # accroche générique
    re.IGNORECASE,
)

def _is_faithful_summary(summary: str, min_len: int = 15, max_len: int = 200) -> bool:
    """True si le résumé ne contient pas de boilerplate et a une longueur raisonnable."""
    if len(summary.split()) < min_len or len(summary.split()) > max_len:
        return False
    return not _BOILERPLATE_RE.search(summary)


def preprocess_function(examples, tokenizer, max_target_length=100):
    model_inputs = tokenizer(
        examples["text"],
        max_length=1024,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=examples["summary"],
        max_length=max_target_length,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def fine_tune():
    # === Configuration via variables d'environnement ====================
    # Priorité : modèle fine-tuné local → modèle de base local → HF Hub
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _default_model = (
        os.path.join(_root, "models", "barthez-finetuned")
        if os.path.isdir(os.path.join(_root, "models", "barthez-finetuned"))
        else os.path.join(_root, "models", "barthez")
        if os.path.isdir(os.path.join(_root, "models", "barthez"))
        else "moussaKam/barthez"
    )
    MODEL_PATH         = os.environ.get("MODEL_PATH", _default_model)
    OUTPUT_DIR         = os.environ.get("OUTPUT_DIR",         "./models/barthez-finetuned-v2")
    TRAIN_SAMPLES      = int(os.environ.get("TRAIN_SAMPLES",  "0"))
    EVAL_SAMPLES       = int(os.environ.get("EVAL_SAMPLES",   "2000"))
    NUM_EPOCHS         = float(os.environ.get("NUM_EPOCHS",   "2"))
    EXTRA_DATASETS     = os.environ.get("EXTRA_DATASETS",     "xlsum")
    LEARNING_RATE      = float(os.environ.get("LEARNING_RATE","5e-6"))
    MAX_TARGET_LENGTH  = int(os.environ.get("MAX_TARGET_LENGTH", "100"))
    FILTER_BOILERPLATE      = os.environ.get("FILTER_BOILERPLATE", "1") == "1"
    USE_SDPA                = os.environ.get("USE_SDPA",           "1") == "1"
    NEFTUNE_NOISE           = float(os.environ.get("NEFTUNE_NOISE","5"))
    EARLY_STOPPING_PATIENCE = int(os.environ.get("EARLY_STOPPING_PATIENCE", "5"))

    # Precision : bf16 si le GPU le supporte (Ampere : A10G, A100, RTX 30xx+),
    # fp16 sinon (T4, V100). bf16 est plus stable numeriquement pour la generation.
    _cuda  = torch.cuda.is_available()
    _bf16  = _cuda and torch.cuda.is_bf16_supported()
    _fp16  = _cuda and not _bf16
    _attn  = "sdpa" if (USE_SDPA and _cuda) else "eager"

    print("=" * 60)
    print("Configuration du fine-tuning")
    print("=" * 60)
    print(f"  MODEL_PATH         = {MODEL_PATH}")
    print(f"  OUTPUT_DIR         = {OUTPUT_DIR}")
    print(f"  TRAIN_SAMPLES      = {TRAIN_SAMPLES if TRAIN_SAMPLES > 0 else 'corpus complet'}")
    print(f"  EVAL_SAMPLES       = {EVAL_SAMPLES}")
    print(f"  NUM_EPOCHS         = {NUM_EPOCHS}")
    print(f"  LEARNING_RATE      = {LEARNING_RATE}")
    print(f"  MAX_TARGET_LENGTH  = {MAX_TARGET_LENGTH}")
    print(f"  FILTER_BOILERPLATE      = {FILTER_BOILERPLATE}")
    print(f"  EXTRA_DATASETS          = {EXTRA_DATASETS if EXTRA_DATASETS else '(aucun)'}")
    print(f"  EARLY_STOPPING_PATIENCE = {EARLY_STOPPING_PATIENCE}")
    print(f"  GPU                = {torch.cuda.get_device_name(0) if _cuda else 'CPU'}")
    print(f"  Precision          = {'bf16' if _bf16 else 'fp16' if _fp16 else 'fp32'}")
    print(f"  Attention          = {_attn}")
    print(f"  NEFTune alpha      = {NEFTUNE_NOISE}")
    print("=" * 60)

    # === 1. Tokenizer ===================================================
    print("\n[1/7] Chargement du tokenizer BARThez...")
    # Si MODEL_PATH est le dossier d'entraînement interrompu, il contient des sous-dossiers
    # checkpoint-XXXX/ mais pas les fichiers tokenizer à la racine (sauvegardés seulement
    # en fin d'entraînement). Dans ce cas on charge depuis le hub.
    _tok_files = ["tokenizer.json", "tokenizer_config.json", "sentencepiece.bpe.model"]
    _has_tokenizer = os.path.isdir(MODEL_PATH) and any(
        os.path.exists(os.path.join(MODEL_PATH, f)) for f in _tok_files
    )
    _tokenizer_source = MODEL_PATH if _has_tokenizer else "moussaKam/barthez"
    if _tokenizer_source != MODEL_PATH:
        print(f"  MODEL_PATH sans tokenizer → chargement depuis HuggingFace Hub")
    try:
        tokenizer = AutoTokenizer.from_pretrained(_tokenizer_source, trust_remote_code=True)
    except (TypeError, OSError, EnvironmentError):
        # OSError/EnvironmentError : dossier local sans fichiers tokenizer valides.
        # TypeError : tokenizers>=0.21 a change l'API de Unigram() — BarthezTokenizer
        # (le tokenizer lent) passe un dict alors que la nouvelle API attend une liste
        # de tuples. On tente d'abord AutoTokenizer depuis le Hub, puis BarthezTokenizerFast
        # si le tokenizer lent echoue encore.
        print("  Fallback tokenizer : moussaKam/barthez (depuis HuggingFace)")
        try:
            tokenizer = AutoTokenizer.from_pretrained("moussaKam/barthez", trust_remote_code=True)
        except TypeError:
            print("  BarthezTokenizer incompatible (tokenizers>=0.21) → BarthezTokenizerFast")
            from transformers import BarthezTokenizerFast
            tokenizer = BarthezTokenizerFast.from_pretrained("moussaKam/barthez")
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = 1
    if tokenizer.bos_token_id is None: tokenizer.bos_token_id = 0
    if tokenizer.eos_token_id is None: tokenizer.eos_token_id = 2
    tokenizer.model_max_length = 1024
    print(f"  pad={tokenizer.pad_token_id} bos={tokenizer.bos_token_id} eos={tokenizer.eos_token_id}")

    # === 2. Modele (reprise depuis checkpoint si dispo) =================
    print("\n[2/7] Chargement du modele...")
    model_source = MODEL_PATH
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
        if last_checkpoint:
            model_source = last_checkpoint
            print(f"  Reprise depuis : {last_checkpoint}")

    # Si model_source est un dossier local sans poids (dossier vide, interruption avant
    # la sauvegarde finale), on repart du modele de base depuis le hub.
    # Note : config.json peut exister sans poids — on verifie uniquement les fichiers de poids.
    _weight_files = ["pytorch_model.bin", "model.safetensors"]
    if os.path.isdir(model_source) and not any(
        os.path.exists(os.path.join(model_source, f)) for f in _weight_files
    ):
        _base_local = os.path.join(_root, "models", "barthez")
        _base = _base_local if os.path.isdir(_base_local) else "moussaKam/barthez"
        print(f"  '{model_source}' sans poids → modele de base : {_base}")
        model_source = _base
        last_checkpoint = None
    else:
        if not last_checkpoint:
            print(f"  Modele de base : {model_source}")

    # attn_implementation="sdpa" utilise torch.nn.functional.scaled_dot_product_attention
    # (PyTorch 2.x, natif) : pas d'installation supplementaire, ~15 % plus rapide que eager.
    _local_only = os.path.isdir(model_source)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_source,
        ignore_mismatched_sizes=True,
        trust_remote_code=True,
        attn_implementation=_attn,
        local_files_only=_local_only,
    )
    model.config.use_cache           = False
    model.config.tie_word_embeddings = True
    model.tie_weights()
    model.config.pad_token_id           = tokenizer.pad_token_id
    model.config.bos_token_id           = tokenizer.bos_token_id
    model.config.eos_token_id           = tokenizer.eos_token_id
    model.config.decoder_start_token_id = tokenizer.eos_token_id

    # === 3. Telechargement des corpus ===================================
    # datasets>=3.0.0 bloque les scripts .py → MLSUM charge depuis Parquet.
    datasets_list = ["MLSUM"] + [n.strip() for n in EXTRA_DATASETS.split(",") if n.strip()] if EXTRA_DATASETS else ["MLSUM"]
    print(f"\n[3/7] Telechargement des corpus : {', '.join(datasets_list)}...")

    ds_mlsum      = _load_mlsum(splits=("train", "validation"))
    train_dataset = ds_mlsum["train"].select_columns(["text", "summary"])
    eval_dataset  = ds_mlsum["validation"].select_columns(["text", "summary"])
    print(f"  MLSUM      : train={len(train_dataset):,} | val={len(eval_dataset):,}")

    # === 3b. Datasets supplementaires ==================================
    if EXTRA_DATASETS:
        extra_trains, extra_evals = [], []
        for name in [n.strip() for n in EXTRA_DATASETS.split(",") if n.strip()]:
            t, v = _load_extra(name)
            if t is not None:
                extra_trains.append(t)
                extra_evals.append(v)
        if extra_trains:
            train_dataset = concatenate_datasets([train_dataset] + extra_trains).shuffle(seed=42)
            eval_dataset  = concatenate_datasets([eval_dataset]  + extra_evals).shuffle(seed=42)
            print(f"  Total combine : train={len(train_dataset):,} | val={len(eval_dataset):,}")

    # === 4. Filtrage boilerplate (phase 2 anti-hallucination) ================
    if FILTER_BOILERPLATE:
        n_before = len(train_dataset)
        train_dataset = train_dataset.filter(
            lambda x: _is_faithful_summary(x["summary"]),
            desc="Filtrage boilerplate train",
        )
        n_removed = n_before - len(train_dataset)
        print(f"  Filtrage : {n_removed:,} resumés boilerplate retires ({n_removed/n_before*100:.1f}%)")
        print(f"  Dataset filtre   : {len(train_dataset):,} exemples")

    # === 5. Sous-echantillonnage =========================================
    if TRAIN_SAMPLES > 0 and TRAIN_SAMPLES < len(train_dataset):
        train_dataset = train_dataset.shuffle(seed=42).select(range(TRAIN_SAMPLES))
        print(f"  Sous-echantillonne train : {len(train_dataset):,} exemples")
    if EVAL_SAMPLES > 0 and EVAL_SAMPLES < len(eval_dataset):
        eval_dataset = eval_dataset.shuffle(seed=42).select(range(EVAL_SAMPLES))
        print(f"  Sous-echantillonne val   : {len(eval_dataset):,} exemples")

    # === 6a. Tokenisation ===============================================
    print("\n[4/7] Tokenisation du dataset...")
    tokenized_train = train_dataset.map(
        preprocess_function, batched=True, batch_size=512,
        remove_columns=["text", "summary"],
        num_proc=1,
        fn_kwargs={"tokenizer": tokenizer, "max_target_length": MAX_TARGET_LENGTH},
        desc="Tokenisation train",
    )
    tokenized_eval = eval_dataset.map(
        preprocess_function, batched=True, batch_size=512,
        remove_columns=["text", "summary"],
        num_proc=1,
        fn_kwargs={"tokenizer": tokenizer, "max_target_length": MAX_TARGET_LENGTH},
        desc="Tokenisation val",
    )

    # === 6b. Arguments d'entrainement ===================================
    print("\n[5/7] Configuration de l'entrainement...")
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, pad_to_multiple_of=8
    )

    batch_size      = 4
    grad_accum      = 4
    effective_batch = batch_size * grad_accum
    total_steps     = (len(tokenized_train) * NUM_EPOCHS) / effective_batch
    # Optimizer : adamw_torch_fused fusionne les operations CUDA → ~10 % plus rapide.
    # Fallback sur adamw_torch si PyTorch < 2.0 ou pas de CUDA.
    _optim = "adamw_torch_fused" if _cuda else "adamw_torch"
    print(f"  Steps prevus   : ~{int(total_steps):,}")
    print(f"  Batch effectif : {effective_batch}")
    print(f"  Optimizer      : {_optim}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,

        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=5,

        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        max_grad_norm=1.0,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",

        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=NUM_EPOCHS,

        bf16=_bf16,                          # bf16 sur Ampere+ (plus stable que fp16)
        fp16=_fp16,                          # fp16 sur GPU sans bf16 (T4, V100)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # pratique PyTorch 2.x
        predict_with_generate=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=_cuda,         # transfert CPU→GPU asynchrone

        optim=_optim,
        neftune_noise_alpha=NEFTUNE_NOISE,   # regularisation NEFTune (bruit embeddings)

        logging_steps=50,
        logging_first_step=True,
        log_level="info",
        report_to="none",
        push_to_hub=False,
    )

    # === 7. Entrainement ================================================
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    print("\n[6/7] Debut du fine-tuning...")
    print("=" * 60)
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # === 8. Sauvegarde ==================================================
    print("\n[7/7] Sauvegarde du modele final...")
    model.tie_weights()
    trainer.save_model(OUTPUT_DIR)   # ecrit model.safetensors (+ config.json, tokenizer si absent)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Source unique de verite pour les parametres de generation.
    # inference.py et api/main.py chargent ce fichier via GenerationConfig.from_pretrained().
    # Valeurs alignees sur la configuration optimisee en production.
    GenerationConfig(
        num_beams=4,
        do_sample=False,
        max_new_tokens=128,
        min_new_tokens=25,
        no_repeat_ngram_size=3,
        encoder_no_repeat_ngram_size=0,     # 0 = autoriser la copie depuis l'entree (fidelite)
        repetition_penalty=1.3,
        length_penalty=1.0,
        early_stopping=True,
        forced_eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.eos_token_id,
    ).save_pretrained(OUTPUT_DIR)

    print(f"Modele sauvegarde dans : {OUTPUT_DIR}")
    print("Fine-tuning termine avec succes.")


if __name__ == "__main__":
    fine_tune()
