"""
Evaluation du modele BARThez fine-tune sur MLSUM (francais).

Charge le jeu de test directement depuis HuggingFace Hub.
Compatible Google Colab gratuit.

Variables d'environnement:
  MODEL_PATH      : chemin du modele fine-tune (defaut "./models/barthez-finetuned")
  BASELINE_PATH   : modele de base pour comparaison (defaut "moussaKam/barthez")
  SAMPLE_SIZE     : nombre d'exemples a evaluer (defaut 1000)
  COMPARE_BASE    : "1" pour comparer modele fine-tune vs base (defaut "0")
"""

import copy
import os
import sys
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig
import evaluate
import glob as _glob
from summa.summarizer import summarize as textrank_summarize
from huggingface_hub import list_repo_files, hf_hub_download

def _load_mlsum_split(split="test"):
    """Charge un split MLSUM : local d'abord, HF Hub (streaming) ensuite."""
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Parquet local
    for _subdir in ("mlsum_parquet", "mlsum_parquet_hf"):
        _local = os.path.join(_root, "data", _subdir, "fr", split)
        _files = sorted(_glob.glob(os.path.join(_local, "*.parquet")))
        if _files:
            print(f"  MLSUM test local ({_subdir}, {len(_files)} fichier(s))")
            return load_dataset("parquet", data_files={split: _files}, split=split)

    # 2. Arrow local
    _arrow = os.path.join(_root, "data", "mlsum")
    if os.path.isfile(os.path.join(_arrow, "dataset_dict.json")):
        from datasets import load_from_disk
        ds = load_from_disk(_arrow)
        if split in ds:
            print(f"  MLSUM test Arrow local")
            return ds[split]

    # 3. HF Hub Parquet direct
    from huggingface_hub import hf_hub_download
    import glob as _g
    _tmpdir = os.path.join(_root, "data", "mlsum_parquet_hf")
    os.makedirs(_tmpdir, exist_ok=True)
    _fr_files = list_repo_files("reciTAL/mlsum", repo_type="dataset", revision="refs/convert/parquet")
    _fr_files = [f for f in _fr_files if f.startswith(f"fr/{split}/")]
    _local_paths = []
    for _f in _fr_files:
        _local = hf_hub_download(
            repo_id="reciTAL/mlsum", filename=_f, repo_type="dataset",
            revision="refs/convert/parquet", local_dir=_tmpdir,
            local_dir_use_symlinks=False
        )
        _local_paths.append(_local)
    if _local_paths:
        print(f"  MLSUM {split} local (HF download, {len(_local_paths)} fichier(s))")
        return load_dataset("parquet", data_files={split: _local_paths}, split=split)

    raise RuntimeError("Impossible de charger MLSUM.")


def compute_extractiveness(predictions, references):
    """Calcule le taux de n-grammes copies (3-grammes) pour mesurer l'extractivite."""
    def get_ngrams(text, n=3):
        words = text.lower().split()
        return set(tuple(words[i:i+n]) for i in range(max(1, len(words)-n+1)))
    
    scores = []
    for pred, ref in zip(predictions, references):
        pred_ngrams = get_ngrams(pred)
        ref_ngrams = get_ngrams(ref)
        if not pred_ngrams:
            scores.append(0.0)
        else:
            overlap = len(pred_ngrams.intersection(ref_ngrams))
            scores.append(overlap / len(pred_ngrams))
    return np.mean(scores) if scores else 0.0


def _evaluate_seed_worker(args):
    seed, model_path, sample_size, label, gen_cfg_dict = args
    import os, sys, gc, json
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig
    import evaluate

    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(model_path) and not model_path.startswith("google/"):
        model_path = os.path.join(_root, "models", os.path.basename(model_path))

    device = "cpu"
    torch.set_num_threads(1)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    gen_cfg = GenerationConfig(**gen_cfg_dict)

    dataset = _load_mlsum_split("test")
    shuffled = dataset.shuffle(seed=seed).select(range(min(sample_size, len(dataset))))

    predictions = []
    references = []
    rouge = evaluate.load("rouge")

    for i, example in enumerate(shuffled):
        inputs = tokenizer(example["text"], max_length=1024, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            summary_ids = model.generate(inputs["input_ids"], generation_config=gen_cfg)
        pred = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        predictions.append(pred)
        references.append(example["summary"])
        del inputs, summary_ids
        if i % 10 == 0:
            gc.collect()
        if (i + 1) % 100 == 0:
            print(f"  [{label}, seed={seed}] {i + 1}/{sample_size}")
            sys.stdout.flush()

    rouge_results = rouge.compute(predictions=predictions, references=references)
    extr = compute_extractiveness(predictions, references)

    result = {
        "seed": seed,
        "rouge1": rouge_results["rouge1"],
        "rouge2": rouge_results["rouge2"],
        "rougeL": rouge_results["rougeL"],
        "bertscore_f1": None,
        "extractiveness": extr,
    }

    with open(f"checkpoint_{label.replace(' ', '_')}_seed{seed}.json", "w", encoding="utf-8") as _f:
        json.dump({"seeds_completed": [seed], "per_seed": [result]}, _f, indent=2, ensure_ascii=False)

    del model
    gc.collect()
    return result


def evaluate_model(model_path, tokenizer, dataset, device, sample_size, num_seeds=3, label="modele"):
    print(f"\nEvaluation en parallele ({num_seeds} graines) : {model_path}")
    sys.stdout.flush()

    try:
        gen_cfg = GenerationConfig.from_pretrained(model_path)
    except Exception:
        gen_cfg = GenerationConfig(
            num_beams=4, max_new_tokens=128, min_new_tokens=25,
            length_penalty=1.0, repetition_penalty=1.5,
            no_repeat_ngram_size=4, encoder_no_repeat_ngram_size=3,
            early_stopping=True,
        )
    gen_cfg = copy.deepcopy(gen_cfg)
    gen_cfg.min_new_tokens = 25
    gen_cfg.num_beams = 4
    gen_cfg.max_new_tokens = 128
    gen_cfg.early_stopping = True

    seeds = [42, 43, 44][:num_seeds]

    from multiprocessing import Pool, cpu_count
    n_workers = min(num_seeds, cpu_count())
    print(f"  Parallelisation sur {n_workers} coeurs...")
    sys.stdout.flush()

    worker_args = [(seed, model_path, sample_size, label, gen_cfg.to_dict()) for seed in seeds]

    with Pool(processes=n_workers) as pool:
        all_results = pool.map(_evaluate_seed_worker, worker_args)

    agg = {}
    for key in ["rouge1", "rouge2", "rougeL", "extractiveness"]:
        vals = [r[key] for r in all_results if r[key] is not None]
        agg[f"{key}_mean"] = np.mean(vals)
        agg[f"{key}_std"] = np.std(vals)
        agg[f"{key}_vals"] = [float(v) for v in vals]

    return agg, None, None


def evaluate_baselines(dataset, sample_size):
    print("\nCalcul des baselines (TextRank, Lead-3)...")
    test_samples = dataset.shuffle(seed=42).select(range(min(sample_size, len(dataset))))
    
    rouge = evaluate.load("rouge")
    
    tr_preds, lead_preds, refs = [], [], []
    for example in test_samples:
        text = example["text"]
        refs.append(example["summary"])
        
        # TextRank
        try:
            tr = textrank_summarize(text, ratio=0.2, language='french')
            if not tr: tr = text[:200]
        except:
            tr = text[:200]
        tr_preds.append(tr)
        
        # Lead-3
        sentences = text.split('.')
        lead = '.'.join(sentences[:3]).strip() + '.' if len(sentences) >= 3 else text
        lead_preds.append(lead)
        
    tr_rouge = rouge.compute(predictions=tr_preds, references=refs)
    lead_rouge = rouge.compute(predictions=lead_preds, references=refs)
    
    tr_extr = compute_extractiveness(tr_preds, refs)
    lead_extr = compute_extractiveness(lead_preds, refs)
    
    return {
        "TextRank": {"rouge1": tr_rouge["rouge1"], "rouge2": tr_rouge["rouge2"], "rougeL": tr_rouge["rougeL"], "extractiveness": tr_extr},
        "Lead-3": {"rouge1": lead_rouge["rouge1"], "rouge2": lead_rouge["rouge2"], "rougeL": lead_rouge["rougeL"], "extractiveness": lead_extr}
    }


def print_results_agg(results, label="Modele"):
    def _fmt(m, s): return f"{m:.4f} (±{s:.4f})"
    print(f"\n--- {label} ---")
    print(f"  ROUGE-1            : {_fmt(results['rouge1_mean'], results['rouge1_std'])}")
    print(f"  ROUGE-2            : {_fmt(results['rouge2_mean'], results['rouge2_std'])}")
    print(f"  ROUGE-L            : {_fmt(results['rougeL_mean'], results['rougeL_std'])}")
    print(f"  Extractiveness (3g): {_fmt(results['extractiveness_mean'], results['extractiveness_std'])}")

def print_baseline(results, label):
    def _fmt(v): return f"{v:.4f}"
    print(f"\n--- Baseline: {label} ---")
    print(f"  ROUGE-1            : {_fmt(results['rouge1'])}")
    print(f"  ROUGE-2            : {_fmt(results['rouge2'])}")
    print(f"  ROUGE-L            : {_fmt(results['rougeL'])}")
    print(f"  Extractiveness (3g): {_fmt(results['extractiveness'])}")

def save_results_json(results, path):
    import json
    serializable = {}
    for k, v in results.items():
        if isinstance(v, (np.floating,)):
            serializable[k] = float(v)
        elif isinstance(v, (np.integer,)):
            serializable[k] = int(v)
        else:
            serializable[k] = v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

def run_evaluation():
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH    = os.environ.get("MODEL_PATH",    os.path.join(_root, "models", "barthez-finetuned"))
    _base_default = os.path.join(_root, "models", "barthez") if os.path.isdir(os.path.join(_root, "models", "barthez")) else "moussaKam/barthez"
    BASELINE_PATH = os.environ.get("BASELINE_PATH", _base_default)
    SAMPLE_SIZE   = int(os.environ.get("SAMPLE_SIZE", "1000"))
    COMPARE_BASE  = os.environ.get("COMPARE_BASE", "0") == "1"
    EXTRA_MODELS  = [m.strip() for m in os.environ.get("EXTRA_MODELS", "").split(",") if m.strip()]

    if not os.path.exists(MODEL_PATH):
        print(f"Modele local introuvable ({MODEL_PATH}), bascule sur {BASELINE_PATH}")
        MODEL_PATH = BASELINE_PATH

    print("=" * 60)
    print("Evaluation etendue du modele de resume (min_new_tokens=25)")
    print(f"Echantillon: {SAMPLE_SIZE} articles, 3 graines")
    print(f"GPU: {torch.cuda.is_available()}")
    print("=" * 60)
    import sys; sys.stdout.flush()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print("\nTelechargement du jeu de test MLSUM (Parquet)...")
    sys.stdout.flush()
    dataset = _load_mlsum_split("test")

    finetuned_results, preds_ft, refs = evaluate_model(
        MODEL_PATH, tokenizer, dataset, device, SAMPLE_SIZE, num_seeds=3, label="fine-tune"
    )
    save_results_json(finetuned_results, "results_finetuned.json")
    print("[SAUVEGARDE] results_finetuned.json ecrit")
    sys.stdout.flush()

    base_results = None
    if COMPARE_BASE and MODEL_PATH != BASELINE_PATH:
        base_results, _, _ = evaluate_model(
            BASELINE_PATH, tokenizer, dataset, device, SAMPLE_SIZE, num_seeds=3, label="base"
        )
        save_results_json(base_results, "results_base.json")
        print("[SAUVEGARDE] results_base.json ecrit")
        sys.stdout.flush()

    extra_results = {}
    for extra_model in EXTRA_MODELS:
        label_extra = extra_model.replace("/", "_")
        print(f"\n--- Evaluation du modele supplementaire : {extra_model} ---")
        sys.stdout.flush()
        try:
            extra_tokenizer = AutoTokenizer.from_pretrained(extra_model, trust_remote_code=True)
            extra_res, _, _ = evaluate_model(
                extra_model, extra_tokenizer, dataset, device, SAMPLE_SIZE, num_seeds=1, label=label_extra
            )
            extra_results[extra_model] = extra_res
            save_results_json(extra_res, f"results_{label_extra}.json")
            print(f"[SAUVEGARDE] results_{label_extra}.json ecrit")
        except Exception as e:
            print(f"[ERREUR] {extra_model} : {e}")
        sys.stdout.flush()

    print("\nCalcul des baselines...")
    sys.stdout.flush()
    baselines = evaluate_baselines(dataset, SAMPLE_SIZE)
    save_results_json(baselines, "results_baselines.json")
    print("[SAUVEGARDE] results_baselines.json ecrit")
    sys.stdout.flush()

    print("\n" + "=" * 60)
    print("RESULTATS FINAUX")
    print("=" * 60)
    sys.stdout.flush()
    
    print_results_agg(finetuned_results, "BARThez fine-tune (3 graines)")
    sys.stdout.flush()
    if base_results:
        print_results_agg(base_results, "BARThez base (3 graines)")
        sys.stdout.flush()
        
    print_baseline(baselines["TextRank"], "TextRank")
    sys.stdout.flush()
    print_baseline(baselines["Lead-3"], "Lead-3")
    sys.stdout.flush()

    for extra_model, extra_res in extra_results.items():
        print_results_agg(extra_res, f"{extra_model}")
        sys.stdout.flush()

    print("\n" + "=" * 60)
    print("Evaluation terminee avec succes.")
    print("=" * 60)

if __name__ == "__main__":
    run_evaluation()
