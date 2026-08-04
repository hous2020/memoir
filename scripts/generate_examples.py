"""Génère de vrais résumés sur des articles MLSUM test pour le mémoire.
Sortie UTF-8 propre dans examples_out.txt : titre, article (extrait), référence, résumé généré.
"""
import os, glob, json, sys
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "barthez-finetuned")

print("Chargement modele...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, local_files_only=True)
model.config.use_cache = True
model.eval()
gen = GenerationConfig.from_pretrained(MODEL)

test_files = sorted(glob.glob(os.path.join(ROOT, "data", "mlsum_parquet", "fr", "test", "*.parquet")))
ds = load_dataset("parquet", data_files={"test": test_files}, split="test")
ds = ds.shuffle(seed=7).select(range(12))  # 12 articles varies

out = open(os.path.join(ROOT, "examples_out.txt"), "w", encoding="utf-8")
for i, ex in enumerate(ds):
    inp = tok(ex["text"], max_length=1024, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(inp["input_ids"], attention_mask=inp["attention_mask"], generation_config=gen)
    summ = tok.decode(ids[0], skip_special_tokens=True)
    out.write(f"===== EXEMPLE {i+1} =====\n")
    out.write(f"TITRE: {ex.get('title','')}\n")
    out.write(f"ARTICLE (600c): {ex['text'][:600]}\n")
    out.write(f"REFERENCE: {ex['summary']}\n")
    out.write(f"GENERE: {summ}\n\n")
    out.flush()
    print(f"  exemple {i+1}/12 ok", flush=True)
out.close()
print("Termine -> examples_out.txt", flush=True)
