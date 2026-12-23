import asyncio
import copy
import io
import ipaddress
import logging
import os
import re
import socket
import unicodedata
from contextlib import asynccontextmanager
from urllib.parse import urljoin, urlparse

import torch
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from fastapi import Request
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig
import requests
from bs4 import BeautifulSoup
import pypdf
import docx

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO)
logger = logging.getLogger("synthex")

MAX_UPLOAD_BYTES   = 10 * 1024 * 1024   # 10 Mo par fichier uploadé
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024    # 5 Mo par page web extraite
MAX_REDIRECTIONS   = 5                  # nb max de redirections suivies par /extract-url
MAX_INPUT_CHARS    = 200_000            # taille max du texte soumis à /summarize
MAX_NEW_TOKENS_CAP = 256                # borne dure sur la longueur du résumé (en nouveaux tokens)
MODEL_INPUT_TOKENS = 1024               # nb de tokens réellement vus par BARThez (au-delà : tronqué)
MIN_SUMMARY_TOKENS = 20                 # plancher : un résumé exploitable fait au moins ~20 mots


# ---------------------------------------------------------------------------
# Modèles Pydantic
# ---------------------------------------------------------------------------

class RequeteArticle(BaseModel):
    text: str = Field(..., max_length=MAX_INPUT_CHARS)
    # Ratio de compression : longueur du résumé en proportion du texte d'entrée.
    # Prioritaire s'il est fourni ; sinon on retombe sur max_length/min_length.
    ratio: float | None = Field(None, ge=0.05, le=0.9)
    max_length: int = Field(100, ge=1, le=MAX_NEW_TOKENS_CAP)  # nb max de nouveaux tokens (fallback)
    min_length: int = Field(20, ge=1, le=MAX_NEW_TOKENS_CAP)   # nb min de nouveaux tokens (fallback)

class UrlRequest(BaseModel):
    url: str = Field(..., max_length=2048)


# ---------------------------------------------------------------------------
# Classes métiers (selon diagramme UML)
# ---------------------------------------------------------------------------

class ModeleBARThez:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.device = None
        self.gen_cfg = None

    def load(self):
        logger.info("Chargement du modèle depuis %s…", self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.tokenizer.pad_token_id = self.tokenizer.pad_token_id or 1
        self.tokenizer.bos_token_id = self.tokenizer.bos_token_id or 0
        self.tokenizer.eos_token_id = self.tokenizer.eos_token_id or 2
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path, trust_remote_code=True)
        self.model.config.use_cache = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        try:
            self.gen_cfg = GenerationConfig.from_pretrained(self.model_path)
        except Exception:
            self.gen_cfg = GenerationConfig()

    def encode_text(self, text: str, max_length: int = 1024):
        return self.tokenizer(
            text,
            max_length=max_length,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)

    def generate(self, input_ids, attention_mask, **kwargs):
        with torch.inference_mode():
            return self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                **kwargs
            )

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids[0], skip_special_tokens=True)


class ServiceDeResume:
    def __init__(self, modele: ModeleBARThez):
        self.modele = modele

    def generate_resume(self, text: str, max_length: int, min_length: int) -> str:
        inputs = self.modele.encode_text(text)
        gen_cfg = copy.deepcopy(self.modele.gen_cfg)
        min_tok = max(1, min_length)
        max_tok = max(min_tok, max_length)
        gen_cfg.max_new_tokens = max_tok
        gen_cfg.min_new_tokens = min_tok
        gen_cfg.early_stopping = gen_cfg.num_beams > 1
        gen_cfg.repetition_penalty = 1.3
        gen_cfg.no_repeat_ngram_size = 3
        gen_cfg.encoder_no_repeat_ngram_size = 0
        gen_cfg.length_penalty = 1.0

        summary_ids = self.modele.generate(
            inputs["input_ids"],
            inputs["attention_mask"],
            generation_config=gen_cfg
        )
        resume = self.modele.decode(summary_ids)
        return _filtrer_resume(text, resume)


# ---------------------------------------------------------------------------
# État global partagé entre handlers
# ---------------------------------------------------------------------------

_state: dict = {}
# Verrou : model.generate() n'est pas thread-safe sur le même objet modèle.
# Les requêtes concurrentes s'exécutent donc en séquence.
_generate_lock = asyncio.Lock()


def _select_model_path() -> str:
    """Choisit le meilleur modèle disponible, du plus récent au modèle de base."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidats = [
        os.path.join(base_dir, "models", "barthez-finetuned-v2"),
        os.path.join(base_dir, "models", "barthez-finetuned"),
        os.path.join(base_dir, "models", "barthez"),
    ]
    for chemin in candidats:
        # Un dossier de modèle valide contient ses poids (pas seulement des checkpoints)
        if any(os.path.exists(os.path.join(chemin, f))
               for f in ("model.safetensors", "pytorch_model.bin")):
            return chemin
    return candidats[-1]


# ---------------------------------------------------------------------------
# Lifespan : chargement/déchargement du modèle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = _select_model_path()
    modele = ModeleBARThez(model_path)
    modele.load()
    service = ServiceDeResume(modele)

    _state["modele"] = modele
    _state["service"] = service

    yield

    # Libération des ressources GPU si nécessaire
    _state.clear()


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

# Origines autorisées : surchargeables via la variable d'environnement
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

_raw_domains = os.getenv("ALLOWED_DOMAINS", "")
ALLOWED_DOMAINS = [d.strip().lower() for d in _raw_domains.split(",") if d.strip()]

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="API de Synthèse d'Articles (BARThez)", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,   # False requis quand allow_origins n'est pas ["*"]
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Points d'accès
# ---------------------------------------------------------------------------

def _nettoyer_texte(texte: str) -> str:
    """Nettoie le texte avant envoi au modèle : supprime les ellipses excessives
    et les suites de caractères répétitifs qui déstabilisent BARThez."""
    texte = re.sub(r'\.{2,}', '.', texte)            # … ou .... → .
    texte = re.sub(r'\s{2,}', ' ', texte)            # espaces multiples
    texte = re.sub(r'([^\w\s])\1{2,}', r'\1', texte)  # ponctuation répétée
    return texte.strip()

_STOPWORDS_FR = {
    "alors", "apres", "assez", "aussi", "autre", "avoir", "avec", "bien", "cela", "cette", "ceci", "comme",
    "dans", "debut", "depuis", "des", "donc", "dont", "elle", "elles", "encore", "ensuite", "entre", "etait",
    "etre", "fait", "faire", "fois", "fond", "hors", "leur", "leurs", "mais", "meme", "moins", "notre",
    "nous", "pour", "plus", "plusieurs", "parce", "parfois", "pendant", "peut", "peuvent", "quand", "que",
    "quel", "quelle", "quelles", "quels", "qui", "sans", "ses", "sont", "sous", "sur", "tandis", "toute",
    "toutes", "tout", "tous", "tres", "une", "un", "vers", "vous", "votre", "vos",
}

_MOIS_FR = {
    "janvier", "fevrier", "février", "mars", "avril", "mai", "juin", "juillet", "aout", "août",
    "septembre", "octobre", "novembre", "decembre", "décembre",
}

_MOTS_INIT_CAP = {
    "Le", "La", "Les", "Un", "Une", "Des", "Du", "De", "En", "Dans", "Sur", "Pour", "Par", "Au", "Aux",
    "Ce", "Cet", "Cette", "Ces", "Son", "Sa", "Ses", "Elle", "Ils", "Elles", "Nous", "Vous",
}


def _normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    texte = texte.lower()
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte


_MOIS_FR_NORM = {_normaliser(m) for m in _MOIS_FR}


def _tokeniser_mots(texte: str) -> list[str]:
    return re.findall(r"[a-zà-öø-ÿ]+", _normaliser(texte))


def _split_phrases(texte: str) -> list[str]:
    texte = re.sub(r"\s+", " ", texte).strip()
    if not texte:
        return []
    parts = re.split(r"(?<=[.!?])\s+", texte)
    return [p.strip() for p in parts if p.strip()]


def _elements_sensibles(phrase: str) -> list[str]:
    elements: list[str] = []

    elements.extend(re.findall(r"\b[A-Z]{2,}\b", phrase))

    for m in re.finditer(r"\b\d{1,4}\b", phrase):
        elements.append(m.group(0))

    mois = "|".join(sorted(_MOIS_FR, key=len, reverse=True))
    for m in re.finditer(rf"\b(?:{mois})\b", phrase, flags=re.IGNORECASE):
        elements.append(m.group(0))

    caps = re.findall(r"\b[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ’'-]{3,}\b", phrase)
    for w in caps:
        if w in _MOTS_INIT_CAP:
            continue
        elements.append(w)

    uniques: list[str] = []
    seen: set[str] = set()
    for e in elements:
        k = _normaliser(e)
        if k and k not in seen:
            uniques.append(e)
            seen.add(k)
    return uniques


def _score_recouvrement(phrase: str, source_words: set[str]) -> float:
    mots = _tokeniser_mots(phrase)
    contenu = {m for m in mots if len(m) > 3 and m not in _STOPWORDS_FR}
    if not contenu:
        return 0.0
    communs = sum(1 for m in contenu if m in source_words)
    return communs / len(contenu)


def _filtrer_resume(source: str, resume: str) -> str:
    source_norm = _normaliser(source)
    source_words = set(_tokeniser_mots(source))
    phrases = _split_phrases(resume)
    if not phrases:
        return resume.strip()

    gardees: list[tuple[float, str]] = []
    for phrase in phrases:
        recouvrement = _score_recouvrement(phrase, source_words)
        sensibles = _elements_sensibles(phrase)
        inconnus = [e for e in sensibles if _normaliser(e) not in source_norm]
        if inconnus:
            inconnus_mois = [e for e in inconnus if _normaliser(e) in _MOIS_FR_NORM]
            if inconnus_mois:
                continue

            inconnus_nums = [e for e in inconnus if _normaliser(e).isdigit()]
            inconnus_nums_grands: list[str] = []
            for e in inconnus_nums:
                try:
                    n = int(_normaliser(e))
                except ValueError:
                    continue
                if n >= 20:
                    inconnus_nums_grands.append(e)
            if inconnus_nums_grands:
                continue
            if inconnus_nums and recouvrement < 0.6:
                continue

            if recouvrement < 0.25:
                continue
        if recouvrement < 0.12 and len(phrase) > 60:
            continue
        gardees.append((recouvrement, phrase))

    if not gardees:
        gardees = [(_score_recouvrement(p, source_words), p) for p in phrases]
        gardees.sort(key=lambda x: x[0], reverse=True)
        gardees = gardees[: max(1, min(3, len(gardees)))]

    gardees.sort(key=lambda x: phrases.index(x[1]))
    resultat = " ".join(p for _, p in gardees).strip()
    if len(_tokeniser_mots(resultat)) < 6:
        return resume.strip()
    return resultat

MIN_TOKENS_REQUIS = 30  # ~120 caractères, soit ~20 mots


@app.post("/summarize")
@limiter.limit("5/minute")
async def summarize(request_model: RequeteArticle, request: Request):
    texte = _nettoyer_texte(request_model.text)
    if not texte:
        raise HTTPException(status_code=400, detail="Le texte de l'article est vide.")

    modele = _state["modele"]
    service = _state["service"]

    # Vérification de la longueur minimale AVANT la génération
    verification = modele.tokenizer(texte, return_tensors="pt", truncation=False)
    nb_tokens = verification["input_ids"].shape[1]
    if nb_tokens < MIN_TOKENS_REQUIS:
        raise HTTPException(
            status_code=422,
            detail=f"Texte trop court ({nb_tokens} tokens). Fournissez au moins {MIN_TOKENS_REQUIS} tokens (~150 caractères) pour obtenir un résumé de qualité."
        )

    try:
        loop = asyncio.get_running_loop()

        # Longueur du résumé : si un ratio est fourni, on le calcule à partir du
        # nombre de tokens RÉELLEMENT vus par le modèle (borné à MODEL_INPUT_TOKENS,
        # car l'entrée est tronquée au-delà). Sinon on garde max_length/min_length.
        if request_model.ratio is not None:
            tokens_utiles = min(nb_tokens, MODEL_INPUT_TOKENS)
            max_tok = int(tokens_utiles * request_model.ratio)
            max_tok = max(MIN_SUMMARY_TOKENS, min(max_tok, MAX_NEW_TOKENS_CAP))
            min_tok = max(MIN_SUMMARY_TOKENS, int(max_tok * 0.5))
        else:
            max_tok = request_model.max_length
            min_tok = request_model.min_length

        logger.info("[summarize] %d tokens | ratio=%s max=%d min=%d",
                    nb_tokens, request_model.ratio, max_tok, min_tok)

        async with _generate_lock:
            summary = await loop.run_in_executor(
                None,
                service.generate_resume,
                texte,
                max_tok,
                min_tok
            )

        logger.info("[summarize] résumé généré avec succès")
        return {"summary": summary, "model_used": modele.model_path}

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health")
async def health():
    modele = _state.get("modele")
    return {
        "status": "ok",
        "device": modele.device if modele else "unknown",
        "model": modele.model_path if modele else "unknown",
    }


def _verifier_hote_public(hostname: str) -> None:
    """Bloque les URLs ciblant le réseau interne (protection SSRF) :
    loopback, adresses privées (RFC 1918), link-local et réservées."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="Nom de domaine introuvable.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        # Une IPv4 encapsulée dans une IPv6 (::ffff:127.0.0.1) est jugée sur l'IPv4
        ip = getattr(ip, "ipv4_mapped", None) or ip
        # is_global exclut les plages privées, loopback, link-local, réservées et 100.64.0.0/10
        if not ip.is_global or ip.is_multicast:
            raise HTTPException(
                status_code=400,
                detail="Cette URL pointe vers une adresse interne et ne peut pas être traitée.",
            )


def _verifier_url(url: str) -> None:
    """Contrôle une URL avant toute requête : schéma, liste blanche, adresse publique."""
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
    except ValueError:
        raise HTTPException(status_code=400, detail="URL invalide.")
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="Seules les URLs http:// et https:// sont acceptées.")
    if not hostname:
        raise HTTPException(status_code=400, detail="URL invalide.")
    if ALLOWED_DOMAINS and hostname.lower() not in ALLOWED_DOMAINS:
        raise HTTPException(status_code=403, detail="Ce domaine n'est pas autorisé pour l'extraction.")
    _verifier_hote_public(hostname)


def _telecharger_page(url: str, headers: dict) -> bytes:
    """Télécharge une page en streaming avec un plafond de taille strict.

    Les redirections sont suivies à la main : chaque nouvelle adresse passe les
    mêmes contrôles que la première, sinon un site public pourrait renvoyer
    l'API vers une adresse interne (SSRF par redirection)."""
    for _ in range(MAX_REDIRECTIONS + 1):
        _verifier_url(url)
        with requests.get(url, headers=headers, timeout=(5, 15), stream=True,
                          allow_redirects=False) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["location"])
                continue
            r.raise_for_status()
            contenu = b""
            for chunk in r.iter_content(chunk_size=65536):
                contenu += chunk
                if len(contenu) > MAX_DOWNLOAD_BYTES:
                    break
            return contenu
    raise HTTPException(status_code=400, detail="Trop de redirections.")


@app.post("/extract-url")
@limiter.limit("10/minute")
async def extract_url(request_model: UrlRequest, request: Request):
    if not request_model.url.strip():
        raise HTTPException(status_code=400, detail="L'URL est vide.")
    try:
        ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        headers = {"User-Agent": ua}

        # requests est synchrone : exécution dans un thread pool pour ne pas
        # bloquer la boucle asyncio ; wait_for impose un délai total strict.
        loop = asyncio.get_running_loop()
        try:
            contenu = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: _telecharger_page(request_model.url, headers),
                ),
                timeout=25.0,  # délai total : 25 s maximum
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Le site a mis trop de temps à répondre (délai > 25 s).")

        soup = BeautifulSoup(contenu, "html.parser")
        
        # Supprimer les balises inutiles
        for tag in soup(["script", "style", "header", "footer", "nav", "aside"]):
            tag.decompose()
            
        text = soup.get_text(separator=" ", strip=True)
        # Nettoyage des espaces multiples
        text = " ".join(text.split())
        
        if len(text) < 100:
            raise HTTPException(status_code=400, detail="Le contenu est trop court ou la page est protégée.")
            
        return {"text": text[:10000]} # Limiter à 10 000 caractères
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur d'extraction de l'URL : {str(exc)}")


@app.post("/extract-file")
async def extract_file(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[-1].lower()
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Fichier trop volumineux (max 10 Mo).")
        text = ""

        if ext == ".txt":
            text = content.decode("utf-8", errors="ignore")
            
        elif ext == ".pdf":
            pdf_reader = pypdf.PdfReader(io.BytesIO(content))
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"

        elif ext == ".docx":
            doc = docx.Document(io.BytesIO(content))
            for para in doc.paragraphs:
                text += para.text + "\n"

        else:
            raise HTTPException(status_code=400, detail="Format non supporté. Veuillez utiliser .txt, .pdf ou .docx.")
            
        text = text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Le fichier semble vide ou le texte ne peut pas être extrait.")
            
        return {"text": text[:100000]} # Le tokeniseur BARThez tronque à 1024 tokens
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de lecture du fichier : {str(exc)}")


# ---------------------------------------------------------------------------
# Fichiers statiques (frontend optionnel)
# ---------------------------------------------------------------------------

if os.path.exists("./frontend"):
    app.mount("/", StaticFiles(directory="./frontend", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
