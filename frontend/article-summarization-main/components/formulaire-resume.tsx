"use client";

import { useState, useRef, useMemo, useEffect, type ChangeEvent } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import {
  FileText,
  Sparkles,
  Copy,
  Check,
  RotateCcw,
  Download,
  Upload,
  FileUp,
  Link,
  ArrowRight,
  AlertTriangle,
} from "lucide-react";

const MIN_MOTS = 100;

type ModeSource = "texte" | "url" | "document";

// ---------------------------------------------------------------------------
// Constante module-level : l'icône JSX est stable, inutile de la recréer
// à chaque rendu du composant.
// ---------------------------------------------------------------------------
const ONGLETS: { id: ModeSource; etiquette: string; icone: React.ReactNode }[] = [
  { id: "texte",    etiquette: "Coller le texte",      icone: <FileText className="w-4 h-4" /> },
  { id: "url",      etiquette: "URL de l'article",     icone: <Link     className="w-4 h-4" /> },
  { id: "document", etiquette: "Importer un document", icone: <Upload   className="w-4 h-4" /> },
];

function compterMots(texte: string): number {
  return texte.trim() ? texte.trim().split(/\s+/).length : 0;
}

export function FormulaireResume() {
  const [modeSource, setModeSource] = useState<ModeSource>("texte");

  const [texteOriginal,     setTexteOriginal]     = useState("");
  const [urlArticle,        setUrlArticle]        = useState("");
  const [nomFichierImporte, setNomFichierImporte] = useState<string | null>(null);

  const [resumeGenere,          setResumeGenere]          = useState("");
  const [enChargement,          setEnChargement]          = useState(false);
  const [erreurExtraction,      setErreurExtraction]      = useState<string | null>(null);
  const [copieDansLePressePapier, setCopieDansLePressePapier] = useState(false);
  const [longueurResume,        setLongueurResume]        = useState([30]);

  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const champTexteRef  = useRef<HTMLTextAreaElement>(null);
  const champFichierRef = useRef<HTMLInputElement>(null);
  // Annulation des requêtes en cours si l'utilisateur relance
  const abortControllerRef = useRef<AbortController | null>(null);

  // ─── Calculs mémoïsés ─────────────────────────────────────────────────────
  const nombreMots       = useMemo(() => compterMots(texteOriginal),  [texteOriginal]);
  const nombreCaracteres = texteOriginal.length;          // O(1), pas besoin de useMemo
  const nombreMotsResume = useMemo(() => compterMots(resumeGenere),   [resumeGenere]);
  const pourcentageReduction = useMemo(
    () => (nombreMots > 0 ? Math.round((1 - nombreMotsResume / nombreMots) * 100) : 0),
    [nombreMots, nombreMotsResume]
  );

  const peutSoumettre = useMemo(() => {
    if (enChargement) return false;
    if (modeSource === "texte")    return texteOriginal.trim().length > 0;
    if (modeSource === "url")      return urlArticle.trim().length > 0;
    /* document */                 return nomFichierImporte !== null && texteOriginal.trim().length > 0;
  }, [enChargement, modeSource, texteOriginal, urlArticle, nomFichierImporte]);

  // ─── Changement de mode ────────────────────────────────────────────────────
  const changerModeSource = (nouveauMode: ModeSource) => {
    setModeSource(nouveauMode);
    setErreurExtraction(null);
  };

  // ─── Extraction URL ────────────────────────────────────────────────────────
  const extraireDepuisUrl = async (signal: AbortSignal): Promise<string | null> => {
    setErreurExtraction(null);
    const reponse = await fetch("/api/extraire-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: urlArticle.trim() }),
      signal,
    });

    const donnees = await reponse.json();

    if (!reponse.ok || donnees.erreur) {
      setErreurExtraction(donnees.erreur ?? "Erreur lors de la récupération de l'article.");
      return null;
    }

    return donnees.texte as string;
  };

  // ─── Génération du résumé ──────────────────────────────────────────────────
  const lancerResume = async () => {
    // Annuler la requête précédente si elle tourne encore
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setEnChargement(true);
    setResumeGenere("");
    setErreurExtraction(null);

    try {
      let texteAResumer = texteOriginal;

      if (modeSource === "url") {
        const texteExtrait = await extraireDepuisUrl(controller.signal);
        if (!texteExtrait) return;
        texteAResumer = texteExtrait;
      }

      if (!texteAResumer.trim()) return;

      const reponse = await fetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: texteAResumer,
          ratio: longueurResume[0] / 100,
        }),
        signal: controller.signal,
      });

      const donnees = await reponse.json();

      if (!reponse.ok) {
        // Erreur retournée par l'API (texte trop court, texte vide, etc.)
        setErreurExtraction(donnees.detail ?? donnees.error ?? "Erreur lors de la génération.");
        return;
      }
      if (donnees.summary) {
        setResumeGenere(donnees.summary);
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") return;
      setResumeGenere("Une erreur est survenue lors de la communication avec le serveur.");
    } finally {
      setEnChargement(false);
    }
  };

  // ─── Copier / Télécharger / Réinitialiser ─────────────────────────────────
  const copierResume = async () => {
    if (!resumeGenere) return;
    try {
      // Méthode moderne (HTTPS uniquement)
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(resumeGenere);
      } else {
        // Fallback compatible HTTP : sélection DOM + execCommand
        const zone = document.createElement("textarea");
        zone.value = resumeGenere;
        zone.style.cssText = "position:fixed;top:-9999px;left:-9999px;opacity:0";
        document.body.appendChild(zone);
        zone.focus();
        zone.select();
        document.execCommand("copy");
        document.body.removeChild(zone);
      }
      setCopieDansLePressePapier(true);
      setTimeout(() => setCopieDansLePressePapier(false), 2000);
    } catch {
      // Dernier recours : sélectionner le texte visuellement
      const zone = document.createElement("textarea");
      zone.value = resumeGenere;
      zone.style.cssText = "position:fixed;top:-9999px;left:-9999px;opacity:0";
      document.body.appendChild(zone);
      zone.focus();
      zone.select();
      document.execCommand("copy");
      document.body.removeChild(zone);
      setCopieDansLePressePapier(true);
      setTimeout(() => setCopieDansLePressePapier(false), 2000);
    }
  };

  const telechargerResume = () => {
    if (!resumeGenere) return;
    const blob = new Blob([resumeGenere], { type: "text/plain" });
    const blobUrl = URL.createObjectURL(blob);
    const lien = document.createElement("a");
    lien.href = blobUrl;
    lien.download = "resume.txt";
    document.body.appendChild(lien);
    lien.click();
    document.body.removeChild(lien);
    URL.revokeObjectURL(blobUrl);
  };

  const reinitialiserFormulaire = () => {
    abortControllerRef.current?.abort();
    setTexteOriginal("");
    setUrlArticle("");
    setResumeGenere("");
    setNomFichierImporte(null);
    setErreurExtraction(null);
    if (champFichierRef.current) champFichierRef.current.value = "";
    champTexteRef.current?.focus();
  };

  // ─── Import de fichier ─────────────────────────────────────────────────────
  const gererImportFichier = async (evenement: ChangeEvent<HTMLInputElement>) => {
    const fichier = evenement.target.files?.[0];
    if (!fichier) return;

    setNomFichierImporte(fichier.name);
    const extensionFichier = fichier.name.split(".").pop()?.toLowerCase();

    try {
      if (fichier.type === "text/plain" || extensionFichier === "txt") {
        setTexteOriginal(await fichier.text());
      } else if (extensionFichier === "pdf" || extensionFichier === "docx" || extensionFichier === "doc") {
        setEnChargement(true);
        setErreurExtraction(null);
        setTexteOriginal("Extraction du texte en cours...");
        
        const formData = new FormData();
        formData.append("file", fichier);
        
        const response = await fetch("/api/extract-file", {
          method: "POST",
          body: formData,
        });
        
        const data = await response.json();
        if (!response.ok || data.erreur) {
          setErreurExtraction(data.erreur || "Erreur lors de l'extraction du fichier.");
          setTexteOriginal("");
        } else {
          setTexteOriginal(data.texte);
        }
      } else {
        setTexteOriginal(await fichier.text());
      }
    } catch {
      setTexteOriginal("");
      setErreurExtraction("Erreur lors de la lecture ou de l'envoi du fichier.");
    } finally {
      setEnChargement(false);
    }
  };

  const ouvrirSelecteurFichier = () => champFichierRef.current?.click();

  // ─── Rendu ────────────────────────────────────────────────────────────────
  return (
    <div className="grid lg:grid-cols-2 gap-8">
      {/* ── Colonne gauche : saisie ── */}
      <section className="flex flex-col">
        <div className="flex items-center gap-3 mb-5">
          <div className="flex items-center justify-center w-10 h-10 rounded-xl bg-primary/10">
            <FileText className="w-5 h-5 text-primary" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-foreground">Texte original</h2>
            <p className="text-sm text-muted-foreground">Choisissez votre mode de saisie</p>
          </div>
        </div>

        <div className="flex-1 flex flex-col gap-5 p-6 rounded-2xl bg-card border border-border shadow-sm">

          {/* Onglets de source */}
          <div className="flex gap-1 p-1 rounded-xl bg-muted/60 border border-border/60">
            {ONGLETS.map((onglet) => (
              <button
                key={onglet.id}
                type="button"
                onClick={() => changerModeSource(onglet.id)}
                className={[
                  "flex-1 flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-all",
                  modeSource === onglet.id
                    ? "bg-card text-foreground shadow-sm border border-border/80"
                    : "text-muted-foreground hover:text-foreground hover:bg-card/60",
                ].join(" ")}
              >
                {onglet.icone}
                <span className="hidden sm:inline">{onglet.etiquette}</span>
              </button>
            ))}
          </div>

          {/* ── Mode URL ── */}
          {modeSource === "url" && (
            <div className="flex flex-col gap-3">
              <Label htmlFor="champ-url-article" className="text-sm font-medium text-foreground">
                URL de l&apos;article en ligne
              </Label>
              <div className="relative">
                <Link className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
                <Input
                  id="champ-url-article"
                  type="url"
                  placeholder="https://www.lemonde.fr/article-exemple..."
                  value={urlArticle}
                  onChange={(e) => { setUrlArticle(e.target.value); setErreurExtraction(null); }}
                  className="pl-9 h-11 rounded-xl border-border bg-input/50 text-foreground placeholder:text-muted-foreground/60 focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
                />
              </div>
              {erreurExtraction && (
                <p role="alert" className="text-sm text-destructive bg-destructive/5 border border-destructive/20 rounded-lg px-4 py-3">
                  {erreurExtraction}
                </p>
              )}
              <p className="text-xs text-muted-foreground">
                Le contenu de la page sera extrait automatiquement. Certains sites protégés peuvent bloquer l&apos;accès.
              </p>
            </div>
          )}

          {/* ── Mode Document ── */}
          {modeSource === "document" && (
            <div className="flex flex-col gap-3">
              <input
                ref={champFichierRef}
                type="file"
                accept=".txt,.pdf,.docx,.doc"
                onChange={gererImportFichier}
                className="hidden"
                aria-label="Importer un fichier"
              />
              <button
                type="button"
                onClick={ouvrirSelecteurFichier}
                className="w-full flex items-center justify-center gap-3 px-4 py-5 rounded-xl border-2 border-dashed border-border bg-muted/30 text-muted-foreground transition-all hover:border-primary/50 hover:bg-primary/5 hover:text-foreground focus:outline-none focus:ring-2 focus:ring-primary/30 focus:border-primary"
              >
                <Upload className="w-5 h-5" />
                <span className="font-medium">Sélectionner un fichier</span>
                <span className="text-sm opacity-70">(.txt, .pdf, .docx)</span>
              </button>
              {nomFichierImporte && (
                <div className="flex items-center gap-2.5 px-4 py-3 rounded-xl bg-primary/5 border border-primary/20">
                  <FileUp className="w-4 h-4 text-primary shrink-0" />
                  <span className="text-sm font-medium text-foreground truncate">{nomFichierImporte}</span>
                </div>
              )}
              {erreurExtraction && (
                <p role="alert" className="text-sm text-destructive bg-destructive/5 border border-destructive/20 rounded-lg px-4 py-3">
                  {erreurExtraction}
                </p>
              )}
            </div>
          )}

          {/* ── Zone texte (mode saisie manuelle uniquement) ── */}
          {modeSource === "texte" && (
            <div className="relative flex-1">
              <Textarea
                ref={champTexteRef}
                placeholder="Collez votre article en français ici..."
                value={texteOriginal}
                onChange={(e) => setTexteOriginal(e.target.value)}
                className="min-h-[220px] h-full resize-none rounded-xl border-border bg-input/50 text-foreground text-base leading-relaxed placeholder:text-muted-foreground/60 focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all"
              />
            </div>
          )}

          {/* ── Indicateur document prêt (mode document, contenu masqué) ── */}
          {modeSource === "document" && texteOriginal && (
            <div className="flex-1 flex items-center justify-center min-h-[180px] p-6 rounded-xl bg-primary/5 border border-primary/20">
              <div className="text-center space-y-2">
                <div className="w-14 h-14 rounded-full bg-primary/10 flex items-center justify-center mx-auto">
                  <FileUp className="w-7 h-7 text-primary" />
                </div>
                <p className="font-semibold text-foreground">Document prêt à analyser</p>
                <p className="text-sm text-muted-foreground">
                  <span className="font-semibold text-primary">{nombreMots}</span> mots extraits
                  <span className="mx-2 text-border">|</span>
                  <span className="font-semibold text-primary">{nombreCaracteres}</span> caractères
                </p>
                <p className="text-xs text-muted-foreground">Le contenu est prêt — cliquez sur «&nbsp;Générer le résumé&nbsp;»</p>
              </div>
            </div>
          )}

          {/* Statistiques texte (mode saisie uniquement) */}
          {modeSource === "texte" && (
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between text-sm">
                <span className={["font-medium", nombreMots > 0 && nombreMots < MIN_MOTS ? "text-destructive" : "text-foreground"].join(" ")}>
                  {nombreMots}{" "}
                  <span className="font-normal opacity-80">mots</span>
                  <span className="mx-2 opacity-30">|</span>
                  {nombreCaracteres}{" "}
                  <span className="font-normal opacity-80">caractères</span>
                </span>
                <span className="text-xs text-muted-foreground">Min. recommandé : {MIN_MOTS} mots</span>
              </div>

              {/* Avertissement affiché dès que l'utilisateur saisit du texte insuffisant */}
              {nombreMots > 0 && nombreMots < MIN_MOTS && (
                <div role="alert" className="flex items-start gap-2.5 px-4 py-3 rounded-xl bg-amber-50 border border-amber-300 text-amber-800">
                  <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-amber-500" />
                  <p className="text-sm leading-snug">
                    Votre texte contient seulement <span className="font-semibold">{nombreMots} mot{nombreMots > 1 ? "s" : ""}</span>.
                    Un minimum de <span className="font-semibold">{MIN_MOTS} mots</span> est recommandé pour obtenir un résumé de qualité.
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Contrôle Longueur */}
          <div className="space-y-4 pt-2 pb-1">
            <div className="flex items-center justify-between">
              <Label className="text-sm font-medium text-foreground">Longueur du résumé</Label>
              <span className="text-sm font-semibold text-primary tabular-nums">{longueurResume[0]}%</span>
            </div>
            <Slider
              value={longueurResume}
              onValueChange={setLongueurResume}
              min={10}
              max={50}
              step={5}
              className="w-full"
            />
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Plus concis</span>
              <span>Plus détaillé</span>
            </div>
          </div>

          {/* Boutons Actions */}
          <div className="flex gap-3 pt-2">
            <Button
              onClick={lancerResume}
              disabled={mounted && !peutSoumettre}
              size="lg"
              className="flex-1 h-12 text-base font-semibold rounded-xl bg-primary hover:bg-primary/90 text-primary-foreground shadow-md shadow-primary/20 transition-all hover:shadow-lg hover:shadow-primary/25 disabled:opacity-50 disabled:shadow-none"
            >
              {enChargement ? (
                <>
                  <Spinner className="w-5 h-5 mr-2" />
                  {modeSource === "url" ? "Récupération..." : "Analyse en cours..."}
                </>
              ) : (
                <>
                  {modeSource === "url"
                    ? <ArrowRight className="w-5 h-5 mr-2" />
                    : <Sparkles className="w-5 h-5 mr-2" />}
                  Générer le résumé
                </>
              )}
            </Button>
            <Button
              variant="outline"
              size="lg"
              onClick={reinitialiserFormulaire}
              className="h-12 w-12 rounded-xl border-border hover:bg-muted hover:border-muted-foreground/30 transition-all"
              aria-label="Réinitialiser le formulaire"
            >
              <RotateCcw className="w-5 h-5" />
            </Button>
          </div>
        </div>
      </section>

      {/* ── Colonne droite : résumé généré ── */}
      <section className="flex flex-col">
        <div className="flex items-center gap-3 mb-5">
          <div className="flex items-center justify-center w-10 h-10 rounded-xl bg-primary/10">
            <Sparkles className="w-5 h-5 text-primary" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-foreground">Résumé généré</h2>
            <p className="text-sm text-muted-foreground">Résultat de l&apos;analyse BARThez</p>
          </div>
        </div>

        <div className="flex-1 flex flex-col gap-5 p-6 rounded-2xl bg-card border border-border shadow-sm">
          {/* Avertissement fidélité — toujours visible côté résumé */}
          <div className="flex items-start gap-2 px-3 py-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-800">
            <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0 text-amber-500" />
            <p className="text-xs leading-snug">
              <span className="font-semibold">Vérifiez les faits.</span>{" "}
              Le modèle BARThez peut introduire des informations absentes du texte original (hallucinations). Utilisez ce résumé comme aide à la lecture, non comme source.
            </p>
          </div>

          <div className="flex-1 min-h-[260px] p-5 rounded-xl bg-muted/50 border border-border/50">
            {enChargement ? (
              <div className="flex flex-col items-center justify-center h-full gap-4">
                <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center">
                  <Spinner className="w-8 h-8 text-primary" />
                </div>
                <div className="text-center">
                  <p className="font-medium text-foreground">
                    {modeSource === "url" ? "Récupération de l'article..." : "Analyse en cours"}
                  </p>
                  <p className="text-sm text-muted-foreground mt-1">
                    {modeSource === "url"
                      ? "Extraction du contenu puis génération du résumé..."
                      : "Le modèle BARThez traite votre texte..."}
                  </p>
                </div>
              </div>
            ) : resumeGenere ? (
              <p className="text-foreground text-base leading-relaxed whitespace-pre-wrap">{resumeGenere}</p>
            ) : (
              <div className="flex flex-col items-center justify-center h-full gap-4 text-center">
                <div className="w-16 h-16 rounded-full bg-muted flex items-center justify-center">
                  <FileText className="w-8 h-8 text-muted-foreground/50" />
                </div>
                <div>
                  <p className="font-medium text-muted-foreground">Aucun résumé généré</p>
                  <p className="text-sm text-muted-foreground/70 mt-1">
                    Le résumé de votre article apparaîtra ici
                  </p>
                </div>
              </div>
            )}
          </div>

          {resumeGenere && !enChargement && (
            <>
              <div className="flex items-center justify-between px-1">
                <div className="flex items-center gap-4">
                  <span className="text-sm">
                    <span className="font-semibold text-foreground">{nombreMotsResume}</span>
                    <span className="text-muted-foreground"> mots</span>
                  </span>
                  <span className="text-sm px-2.5 py-1 rounded-full bg-primary/10 text-primary font-medium">
                    -{pourcentageReduction}%
                  </span>
                </div>
              </div>

              <div className="flex gap-3">
                <Button
                  variant="outline"
                  size="lg"
                  onClick={copierResume}
                  className="flex-1 h-11 rounded-xl border-border hover:bg-muted hover:border-muted-foreground/30 transition-all"
                >
                  {copieDansLePressePapier ? (
                    <>
                      <Check className="w-4 h-4 mr-2 text-primary" />
                      <span className="text-primary font-medium">Copié !</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-4 h-4 mr-2" />
                      Copier le texte
                    </>
                  )}
                </Button>
                <Button
                  variant="outline"
                  size="lg"
                  onClick={telechargerResume}
                  className="flex-1 h-11 rounded-xl border-border hover:bg-muted hover:border-muted-foreground/30 transition-all"
                >
                  <Download className="w-4 h-4 mr-2" />
                  Télécharger
                </Button>
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
