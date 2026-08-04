import Link from "next/link";
import { Sparkles } from "lucide-react";

export function PiedDePage() {
  const anneeActuelle = new Date().getFullYear();

  return (
    <footer className="border-t border-border/60 bg-muted/30 py-8 px-4 sm:px-6 lg:px-8">
      <div className="mx-auto flex flex-col sm:flex-row items-center justify-between gap-4 max-w-6xl">
        <Link 
          href="/" 
          className="flex items-center gap-2 transition-opacity hover:opacity-70"
        >
          <div className="w-7 h-7 rounded-lg bg-primary/10 flex items-center justify-center">
            <Sparkles className="w-3.5 h-3.5 text-primary" />
          </div>
          <span className="text-sm font-medium text-foreground">
            Synthex
          </span>
        </Link>

        <p className="text-sm text-muted-foreground text-center">
          Projet de resumeur automatique - Modele BARThez + Corpus MLSUM
        </p>

        <p className="text-sm text-muted-foreground">
          {anneeActuelle}
        </p>
      </div>
    </footer>
  );
}
