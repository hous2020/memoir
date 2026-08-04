import Link from "next/link";
import { Sparkles } from "lucide-react";

export function EnteteApplication() {
  return (
    <header className="sticky top-0 z-50 border-b border-border/60 bg-background/95 backdrop-blur-sm supports-[backdrop-filter]:bg-background/80">
      <div className="mx-auto flex items-center justify-between h-16 px-4 sm:px-6 lg:px-8 max-w-6xl">
        <Link 
          href="/" 
          className="flex items-center gap-2.5 transition-opacity hover:opacity-80"
        >
          <div className="w-9 h-9 rounded-xl bg-primary flex items-center justify-center shadow-sm">
            <Sparkles className="w-5 h-5 text-primary-foreground" />
          </div>
          <span className="text-xl font-semibold tracking-tight text-foreground">
            Synthex
          </span>
        </Link>

        <div className="flex items-center gap-2">
          <span className="hidden sm:inline-flex items-center gap-1.5 text-sm text-muted-foreground px-3 py-1.5 rounded-full bg-secondary/80">
            <span className="w-1.5 h-1.5 rounded-full bg-primary animate-pulse" />
            Modele BARThez
          </span>
        </div>
      </div>
    </header>
  );
}
