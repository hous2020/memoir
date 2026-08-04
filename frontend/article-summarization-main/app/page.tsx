import { EnteteApplication } from "@/components/entete-application";
import { FormulaireResume } from "@/components/formulaire-resume";
import { PiedDePage } from "@/components/pied-de-page";

export default function PageAccueil() {
  return (
    <div className="min-h-screen flex flex-col bg-background">
      <EnteteApplication />
      
      <main className="flex-1 py-12 px-4 sm:px-6 lg:px-8">
        <div className="mx-auto max-w-6xl">
          <header className="text-center mb-12">
            <h1 className="text-balance text-4xl sm:text-5xl font-bold tracking-tight text-foreground mb-4">
              Resumeur d&apos;Articles
            </h1>
            <p className="text-pretty text-lg text-muted-foreground max-w-2xl mx-auto leading-relaxed">
              Collez votre texte ou importez un document pour obtenir un resume 
              automatique genere par le modele BARThez.
            </p>
          </header>

          <FormulaireResume />
        </div>
      </main>

      <PiedDePage />
    </div>
  );
}
