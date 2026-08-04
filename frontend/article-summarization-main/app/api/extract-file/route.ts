import { NextRequest, NextResponse } from "next/server";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://localhost:8000";

export async function POST(req: NextRequest) {
  try {
    const formData = await req.formData();
    const file = formData.get("file");

    if (!file) {
      return NextResponse.json({ erreur: "Aucun fichier fourni." }, { status: 400 });
    }

    const backendFormData = new FormData();
    backendFormData.append("file", file);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30_000);

    let response: Response;
    try {
      response = await fetch(`${BACKEND_URL}/extract-file`, {
        method: "POST",
        body: backendFormData,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeoutId);
    }

    const data = await response.json();

    if (!response.ok) {
      return NextResponse.json(
        { erreur: data.detail || "Erreur lors de l'extraction du fichier." },
        { status: response.status }
      );
    }

    return NextResponse.json({ texte: data.text });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      return NextResponse.json({ erreur: "L'extraction du fichier a pris trop de temps (> 30 s)." }, { status: 504 });
    }
    return NextResponse.json({ erreur: "Impossible de joindre le serveur d'extraction." }, { status: 503 });
  }
}
