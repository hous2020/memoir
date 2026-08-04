import { NextRequest, NextResponse } from "next/server";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://localhost:8000";

export async function POST(req: NextRequest) {
  try {
    const { url } = await req.json();
    if (!url || typeof url !== "string") {
      return NextResponse.json({ erreur: "URL manquante ou invalide." }, { status: 400 });
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30_000); // 30 s max

    let response: Response;
    try {
      response = await fetch(`${BACKEND_URL}/extract-url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeoutId);
    }

    const data = await response.json();

    if (!response.ok) {
      return NextResponse.json(
        { erreur: data.detail || "Erreur lors de l'extraction." },
        { status: response.status }
      );
    }

    return NextResponse.json({ texte: data.text });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      return NextResponse.json({ erreur: "L'extraction a pris trop de temps (> 30 s). Essayez un autre site." }, { status: 504 });
    }
    return NextResponse.json({ erreur: "Impossible de joindre le serveur d'extraction." }, { status: 503 });
  }
}
