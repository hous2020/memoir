import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic"; // Jamais mis en cache côté Next.js

const BACKEND_URL = process.env.BACKEND_URL ?? "http://localhost:8000";

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();

    const controller = new AbortController();
    // La génération sur CPU peut prendre jusqu'à 2 min pour un long article
    const timeoutId = setTimeout(() => controller.abort(), 120_000);

    let response: Response;
    try {
      response = await fetch(`${BACKEND_URL}/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
        cache: "no-store",
      });
    } finally {
      clearTimeout(timeoutId);
    }

    const data = await response.json();
    return NextResponse.json(data, { status: response.status });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      return NextResponse.json({ error: "La génération a pris trop de temps (> 2 min)." }, { status: 504 });
    }
    return NextResponse.json({ error: "Impossible de joindre le serveur BARThez." }, { status: 503 });
  }
}
