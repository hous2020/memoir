"""Tests de /extract-url contre les redirections vers une adresse interne.
Lancer depuis la racine du projet :  python -m pytest tests/test_ssrf.py
Le modèle n'est pas chargé (le lifespan n'est pas exécuté)."""
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from api import main

SECRET = "SECRET INTERNE " * 20
ARTICLE = "Article public de test. " * 20
appels = []


class Serveur(BaseHTTPRequestHandler):
    def do_GET(self):
        appels.append(self.path)
        port = self.server.server_port
        cibles = {"/vers-interne": f"http://127.0.0.1:{port}/secret",
                  "/vers-article": "/article",
                  "/boucle": "/boucle",
                  "/vers-fichier": "file:///etc/passwd"}
        if self.path in cibles:
            self.send_response(302)
            self.send_header("Location", cibles[self.path])
            self.end_headers()
            return
        corps = (SECRET if self.path == "/secret" else ARTICLE).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def log_message(self, *a):
        pass


@pytest.fixture()
def base(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Serveur)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    vrai = main._verifier_hote_public
    # « localhost » joue le rôle d'un site public ; les autres hôtes passent le vrai contrôle
    monkeypatch.setattr(main, "_verifier_hote_public", lambda h: None if h == "localhost" else vrai(h))
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setattr(main.limiter, "enabled", False)
    appels.clear()
    yield f"http://localhost:{srv.server_port}"
    srv.shutdown()


def extraire(url):
    return TestClient(main.app).post("/extract-url", json={"url": url})


def test_page_normale(base):
    assert extraire(base + "/article").status_code == 200


def test_redirection_legitime(base):
    r = extraire(base + "/vers-article")
    assert r.status_code == 200 and "Article public" in r.json()["text"]


def test_redirection_vers_interne_refusee(base):
    r = extraire(base + "/vers-interne")
    assert r.status_code == 400 and "SECRET" not in r.text
    assert "/secret" not in appels


def test_boucle_et_schema(base):
    assert extraire(base + "/boucle").status_code == 400
    assert extraire(base + "/vers-fichier").status_code == 400


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "100.64.0.1", "::1", "::ffff:127.0.0.1", "0.0.0.0"])
def test_adresses_internes(ip, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", (ip, 0))])
    with pytest.raises(main.HTTPException):
        main._verifier_hote_public("exemple.test")


def test_adresse_publique(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 0))])
    main._verifier_hote_public("exemple.test")
