"""Phase H4.5 Frontend Security, Static Asset & Paginated Universe Tests."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intelligence_service.config import IntelConfig
from intelligence_service.main import build_container, create_app

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"


class TestH45FrontendSecurityAndFiles:
    def test_required_pages_and_preserved_market_lab_files_exist(self):
        expected = [
            "index.html",
            "universe.html",
            "flow.html",
            "stock.html",
            "risk.html",
            "paper.html",
            "events.html",
            "sources.html",
            "lab.html",
            "sector.html",
            "smart.html",
            "css/stratyn.css",
            "js/api/client.js",
            "js/api/updater.js",
            "js/components/shell.js",
        ]
        for rel in expected:
            assert (FRONTEND / rel).exists(), f"Missing frontend file: {rel}"

    def test_no_hardcoded_secrets_or_direct_internal_ports_in_stratyn_frontend(self):
        stratyn_files = [
            FRONTEND / "index.html",
            FRONTEND / "universe.html",
            FRONTEND / "flow.html",
            FRONTEND / "stock.html",
            FRONTEND / "risk.html",
            FRONTEND / "paper.html",
            FRONTEND / "events.html",
            FRONTEND / "sources.html",
            FRONTEND / "js/api/client.js",
            FRONTEND / "js/api/updater.js",
            FRONTEND / "js/components/shell.js",
        ]
        forbidden = ["stratyn_local_dev_key", "127.0.0.1:8100", "127.0.0.1:4600", "127.0.0.1:5434", "127.0.0.1:6379", "UPSTOX_API", "TREDYE_PASSWORD"]
        for fp in stratyn_files:
            txt = fp.read_text(encoding="utf-8")
            for pat in forbidden:
                assert pat not in txt, f"Forbidden pattern {pat!r} found in {fp.name}"


class TestH45UniverseEndpoint:
    def test_paginated_universe_endpoint(self):
        env_path = ROOT / ".env"
        if not env_path.exists():
            pytest.skip(".env not present")
        cfg = IntelConfig.from_env(env_path)
        container = build_container(cfg)
        if container.db.check_health() != "healthy":
            container.db.dispose()
            pytest.skip("TimescaleDB not reachable")

        app = create_app(config=cfg, container=container)
        with TestClient(app) as client:
            r = client.get("/intel/flow/universe?q=RELIANCE&page=1&page_size=25")
            assert r.status_code == 200
            body = r.json()
            assert body["page"] == 1
            assert body["page_size"] == 25
            assert body["total"] >= 1
            assert any(item["symbol_id"] == "RELIANCE" for item in body["items"])
