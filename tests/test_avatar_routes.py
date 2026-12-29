import json

import pytest
from fastapi.testclient import TestClient

import server

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


@pytest.fixture
def avatar_root(tmp_path, monkeypatch):
    root = tmp_path / "avatar"
    herta = root / "herta"
    (herta / "parts").mkdir(parents=True)
    manifest = {
        "rig": {
            "schema": 2,
            "parts": [{"id": "face_base", "src": "parts/face_base.png"}],
        }
    }
    (herta / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (herta / "parts" / "face_base.png").write_bytes(PNG_BYTES)
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    monkeypatch.setenv("AVATAR_DIR", str(root))
    return root


@pytest.fixture
def client(avatar_root):
    return TestClient(server.app)


def test_manifest_ok(client):
    res = client.get("/api/chat/herta/avatar/manifest")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    data = res.json()
    assert data["rig"]["schema"] == 2
    assert isinstance(data["rig"]["parts"], list)
    assert data["rig"]["parts"][0]["src"] == "parts/face_base.png"


def test_part_file_ok(client):
    res = client.get("/api/chat/herta/avatar/files/parts/face_base.png")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("image/png")
    assert res.content == PNG_BYTES


def test_manifest_missing_persona_404(client):
    assert client.get("/api/chat/nobody/avatar/manifest").status_code == 404


def test_file_missing_persona_404(client):
    res = client.get("/api/chat/nobody/avatar/files/parts/face_base.png")
    assert res.status_code == 404


def test_file_missing_404(client):
    res = client.get("/api/chat/herta/avatar/files/parts/nope.png")
    assert res.status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "../secret.txt",
        "..%2fsecret.txt",
        "%2e%2e%2fsecret.txt",
        "%2e%2e%5csecret.txt",
        "..\\secret.txt",
        "parts/../../secret.txt",
        "%2fetc%2fpasswd",
    ],
)
def test_traversal_rejected(client, path):
    res = client.get(f"/api/chat/herta/avatar/files/{path}")
    assert res.status_code in (400, 404)
    assert b"TOP_SECRET" not in res.content


def test_manifest_persona_traversal_rejected(client):
    res = client.get("/api/chat/..%2f..%2fsecret/avatar/manifest")
    assert res.status_code in (400, 404)
    assert b"TOP_SECRET" not in res.content
