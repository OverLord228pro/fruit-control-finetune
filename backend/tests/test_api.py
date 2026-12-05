"""Проверяет загрузку, историю, доступ к фото и экспорт через TestClient.
Веса для тестов API не требуются.
"""

from fastapi.testclient import TestClient

from backend.app.main import app, detector


def test_scene_flow(tmp_path, monkeypatch, photo, detection):
    monkeypatch.setenv("FRUIT_STORAGE", str(tmp_path))
    monkeypatch.setattr(detector, "detect", lambda image: detection)
    image = {"image": ("fixture.png", photo, "image/png")}
    with TestClient(app) as client:
        parse = client.post("/api/parse", json={"text": "1 яблоко, 2 груши"})
        assert parse.status_code == 200 and parse.json()["pear"] == 2
        expected = parse.json()
        outcome = client.post("/api/detect", files=image)
        assert outcome.status_code == 200 and outcome.json()["counts"]["pear"] == 0
        check = client.post("/api/compare", json={"expected": expected, "detection": outcome.json()})
        assert "проверьте" in check.json()[2]["status"]
        created = client.post("/api/scenes", files=image, data={
            "result": outcome.text, "expected": parse.text, "note": "Свет из окна",
        })
        assert created.status_code == 201
        scene = created.json()["id"]
    with TestClient(app) as client:
        assert client.get("/api/scenes").json()[0]["id"] == scene
        assert client.get(f"/api/scenes/{scene}").json()["expected"] == expected
        assert client.get(f"/api/scenes/{scene}/image").content == photo
        assert client.get(f"/api/export?ids={scene}&format=json").json()[0]["id"] == scene
        assert "pear_found" in client.get("/api/export").text
        assert client.get("/api/export?ids=0").status_code == 422
        assert client.get("/api/scenes/999").status_code == 404
        assert client.post("/api/detect", files={"image": ("bad.png", b"broken")}).status_code == 400
        assert client.post("/api/scenes", files=image, data={"result": "{}", "expected": "{}"}).status_code == 422
