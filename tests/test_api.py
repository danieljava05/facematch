from fastapi.testclient import TestClient

from conftest import KEY, photo


def enrol(client, name="Ada", who="ada", consent="true"):
    return client.post("/api/v1/people", data={"name": name, "consent": consent}, files=photo(who))


def test_every_endpoint_needs_the_api_key(client):
    anonymous = TestClient(client.app)
    assert anonymous.get("/api/v1/people").status_code == 401
    assert anonymous.post("/api/v1/identify", files=photo("ada")).status_code == 401
    assert TestClient(client.app, headers={"X-Api-Key": KEY + "x"}).get("/api/v1/people").status_code == 401
    assert anonymous.get("/health").status_code == 200


def test_enrolment_needs_consent(client):
    response = enrol(client, consent="false")
    assert response.status_code == 422
    assert "consent" in response.json()["error"]
    assert client.get("/api/v1/people").json() == []


def test_enrol_then_identify_the_same_person_from_a_different_photo(client):
    person = enrol(client).json()
    assert person["name"] == "Ada" and person["photos"] == 1

    result = client.post("/api/v1/identify", files=photo("ada#second-photo")).json()
    assert result["matched"] is True
    assert result["candidates"][0]["personId"] == person["id"]
    assert result["candidates"][0]["score"] > result["threshold"]


def test_a_stranger_is_not_matched(client):
    enrol(client)
    enrol(client, name="Bola", who="bola")
    result = client.post("/api/v1/identify", files=photo("someone-else")).json()
    assert result == {"matched": False, "threshold": 0.363, "candidates": []}


def test_identify_picks_the_right_person_among_several(client):
    ada = enrol(client).json()["id"]
    bola = enrol(client, name="Bola", who="bola").json()["id"]
    assert client.post("/api/v1/identify", files=photo("bola#x")).json()["candidates"][0]["personId"] == bola
    assert client.post("/api/v1/identify", files=photo("ada#y")).json()["candidates"][0]["personId"] == ada


def test_verify_accepts_the_right_person_and_rejects_another(client):
    ada = enrol(client).json()["id"]
    right = client.post("/api/v1/verify", data={"personId": ada}, files=photo("ada#z")).json()
    wrong = client.post("/api/v1/verify", data={"personId": ada}, files=photo("bola")).json()
    assert right["match"] is True and wrong["match"] is False
    assert right["score"] > wrong["score"]


def test_verify_unknown_person_is_404(client):
    assert client.post("/api/v1/verify", data={"personId": "nope"}, files=photo("ada")).status_code == 404


def test_extra_photos_are_capped(client):
    ada = enrol(client).json()["id"]
    for i in range(4):
        assert client.post(f"/api/v1/people/{ada}/photos", files=photo(f"ada#{i}")).status_code == 201
    over = client.post(f"/api/v1/people/{ada}/photos", files=photo("ada#5"))
    assert over.status_code == 409


def test_erasing_a_person_removes_them_completely(client, store):
    ada = enrol(client).json()["id"]
    client.post(f"/api/v1/people/{ada}/photos", files=photo("ada#2"))
    assert client.delete(f"/api/v1/people/{ada}").status_code == 204
    assert client.delete(f"/api/v1/people/{ada}").status_code == 404
    assert store.vectors() == []
    assert client.post("/api/v1/identify", files=photo("ada")).json()["matched"] is False


def test_unusable_photos_are_rejected_with_a_reason(client):
    assert client.post("/api/v1/identify", files=photo("noface")).status_code == 422
    crowd = enrol(client, who="crowd")
    assert crowd.status_code == 422 and "2 faces" in crowd.json()["error"]
    assert client.get("/api/v1/people").json() == []


def test_only_image_types_and_sizes_are_accepted(client):
    assert client.post("/api/v1/identify", files=photo("ada", "text/plain")).status_code == 415
    big = {"photo": ("p.jpg", b"a" * (5 * 1024 * 1024 + 1), "image/jpeg")}
    assert client.post("/api/v1/identify", files=big).status_code == 413


def test_the_database_holds_embeddings_not_photos(client, store):
    enrol(client)
    ((_, _, vector),) = store.vectors()
    assert vector.shape == (128,)
    assert store._db.execute("SELECT length(vector) FROM embeddings").fetchone()[0] == 128 * 4
    assert [c[1] for c in store._db.execute("PRAGMA table_info(embeddings)")] == ["id", "person_id", "vector", "created_at"]
