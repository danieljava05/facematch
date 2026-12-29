from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from .config import Settings
from .engine import FaceEngine, FaceError
from .matching import rank
from .store import Store

_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


def create_app(settings: Settings, engine: FaceEngine, store: Store) -> FastAPI:
    app = FastAPI(title="facematch", version="1.0.0")

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), settings.api_key.encode()):
            raise HTTPException(status_code=401, detail="Missing or wrong X-Api-Key")

    auth = [Depends(require_key)]

    def read_photo(photo: UploadFile) -> bytes:
        if photo.content_type not in _ALLOWED_TYPES:
            raise HTTPException(status_code=415, detail="Photo must be a JPEG, PNG or WebP image")
        data = photo.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"Photo is larger than {settings.max_upload_bytes} bytes")
        return data

    def embed(photo: UploadFile):
        try:
            return engine.embed(read_photo(photo))
        except FaceError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.exception_handler(HTTPException)
    async def problem(_, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/v1/people", status_code=201, dependencies=auth)
    def enrol(name: Annotated[str, Form(min_length=1, max_length=100)],
              consent: Annotated[bool, Form()],
              photo: Annotated[UploadFile, File()]):
        """Enrol someone. Consent must be true: a face embedding is biometric data."""
        if not consent:
            raise HTTPException(status_code=422, detail="Enrolment requires the person's consent")
        person_id = store.add_person(name.strip(), embed(photo))
        return store.person(person_id)

    @app.post("/api/v1/people/{person_id}/photos", status_code=201, dependencies=auth)
    def add_photo(person_id: str, photo: Annotated[UploadFile, File()]):
        person = store.person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail="No such person")
        if person["photos"] >= settings.max_photos_per_person:
            raise HTTPException(status_code=409, detail=f"At most {settings.max_photos_per_person} photos per person")
        store.add_photo(person_id, embed(photo))
        return store.person(person_id)

    @app.get("/api/v1/people", dependencies=auth)
    def list_people():
        return store.people()

    @app.delete("/api/v1/people/{person_id}", status_code=204, dependencies=auth)
    def erase(person_id: str):
        """Erase the person and every embedding held for them."""
        if not store.delete_person(person_id):
            raise HTTPException(status_code=404, detail="No such person")
        return Response(status_code=204)

    @app.post("/api/v1/verify", dependencies=auth)
    def verify(person_id: Annotated[str, Form(alias="personId")], photo: Annotated[UploadFile, File()]):
        """1:1 - is the face in the photo this enrolled person?"""
        person = store.person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail="No such person")
        query = embed(photo)
        best = max((float(query @ vector) for _, _, vector in store.vectors(person_id)), default=0.0)
        return {"personId": person_id, "match": best >= settings.match_threshold,
                "score": round(best, 4), "threshold": settings.match_threshold}

    @app.post("/api/v1/identify", dependencies=auth)
    def identify(photo: Annotated[UploadFile, File()]):
        """1:N - who, if anyone, is in the photo? Returns only people at or above the threshold."""
        candidates = rank(embed(photo), store.vectors(), settings.match_threshold)
        return {"matched": bool(candidates), "threshold": settings.match_threshold,
                "candidates": [{"personId": c.person_id, "name": c.name, "score": c.score} for c in candidates]}

    return app
