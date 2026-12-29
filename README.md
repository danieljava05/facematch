# facematch

A small API for enrolling people and recognising them from a photo. It does three things: **enrol** someone, **verify** that a photo is a specific enrolled person (1:1), and **identify** who is in a photo (1:N). It is built around the fact that a face embedding is biometric data, so consent and erasure are part of the API, not an afterthought.

Python 3.11, FastAPI, OpenCV (YuNet face detector and SFace recogniser, both ONNX), SQLite. No GPU, TensorFlow or dlib.

## How it works

1. **Detect.** YuNet finds the face. Photos with no face, or with more than one, are refused with a reason. A dim photo gets one retry with the shadows lifted.
2. **Embed.** SFace aligns the face and turns it into 128 numbers, scaled to unit length.
3. **Compare.** Cosine similarity between embeddings. A match is a score at or above the threshold (default **0.363**, the value the OpenCV authors recommend for SFace). A person with several photos is scored by their closest one.

Only the 128-number embedding is stored. The photo itself is never written to disk or to the database.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_models.py        # ~39 MB, checked against a pinned SHA-256
export FACEMATCH_API_KEY="a-long-random-secret-of-16+-characters"
uvicorn facematch.main:app
```

Interactive docs are at `http://127.0.0.1:8000/docs`. Every endpoint except `/health` needs the header `X-Api-Key`.

| Method and path | What it does |
|---|---|
| `POST /api/v1/people` | Enrol: form fields `name`, `consent` (must be `true`), file `photo` |
| `POST /api/v1/people/{id}/photos` | Add another photo (max 5 per person) to improve matching |
| `GET /api/v1/people` | List people and how many photos each has |
| `DELETE /api/v1/people/{id}` | Erase the person and every embedding held for them |
| `POST /api/v1/verify` | 1:1 check: form field `personId`, file `photo` → `{match, score, threshold}` |
| `POST /api/v1/identify` | 1:N search: file `photo` → candidates at or above the threshold |

```bash
curl -H "X-Api-Key: $FACEMATCH_API_KEY" -F name="Ada" -F consent=true -F photo=@ada.jpg http://127.0.0.1:8000/api/v1/people
curl -H "X-Api-Key: $FACEMATCH_API_KEY" -F photo=@someone.jpg http://127.0.0.1:8000/api/v1/identify
```

Settings: `FACEMATCH_DB` (SQLite path), `FACEMATCH_MODELS` (model folder), `FACEMATCH_THRESHOLD`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

17 tests. The API and matching tests use a stand-in embedder, so they check the behaviour around the models (auth, consent, thresholds, erasure, upload limits, one-face rule) without needing face photos. Two engine tests run the real OpenCV models on non-face inputs. **No test commits real faces**, so matching accuracy is not covered by the automated suite.

## Honest limits

- **Accuracy is the model's, not mine.** SFace is a small, fast model. In a manual check, photos of one person (resized, compressed, darkened, mirrored, blurred) scored 0.71–0.83, well above the threshold. I did not have a set of different people to measure the false-match rate, so the default threshold is the published recommendation, not something I tuned. For anything that matters, measure on your own data and raise `FACEMATCH_THRESHOLD`.
- **Very dark or backlit photos** can still fail to be detected and are refused rather than guessed at.
- **No liveness check.** A photo of a photo will match. Do not use this as the only gate for anything sensitive.
- **Brute-force search.** Identify compares against every stored embedding. That is fine for thousands, not millions.
- **Single process, SQLite.** One writer at a time.
- **Not an access-control product.** It is a learning and portfolio project.

## Privacy

Face embeddings are biometric personal data. If you run this on real people you need their informed consent, a lawful purpose, and a way to erase them. The API requires `consent=true` at enrolment, records when it was given, and `DELETE` removes everything held for that person. In Nigeria this falls under the NDPA 2023.
