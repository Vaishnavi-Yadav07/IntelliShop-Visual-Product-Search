"""IntelliShop reference backend: exact cosine search on a local index."""
import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from embeddings import decode_image, embed, MAX_UPLOAD
from search_index import load_index, rank

ROOT = Path(__file__).resolve().parent
CATALOG = Path(os.getenv("CATALOG_DIR", ROOT / "catalog")).resolve()
INDEX = Path(os.getenv("INDEX_FILE", ROOT / "catalog_index.npz")).resolve()

app = FastAPI(title="IntelliShop Reference", version="0.1.0")
app.mount("/catalog", StaticFiles(directory=CATALOG, check_dir=False), name="catalog")


@lru_cache(maxsize=1)
def get_index():
    return load_index(INDEX)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health():
    try:
        mode, paths, _ = get_index()
        return {"status": "ready", "mode": mode, "items": len(paths)}
    except (OSError, ValueError, KeyError):
        return {"status": "index_required", "hint": "Run build_index.py and restart the server."}


def search_image(data, top_k):
    try:
        mode, paths, matrix = get_index()
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Build the catalog index before searching.") from exc
    try:
        vector = embed(decode_image(data), mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(503, "Install the optional ResNet50 dependencies.") from exc
    matches = []
    for index, score in rank(matrix, vector, top_k):
        name = paths[index]
        matches.append({"product": name, "similarity": round(score, 5),
                        "image_url": "/catalog/" + quote(name, safe="/")})
    return {"mode": mode, "catalog_size": len(paths), "results": matches}


@app.post("/search")
async def search(image: UploadFile = File(...), top_k: int = Query(8, ge=1, le=50)):
    try:
        data = await image.read(MAX_UPLOAD + 1)
    finally:
        await image.close()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image exceeds 8 MB.")
    return await run_in_threadpool(search_image, data, top_k)
