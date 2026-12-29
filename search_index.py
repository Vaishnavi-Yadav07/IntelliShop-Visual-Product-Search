"""Portable vector index with exact cosine similarity retrieval."""
from pathlib import Path
import numpy as np
from embeddings import decode_image, embed, normalize, MAX_UPLOAD

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DIMENSIONS = {"histogram": 48, "resnet50": 2048}


def build_catalog(catalog: Path, destination: Path, mode: str):
    catalog = catalog.resolve()
    if mode not in DIMENSIONS:
        raise ValueError("Unsupported embedding mode.")
    paths, vectors = [], []
    for path in sorted(catalog.rglob("*")):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.stat().st_size > MAX_UPLOAD:
            continue
        try:
            vector = embed(decode_image(path.read_bytes()), mode)
        except ValueError:
            continue  # malformed catalog images
        paths.append(path.relative_to(catalog).as_posix())
        vectors.append(vector)
    if not vectors:
        raise ValueError("No valid catalog images found.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Write a complete temporary file before replacing the previous index.
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, embeddings=np.stack(vectors),
                            paths=np.asarray(paths), mode=np.asarray(mode))
    temporary.replace(destination)
    return len(paths)


def load_index(path: Path):
    with np.load(path, allow_pickle=False) as data:
        mode = str(data["mode"].item())
        paths = data["paths"].astype(str).tolist()
        matrix = data["embeddings"]
    if (mode not in DIMENSIONS or matrix.ndim != 2 or
            matrix.shape != (len(paths), DIMENSIONS[mode]) or not paths):
        raise ValueError("Invalid index metadata or dimensions.")
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise ValueError("Unsafe path in catalog index.")
    return mode, paths, normalize(matrix)


def rank(matrix, query, top_k=8):
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        raise ValueError("Query and index embedding dimensions differ.")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50.")
    scores = np.clip(normalize(matrix) @ normalize(query), -1.0, 1.0)
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(i), float(scores[i])) for i in order]
