# IntelliShop | Visual Product Search

**Computer vision · Content-based image retrieval · E-commerce**

An image-to-image product retrieval system inspired by the IntelliShop AI/ML internship project. Instead of typing keywords, a shopper can provide a query image, extract its visual representation, compare it with catalog embeddings, and retrieve visually similar products.

[Run the reference implementation](IMPLEMENTATION.md) · [API source](app.py) · [Search engine](search_index.py) · [Tests](test_search.py)

> **Repository status:** This repository contains the internship case study and a newly created, independent, runnable reference implementation. The original team source code, 6,000-image dataset, React application and evaluation results are not published here. The reference build uses an original synthetic catalog and an offline color-histogram baseline, with optional ResNet50 support.

## Internship project at a glance

| Catalog used in internship | ResNet50 features | Matches returned |
| :---: | :---: | :---: |
| **6,000** product images | **2,048** per image | **Top 8** |

### My contribution
AI/ML engineering as part of a four-member team during the IBM internship program. My work focused on image representation and similarity retrieval: pretrained ResNet50 feature extraction, consistent preprocessing, embedding normalization, cosine similarity and ranking.

## Architecture

```mermaid
flowchart TB
    subgraph Offline[Catalog indexing]
      C[Product images] --> P[Image preprocessing]
      P --> R[Embedding adapter]
      R --> E[Normalized vectors]
      E --> S[(Catalog index)]
    end
    subgraph Online[Visual search]
      U[Upload image] --> A[FastAPI endpoint]
      A --> Q[Same embedding adapter]
      Q --> V[Query vector]
      V --> M[Cosine similarity and ranking]
      S --> M
      M --> T[Top K products with scores]
      T --> F[Search interface]
    end
```

## Run the portfolio demo

Requires Python 3.10 or newer. The following creates 12 synthetic product images and indexes them with a lightweight offline baseline.

```bash
python -m venv .venv
# Activate the virtual environment before installing
pip install -r requirements.txt
python demo_catalog.py
python build_index.py
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000**. Choose a generated image from the catalog folder and search. API documentation is available at '/docs'.

### Optional deep-learning mode

Install `requirements-resnet.txt`, provide authorized product images in the catalog directory, and run `python build_index.py --mode resnet50`. Restart the service. The pretrained model produces normalized 2,048-D vectors. Model weights download on first use. See [implementation guide](IMPLEMENTATION.md) for details and limitations.

## Repository structure

| Module | Responsibility |
| --- | --- |
| [app.py](app.py) | FastAPI endpoints and local web interface routes |
| [embeddings.py](embeddings.py) | Image decoding, baseline features and optional ResNet50 |
| [search_index.py](search_index.py) | Vector index and cosine similarity ranking |
| [build_index.py](build_index.py) | Offline catalog indexing command |
| [demo_catalog.py](demo_catalog.py) | Original synthetic product catalog generator |
| [index.html](index.html) | Browser-based image upload and results |
| [test_search.py](test_search.py) | Automated ranking, validation and API tests |

## Testing

```bash
python -m unittest -v test_search
```

Three tests passed locally: exact cosine ordering, invalid image handling, and synthetic catalog / API round-trip retrieval. ResNet50 mode requires optional dependencies and has not been tested in this environment.

## Technical choices

- **ResNet50:** Transfer learning provides visual features without training a CNN from scratch.
- **Offline indexing:** Catalog representations are computed once and reused.
- **Cosine similarity:** A similarity measure used for ranking, not a probability.
- **Consistent preprocessing:** The catalog and uploaded queries use the same extraction pipeline.

**Internship stack:** Python, ResNet50, FastAPI, SQLite, SQLAlchemy, React and TypeScript. **Reference implementation:** Python, NumPy, Pillow, FastAPI, HTML and JavaScript, optional PyTorch/TorchVision.

This is a learning and portfolio demonstration, not a deployed production service. No performance claim is made for the reference implementation.
