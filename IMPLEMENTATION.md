# IntelliShop — runnable reference implementation

This independent educational implementation was created for the portfolio after the internship. It demonstrates the search pipeline described in the existing case study; it is **not** the original IBM team source code, dataset, evaluation or React application.

## Quick start: offline demo

Requires Python 3.10+. From the repository root:

```bash
python -m venv .venv
# Activate .venv: Windows: .venv\Scripts\activate ; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python demo_catalog.py
python build_index.py
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 and select any image from the generated catalog; the same image should appear near the top. The default uses a 48-dimensional color histogram baseline, not a learned semantic model. The generated catalog is twelve synthetic illustrations; it is not the internship dataset.

## ResNet50 mode

Install the optional dependencies with `pip install -r requirements-resnet.txt`. Put images you have permission to use into `catalog/`, run `python build_index.py --mode resnet50`, then restart the server. The model uses torchvision pretrained weights (downloads on first use), removes the classification layer and yields normalized 2,048-D features. The same embedding adapter is used for indexing and query.

## Project map

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI service and static image routes |
| `embeddings.py` | Decoding, normalization, color baseline and optional ResNet50 |
| `search_index.py` | Compact index serialization and exact cosine ranking |
| `build_index.py` | Offline catalog indexing CLI |
| `demo_catalog.py` | Generates synthetic sample product illustrations |
| `index.html` | Accessible local browser interface |
| `test_search.py` | Regression and API integration tests |
| `requirements*.txt` | Core and optional model dependencies |

## API

- `GET /health`: index readiness, embedding mode and item count.
- `POST /search?top_k=8`: multipart field `image`, returns ranked paths, similarity scores and image URLs.
- `GET /docs`: interactive OpenAPI documentation.

```bash
curl -F "image=@catalog/navy-shirt.png" "http://127.0.0.1:8000/search?top_k=8"
python -m unittest -v test_search
```

## Scope

Local learning demo only. No authentication, production deployment, distributed vector database, model fine-tuning, real inventory, or claimed production accuracy. Rebuild the index on catalog changes and restart the app. Cosine similarity is not a probability. ResNet50 mode requires a compatible PyTorch/TorchVision installation and network access for model weights.
