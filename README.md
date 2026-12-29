# IntelliShop | Visual Product Search

**Computer vision · Content-based image retrieval · E-commerce**

An AI/ML internship project that lets shoppers search a fashion catalog by uploading an image rather than typing product keywords. The system extracts visual features, compares them with catalog embeddings, and ranks the most visually similar products.

> **Repository status:** Project case study and technical documentation. The application source code and dataset are not currently published in this repository, so this is not a runnable release.

## Project at a glance

| Catalog used | Embedding size | Search results |
| :---: | :---: | :---: |
| **6,000** product images | **2,048** features per image | **Top 8** matches |

## My contribution

AI/ML engineering as part of a four-member team during the IBM internship program. My work focused on the image representation and similarity-retrieval pipeline: pretrained ResNet50 feature extraction, consistent preprocessing, embedding normalization, cosine similarity and ranking.

## System architecture

```mermaid
flowchart TB
    subgraph Offline[Offline catalog preparation]
      C[Product image catalog] --> P[Image preprocessing]
      P --> R[Pretrained ResNet50]
      R --> E[Normalized 2048-D embeddings]
      E --> S[(Catalog embeddings and metadata)]
    end
    subgraph Online[Online visual search]
      U[Upload query image] --> A[FastAPI search endpoint]
      A --> Q[Same preprocessing and ResNet50]
      Q --> V[Query embedding]
      V --> M[Cosine similarity and ranking]
      S --> M
      M --> T[Top 8 products with similarity scores]
      T --> F[React and TypeScript interface]
    end
```

## Why this approach?

- **ResNet50:** Transfer learning provides meaningful visual representations without training a CNN from scratch.
- **Embedding reuse:** Catalog features can be computed offline, avoiding repeated model inference during each search.
- **Cosine similarity:** Compares embedding direction to rank visual matches; a higher similarity score indicates closer feature alignment, not a calibrated probability.
- **Consistent preprocessing:** Uses the same transformation pipeline for catalog and query images to keep embeddings comparable.

## Tech stack

| Layer | Tools and methods |
| --- | --- |
| Computer vision | Python, pretrained ResNet50, image preprocessing |
| Retrieval | Content-based image retrieval, normalized embeddings, cosine similarity |
| API | FastAPI, REST |
| Data | SQLite, SQLAlchemy, catalog metadata |
| UI | React, TypeScript |

## Search workflow

1. Upload an image of a fashion item.
2. The search service converts it to a normalized feature vector.
3. The ranking engine compares this vector to the catalog embeddings.
4. The API returns the eight highest-scoring product candidates for display.

## Evaluation and limitations

The project used a working catalog of 6,000 images. A meaningful evaluation should measure retrieval relevance (e.g., precision@8 or recall@8), inference latency and robustness to lighting, pose and background changes. Visual similarity does not guarantee identical products, size availability or category correctness. No independently reproducible benchmark or live demo is included here.

## Further work

- Publish authorized source code with dependency and setup instructions.
- Add reproducible retrieval evaluation, demo screenshots and sample queries.
- Explore approximate nearest-neighbor indexing for larger catalogs.

---

[Back to my portfolio](https://github.com/Vaishnavi-Yadav07) · [LinkedIn](https://www.linkedin.com/in/vaishnaviyadav07/)
