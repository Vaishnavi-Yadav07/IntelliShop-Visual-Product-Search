"""Tests for ranking, decoding, indexing and the local API."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import app
from demo_catalog import generate
from embeddings import decode_image, embed
from search_index import build_catalog, load_index, rank


class SearchTests(unittest.TestCase):
    def test_exact_cosine(self):
        matrix = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        self.assertEqual([i for i, _ in rank(matrix, np.array([1., 0.]), 3)], [0, 1, 2])

    def test_invalid_upload(self):
        with self.assertRaises(ValueError):
            decode_image(b"not an image")

    def test_catalog_round_trip_and_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            catalog = root / "catalog"
            index = root / "index.npz"
            self.assertEqual(generate(catalog), 12)
            self.assertEqual(build_catalog(catalog, index, "histogram"), 12)
            mode, paths, vectors = load_index(index)
            photo = catalog / "navy-shirt.png"
            query = embed(decode_image(photo.read_bytes()), mode)
            best, score = rank(vectors, query, 1)[0]
            self.assertEqual(paths[best], photo.name)
            self.assertAlmostEqual(score, 1.0, places=5)
            with patch.object(app, "INDEX", index):
                app.get_index.cache_clear()
                client = TestClient(app.app)
                self.assertEqual(client.get("/health").json()["items"], 12)
                resp = client.post("/search?top_k=8", files={"image": (photo.name, photo.read_bytes(), "image/png")})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(resp.json()["results"]), 8)
                self.assertEqual(resp.json()["results"][0]["product"], photo.name)
                self.assertEqual(client.post("/search", files={"image": ("invalid.png", b"invalid", "image/png")}).status_code, 400)
                app.get_index.cache_clear()


if __name__ == "__main__":
    unittest.main()
