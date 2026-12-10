import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.siamese_resnet import EMBEDDING_SIZE, SiameseResNet
from src.preprocessing.preprocess_dataset import preprocess_gray_array
from src.training.train_writer_aware_v3 import centroid_distance


class TestSignaturePipeline(unittest.TestCase):
    def test_preprocess_gray_array_valid_and_blank(self):
        img = np.full((300, 500), 255, dtype=np.uint8)
        img[100:150, 150:350] = 0
        gray, binary = preprocess_gray_array(img)
        self.assertEqual(gray.shape, (224, 224))
        self.assertEqual(binary.shape, (224, 224))
        self.assertEqual(gray.dtype, np.uint8)

        blank = np.full((224, 224), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            preprocess_gray_array(blank)

    def test_siamese_resnet_v3_checkpoint_and_normalization(self):
        ckpt_path = ROOT / "models/writer_aware_siamese_model_v3.pth"
        thr_path = ROOT / "reports/writer_aware/decision_threshold_v3.json"
        self.assertTrue(ckpt_path.is_file(), "V3 checkpoint missing")
        self.assertTrue(thr_path.is_file(), "V3 threshold JSON missing")

        model = SiameseResNet(pretrained=False)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            emb = model.cnn(x)
        self.assertEqual(emb.shape, (2, EMBEDDING_SIZE))
        norms = torch.norm(emb, p=2, dim=1).numpy()
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)

        with open(thr_path, "r", encoding="utf-8") as f:
            thr = json.load(f)["threshold"]
        self.assertGreater(thr, 0.0)

    def test_centroid_distance(self):
        refs = np.eye(8, EMBEDDING_SIZE, dtype=np.float32)
        centroid = np.mean(refs, axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        self.assertAlmostEqual(centroid_distance(centroid, refs), 0.0, places=6)

        opposite = -centroid
        self.assertAlmostEqual(centroid_distance(opposite, refs), 2.0, places=5)

    def test_sqlite_enrollment_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_enrollments.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE enrolled_people (name TEXT PRIMARY KEY, embeddings BLOB NOT NULL)"
            )
            embs = np.random.randn(8, EMBEDDING_SIZE).astype(np.float32)
            conn.execute(
                "INSERT INTO enrolled_people VALUES (?, ?)",
                ("Alice", embs.tobytes()),
            )
            conn.commit()

            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO enrolled_people VALUES (?, ?)",
                    ("Alice", embs.tobytes()),
                )

            row = conn.execute(
                "SELECT embeddings FROM enrolled_people WHERE name = ?", ("Alice",)
            ).fetchone()
            conn.close()
            loaded = np.frombuffer(row[0], dtype=np.float32).reshape(8, EMBEDDING_SIZE)
            np.testing.assert_array_equal(loaded, embs)


if __name__ == "__main__":
    unittest.main()
