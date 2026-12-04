import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app import app
from cnn_model import TomatoCNN
from cnn_train import model_parameter_count
from dataset_service import dataset_snapshot


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.snapshot = dataset_snapshot()

    def test_dashboard_pages_render_with_existing_gate_pages(self):
        for path in (
            "/",
            "/dataset",
            "/eda",
            "/cnn",
            "/about",
            "/experiment/or",
            "/experiment/and",
            "/experiment/xor",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_static_assets_are_served_from_the_project_root(self):
        for path in ("/static/style.css", "/static/experiments.js"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertGreater(len(response.data), 0)
                response.close()

    def test_gate_training_routes_use_the_split_implementations(self):
        for gate, expected in (
            ("and", [0, 0, 0, 1]),
            ("or", [0, 1, 1, 1]),
            ("xor", [0, 1, 1, 0]),
        ):
            with self.subTest(gate=gate):
                response = self.client.post(f"/api/train/{gate}")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json()["predictions"], expected)

    def test_workspace_fragments_and_source_routes_exist(self):
        for path in (
            "/workspace/home",
            "/workspace/dataset",
            "/workspace/eda",
            "/workspace/cnn",
            "/workspace/about",
            "/workspace/experiment/or",
            "/workspace/experiment/and",
            "/workspace/experiment/xor",
            "/cnn/source",
            "/logic-gates/source",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
        self.assertIn(
            b"def train_and_perceptron",
            self.client.get("/logic-gates/source?gate=and").data,
        )
        self.assertEqual(self.client.get("/logic-gates/source?gate=unknown").status_code, 404)
        self.assertEqual(self.client.get("/workspace/unknown").status_code, 404)

    def test_dataset_summary_and_eda_use_local_data(self):
        if not self.snapshot["available"]:
            self.skipTest("Local tomato dataset folders are not available.")
        summary_response = self.client.get("/api/dataset/summary")
        self.assertEqual(summary_response.status_code, 200)
        summary = summary_response.get_json()
        self.assertEqual(summary["total"], summary["train_total"] + summary["val_total"])
        self.assertEqual(summary["class_count"], len(self.snapshot["classes"]))
        self.assertGreater(summary["total"], 0)

        eda_response = self.client.get("/api/dataset/eda")
        self.assertEqual(eda_response.status_code, 200)
        eda = eda_response.get_json()
        self.assertGreater(eda["analyzed_images"], 0)
        self.assertEqual(len(eda["histograms"]["red"]), 256)
        self.assertEqual(len(eda["property_rows"]), eda["analyzed_images"])

    def test_dataset_gallery_image_route_rejects_unknown_paths(self):
        if not self.snapshot["available"]:
            self.skipTest("Local tomato dataset folders are not available.")
        response = self.client.get("/api/dataset/summary")
        sample = response.get_json()["gallery"][0]
        image_response = self.client.get(sample["url"])
        self.assertEqual(image_response.status_code, 200)
        image_response.close()
        self.assertEqual(self.client.get("/dataset/image/train/not-a-class/../secret.jpg").status_code, 404)

    def test_cnn_model_shape_and_prediction_upload_validation(self):
        model = TomatoCNN(10)
        self.assertGreater(model_parameter_count(10), 0)
        self.assertEqual(tuple(model.forward(torch.zeros(1, 3, 128, 128)).shape), (1, 10))
        self.assertEqual(self.client.post("/api/cnn/predict").status_code, 400)
        self.assertEqual(
            self.client.post(
                "/api/cnn/predict",
                data={"image": (io.BytesIO(b"not an image"), "leaf.gif")},
                content_type="multipart/form-data",
            ).status_code,
            400,
        )

    def test_cnn_training_epoch_configuration_is_validated(self):
        self.assertEqual(
            self.client.post("/api/cnn/train", json={"epochs": 0}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/cnn/train", json={"epochs": 31}).status_code,
            400,
        )

    def test_cnn_training_job_reports_completed_results(self):
        history = {
            "train_loss": [1.2],
            "val_loss": [1.1],
            "train_accuracy": [0.4],
            "val_accuracy": [0.5],
        }

        def fake_training(epochs, progress_callback):
            progress_callback({
                "epoch": 1,
                "history": history,
                "best_val_accuracy": 0.5,
                "elapsed_seconds": 0.2,
            })
            return {
                **history,
                "best_val_accuracy": 0.5,
                "elapsed_seconds": 0.2,
                "invalid_images": 0,
                "config": {"epochs": epochs},
            }

        with patch("app.train_model", side_effect=fake_training):
            response = self.client.post("/api/cnn/train", json={"epochs": 1})
            self.assertEqual(response.status_code, 202)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = self.client.get("/api/cnn/status").get_json()
                if status["status"] != "running":
                    break
                time.sleep(0.01)
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["history"]["val_accuracy"], [0.5])

    def test_cnn_training_persists_the_full_history(self):
        class SmallModel(nn.Module):
            def __init__(self, number_of_classes):
                super().__init__()
                self.classifier = nn.Linear(3, number_of_classes)

            def forward(self, inputs):
                return self.classifier(inputs.mean(dim=(2, 3)))

        from cnn_train import train_model

        images = torch.rand(4, 3, 128, 128)
        labels = torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pth"
            with (
                patch("cnn_train.TomatoCNN", SmallModel),
                patch("cnn_train.MODEL_PATH", model_path),
                patch("cnn_train._dataset_loaders", return_value=(["healthy", "diseased"], loader, loader, 0)),
            ):
                result = train_model(2, lambda metrics: None)
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

        self.assertEqual(len(result["train_loss"]), 2)
        self.assertEqual(checkpoint["history"], {
            key: result[key]
            for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy")
        })
        self.assertEqual(checkpoint["config"]["epochs"], 2)
        self.assertGreater(checkpoint["elapsed_seconds"], 0)

    def test_about_and_source_pages_have_project_content(self):
        self.assertIn(b"Future scope", self.client.get("/about").data)
        source = self.client.get("/cnn/source")
        self.assertEqual(source.status_code, 200)
        self.assertIn(b"class TomatoCNN", source.data)
        self.assertIn(b"def train_model", source.data)


if __name__ == "__main__":
    unittest.main()
