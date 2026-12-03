"""Reusable PyTorch CNN architecture, training, and inference functions."""

import os
import time

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataset_service import PROJECT_ROOT, dataset_snapshot

IMAGE_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MODEL_PATH = PROJECT_ROOT / "models" / "tomato_cnn.pth"


class TomatoCNN(nn.Module):
    """Three convolution/pooling blocks followed by a compact classifier."""

    def __init__(self, number_of_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 8, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, number_of_classes),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


class ImagePathDataset(Dataset):
    """Load verified paths while applying the same RGB resize and scaling."""

    def __init__(self, paths, labels, training=False):
        self.paths = paths
        self.labels = labels
        base = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
        if training:
            base.append(transforms.RandomHorizontalFlip())
        base.extend([transforms.ToTensor()])
        self.transform = transforms.Compose(base)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
            return self.transform(image), self.labels[index]


def _dataset_loaders(batch_size, progress_callback=None, include_training=True):
    snapshot = dataset_snapshot()
    if not snapshot["available"]:
        raise RuntimeError(snapshot["error"])
    class_names = [row["name"] for row in snapshot["classes"]]
    if not class_names:
        raise RuntimeError("The dataset has no class folders.")
    class_indices = {name: index for index, name in enumerate(class_names)}
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    candidates = []
    for class_name in class_names:
        if include_training:
            candidates.extend(
                (path, class_indices[class_name], "train")
                for path in snapshot["paths"]["train"].get(class_name, [])
            )
        candidates.extend(
            (path, class_indices[class_name], "val")
            for path in snapshot["paths"]["val"].get(class_name, [])
        )
    invalid_images = 0
    for checked, (path, label, split) in enumerate(candidates, start=1):
        try:
            with Image.open(path) as image:
                image.verify()
            if split == "train":
                train_paths.append(path)
                train_labels.append(label)
            else:
                val_paths.append(path)
                val_labels.append(label)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            invalid_images += 1
        if progress_callback and (checked % 250 == 0 or checked == len(candidates)):
            progress_callback({
                "stage": "validating",
                "checked": checked,
                "total": len(candidates),
                "invalid_images": invalid_images,
            })
    if (include_training and not train_paths) or not val_paths:
        raise RuntimeError("Both training and validation images are required.")

    train_loader = None
    if include_training:
        train_loader = DataLoader(
            ImagePathDataset(train_paths, train_labels, training=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )
    val_loader = DataLoader(
        ImagePathDataset(val_paths, val_labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return class_names, train_loader, val_loader, invalid_images


def model_parameter_count(number_of_classes):
    return sum(parameter.numel() for parameter in TomatoCNN(number_of_classes).parameters())


def train_model(epochs, progress_callback):
    """Train and save the CNN; report actual epoch metrics through callback."""
    torch.manual_seed(1337)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        device = torch.device("cpu")
    class_names, train_loader, val_loader, invalid_images = _dataset_loaders(
        BATCH_SIZE, progress_callback
    )
    model = TomatoCNN(len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    best_val_accuracy = -1.0
    started_at = time.perf_counter()
    progress_callback({
        "stage": "training",
        "epoch": 0,
        "history": {key: values[:] for key, values in history.items()},
        "best_val_accuracy": 0.0,
        "elapsed_seconds": 0.0,
    })

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_seen += labels.size(0)

        model.eval()
        val_loss_total = 0.0
        val_correct = 0
        val_seen = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss_total += loss_function(logits, labels).item() * labels.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_seen += labels.size(0)

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss_total / train_seen,
            "val_loss": val_loss_total / val_seen,
            "train_accuracy": train_correct / train_seen,
            "val_accuracy": val_correct / val_seen,
        }
        for key in history:
            history[key].append(metrics[key])
        if metrics["val_accuracy"] > best_val_accuracy:
            best_val_accuracy = metrics["val_accuracy"]
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = MODEL_PATH.with_suffix(".tmp")
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": class_names,
                "invalid_images": invalid_images,
                "image_size": IMAGE_SIZE,
                "history": {key: values[:] for key, values in history.items()},
                "best_val_accuracy": best_val_accuracy,
                "elapsed_seconds": time.perf_counter() - started_at,
                "config": {
                    "epochs": epochs,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "optimizer": "Adam",
                    "loss": "CrossEntropyLoss",
                },
            }, temporary_path)
            temporary_path.replace(MODEL_PATH)
        progress_callback({
            **metrics,
            "history": {key: values[:] for key, values in history.items()},
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": time.perf_counter() - started_at,
        })

    elapsed_seconds = time.perf_counter() - started_at
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    checkpoint.update({
        "history": {key: values[:] for key, values in history.items()},
        "best_val_accuracy": best_val_accuracy,
        "elapsed_seconds": elapsed_seconds,
        "invalid_images": invalid_images,
        "config": {
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "image_size": IMAGE_SIZE,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
        },
    })
    temporary_path = MODEL_PATH.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(MODEL_PATH)

    return {
        **history,
        "best_val_accuracy": best_val_accuracy,
        "elapsed_seconds": elapsed_seconds,
        "class_names": class_names,
        "invalid_images": invalid_images,
        "model_path": str(MODEL_PATH),
        "config": {
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "image_size": IMAGE_SIZE,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
        },
    }


def load_model():
    if not MODEL_PATH.is_file():
        return None, None, None
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    model = TomatoCNN(len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names, checkpoint


def predict_image(image):
    """Predict probabilities for an RGB PIL image using training preprocessing."""
    model, class_names, _ = load_model()
    if model is None:
        raise FileNotFoundError("No trained CNN model is available. Train the model first.")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).tolist()
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "predicted_class": class_names[best_index],
        "confidence": probabilities[best_index],
        "probabilities": [
            {"class_name": name, "probability": probability}
            for name, probability in zip(class_names, probabilities)
        ],
    }


def evaluate_model():
    """Return validation predictions and sklearn metrics from the saved model."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    model, class_names, checkpoint = load_model()
    if model is None:
        raise FileNotFoundError("No trained CNN model is available. Train the model first.")
    _, _, val_loader, _ = _dataset_loaders(BATCH_SIZE, include_training=False)
    expected, predicted = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images)
            expected.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())

    report = classification_report(
        expected,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=list(range(len(class_names))))
    return {
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "accuracy": accuracy_score(expected, predicted),
        "support": len(expected),
        "config": checkpoint["config"],
    }
