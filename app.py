"""Flask dashboard for logic-gate and tomato-leaf classification experiments."""

import io
import threading

from flask import Flask, jsonify, render_template, request, send_file, url_for
from PIL import Image, UnidentifiedImageError

from cnn_train import (
    MODEL_PATH,
    evaluate_model,
    load_model,
    model_parameter_count,
    predict_image,
    train_model,
)
from and_perceptron import train_and_perceptron
from dataset_service import (
    PROJECT_ROOT,
    dataset_snapshot,
    eda_summary,
    gallery_samples,
    resolve_image,
)
from or_perceptron import train_or_perceptron
from xor_mlp import train_xor_mlp

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png"}

EXPERIMENTS = {
    "or": {
        "title": "Perceptron - OR Gate",
        "group": "Perceptron",
        "intro": "Train a single-layer perceptron to produce 1 when either input is 1.",
        "architecture": "2 inputs -> 1 output (step activation)",
        "truth_table": [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)],
        "source_filename": "or_perceptron.py",
    },
    "and": {
        "title": "Perceptron - AND Gate",
        "group": "Perceptron",
        "intro": "Train a single-layer perceptron to produce 1 only when both inputs are 1.",
        "architecture": "2 inputs -> 1 output (step activation)",
        "truth_table": [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)],
        "source_filename": "and_perceptron.py",
    },
    "xor": {
        "title": "MLP - XOR Gate",
        "group": "MLP",
        "intro": (
            "XOR is not linearly separable, so this experiment uses a hidden layer "
            "to learn its decision boundary."
        ),
        "architecture": "2 inputs -> 4 hidden neurons (ReLU) -> 1 sigmoid output",
        "truth_table": [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)],
        "source_filename": "xor_mlp.py",
    },
}

GATE_TRAINERS = {
    "and": train_and_perceptron,
    "or": train_or_perceptron,
    "xor": train_xor_mlp,
}

_training_lock = threading.Lock()
_training_state = {
    "status": "idle",
    "epoch": 0,
    "epochs": 0,
    "history": {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    },
    "error": None,
}


def _dashboard(section, workspace, gate=None):
    return render_template(
        "dashboard.html",
        section=section,
        gate=gate,
        workspace=workspace,
        model_available=MODEL_PATH.is_file(),
    )


def _render_workspace(section):
    if section == "home":
        snapshot = dataset_snapshot()
        return render_template(
            "partials/home.html",
            dataset=snapshot,
            model_available=MODEL_PATH.is_file(),
        )
    if section == "dataset":
        snapshot = dataset_snapshot()
        return render_template(
            "partials/dataset.html",
            dataset=snapshot,
            gallery=gallery_samples(),
        )
    if section == "eda":
        return render_template("partials/eda.html")
    if section == "cnn":
        snapshot = dataset_snapshot()
        class_count = len(snapshot["classes"]) if snapshot["available"] else 0
        return render_template(
            "partials/cnn.html",
            model_available=MODEL_PATH.is_file(),
            class_count=class_count,
            parameter_count=model_parameter_count(class_count) if class_count else 0,
        )
    if section == "about":
        return render_template("partials/about.html", dataset=dataset_snapshot())
    return None


@app.get("/")
def home():
    return _dashboard("home", _render_workspace("home"))


@app.get("/dataset")
def dataset_page():
    return _dashboard("dataset", _render_workspace("dataset"))


@app.get("/eda")
def eda_page():
    return _dashboard("eda", _render_workspace("eda"))


@app.get("/cnn")
def cnn_page():
    return _dashboard("cnn", _render_workspace("cnn"))


@app.get("/about")
def about_page():
    return _dashboard("about", _render_workspace("about"))


@app.get("/workspace/<section>")
def workspace_fragment(section):
    workspace = _render_workspace(section)
    if workspace is None:
        return "Workspace not found", 404
    return workspace


@app.get("/experiment/<gate>")
def experiment_page(gate):
    experiment = EXPERIMENTS.get(gate)
    if experiment is None:
        return "Experiment not found", 404
    workspace = render_template(
        "experiment.html",
        gate=gate,
        experiment=experiment,
    )
    return _dashboard("experiment", workspace, gate=gate)


@app.get("/workspace/experiment/<gate>")
def experiment_fragment(gate):
    experiment = EXPERIMENTS.get(gate)
    if experiment is None:
        return "Experiment not found", 404
    return render_template("experiment.html", gate=gate, experiment=experiment)


@app.post("/api/train/<gate>")
def train_gate(gate):
    if gate not in EXPERIMENTS:
        return jsonify({"error": "Unknown experiment"}), 404
    return jsonify(GATE_TRAINERS[gate]())


@app.get("/dataset/image/<split>/<path:class_name>/<path:filename>")
def dataset_image(split, class_name, filename):
    path = resolve_image(split, class_name, filename)
    if path is None:
        return "Dataset image not found", 404
    return send_file(path)


@app.get("/api/dataset/summary")
def dataset_summary_api():
    snapshot = dataset_snapshot()
    if not snapshot["available"]:
        return jsonify({"error": snapshot["error"]}), 404
    return jsonify({
        "available": True,
        "train_total": snapshot["train_total"],
        "val_total": snapshot["val_total"],
        "total": snapshot["total"],
        "class_count": len(snapshot["classes"]),
        "classes": snapshot["classes"],
        "image_dimensions": snapshot["image_dimensions"],
        "image_formats": snapshot["image_formats"],
        "invalid_images": snapshot["invalid_images"],
        "gallery": gallery_samples(),
    })


@app.get("/api/dataset/eda")
def dataset_eda_api():
    summary = eda_summary()
    if not summary["available"]:
        return jsonify({"error": summary["error"]}), 404
    return jsonify(summary)


def _run_cnn_training(epochs):
    global _training_state

    def update_progress(metrics):
        with _training_lock:
            if metrics.get("stage") == "validating":
                _training_state.update({
                    "status": "running",
                    "stage": "validating",
                    "checked": metrics["checked"],
                    "total": metrics["total"],
                    "invalid_images": metrics["invalid_images"],
                    "error": None,
                })
                return
            _training_state.update({
                "status": "running",
                "stage": "training",
                "epoch": metrics["epoch"],
                "epochs": epochs,
                "history": metrics["history"],
                "best_val_accuracy": metrics["best_val_accuracy"],
                "elapsed_seconds": metrics["elapsed_seconds"],
                "error": None,
            })

    try:
        results = train_model(epochs, update_progress)
        with _training_lock:
            _training_state.update({
                "status": "completed",
                "epoch": epochs,
                "epochs": epochs,
                "history": {
                    key: results[key]
                    for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy")
                },
                "best_val_accuracy": results["best_val_accuracy"],
                "elapsed_seconds": results["elapsed_seconds"],
                "config": results["config"],
                "invalid_images": results["invalid_images"],
                "model_available": True,
                "error": None,
            })
    except Exception as error:
        with _training_lock:
            _training_state.update({
                "status": "failed",
                "error": str(error),
            })


@app.post("/api/cnn/train")
def start_cnn_training():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        body = {}
    try:
        epochs = int(body.get("epochs", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "Epochs must be an integer from 1 to 30."}), 400
    if epochs < 1 or epochs > 30:
        return jsonify({"error": "Epochs must be between 1 and 30."}), 400

    global _training_state
    with _training_lock:
        if _training_state["status"] == "running":
            return jsonify({"error": "CNN training is already running."}), 409
        _training_state = {
            "status": "running",
            "epoch": 0,
            "epochs": epochs,
            "history": {
                "train_loss": [],
                "val_loss": [],
                "train_accuracy": [],
                "val_accuracy": [],
            },
            "error": None,
        }
    worker = threading.Thread(target=_run_cnn_training, args=(epochs,), daemon=True)
    worker.start()
    return jsonify({"status": "running", "epochs": epochs}), 202


@app.get("/api/cnn/status")
def cnn_training_status():
    with _training_lock:
        state = dict(_training_state)
        state["history"] = {
            key: values[:] for key, values in _training_state["history"].items()
        }
    if state["status"] == "idle" and MODEL_PATH.is_file():
        _, _, checkpoint = load_model()
        if checkpoint and checkpoint.get("history"):
            history = checkpoint["history"]
            epochs = checkpoint.get("config", {}).get(
                "epochs", len(history.get("train_loss", []))
            )
            state.update({
                "status": "completed",
                "stage": "completed",
                "epoch": len(history.get("train_loss", [])),
                "epochs": epochs,
                "history": history,
                "best_val_accuracy": checkpoint.get("best_val_accuracy"),
                "elapsed_seconds": checkpoint.get("elapsed_seconds"),
                "invalid_images": checkpoint.get("invalid_images", 0),
                "config": checkpoint.get("config"),
            })
    state["model_available"] = MODEL_PATH.is_file()
    return jsonify(state)


@app.post("/api/cnn/predict")
def cnn_predict():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"error": "Choose a JPG, JPEG, or PNG image first."}), 400
    extension = "." + upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
    if extension not in ALLOWED_UPLOAD_EXTENSIONS:
        return jsonify({"error": "Only JPG, JPEG, and PNG images are allowed."}), 400
    try:
        image = Image.open(io.BytesIO(upload.read()))
        if image.width * image.height > 25_000_000:
            return jsonify({"error": "The uploaded image is too large to process."}), 400
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify({"error": "The uploaded file is not a valid image."}), 400
    try:
        return jsonify(predict_image(image))
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 409


@app.get("/api/cnn/evaluation")
def cnn_evaluation():
    try:
        return jsonify(evaluate_model())
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 409
    except Exception as error:
        app.logger.exception("CNN validation evaluation failed")
        return jsonify({"error": str(error)}), 500


@app.get("/cnn/source")
def cnn_source():
    source_files = ("cnn_model.py", "cnn_train.py")
    source = "\n\n".join(
        (PROJECT_ROOT / filename).read_text(encoding="utf-8")
        for filename in source_files
    )
    return app.response_class(source, mimetype="text/plain")


@app.get("/logic-gates/source")
def logic_gates_source():
    gate = request.args.get("gate", "and")
    experiment = EXPERIMENTS.get(gate)
    if experiment is None:
        return "Experiment not found", 404
    source_path = PROJECT_ROOT / experiment["source_filename"]
    return app.response_class(source_path.read_text(encoding="utf-8"), mimetype="text/plain")


if __name__ == "__main__":
    app.run(debug=True)
