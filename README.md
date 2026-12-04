"# Tomato Leaf Disease Detection and Classification

An educational project that progresses from binary logic-gate neural networks to
tomato-leaf image exploration and convolutional neural-network classification.
The Flask dashboard exposes the experiments, dataset statistics, training,
validation evaluation, and image prediction workflows.

## Project objectives

- Implement and inspect AND and OR perceptrons and an XOR multi-layer perceptron.
- Load the local tomato-leaf dataset and explore its class distribution and image
  properties.
- Train a CNN, review validation metrics, and predict the class of an uploaded
  leaf image.

## Development versions

### Version 1.0 – Basic neural-network models

- `and_perceptron.py`: trains a single-layer perceptron for the AND gate.
- `or_perceptron.py`: trains a single-layer perceptron for the OR gate.
- `xor_mlp.py`: trains a multi-layer perceptron for the XOR gate.

Each program can be run directly with Python to print its measured results.

### Version 2.0 – Dataset loading and EDA

`dataset_service.py` discovers local `train/` and `val/` image folders, reports
image information, creates a sample gallery, and computes EDA statistics.
`app.py` provides the Flask dashboard, navigation, dataset and EDA views, and
the corresponding API routes.

### Version 3.0 – CNN model

`cnn_model.py` defines the CNN architecture. `cnn_train.py` handles dataset
validation, training, checkpoint loading, prediction, and evaluation.
Checkpoints are stored in `models/`; focused project tests are in `tests/`.

## Technologies

Python, PyTorch, Torchvision, Flask, NumPy, Pandas, Matplotlib, Pillow,
Scikit-learn, HTML, CSS, and JavaScript.

## Project structure

```text
Tomato_Leaf_Disease_Prediciton/
├── .gitignore
├── and_perceptron.py
├── or_perceptron.py
├── xor_mlp.py
├── dataset_service.py
├── app.py
├── cnn_train.py
├── cnn_model.py
├── models/
├── static/
├── templates/
├── tests/
├── requirements.txt
└── README.md
```

`templates/` includes the dashboard, experiment page, and partial views;
`static/` contains the dashboard styles and JavaScript.

## Installation

From the project root, create a virtual environment:

```powershell
py -m venv .venv
```

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or activate it in Command Prompt:

```bat
.\.venv\Scripts\activate.bat
```

Install the application dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset setup

Place the dataset in the project root using one of these layouts:

```text
train/
├── Tomato___Healthy/
└── Tomato___Disease_Name/
val/
├── Tomato___Healthy/
└── Tomato___Disease_Name/
```

Each split must contain one subdirectory per class with that split's images.
The service discovers sibling `train/` and `val/` folders under the project
directory, so existing custom locations containing both folders can also be
used. Dataset image folders are ignored by Git and should not be committed.

## Run the application

With the virtual environment activated, run:

```powershell
python app.py
```

Open the local address printed by Flask (by default
`http://127.0.0.1:5000`). CNN training starts only when requested from the
dashboard; it is not started automatically. Trained checkpoints are saved under
`models/`.

Run the existing automated tests with:

```powershell
python -m unittest discover -s tests -v
```

## Future enhancements

- Compare transfer-learning models such as ResNet and MobileNet.
- Improve performance through augmentation, tuning, and class-imbalance
  handling.
- Add model export, deployment, and mobile or real-time inference workflows.
- Expand the automated test suite with broader data and model integration tests."
