"""Training routines for manually specified binary logic-gate data."""

from itertools import product

import torch
from torch import nn

PERCEPTRON_EPOCH_LIMIT = 100
PERCEPTRON_LEARNING_RATE = 0.1
MLP_EPOCHS = 3000
MLP_LEARNING_RATE = 0.03

GATE_OUTPUTS = {
    "or": (0, 1, 1, 1),
    "and": (0, 0, 0, 1),
    "xor": (0, 1, 1, 0),
}


def _truth_table(gate):
    inputs = list(product((0, 1), repeat=2))
    return [
        {"x1": x1, "x2": x2, "expected": expected}
        for (x1, x2), expected in zip(inputs, GATE_OUTPUTS[gate])
    ]


def _accuracy(rows, predictions):
    correct = sum(row["expected"] == prediction for row, prediction in zip(rows, predictions))
    return correct / len(rows) * 100


def _train_perceptron(gate):
    rows = _truth_table(gate)
    weights = [0.0, 0.0]
    bias = 0.0
    converged = False

    # Apply the perceptron update to each misclassified example until an epoch is error-free.
    for epoch in range(1, PERCEPTRON_EPOCH_LIMIT + 1):
        errors = 0
        for row in rows:
            net_input = (
                weights[0] * row["x1"]
                + weights[1] * row["x2"]
                + bias
            )
            prediction = int(net_input >= 0)
            error = row["expected"] - prediction
            if error:
                weights[0] += PERCEPTRON_LEARNING_RATE * error * row["x1"]
                weights[1] += PERCEPTRON_LEARNING_RATE * error * row["x2"]
                bias += PERCEPTRON_LEARNING_RATE * error
                errors += 1
        if errors == 0:
            converged = True
            break

    predictions = [
        int(weights[0] * row["x1"] + weights[1] * row["x2"] + bias >= 0)
        for row in rows
    ]
    return {
        "gate": gate,
        "architecture": "2 inputs -> 1 output (step activation)",
        "truth_table": rows,
        "predictions": predictions,
        "accuracy": _accuracy(rows, predictions),
        "learned": converged and predictions == [row["expected"] for row in rows],
        "epochs": epoch,
        "weights": [round(weight, 6) for weight in weights],
        "bias": round(bias, 6),
    }


def _train_xor():
    # Keep initialization repeatable so each click can be compared consistently.
    torch.manual_seed(7)
    inputs = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
        nn.Sigmoid(),
    )
    loss_function = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LEARNING_RATE)
    losses = []

    # Full-batch training uses the four manually defined XOR examples on every epoch.
    for _ in range(MLP_EPOCHS):
        optimizer.zero_grad()
        probabilities = model(inputs)
        loss = loss_function(probabilities, targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    with torch.no_grad():
        probabilities = model(inputs).squeeze(1).tolist()
    predictions = [int(probability >= 0.5) for probability in probabilities]
    rows = _truth_table("xor")

    first_layer = model[0]
    output_layer = model[2]
    return {
        "gate": "xor",
        "architecture": "2 inputs -> 4 hidden neurons (ReLU) -> 1 sigmoid output",
        "truth_table": rows,
        "predictions": predictions,
        "probabilities": [round(probability, 6) for probability in probabilities],
        "accuracy": _accuracy(rows, predictions),
        "epochs": MLP_EPOCHS,
        "losses": losses,
        "weights": {
            "input_to_hidden": first_layer.weight.detach().tolist(),
            "hidden_bias": first_layer.bias.detach().tolist(),
            "hidden_to_output": output_layer.weight.detach().tolist(),
            "output_bias": output_layer.bias.detach().tolist(),
        },
    }


def train_experiment(gate):
    """Train one supported experiment and return its measured results."""
    if gate in ("or", "and"):
        return _train_perceptron(gate)
    if gate == "xor":
        return _train_xor()
    raise ValueError("gate must be one of: or, and, xor")
