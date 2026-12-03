const workspace = document.getElementById("workspace");
let charts = [];
let pollTimer = null;
let selectedImage = null;

function destroyCharts() {
    charts.forEach((chart) => chart.destroy());
    charts = [];
}

function addCell(row, value, className) {
    const cell = document.createElement("td");
    cell.textContent = value;
    if (className) cell.className = className;
    row.appendChild(cell);
}

function makeChart(canvasId, config) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    if (!window.Chart) {
        canvas.insertAdjacentHTML("afterend", '<p class="inline-status">Charts need an internet connection to load Chart.js.</p>');
        return null;
    }
    return new Chart(canvas, config);
}

function updateChart(canvasId, config) {
    const existing = charts.find((chart) => chart.canvas.id === canvasId);
    if (existing) {
        existing.data = config.data;
        existing.options = config.options;
        existing.update("none");
        return existing;
    }
    const chart = makeChart(canvasId, config);
    if (chart) charts.push(chart);
    return chart;
}

function chartOptions() {
    return {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: { labels: { color: "#b9c1d5", boxWidth: 12, font: { size: 10 } } },
        },
        scales: {
            x: { ticks: { color: "#9ba4bd", maxRotation: 55, minRotation: 0 }, grid: { color: "#29334b" } },
            y: { ticks: { color: "#9ba4bd" }, grid: { color: "#29334b" }, beginAtZero: true },
        },
    };
}

function initializeNavigation() {
    document.querySelectorAll("[data-workspace-url]").forEach((link) => {
        if (link.dataset.navigationBound) return;
        link.dataset.navigationBound = "true";
        link.addEventListener("click", async (event) => {
            event.preventDefault();
            await loadWorkspace(link.dataset.workspaceUrl, link.href, true);
        });
    });
}

async function loadWorkspace(fragmentUrl, pageUrl, pushHistory) {
    if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
    }
    try {
        const response = await fetch(fragmentUrl);
        if (!response.ok) throw new Error("Unable to load this workspace.");
        workspace.innerHTML = await response.text();
        document.querySelectorAll(".nav-link").forEach((link) => {
            link.classList.toggle("active", link.href === pageUrl);
        });
        if (pushHistory) history.pushState({ fragmentUrl }, "", pageUrl);
        const route = fragmentUrl.split("/").filter(Boolean);
        document.body.dataset.section = route[route.length - 1] || "home";
        const gate = pageUrl.startsWith(`${location.origin}/experiment/`) ? pageUrl.split("/").pop() : "";
        document.body.dataset.gate = gate;
        initializeWorkspace();
    } catch (error) {
        workspace.innerHTML = `<section class="card error-card">${error.message}</section>`;
    }
}

function renderGatePredictions(result) {
    const body = document.getElementById("prediction-rows");
    body.replaceChildren();
    result.truth_table.forEach((item, index) => {
        const row = document.createElement("tr");
        const prediction = result.predictions[index];
        addCell(row, item.x1);
        addCell(row, item.x2);
        addCell(row, item.expected);
        addCell(row, prediction);
        addCell(row, prediction === item.expected ? "Correct" : "Incorrect",
            prediction === item.expected ? "match-yes" : "match-no");
        body.appendChild(row);
    });
}

function renderGateLoss(losses) {
    destroyCharts();
    const chart = makeChart("loss-chart", {
        type: "line",
        data: {
            labels: losses.map((_, index) => index + 1),
            datasets: [{ label: "Binary cross-entropy loss", data: losses, borderColor: "#a78bfa", pointRadius: 0, borderWidth: 2 }],
        },
        options: chartOptions(),
    });
    if (chart) charts.push(chart);
}

function renderGateResult(result) {
    const gate = document.body.dataset.gate;
    document.getElementById("results").hidden = false;
    document.getElementById("accuracy").textContent = `${result.accuracy.toFixed(2)}% accuracy`;
    renderGatePredictions(result);
    const perceptronDetails = document.getElementById("perceptron-details");
    const mlpDetails = document.getElementById("mlp-details");
    if (gate === "xor") {
        perceptronDetails.hidden = true;
        mlpDetails.hidden = false;
        document.getElementById("mlp-epochs").textContent = `${result.epochs} epochs`;
        document.getElementById("final-weights").textContent =
            `Final weights and biases: ${JSON.stringify(result.weights)}`;
        renderGateLoss(result.losses);
    } else {
        mlpDetails.hidden = true;
        perceptronDetails.hidden = false;
        document.getElementById("weights").textContent = JSON.stringify(result.weights);
        document.getElementById("bias").textContent = result.bias;
        document.getElementById("epochs").textContent = result.epochs;
        document.getElementById("learned-status").textContent = result.learned
            ? "The perceptron correctly learned this gate."
            : "The perceptron did not fully learn this gate within the epoch limit.";
    }
}

function initializeGate() {
    const button = document.getElementById("train-button");
    if (!button) return;
    const runTraining = async (scrollToResults) => {
        if (button.disabled) return;
        button.disabled = true;
        button.querySelector(".button-label").textContent = "Training…";
        const status = document.getElementById("status-message");
        status.textContent = "";
        document.getElementById("results").hidden = true;
        try {
            const response = await fetch(`/api/train/${document.body.dataset.gate}`, { method: "POST" });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || "Training request failed.");
            renderGateResult(result);
            if (scrollToResults) document.getElementById("results").scrollIntoView({ behavior: "smooth" });
        } catch (error) {
            status.textContent = error.message || "Unable to train the model.";
        } finally {
            button.disabled = false;
            button.querySelector(".button-label").textContent = "Train Model";
        }
    };
    button.addEventListener("click", () => runTraining(false));
    const outputButton = document.getElementById("interactive-output");
    if (outputButton) outputButton.addEventListener("click", () => runTraining(true));
}

async function initializeDataset() {
    const dialog = document.getElementById("image-dialog");
    if (!dialog) return;
    workspace.querySelectorAll("[data-preview]").forEach((button) => {
        button.addEventListener("click", () => {
            dialog.querySelector("img").src = button.dataset.preview;
            dialog.showModal();
        });
    });
    dialog.querySelector(".dialog-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
        if (event.target === dialog) dialog.close();
    });
}

async function initializeEda() {
    const status = document.getElementById("eda-status");
    if (!status) return;
    try {
        const response = await fetch("/api/dataset/eda");
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Dataset analysis failed.");
        status.textContent = `Analysis complete. Pixel histograms use ${data.analyzed_images} readable sample images.`;
        document.getElementById("eda-stats").hidden = false;
        document.getElementById("eda-total").textContent = data.total_images.toLocaleString();
        document.getElementById("eda-class-count").textContent = data.class_count;
        document.getElementById("eda-balance").textContent = data.class_balance;
        document.getElementById("eda-invalid").textContent = data.invalid_images;
        document.getElementById("analyzed-count").textContent = `${data.analyzed_images} images sampled`;
        const propertyRows = document.getElementById("property-rows");
        data.property_rows.forEach((item) => {
            const row = document.createElement("tr");
            [item.class_name, item.width, item.height, item.channels, item.format,
                item.minimum, item.maximum, item.average_intensity].forEach((value) => addCell(row, value));
            propertyRows.appendChild(row);
        });

        if (!window.Chart) {
            status.textContent = "Dataset analysis loaded, but charts are unavailable because Chart.js did not load.";
            status.classList.add("error-card");
            return;
        }
        const colors = ["#9b7bf7", "#45d4ce", "#54d49c", "#e7a951", "#eb718b", "#6f9cf5", "#c58ae8", "#87bd67", "#e98251", "#69b9dd"];
        const base = chartOptions();
        const bar = makeChart("class-bar-chart", {
            type: "bar",
            data: { labels: data.classes, datasets: [{ label: "All images", data: data.totals, backgroundColor: colors }] },
            options: base,
        });
        if (bar) charts.push(bar);
        const pie = makeChart("class-pie-chart", {
            type: "doughnut",
            data: { labels: data.classes, datasets: [{ data: data.totals, backgroundColor: colors }] },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "right", labels: { color: "#b9c1d5", boxWidth: 10, font: { size: 9 } } } } },
        });
        if (pie) charts.push(pie);
        const split = makeChart("split-chart", {
            type: "bar",
            data: { labels: data.classes, datasets: [
                { label: "Training", data: data.train_counts, backgroundColor: "#8b5cf6" },
                { label: "Validation", data: data.val_counts, backgroundColor: "#4dd5ce" },
            ] },
            options: { ...base, scales: { ...base.scales, x: { ...base.scales.x, stacked: false }, y: { ...base.scales.y, stacked: false } } },
        });
        if (split) charts.push(split);
        const bins = Array.from({ length: 256 }, (_, index) => index);
        const pixel = makeChart("pixel-chart", {
            type: "line",
            data: { labels: bins, datasets: [
                { label: "Red", data: data.histograms.red, borderColor: "#fa6474", pointRadius: 0, borderWidth: 1.5 },
                { label: "Green", data: data.histograms.green, borderColor: "#52d49a", pointRadius: 0, borderWidth: 1.5 },
                { label: "Blue", data: data.histograms.blue, borderColor: "#619bfa", pointRadius: 0, borderWidth: 1.5 },
            ] },
            options: { ...base, scales: { ...base.scales, x: { ...base.scales.x, ticks: { ...base.scales.x.ticks, maxTicksLimit: 9, maxRotation: 0 }, title: { display: true, text: "Pixel intensity (0–255)", color: "#9ba4bd" } } } },
        });
        if (pixel) charts.push(pixel);
    } catch (error) {
        status.textContent = error.message;
        status.classList.add("error-card");
    }
}

function percent(value) {
    return `${(value * 100).toFixed(2)}%`;
}

function showCnnHistoryMessage(message) {
    ["cnn-accuracy-chart", "cnn-loss-chart"].forEach((canvasId) => {
        const chart = charts.find((item) => item.canvas.id === canvasId);
        if (chart) chart.destroy();
        charts = charts.filter((item) => item.canvas.id !== canvasId);
        const canvas = document.getElementById(canvasId);
        const status = document.getElementById(
            canvasId === "cnn-accuracy-chart" ? "cnn-accuracy-message" : "cnn-loss-message"
        );
        canvas.hidden = true;
        status.textContent = message;
        status.hidden = false;
    });
}

function renderCnnHistory(history, emptyMessage) {
    const metricNames = ["train_loss", "val_loss", "train_accuracy", "val_accuracy"];
    if (!history || !metricNames.every((name) =>
        Array.isArray(history[name]) && history[name].length > 0
    )) {
        showCnnHistoryMessage(emptyMessage || "Model not trained yet. Please train the CNN first.");
        return;
    }
    const historyLength = history.train_loss.length;
    if (!metricNames.every((name) => history[name].length === historyLength)) {
        showCnnHistoryMessage("Training history is incomplete and cannot be charted.");
        return;
    }
    if (!window.Chart) {
        showCnnHistoryMessage("Charts are unavailable because Chart.js did not load.");
        return;
    }
    document.getElementById("cnn-accuracy-chart").hidden = false;
    document.getElementById("cnn-loss-chart").hidden = false;
    document.getElementById("cnn-accuracy-message").hidden = true;
    document.getElementById("cnn-loss-message").hidden = true;
    const labels = history.train_loss.map((_, index) => index + 1);
    updateChart("cnn-accuracy-chart", {
        type: "line",
        data: { labels, datasets: [
            { label: "Training accuracy", data: history.train_accuracy, borderColor: "#a78bfa", pointRadius: 3 },
            { label: "Validation accuracy", data: history.val_accuracy, borderColor: "#4dd5ce", pointRadius: 3 },
        ] },
        options: { ...chartOptions(), scales: { ...chartOptions().scales, y: { ...chartOptions().scales.y, max: 1, ticks: { color: "#9ba4bd", callback: (value) => `${(value * 100).toFixed(0)}%` } } } },
    });
    updateChart("cnn-loss-chart", {
        type: "line",
        data: { labels, datasets: [
            { label: "Training loss", data: history.train_loss, borderColor: "#a78bfa", pointRadius: 3 },
            { label: "Validation loss", data: history.val_loss, borderColor: "#4dd5ce", pointRadius: 3 },
        ] },
        options: chartOptions(),
    });
    document.getElementById("final-train").textContent = percent(history.train_accuracy[historyLength - 1]);
    document.getElementById("final-val").textContent = percent(history.val_accuracy[historyLength - 1]);
}

async function pollCnnStatus() {
    try {
        const response = await fetch("/api/cnn/status");
        const state = await response.json();
        if (!response.ok) throw new Error(state.error || "Unable to read CNN status.");
        const status = document.getElementById("cnn-status");
        if (!status) return;
        const progress = document.getElementById("cnn-progress");
        const modelStatus = document.getElementById("model-status");
        const trainButton = document.getElementById("cnn-train");
        if (trainButton) trainButton.disabled = state.status === "running";
        modelStatus.textContent = state.model_available ? "Model ready" : "Model not trained yet";
        modelStatus.classList.toggle("status-ready", state.model_available);
        if (state.status === "running") {
            const lastIndex = state.history && state.history.train_loss
                ? state.history.train_loss.length - 1
                : -1;
            const epochSummary = lastIndex >= 0
                ? ` · loss ${state.history.train_loss[lastIndex].toFixed(3)}/${state.history.val_loss[lastIndex].toFixed(3)} · accuracy ${percent(state.history.train_accuracy[lastIndex])}/${percent(state.history.val_accuracy[lastIndex])}`
                : "";
            status.textContent = state.stage === "validating"
                ? `Checking readable dataset images: ${state.checked.toLocaleString()} of ${state.total.toLocaleString()}…`
                : state.epoch > 0
                ? `Training epoch ${state.epoch} of ${state.epochs}${epochSummary}`
                : `Starting CNN training (${state.epochs} epochs)…`;
            progress.style.width = state.stage === "validating"
                ? `${state.total ? state.checked / state.total * 10 : 2}%`
                : `${state.epochs ? 10 + state.epoch / state.epochs * 90 : 2}%`;
            renderCnnHistory(
                state.history,
                state.model_available
                    ? "Waiting for the first new training epoch to produce chart history."
                    : "Model not trained yet. Please train the CNN first."
            );
            pollTimer = setTimeout(pollCnnStatus, 1500);
            return;
        }
        if (state.history) renderCnnHistory(
            state.history,
            state.model_available
                ? "Training history is unavailable. Train the CNN to generate charts."
                : "Model not trained yet. Please train the CNN first."
        );
        if (state.elapsed_seconds !== undefined) {
            document.getElementById("train-time").textContent = `${state.elapsed_seconds.toFixed(1)} s`;
        }
        if (state.best_val_accuracy !== undefined) {
            document.getElementById("best-val").textContent = percent(state.best_val_accuracy);
        }
        if (state.status === "completed") {
            status.textContent = `Training completed. The best validation checkpoint was saved. ${state.invalid_images || 0} unreadable image(s) were skipped.`;
            progress.style.width = "100%";
        } else if (state.status === "idle") {
            status.textContent = "Model not trained yet. Please train the CNN first.";
        } else if (state.status === "failed") {
            status.textContent = `Training failed: ${state.error}`;
            status.classList.add("error-card");
            progress.style.width = "0";
        } else {
            status.textContent = "Training has not produced a saved model history yet.";
        }
    } catch (error) {
        const status = document.getElementById("cnn-status");
        if (status) status.textContent = `Unable to read training status: ${error.message}`;
    }
}

function renderEvaluation(data) {
    const matrix = document.getElementById("confusion-table");
    matrix.replaceChildren();
    const header = document.createElement("tr");
    ["Actual / Predicted", ...data.class_names].forEach((label) => {
        const cell = document.createElement("th");
        cell.textContent = label;
        header.appendChild(cell);
    });
    const thead = document.createElement("thead");
    thead.appendChild(header);
    matrix.appendChild(thead);
    const tbody = document.createElement("tbody");
    data.confusion_matrix.forEach((values, index) => {
        const row = document.createElement("tr");
        addCell(row, data.class_names[index]);
        values.forEach((value) => addCell(row, value));
        tbody.appendChild(row);
    });
    matrix.appendChild(tbody);

    const reportTable = document.getElementById("report-table");
    reportTable.replaceChildren();
    const reportHead = document.createElement("tr");
    ["Class", "Precision", "Recall", "F1-score", "Support"].forEach((label) => {
        const cell = document.createElement("th");
        cell.textContent = label;
        reportHead.appendChild(cell);
    });
    const reportThead = document.createElement("thead");
    reportThead.appendChild(reportHead);
    reportTable.appendChild(reportThead);
    const reportBody = document.createElement("tbody");
    [...data.class_names, "accuracy", "macro avg", "weighted avg"].forEach((label) => {
        const row = document.createElement("tr");
        addCell(row, label);
        const item = data.classification_report[label];
        if (label === "accuracy") {
            addCell(row, "—");
            addCell(row, "—");
            addCell(row, Number(item).toFixed(3));
            addCell(row, data.support);
        } else {
            [item.precision, item.recall, item["f1-score"], item.support].forEach((value) =>
                addCell(row, Number(value).toFixed(3)));
        }
        reportBody.appendChild(row);
    });
    reportTable.appendChild(reportBody);
}

function initializeCnn() {
    const trainButton = document.getElementById("cnn-train");
    if (!trainButton) return;
    pollCnnStatus();
    trainButton.addEventListener("click", async () => {
        trainButton.disabled = true;
        const status = document.getElementById("cnn-status");
        status.classList.remove("error-card");
        status.textContent = "Submitting training job…";
        try {
            const response = await fetch("/api/cnn/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ epochs: Number(document.getElementById("cnn-epochs").value) }),
            });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || "Unable to start training.");
            pollCnnStatus();
        } catch (error) {
            status.textContent = error.message;
            status.classList.add("error-card");
        } finally {
            trainButton.disabled = false;
        }
    });
    const evaluateButton = document.getElementById("cnn-evaluate");
    evaluateButton.addEventListener("click", async () => {
        evaluateButton.disabled = true;
        const status = document.getElementById("evaluation-status");
        status.textContent = "Evaluating all validation images…";
        status.classList.remove("error-card");
        try {
            const response = await fetch("/api/cnn/evaluation");
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || "Evaluation failed.");
            renderEvaluation(data);
            status.textContent = `Validation accuracy: ${percent(data.accuracy)} across ${data.support} images.`;
        } catch (error) {
            status.textContent = error.message.includes("No trained CNN model")
                ? "Model not trained yet. Please train the CNN first."
                : error.message;
        } finally {
            evaluateButton.disabled = false;
        }
    });

    const fileInput = document.getElementById("prediction-file");
    const dropZone = document.getElementById("drop-zone");
    const preview = document.getElementById("image-preview");
    const predictButton = document.getElementById("predict-image");
    const clearButton = document.getElementById("clear-image");
    function selectImage(file) {
        if (!file) return;
        const extension = file.name.split(".").pop().toLowerCase();
        if (!["jpg", "jpeg", "png"].includes(extension) || file.size > 10 * 1024 * 1024) {
            document.getElementById("prediction-status").textContent = "Choose a JPG, JPEG, or PNG image under 10 MB.";
            selectedImage = null;
            predictButton.disabled = true;
            return;
        }
        selectedImage = file;
        if (preview.dataset.objectUrl) URL.revokeObjectURL(preview.dataset.objectUrl);
        const objectUrl = URL.createObjectURL(file);
        preview.src = objectUrl;
        preview.dataset.objectUrl = objectUrl;
        preview.hidden = false;
        predictButton.disabled = false;
        document.getElementById("prediction-status").textContent = "Image selected. Click Predict Disease to run the trained model.";
        document.getElementById("prediction-output").replaceChildren();
    }
    document.getElementById("choose-image").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => selectImage(fileInput.files[0]));
    ["dragenter", "dragover"].forEach((name) => dropZone.addEventListener(name, (event) => {
        event.preventDefault();
        dropZone.classList.add("dragging");
    }));
    ["dragleave", "drop"].forEach((name) => dropZone.addEventListener(name, (event) => {
        event.preventDefault();
        dropZone.classList.remove("dragging");
    }));
    dropZone.addEventListener("drop", (event) => selectImage(event.dataTransfer.files[0]));
    dropZone.addEventListener("click", (event) => {
        if (event.target.tagName !== "BUTTON") fileInput.click();
    });
    predictButton.addEventListener("click", async () => {
        if (!selectedImage) return;
        const status = document.getElementById("prediction-status");
        status.textContent = "Running model inference…";
        predictButton.disabled = true;
        const formData = new FormData();
        formData.append("image", selectedImage);
        try {
            const response = await fetch("/api/cnn/predict", { method: "POST", body: formData });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || "Prediction failed.");
            status.textContent = `Predicted disease: ${result.predicted_class} · Confidence: ${percent(result.confidence)}`;
            const output = document.getElementById("prediction-output");
            output.replaceChildren();
            result.probabilities.forEach((item) => {
                const line = document.createElement("div");
                line.className = "probability-row";
                const label = document.createElement("span");
                label.textContent = item.class_name;
                const track = document.createElement("div");
                track.className = "probability-track";
                const fill = document.createElement("i");
                fill.style.width = percent(item.probability);
                track.appendChild(fill);
                const value = document.createElement("strong");
                value.textContent = percent(item.probability);
                line.append(label, track, value);
                output.appendChild(line);
            });
        } catch (error) {
            status.textContent = error.message;
        } finally {
            predictButton.disabled = false;
        }
    });
    clearButton.addEventListener("click", () => {
        selectedImage = null;
        fileInput.value = "";
        preview.hidden = true;
        preview.removeAttribute("src");
        if (preview.dataset.objectUrl) URL.revokeObjectURL(preview.dataset.objectUrl);
        delete preview.dataset.objectUrl;
        predictButton.disabled = true;
        document.getElementById("prediction-status").textContent = "Select a leaf image to continue.";
        document.getElementById("prediction-output").replaceChildren();
    });
}

function initializeSourceControls() {
    workspace.querySelectorAll(".source-toggle[data-source-url]").forEach((button) => {
        button.addEventListener("click", async () => {
            const panel = document.getElementById("source-panel");
            const code = document.getElementById("source-code");
            panel.hidden = !panel.hidden;
            if (panel.hidden || panel.dataset.loaded) return;
            button.disabled = true;
            code.textContent = "Loading source code…";
            try {
                const response = await fetch(button.dataset.sourceUrl);
                if (!response.ok) throw new Error("Unable to load the source file.");
                code.textContent = await response.text();
                panel.dataset.loaded = "true";
            } catch (error) {
                code.textContent = `Unable to load source code: ${error.message}`;
            } finally {
                button.disabled = false;
            }
        });
    });
}

function initializeScrollButtons() {
    workspace.querySelectorAll("[data-scroll]").forEach((button) => {
        button.addEventListener("click", () => {
            const target = document.querySelector(button.dataset.scroll);
            if (target) target.scrollIntoView({ behavior: "smooth" });
        });
    });
}

function initializeWorkspace() {
    destroyCharts();
    initializeNavigation();
    initializeSourceControls();
    initializeScrollButtons();
    initializeGate();
    initializeDataset();
    initializeCnn();
    if (document.getElementById("eda-status")) initializeEda();
}

window.addEventListener("popstate", () => {
    const path = location.pathname;
    const gateMatch = path.match(/^\/experiment\/(or|and|xor)$/);
    const section = gateMatch ? `experiment/${gateMatch[1]}` : path.slice(1) || "home";
    loadWorkspace(`/workspace/${section}`, location.href, false);
});

initializeWorkspace();
