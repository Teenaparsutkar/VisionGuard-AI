const API_URL = "http://127.0.0.1:8000";

const imageInput = document.getElementById("imageInput");
const uploadBox = document.getElementById("uploadBox");
const fileName = document.getElementById("fileName");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const analyzeBtn = document.getElementById("analyzeBtn");

const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");

const resultsSection = document.getElementById("resultsSection");

const qualityScore = document.getElementById("qualityScore");
const qualityLabel = document.getElementById("qualityLabel");

const predictionLabel = document.getElementById("predictionLabel");
const predictionConfidence =
    document.getElementById("predictionConfidence");

const issuesContainer =
    document.getElementById("issuesContainer");

const statisticsContainer =
    document.getElementById("statisticsContainer");

const probabilitiesContainer =
    document.getElementById("probabilitiesContainer");

const historyContainer =
    document.getElementById("historyContainer");

const refreshHistory =
    document.getElementById("refreshHistory");


let selectedFile = null;


/* -------------------------------------------------------
   File Selection
------------------------------------------------------- */

imageInput.addEventListener(
    "change",
    function () {

        if (this.files.length === 0) {
            return;
        }

        handleFile(this.files[0]);
    }
);


/* -------------------------------------------------------
   Drag & Drop
------------------------------------------------------- */

uploadBox.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        uploadBox.classList.add("dragover");
    }
);


uploadBox.addEventListener(
    "dragleave",
    function () {

        uploadBox.classList.remove("dragover");
    }
);


uploadBox.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        uploadBox.classList.remove("dragover");

        const files = event.dataTransfer.files;

        if (files.length > 0) {
            handleFile(files[0]);
        }
    }
);


/* -------------------------------------------------------
   Handle File
------------------------------------------------------- */

function handleFile(file) {

    if (
        file.type !== "image/jpeg" &&
        file.type !== "image/png"
    ) {

        showError(
            "Please select a JPG or PNG image."
        );

        return;
    }


    selectedFile = file;

    fileName.textContent =
        `${file.name} (${formatFileSize(file.size)})`;


    const reader = new FileReader();


    reader.onload = function (event) {

        previewImage.src =
            event.target.result;

        previewContainer.hidden = false;
    };


    reader.readAsDataURL(file);


    analyzeBtn.disabled = false;

    hideError();
}


/* -------------------------------------------------------
   Analyze
------------------------------------------------------- */

analyzeBtn.addEventListener(
    "click",
    analyzeImage
);


async function analyzeImage() {

    if (!selectedFile) {
        return;
    }


    hideError();

    resultsSection.hidden = true;

    loading.hidden = false;

    analyzeBtn.disabled = true;


    const formData = new FormData();

    formData.append(
        "file",
        selectedFile
    );


    try {

        const response = await fetch(
            `${API_URL}/api/analyze`,
            {
                method: "POST",
                body: formData
            }
        );


        const data = await response.json();


        if (!response.ok) {

            throw new Error(
                data.detail ||
                "Image analysis failed."
            );
        }


        displayResults(data);

        loadHistory();


    } catch (error) {

        showError(
            error.message ||
            "Unable to connect to the API."
        );

    } finally {

        loading.hidden = true;

        analyzeBtn.disabled = false;
    }
}


/* -------------------------------------------------------
   Display Results
------------------------------------------------------- */

function displayResults(data) {

    resultsSection.hidden = false;


    /* Score */

    qualityScore.textContent =
        `${data.quality_score}/100`;


    qualityLabel.textContent =
        data.quality_label;


    /* Prediction */

    predictionLabel.textContent =
        data.prediction.label.replace(
            "_",
            " "
        );


    predictionConfidence.textContent =
        `${(data.prediction.confidence * 100).toFixed(1)}%`;


    /* Issues */

    displayIssues(
        data.issues
    );


    /* Statistics */

    displayStatistics(
        data.image_statistics
    );


    /* Probabilities */

    displayProbabilities(
        data.probabilities
    );


    resultsSection.scrollIntoView({
        behavior: "smooth"
    });
}


/* -------------------------------------------------------
   Issues
------------------------------------------------------- */

function displayIssues(issues) {

    issuesContainer.innerHTML = "";


    if (!issues || issues.length === 0) {

        issuesContainer.innerHTML = `
            <div class="no-issues">
                ✓ No significant quality issues detected.
            </div>
        `;

        return;
    }


    issues.forEach(issue => {

        const element =
            document.createElement("div");

        element.className = "issue";


        const confidence =
            (issue.confidence * 100)
            .toFixed(1);


        element.innerHTML = `

            <div>
                <div class="issue-name">
                    ${formatLabel(issue.type)}
                </div>

                <div class="issue-details">
                    Severity:
                    ${formatLabel(issue.severity)}
                </div>
            </div>

            <strong>
                ${confidence}%
            </strong>

        `;


        issuesContainer.appendChild(
            element
        );
    });
}


/* -------------------------------------------------------
   Statistics
------------------------------------------------------- */

function displayStatistics(
    statistics
) {

    statisticsContainer.innerHTML = "";


    Object.entries(statistics)
        .forEach(([key, value]) => {

            const element =
                document.createElement("div");

            element.className = "stat";


            element.innerHTML = `

                <div class="stat-name">
                    ${formatLabel(key)}
                </div>

                <div class="stat-value">
                    ${Number(value).toFixed(2)}
                </div>

            `;


            statisticsContainer.appendChild(
                element
            );
        });
}


/* -------------------------------------------------------
   Probabilities
------------------------------------------------------- */

function displayProbabilities(
    probabilities
) {

    probabilitiesContainer.innerHTML = "";


    Object.entries(probabilities)
        .sort((a, b) => b[1] - a[1])
        .forEach(([label, probability]) => {

            const percentage =
                probability * 100;


            const element =
                document.createElement("div");

            element.className =
                "probability";


            element.innerHTML = `

                <div class="probability-header">

                    <span>
                        ${formatLabel(label)}
                    </span>

                    <strong>
                        ${percentage.toFixed(1)}%
                    </strong>

                </div>

                <div class="progress">

                    <div
                        class="progress-bar"
                        style="width: ${percentage}%"
                    ></div>

                </div>

            `;


            probabilitiesContainer.appendChild(
                element
            );
        });
}


/* -------------------------------------------------------
   History
------------------------------------------------------- */

async function loadHistory() {

    try {

        const response = await fetch(
            `${API_URL}/api/history`
        );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                "Unable to load history."
            );
        }


        displayHistory(
            data.results
        );


    } catch (error) {

        historyContainer.innerHTML = `

            <div class="empty-history">

                Unable to load analysis history.

            </div>

        `;
    }
}


/* -------------------------------------------------------
   Display History
------------------------------------------------------- */

function displayHistory(
    results
) {

    historyContainer.innerHTML = "";


    if (!results || results.length === 0) {

        historyContainer.innerHTML = `

            <div class="empty-history">

                No previous analyses yet.

            </div>

        `;

        return;
    }


    results.forEach(result => {

        const element =
            document.createElement("div");

        element.className =
            "history-item";


        const date =
            new Date(
                result.created_at
            ).toLocaleString();


        element.innerHTML = `

            <div class="history-file">
                ${escapeHtml(result.filename)}
            </div>

            <div class="history-score">
                ${result.quality_score}/100
            </div>

            <div class="history-label">
                ${formatLabel(result.quality_label)}
            </div>

            <div class="history-date">
                ${date}
            </div>

        `;


        historyContainer.appendChild(
            element
        );
    });
}


/* -------------------------------------------------------
   Refresh History
------------------------------------------------------- */

refreshHistory.addEventListener(
    "click",
    loadHistory
);


/* -------------------------------------------------------
   Helpers
------------------------------------------------------- */

function formatLabel(value) {

    return String(value)
        .replaceAll("_", " ")
        .replace(/\b\w/g, char =>
            char.toUpperCase()
        );
}


function formatFileSize(bytes) {

    if (bytes < 1024) {
        return `${bytes} B`;
    }


    if (bytes < 1024 * 1024) {

        return `${(
            bytes / 1024
        ).toFixed(1)} KB`;
    }


    return `${(
        bytes / (1024 * 1024)
    ).toFixed(1)} MB`;
}


function showError(message) {

    errorMessage.textContent =
        message;

    errorMessage.hidden = false;
}


function hideError() {

    errorMessage.hidden = true;
}


function escapeHtml(value) {

    const div =
        document.createElement("div");

    div.textContent = value;

    return div.innerHTML;
}


/* -------------------------------------------------------
   Initial History Load
------------------------------------------------------- */

loadHistory();