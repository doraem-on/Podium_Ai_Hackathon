document.addEventListener("DOMContentLoaded", () => {
    // --- FORM & BUTTONS ---
    const uploadForm = document.getElementById("upload-form");
    const compareButton = document.getElementById("compare-button");
    const analysisModeInput = document.getElementById("analysis_mode");

    // --- TABS ---
    const tabDamage = document.getElementById("tab-damage");
    const tabCompetitor = document.getElementById("tab-competitor");
    const formTitle = document.getElementById("form-title");
    const baselineLabel = document.getElementById("baseline-label");
    const currentLabel = document.getElementById("current-label");

    // --- DISPLAY DIVS ---
    const resultsContainer = document.getElementById("results-container");
    const resultsSummary = document.getElementById("results-summary");
    const resultsImage = document.getElementById("results-image");
    const loadingDiv = document.getElementById("loading");
    const loadingMessage = document.getElementById("loading-message");
    const errorDiv = document.getElementById("error");
    const errorText = errorDiv.querySelector(".error-text");

    // --- INITIALIZATION ---
    setMode("damage"); // Set default mode on page load

    // --- TAB CLICK LOGIC ---
    function setMode(mode) {
        analysisModeInput.value = mode; // Update hidden form field

        // Update active class for buttons
        tabDamage.classList.toggle("active", mode === "damage");
        tabCompetitor.classList.toggle("active", mode === "competitor");

        // Update UI text based on mode
        if (mode === 'damage') {
            formTitle.innerHTML = '<span class="icon">🏁</span> Upload for Scrutineering';
            baselineLabel.innerText = "1. Baseline Image (Golden Standard)";
            currentLabel.innerText = "2. Current Image (Post-Race Scan)";
        } else if (mode === 'competitor') {
            formTitle.innerHTML = '<span class="icon">🕵️</span> Upload for Competitor S.C.A.N.';
            baselineLabel.innerText = "1. Competitor Car (LAST Race)";
            currentLabel.innerText = "2. Competitor Car (THIS Race)";
        }
        // Clear previous results/errors when changing tabs
        resultsContainer.style.display = "none";
        errorDiv.style.display = "none";
    }

    tabDamage.addEventListener("click", () => setMode("damage"));
    tabCompetitor.addEventListener("click", () => setMode("competitor"));

    // --- FORM SUBMIT LOGIC ---
    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault(); 

        const formData = new FormData(uploadForm);
        
        // Basic validation
        if (!formData.get("baselineImage").name || !formData.get("currentImage").name) {
            showError("Please select both images to proceed with analysis.");
            return;
        }

        // Show loading spinner and disable button
        showLoading("Initializing AI & CV Engines...");
        resultsContainer.style.display = "none";
        errorDiv.style.display = "none";
        compareButton.disabled = true;
        compareButton.innerHTML = '<span class="button-icon">⏳</span> Analyzing...';

        try {
            const response = await fetch("/api/compare", {
                method: "POST",
                body: formData,
            });

            if (!response.ok) {
                let errorDetails = "";
                try {
                    const err = await response.json();
                    errorDetails = err.error || `HTTP Status: ${response.status}`;
                } catch (jsonError) {
                    errorDetails = `HTTP Status: ${response.status}. Could not parse error details.`;
                }
                throw new Error(errorDetails);
            }

            const data = await response.json();
            
            // Update loading message based on progress (simple example)
            if (data.change_count > 0) {
                 showLoading("Changes detected. Sending cropped regions to AI for classification...");
            } else {
                 showLoading("No significant changes found by CV engine. Finalizing...");
            }
            
            displayResults(data);

        } catch (error) {
            console.error("Analysis Error:", error);
            showError(`Analysis failed: ${error.message}. Please try again or check server logs.`);
        } finally {
            hideLoading();
            compareButton.disabled = false;
            compareButton.innerHTML = '<span class="button-icon">🚀</span> Analyze';
        }
    });

    // --- UI DISPLAY FUNCTIONS ---
    function showLoading(message) {
        loadingMessage.innerText = message;
        loadingDiv.style.display = "block";
    }

    function hideLoading() {
        loadingDiv.style.display = "none";
    }

    function displayResults(data) {
        resultsSummary.innerHTML = "";
        resultsImage.innerHTML = "";

        let summaryHtml = `
            <p><strong>SSIM Score:</strong> <span class="highlight-value">${(data.ssim_score * 100).toFixed(2)}%</span></p>
            <p><strong>Changes Detected:</strong> <span class="highlight-value">${data.change_count}</span></p>
        `;
        
        if (data.change_count > 0) {
            summaryHtml += `<h3>Classified Changes:</h3><ul class="change-list">`;
            for (const change of data.classified_changes) {
                summaryHtml += `<li><strong>Change #${change.id}:</strong> ${change.classification}</li>`;
            }
            summaryHtml += `</ul>`;
        } else {
            summaryHtml += `<p class="no-change">No significant changes were detected by the system.</p>`;
        }
        
        resultsSummary.innerHTML = summaryHtml;

        const img = document.createElement("img");
        img.src = data.output_image_path + `?t=${new Date().getTime()}`; // Cache buster
        img.alt = "Comparison result with changes highlighted and classified";
        resultsImage.appendChild(img);

        resultsContainer.style.display = "block";
    }

    function showError(message) {
        errorText.innerText = message;
        errorDiv.style.display = "block";
    }
});