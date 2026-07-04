// ==========================================================================
// AeroLeaf AI - Frontend Controller Javascript
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements - Upload Section
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const dropzonePrompt = document.getElementById('dropzone-prompt');
    const dropzonePreview = document.getElementById('dropzone-preview');
    const imagePreview = document.getElementById('image-preview');
    const cancelUploadBtn = document.getElementById('cancel-upload');
    const btnAnalyze = document.getElementById('btn-analyze');
    const scanningLaser = document.getElementById('scanning-laser');

    // DOM Elements - Results Card
    const resultsPlaceholder = document.getElementById('results-placeholder');
    const resultsCard = document.getElementById('results-card');
    const resCropLabel = document.getElementById('res-crop-label');
    const resDiseaseLabel = document.getElementById('res-disease-label');
    const resCauseLabel = document.getElementById('res-cause-label');
    const confidenceCircle = document.getElementById('confidence-circle');
    const confidenceText = document.getElementById('confidence-text');
    const resDesc = document.getElementById('res-desc');
    const resSymptoms = document.getElementById('res-symptoms');
    const resPrevention = document.getElementById('res-prevention');
    const resTreatment = document.getElementById('res-treatment');
    const probabilityChartContainer = document.getElementById('probability-chart-container');
    const btnPrintReport = document.getElementById('btn-print-report');

    // DOM Elements - Training & Metrics
    const btnTrain = document.getElementById('btn-train');
    const trainingStatusDot = document.getElementById('training-status-dot');
    const trainingStatusText = document.getElementById('training-status-text');
    const trainingMessage = document.getElementById('training-message');
    const trainingProgressWrapper = document.getElementById('training-progress-wrapper');
    const trainingProgressFill = document.getElementById('training-progress-fill');
    const plotPreviewContainer = document.getElementById('plot-preview-container');
    const btnViewMetrics = document.getElementById('btn-view-metrics');
    const metricsModal = document.getElementById('metrics-modal');
    const btnCloseModal = document.getElementById('btn-close-modal');
    const trainingPlotImg = document.getElementById('training-plot-img');
    const modelBadge = document.getElementById('model-badge');

    // DOM Elements - History Section
    const historyGrid = document.getElementById('history-grid');
    const btnClearHistory = document.getElementById('btn-clear-history');

    // Global State Variables
    let selectedFile = null;
    let activeResultData = null; // Stores current diagnosis data for printing
    let trainingPollInterval = null;
    const circleCircumference = 2 * Math.PI * 34; // 213.6 px

    // ==========================================================================
    // File Upload & Drag-and-Drop Handling
    // ==========================================================================

    // Trigger file selection on click
    dropzone.addEventListener('click', (e) => {
        // Prevent click if clicking cancel button
        if (e.target.closest('#cancel-upload')) return;
        fileInput.click();
    });

    // File Input change listener
    fileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
    });

    // Drag-and-drop events
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('dragover');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        handleFiles(dt.files);
    });

    function handleFiles(files) {
        if (files.length === 0) return;
        const file = files[0];

        // File validation
        if (!file.type.startsWith('image/')) {
            alert('Error: Please upload an image file.');
            return;
        }
        if (file.size > 16 * 1024 * 1024) {
            alert('Error: File size exceeds the 16MB limit.');
            return;
        }

        selectedFile = file;

        // Show preview in dropzone
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropzonePrompt.style.display = 'none';
            dropzonePreview.style.display = 'flex';
            btnAnalyze.removeAttribute('disabled');
        };
        reader.readAsDataURL(file);
    }

    // Cancel / Clear Image Button
    cancelUploadBtn.addEventListener('click', (e) => {
        e.preventDefault();
        resetUploadConsole();
    });

    function resetUploadConsole() {
        selectedFile = null;
        fileInput.value = '';
        imagePreview.src = '#';
        dropzonePreview.style.display = 'none';
        dropzonePrompt.style.display = 'flex';
        btnAnalyze.setAttribute('disabled', 'true');
        scanningLaser.style.display = 'none';
    }

    // ==========================================================================
    // Disease Diagnostics Inference Trigger
    // ==========================================================================

    btnAnalyze.addEventListener('click', () => {
        if (!selectedFile) return;
        runLeafDiagnostics();
    });

    function runLeafDiagnostics() {
        // UI loading state
        btnAnalyze.setAttribute('disabled', 'true');
        cancelUploadBtn.style.display = 'none';
        scanningLaser.style.display = 'block';

        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Server Error'); });
            }
            return response.json();
        })
        .then(data => {
            if (data.success) {
                // Populate and display result sheet
                displayResults(data.prediction, data.top_predictions, data.is_fallback);
                // Refresh list of past scans
                loadHistory();
            } else {
                throw new Error(data.error || 'Prediction failed');
            }
        })
        .catch(error => {
            console.error('Diagnostics Error:', error);
            alert(`Inspection Failed: ${error.message}`);
        })
        .finally(() => {
            // Restore upload state
            btnAnalyze.removeAttribute('disabled');
            cancelUploadBtn.style.display = 'flex';
            scanningLaser.style.display = 'none';
        });
    }

    function displayResults(prediction, topPreds, isFallback) {
        activeResultData = prediction; // save reference for print formatting

        // Update Text Fields
        resCropLabel.textContent = prediction.crop;
        resDiseaseLabel.textContent = prediction.disease;
        resCauseLabel.textContent = prediction.details.cause;
        resDesc.textContent = prediction.details.description;
        resSymptoms.textContent = prediction.details.symptoms;
        resPrevention.textContent = prediction.details.prevention;
        resTreatment.textContent = prediction.details.treatment;

        // Animate Radial Confidence Circle
        const percentageString = prediction.confidence;
        const confidenceVal = parseFloat(percentageString) / 100;
        confidenceText.textContent = percentageString;

        // Formula for circular dashoffset: circumference - (ratio * circumference)
        const dashOffset = circleCircumference - (confidenceVal * circleCircumference);
        confidenceCircle.style.strokeDashoffset = dashOffset;

        // Render Probability Bars
        probabilityChartContainer.innerHTML = '';
        topPreds.forEach(pred => {
            // Format name nicely (replace ___ with : and _ with space)
            const cleanName = pred.class.replace('___', ' - ').replace(/_/g, ' ');
            
            const chartItem = document.createElement('div');
            chartItem.className = 'chart-item';
            chartItem.innerHTML = `
                <div class="chart-labels">
                    <span class="chart-class">${cleanName}</span>
                    <span class="chart-percentage">${pred.percentage}</span>
                </div>
                <div class="chart-bar-bg">
                    <div class="chart-bar-fill" style="width: 0%;"></div>
                </div>
            `;
            probabilityChartContainer.appendChild(chartItem);

            // Animate width expansion
            setTimeout(() => {
                const fill = chartItem.querySelector('.chart-bar-fill');
                if (fill) fill.style.width = `${pred.value * 100}%`;
            }, 100);
        });

        // Toggle badge fallback state
        updateBadgeStatus(isFallback);

        // Switch panels (hide empty state, display report card)
        resultsPlaceholder.style.display = 'none';
        resultsCard.style.display = 'flex';

        // Auto scroll to results on narrow screens
        if (window.innerWidth <= 1000) {
            resultsCard.scrollIntoView({ behavior: 'smooth' });
        }
    }

    function updateBadgeStatus(isFallback) {
        if (isFallback) {
            modelBadge.className = 'badge badge-fallback';
            modelBadge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> Fallback Analyzer Active';
        } else {
            modelBadge.className = 'badge badge-active';
            modelBadge.innerHTML = '<i class="fa-solid fa-circle-check"></i> Neural Network Active';
        }
    }

    // ==========================================================================
    // Results Navigation Tabs
    // ==========================================================================

    const tabButtons = document.querySelectorAll('.tab-btn');
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetPaneId = btn.getAttribute('data-tab');
            
            // Deactivate all tabs and panes
            tabButtons.forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
            
            // Activate selected
            btn.classList.add('active');
            document.getElementById(targetPaneId).classList.add('active');
        });
    });

    // ==========================================================================
    // Scanned Leaf History (Archive)
    // ==========================================================================

    function loadHistory() {
        fetch('/history')
        .then(response => response.json())
        .then(history => {
            historyGrid.innerHTML = '';
            
            if (history.length === 0) {
                historyGrid.innerHTML = `
                    <div class="history-empty">
                        <p>No previous inspections logged in this session.</p>
                    </div>
                `;
                btnClearHistory.style.display = 'none';
                return;
            }

            btnClearHistory.style.display = 'inline-flex';

            history.forEach(item => {
                const cleanDiseaseName = item.disease.replace(/_/g, ' ');
                const historyCard = document.createElement('div');
                historyCard.className = 'history-card';
                historyCard.innerHTML = `
                    <div class="history-thumb-wrapper">
                        <img class="history-thumb" src="${item.filepath}" alt="${item.filename}">
                    </div>
                    <div class="history-info">
                        <span class="history-crop">${item.crop}</span>
                        <span class="history-disease" title="${cleanDiseaseName}">${cleanDiseaseName}</span>
                        <div class="history-meta">
                            <span class="history-time">${formatShortDate(item.timestamp)}</span>
                            <span class="history-conf">${item.confidence}</span>
                        </div>
                    </div>
                `;
                
                // Clicking a history card restores its diagnostic report onto the screen
                historyCard.addEventListener('click', () => {
                    // Populate synthetic top prediction list containing just this item for display convenience
                    const simulatedTopPreds = [
                        { class: item.predicted_class, percentage: item.confidence, value: parseFloat(item.confidence)/100 }
                    ];
                    
                    // We can read fallback indicator from model badge to preserve correctness
                    const fallbackStatus = modelBadge.classList.contains('badge-fallback');
                    
                    displayResults(item, simulatedTopPreds, fallbackStatus);
                    
                    // Also populate upload preview so the user knows which image they are viewing
                    imagePreview.src = item.filepath;
                    dropzonePrompt.style.display = 'none';
                    dropzonePreview.style.display = 'flex';
                    btnAnalyze.removeAttribute('disabled');
                });

                historyGrid.appendChild(historyCard);
            });
        })
        .catch(err => console.error('Failed to load history list:', err));
    }

    function formatShortDate(timestampStr) {
        // Formats: "YYYY-MM-DD HH:MM:SS" -> "MM-DD HH:MM"
        try {
            const parts = timestampStr.split(' ');
            const dateParts = parts[0].split('-');
            const timeParts = parts[1].split(':');
            return `${dateParts[1]}-${dateParts[2]} ${timeParts[0]}:${timeParts[1]}`;
        } catch (e) {
            return timestampStr;
        }
    }

    // Clear History Action
    btnClearHistory.addEventListener('click', () => {
        if (!confirm('Are you sure you want to flush the prediction archive? This deletes all files and history entries.')) return;
        
        fetch('/clear_history', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                loadHistory();
                // Clear active dashboard display if it matches history
                resultsPlaceholder.style.display = 'flex';
                resultsCard.style.display = 'none';
                resetUploadConsole();
            }
        })
        .catch(err => console.error('Failed to clear archive history:', err));
    });

    // ==========================================================================
    // AI Lab Training Thread Manager
    // ==========================================================================

    btnTrain.addEventListener('click', () => {
        if (!confirm('Start training process? This runs a Convolutional Neural Network (CNN) fit cycle. The web server remains fully operational during training.')) return;
        
        btnTrain.setAttribute('disabled', 'true');
        
        fetch('/train', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                // Instantly poll training metrics
                startTrainingPolling();
            } else {
                alert(`Training Error: ${data.error}`);
                btnTrain.removeAttribute('disabled');
            }
        })
        .catch(err => {
            console.error('Failed to trigger training thread:', err);
            btnTrain.removeAttribute('disabled');
        });
    });

    function startTrainingPolling() {
        if (trainingPollInterval) clearInterval(trainingPollInterval);
        
        // Show progress bar
        trainingProgressWrapper.style.display = 'block';
        trainingProgressFill.style.width = '10%';
        
        trainingPollInterval = setInterval(() => {
            fetch('/train_status')
            .then(response => response.json())
            .then(data => {
                updateTrainingUI(data);
                
                // Stop polling if completed or failed
                if (data.status === 'completed' || data.status === 'failed') {
                    clearInterval(trainingPollInterval);
                    trainingPollInterval = null;
                    btnTrain.removeAttribute('disabled');
                    
                    // Reload badge status from server values on next scan
                    if (data.status === 'completed') {
                        updateBadgeStatus(false); // Model trained! Fallback is false.
                        // Force reload page assets if desired, or show metrics
                        checkModelHistoryPlot();
                    }
                }
            })
            .catch(err => {
                console.error('Error polling training progress:', err);
                clearInterval(trainingPollInterval);
                trainingPollInterval = null;
                btnTrain.removeAttribute('disabled');
            });
        }, 1500);
    }

    function updateTrainingUI(data) {
        // Toggle indicator colors
        trainingStatusDot.className = 'status-dot';
        trainingStatusText.textContent = data.status;
        trainingMessage.textContent = data.message;

        if (data.status === 'training') {
            trainingStatusDot.classList.add('dot-active');
            // Simulate progression of the bar during training since backend does block-training
            let curWidth = parseFloat(trainingProgressFill.style.width) || 0;
            if (curWidth < 90) {
                trainingProgressFill.style.width = `${curWidth + 8}%`;
            }
        } else if (data.status === 'completed') {
            trainingStatusDot.classList.add('dot-completed');
            trainingProgressFill.style.width = '100%';
            setTimeout(() => {
                trainingProgressWrapper.style.display = 'none';
            }, 2000);
        } else if (data.status === 'failed') {
            trainingStatusDot.classList.add('dot-failed');
            trainingProgressFill.style.width = '0%';
            trainingProgressWrapper.style.display = 'none';
        } else {
            trainingStatusDot.classList.add('dot-idle');
            trainingProgressWrapper.style.display = 'none';
        }
    }

    function checkModelHistoryPlot() {
        fetch('/train_status')
        .then(response => response.json())
        .then(data => {
            if (data.has_plot) {
                // Display link button to open validation metrics plot
                plotPreviewContainer.style.display = 'block';
                // Append random timestamp to URL to bypass image caching
                trainingPlotImg.src = `/static/img/training_plot.png?t=${new Date().getTime()}`;
                
                // Also update header badge if trained
                updateBadgeStatus(false);
            } else {
                plotPreviewContainer.style.display = 'none';
                updateBadgeStatus(true);
            }
        });
    }

    // Modal Control listeners
    btnViewMetrics.addEventListener('click', () => {
        metricsModal.style.display = 'flex';
    });

    btnCloseModal.addEventListener('click', () => {
        metricsModal.style.display = 'none';
    });

    // Close modal when clicking outside content
    metricsModal.addEventListener('click', (e) => {
        if (e.target === metricsModal) {
            metricsModal.style.display = 'none';
        }
    });

    // ==========================================================================
    // Save Diagnostic Report (Print Media Controller)
    // ==========================================================================

    btnPrintReport.addEventListener('click', () => {
        if (!activeResultData) return;
        
        // Populate printable layout elements
        document.getElementById('print-timestamp').textContent = new Date().toLocaleString();
        document.getElementById('print-filename').textContent = activeResultData.filename;
        document.getElementById('print-crop').textContent = activeResultData.crop;
        document.getElementById('print-condition').textContent = activeResultData.disease;
        document.getElementById('print-confidence').textContent = activeResultData.confidence;
        document.getElementById('print-pathogen').textContent = activeResultData.details.cause;
        
        // Leaf target image
        document.getElementById('print-leaf-img').src = activeResultData.filepath;
        
        // Descriptions
        document.getElementById('print-desc').textContent = activeResultData.details.description;
        document.getElementById('print-symptoms').textContent = activeResultData.details.symptoms;
        document.getElementById('print-prevention').textContent = activeResultData.details.prevention;
        document.getElementById('print-treatment').textContent = activeResultData.details.treatment;
        
        // Trigger browser print window (styled by @media print in style.css)
        window.print();
    });

    // ==========================================================================
    // Init Setup on Load
    // ==========================================================================
    // Fetch log database and training status on bootstrap
    loadHistory();
    checkModelHistoryPlot();
    
    // Check if training was currently running (e.g. user refreshed the page)
    fetch('/train_status')
    .then(response => response.json())
    .then(data => {
        updateTrainingUI(data);
        if (data.status === 'training') {
            startTrainingPolling();
        }
    });
});
