const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const resultsSection = document.getElementById('results-section');
const loader = document.getElementById('loader');

// Elements to update
const predictionText = document.getElementById('prediction-text');
const confidenceText = document.getElementById('confidence-text');
const confidenceFill = document.getElementById('confidence-fill');
const originalPreview = document.getElementById('original-preview');
const gradcamPreview = document.getElementById('gradcam-preview');
const resetBtn = document.getElementById('reset-btn');

// Click to browse
dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
});

// Drag and drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

async function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file (JPEG/PNG).');
        return;
    }

    // Show preview immediately
    const reader = new FileReader();
    reader.onload = (e) => {
        originalPreview.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Prepare for upload
    loader.classList.remove('hidden');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error('Prediction failed');

        const data = await response.json();
        renderResults(data);
    } catch (error) {
        console.error(error);
        alert('Error analyzing the image. Please try again.');
    } finally {
        loader.classList.add('hidden');
    }
}

function renderResults(data) {
    // Hide upload, show results
    document.querySelector('.upload-section').classList.add('hidden');
    resultsSection.classList.remove('hidden');

    // Update text
    predictionText.textContent = data.prediction;
    
    // Set class for color
    const box = document.querySelector('.prediction-box');
    box.classList.remove('prediction-NORMAL', 'prediction-PNEUMONIA');
    box.classList.add(`prediction-${data.prediction}`);

    // Update confidence
    const confPercent = (data.confidence * 100).toFixed(1);
    confidenceText.textContent = `${confPercent}%`;
    
    // Animate bar (small timeout to ensure DOM transition)
    setTimeout(() => {
        confidenceFill.style.width = `${confPercent}%`;
    }, 100);

    // Update Grad-CAM image
    gradcamPreview.src = data.gradcam_image;
}

resetBtn.addEventListener('click', () => {
    resultsSection.classList.add('hidden');
    document.querySelector('.upload-section').classList.remove('hidden');
    fileInput.value = '';
    confidenceFill.style.width = '0%';
});
