// API Configuration
const API_BASE_URL = 'http://localhost:5000';

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const previewImage = document.getElementById('previewImage');
const resultContainer = document.getElementById('resultContainer');
const resultsList = document.getElementById('resultsList');
const loading = document.getElementById('loading');

const uploadAreaMulti = document.getElementById('uploadAreaMulti');
const multiImageInput = document.getElementById('multiImageInput');
const fileList = document.getElementById('fileList');
const personName = document.getElementById('personName');
const registerBtn = document.getElementById('registerBtn');
const registerStatus = document.getElementById('registerStatus');

const navBtns = document.querySelectorAll('.nav-btn');
const tabContents = document.querySelectorAll('.tab-content');

let selectedFiles = [];

// Tab Navigation
navBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
        const tabName = e.target.dataset.tab;
        switchTab(tabName);
    });
});

function switchTab(tabName) {
    // Hide all tabs
    tabContents.forEach(tab => tab.classList.remove('active'));
    navBtns.forEach(btn => btn.classList.remove('active'));
    
    // Show selected tab
    document.getElementById(tabName).classList.add('active');
    document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
}

// Single Image Upload
uploadArea.addEventListener('click', () => imageInput.click());
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleImageUpload(e.dataTransfer.files[0]);
    }
});

imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleImageUpload(e.target.files[0]);
    }
});

async function handleImageUpload(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file');
        return;
    }

    // Preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Upload and recognize
    await recognizeFace(file);
}

async function recognizeFace(file) {
    loading.style.display = 'flex';
    resultContainer.style.display = 'none';

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_BASE_URL}/api/recognize`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data.faces);
            resultContainer.style.display = 'block';
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Error uploading image');
    } finally {
        loading.style.display = 'none';
    }
}

function displayResults(faces) {
    resultsList.innerHTML = '';

    if (faces.length === 0) {
        resultsList.innerHTML = '<p class="no-results">No faces detected</p>';
        return;
    }

    faces.forEach((face, index) => {
        const resultDiv = document.createElement('div');
        resultDiv.className = 'result-item';
        
        const confidence = face.person_name ? face.confidence : 0;
        const status = face.person_name ? 'Recognized' : 'Unknown';
        const statusClass = face.person_name ? 'success' : 'unknown';

        resultDiv.innerHTML = `
            <div class="result-header">
                <h3>Face #${index + 1}</h3>
                <span class="status ${statusClass}">${status}</span>
            </div>
            <div class="result-details">
                <p><strong>Person:</strong> ${face.person_name || 'Unknown'}</p>
                <p><strong>Confidence:</strong> ${(confidence * 100).toFixed(2)}%</p>
                <p><strong>Detection Confidence:</strong> ${(face.confidence_detection * 100).toFixed(2)}%</p>
            </div>
        `;
        
        resultsList.appendChild(resultDiv);
    });
}

// Multiple Image Upload for Registration
uploadAreaMulti.addEventListener('click', () => multiImageInput.click());
uploadAreaMulti.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadAreaMulti.classList.add('dragover');
});
uploadAreaMulti.addEventListener('dragleave', () => uploadAreaMulti.classList.remove('dragover'));
uploadAreaMulti.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadAreaMulti.classList.remove('dragover');
    handleMultipleFiles(e.dataTransfer.files);
});

multiImageInput.addEventListener('change', (e) => {
    handleMultipleFiles(e.target.files);
});

function handleMultipleFiles(files) {
    selectedFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
    updateFileList();
    registerBtn.disabled = selectedFiles.length === 0 || !personName.value;
}

function updateFileList() {
    fileList.innerHTML = '';
    selectedFiles.forEach((file, index) => {
        const fileItem = document.createElement('div');
        fileItem.className = 'file-item';
        fileItem.innerHTML = `
            <span>${file.name}</span>
            <button class="btn-remove" onclick="removeFile(${index})">✕</button>
        `;
        fileList.appendChild(fileItem);
    });
}

function removeFile(index) {
    selectedFiles.splice(index, 1);
    updateFileList();
    registerBtn.disabled = selectedFiles.length === 0 || !personName.value;
}

personName.addEventListener('input', () => {
    registerBtn.disabled = selectedFiles.length === 0 || !personName.value;
});

registerBtn.addEventListener('click', registerFace);

async function registerFace() {
    if (!personName.value || selectedFiles.length === 0) {
        alert('Please enter name and select images');
        return;
    }

    registerStatus.textContent = 'Registering...';
    registerStatus.className = 'status-message loading';

    try {
        const formData = new FormData();
        formData.append('person_name', personName.value);
        
        selectedFiles.forEach(file => {
            formData.append('files[]', file);
        });

        const response = await fetch(`${API_BASE_URL}/api/register`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            registerStatus.textContent = '✓ ' + data.message;
            registerStatus.className = 'status-message success';
            
            // Reset form
            personName.value = '';
            selectedFiles = [];
            updateFileList();
            registerBtn.disabled = true;
        } else {
            registerStatus.textContent = '✗ Error: ' + data.error;
            registerStatus.className = 'status-message error';
        }
    } catch (error) {
        console.error('Error:', error);
        registerStatus.textContent = '✗ Error uploading files';
        registerStatus.className = 'status-message error';
    }
}

// Database Management
document.getElementById('refreshBtn').addEventListener('click', loadRegisteredFaces);

async function loadRegisteredFaces() {
    const facesList = document.getElementById('facesList');
    facesList.innerHTML = '<p>Loading...</p>';

    try {
        const response = await fetch(`${API_BASE_URL}/api/faces`);
        const data = await response.json();

        facesList.innerHTML = '';

        if (data.success && data.faces.length > 0) {
            data.faces.forEach(face => {
                const faceItem = document.createElement('div');
                faceItem.className = 'face-item';
                faceItem.innerHTML = `
                    <span>${face}</span>
                `;
                facesList.appendChild(faceItem);
            });
        } else {
            facesList.innerHTML = '<p class="no-results">No registered faces</p>';
        }
    } catch (error) {
        console.error('Error:', error);
        facesList.innerHTML = '<p class="error">Error loading faces</p>';
    }
}
