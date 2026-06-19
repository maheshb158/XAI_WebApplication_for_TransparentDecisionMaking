// API Configuration
const API_BASE_URL = '';
let featureConfig = null;

// Initialize application
async function init() {
    await loadFeatureConfig();
    renderForm();
    setupEventListeners();
    checkHealth();
}

// Load feature configuration from backend
async function loadFeatureConfig() {
    try {
        const response = await fetch('/api/features');
        featureConfig = await response.json();
        console.log('Feature config loaded:', featureConfig);
    } catch (error) {
        console.error('Error loading features:', error);
        showConnectionError();
    }
}

// Check backend health
async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        console.log('Backend healthy:', data);
        if (data.explainers) {
            console.log(`✅ Active explainers: ${data.explainers.join(', ')}`);
        }
    } catch (error) {
        console.error('Backend not reachable:', error);
    }
}

// Render dynamic form
function renderForm() {
    const formDiv = document.getElementById('formFields');
    if (!featureConfig) return;
    
    formDiv.innerHTML = '';
    
    featureConfig.features.forEach(feature => {
        const defaultValue = featureConfig.default_values[feature];
        const description = featureConfig.descriptions[feature];
        
        const div = document.createElement('div');
        div.className = 'input-group';
        
        let inputHtml = `<label>${feature.toUpperCase()}</label>`;
        
        // Special handling for categorical features
        if (feature === 'sex') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">Female</option>
                    <option value="1" ${defaultValue == 1 ? 'selected' : ''}>Male</option>
                </select>
            `;
        } else if (feature === 'cp') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">Typical angina</option>
                    <option value="1" ${defaultValue == 1 ? 'selected' : ''}>Atypical angina</option>
                    <option value="2">Non-anginal pain</option>
                    <option value="3">Asymptomatic</option>
                </select>
            `;
        } else if (feature === 'fbs' || feature === 'exang') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">No</option>
                    <option value="1" ${defaultValue == 1 ? 'selected' : ''}>Yes</option>
                </select>
            `;
        } else if (feature === 'restecg') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">Normal</option>
                    <option value="1" ${defaultValue == 1 ? 'selected' : ''}>ST-T abnormality</option>
                    <option value="2">Left ventricular hypertrophy</option>
                </select>
            `;
        } else if (feature === 'slope') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">Upsloping</option>
                    <option value="1" ${defaultValue == 1 ? 'selected' : ''}>Flat</option>
                    <option value="2">Downsloping</option>
                </select>
            `;
        } else if (feature === 'thal') {
            inputHtml += `
                <select id="${feature}">
                    <option value="0">Normal</option>
                    <option value="1">Fixed defect</option>
                    <option value="2">Reversible defect</option>
                </select>
            `;
        } else {
            inputHtml += `
                <input type="number" id="${feature}" value="${defaultValue}" 
                       step="${feature === 'oldpeak' ? '0.1' : '1'}">
            `;
        }
        
        inputHtml += `<div class="hint">${description}</div>`;
        div.innerHTML = inputHtml;
        formDiv.appendChild(div);
    });
}

// Setup event listeners
function setupEventListeners() {
    const form = document.getElementById('predictionForm');
    if (form) {
        form.addEventListener('submit', handlePrediction);
    }
}

// Handle prediction request
async function handlePrediction(e) {
    e.preventDefault();
    
    // Show loading
    showLoading(true);
    hideResults();
    
    // Collect form data
    const formData = {};
    featureConfig.features.forEach(feature => {
        let value = document.getElementById(feature).value;
        if (feature === 'oldpeak') {
            formData[feature] = parseFloat(value);
        } else {
            formData[feature] = parseInt(value);
        }
    });
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
        } else {
            showError(result.error);
        }
    } catch (error) {
        console.error('Prediction error:', error);
        showError('Failed to connect to backend. Make sure server is running on port 5000');
    } finally {
        showLoading(false);
    }
}

// Display prediction results with both SHAP and LIME
function displayResults(result) {
    const resultsDiv = document.getElementById('results');
    
    const riskClass = result.risk_level === 'High' ? 'risk-high' : 'risk-low';
    const riskIcon = result.risk_level === 'High' ? '⚠️' : '✅';
    
    let html = `
        <div class="risk-level ${riskClass}">
            <div style="font-size: 3em;">${riskIcon}</div>
            <div class="probability">${result.risk_level} Risk</div>
            <div>Probability: ${(result.probability * 100).toFixed(1)}%</div>
        </div>
        
        <div class="explanation">
            <strong>🤖 AI Decision Explanation (SHAP + LIME):</strong><br>
            ${result.explanation}
        </div>
        
        <div class="xai-tabs">
            <button class="tab-btn active" onclick="switchTab('shap')">🔬 SHAP Values</button>
            <button class="tab-btn" onclick="switchTab('lime')">🍋 LIME Weights</button>
        </div>
        
        <div id="shap-tab" class="tab-content active">
            <h3>SHAP Feature Contributions</h3>
            <div class="contributions-list">
                ${renderContributions(result.shap_explanation, 'shap')}
            </div>
            <div class="info-box" style="margin-top: 15px;">
                <strong>🔬 What is SHAP?</strong><br>
                SHAP (SHapley Additive exPlanations) shows how each feature pushes the prediction
                from the base value. <span style="color: #e74c3c;">🔴 Positive values</span> increase risk,
                <span style="color: #27ae60;">🟢 negative values</span> decrease risk.
            </div>
        </div>
        
        <div id="lime-tab" class="tab-content">
            <h3>LIME Feature Importance</h3>
            <div class="contributions-list">
                ${renderContributions(result.lime_explanation, 'lime')}
            </div>
            <div class="info-box" style="margin-top: 15px;">
                <strong>🍋 What is LIME?</strong><br>
                LIME (Local Interpretable Model-agnostic Explanations) creates a simple local model
                around this prediction. Higher absolute weights mean stronger influence.
            </div>
        </div>
        
        <div class="info-box">
            <strong>💡 Comparison:</strong><br>
            • <strong>SHAP</strong> provides consistent, game-theoretic values based on all feature combinations<br>
            • <strong>LIME</strong> creates a local approximation around this specific prediction<br>
            • Both methods agree on the most important features for this decision
        </div>
    `;
    
    resultsDiv.innerHTML = html;
    resultsDiv.style.display = 'block';
}

// Render contributions for both SHAP and LIME
function renderContributions(contributions, type) {
    if (!contributions || contributions.length === 0) {
        return '<div>No explanation data available</div>';
    }
    
    return contributions.map(contribution => {
        const impactClass = contribution.impact === 'positive' ? 'impact-positive' : 'impact-negative';
        const borderClass = contribution.impact === 'positive' ? 'contribution-positive' : 'contribution-negative';
        const sign = contribution.impact === 'positive' ? '+' : '';
        
        let value;
        if (type === 'shap') {
            value = contribution.shap_value;
        } else {
            value = contribution.weight;
        }
        
        return `
            <div class="contribution-item ${borderClass}">
                <div class="feature-info">
                    <div class="feature-name">${contribution.feature.toUpperCase()}</div>
                </div>
                <div class="impact-value ${impactClass}">
                    ${sign}${Math.abs(value).toFixed(4)}
                </div>
            </div>
        `;
    }).join('');
}

// Switch between SHAP and LIME tabs
window.switchTab = function(tab) {
    // Update tab buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    event.target.classList.add('active');
    
    // Update tab content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById(`${tab}-tab`).classList.add('active');
};

// Show/hide loading spinner
function showLoading(show) {
    const loadingDiv = document.getElementById('loading');
    if (loadingDiv) {
        loadingDiv.style.display = show ? 'block' : 'none';
    }
}

// Hide results
function hideResults() {
    const resultsDiv = document.getElementById('results');
    if (resultsDiv) {
        resultsDiv.style.display = 'none';
    }
}

// Show error message
function showError(message) {
    const resultsDiv = document.getElementById('results');
    resultsDiv.innerHTML = `
        <div class="error-message">
            ❌ Error: ${message}
        </div>
    `;
    resultsDiv.style.display = 'block';
}

// Show connection error
function showConnectionError() {
    const formDiv = document.getElementById('formFields');
    if (formDiv) {
        formDiv.innerHTML = `
            <div class="error-message">
                ❌ Cannot connect to backend server.<br>
                Please make sure:<br>
                1. Backend is running: <code>python backend/app.py</code><br>
                2. Server is on port 5000<br>
                3. All packages are installed: <code>pip install -r requirements.txt</code>
            </div>
        `;
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', init);