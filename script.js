let featureConfig = null;

async function init() {
    await loadFeatures();
    renderForm();
    document.getElementById('predictionForm').addEventListener('submit', makePrediction);
    checkHealth();
}

async function loadFeatures() {
    try {
        const response = await fetch('/api/features');
        featureConfig = await response.json();
    } catch (error) {
        showConnectionError();
    }
}

async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        console.log('Server ready:', data);
    } catch (error) {
        console.log('Health check failed');
    }
}

function renderForm() {
    const container = document.getElementById('formFields');
    container.className = 'form-grid';
    
    featureConfig.features.forEach(feature => {
        const defaultValue = featureConfig.default_values[feature];
        const description = featureConfig.descriptions[feature];
        
        const div = document.createElement('div');
        div.className = 'input-group';
        
        let inputHtml = `<label>${feature.toUpperCase()}</label>`;
        
        if (feature === 'sex') {
            inputHtml += `<select id="${feature}">
                <option value="0">Female</option>
                <option value="1" ${defaultValue == 1 ? 'selected' : ''}>Male</option>
            </select>`;
        } else if (feature === 'cp') {
            inputHtml += `<select id="${feature}">
                <option value="0">Typical angina</option>
                <option value="1">Atypical angina</option>
                <option value="2">Non-anginal pain</option>
                <option value="3">Asymptomatic</option>
            </select>`;
        } else if (feature === 'fbs' || feature === 'exang') {
            inputHtml += `<select id="${feature}">
                <option value="0">No</option>
                <option value="1">Yes</option>
            </select>`;
        } else {
            inputHtml += `<input type="number" id="${feature}" value="${defaultValue}">`;
        }
        
        inputHtml += `<small>${description}</small>`;
        div.innerHTML = inputHtml;
        container.appendChild(div);
    });
}

async function makePrediction(e) {
    e.preventDefault();
    
    document.getElementById('loading').style.display = 'block';
    document.getElementById('results').innerHTML = '';
    
    const formData = {};
    featureConfig.features.forEach(feature => {
        formData[feature] = parseFloat(document.getElementById(feature).value);
    });
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
        } else {
            showError(result.error);
        }
    } catch (error) {
        showError('Connection failed: ' + error.message);
    } finally {
        document.getElementById('loading').style.display = 'none';
    }
}

function displayResults(result) {
    const riskClass = result.risk_level === 'High' ? 'risk-high' : 'risk-low';
    const icon = result.risk_level === 'High' ? '⚠️' : '✅';
    
    let html = `
        <div class="${riskClass}">
            <div style="font-size: 40px;">${icon}</div>
            <div class="probability">${result.risk_level} RISK</div>
            <div>Probability: ${(result.probability * 100).toFixed(1)}%</div>
        </div>
        
        <div class="explanation">
            <strong>🤖 AI Explanation:</strong><br>
            ${result.explanation}
        </div>
        
        <div class="xai-tabs">
            <button class="tab-btn active" onclick="switchTab('shap', this)">🔬 SHAP Values</button>
            <button class="tab-btn" onclick="switchTab('lime', this)">🍋 LIME Weights</button>
        </div>
        
        <div id="shap-tab" class="tab-content active">
            <h3>Feature Contributions (SHAP)</h3>
            ${renderContributions(result.shap_explanation, 'shap')}
        </div>
        
        <div id="lime-tab" class="tab-content">
            <h3>Feature Importance (LIME)</h3>
            ${renderContributions(result.lime_explanation, 'lime')}
        </div>
    `;
    
    document.getElementById('results').innerHTML = html;
}

function renderContributions(contributions, type) {
    if (!contributions || contributions.length === 0) {
        return '<p>No explanation available</p>';
    }
    
    return contributions.map(c => {
        const value = type === 'shap' ? c.shap_value : c.weight;
        const sign = value > 0 ? '+' : '';
        const className = c.impact === 'positive' ? 'positive' : 'negative';
        
        return `
            <div class="contribution-item ${className}">
                <strong>${c.feature.toUpperCase()}</strong>
                <span>${sign}${Math.abs(value).toFixed(4)}</span>
            </div>
        `;
    }).join('');
}

window.switchTab = function(tab, btn) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    document.getElementById(`${tab}-tab`).classList.add('active');
};

function showError(message) {
    document.getElementById('results').innerHTML = `
        <div class="error-message">
            ❌ Error: ${message}
        </div>
    `;
}

function showConnectionError() {
    document.getElementById('formFields').innerHTML = `
        <div class="error-message">
            ❌ Cannot connect to server.<br>
            Make sure to run: <strong>python app.py</strong>
        </div>
    `;
}

document.addEventListener('DOMContentLoaded', init);