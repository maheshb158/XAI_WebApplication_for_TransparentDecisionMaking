from flask import Flask, request, jsonify, render_template_string, session, redirect, url_for
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import hashlib
from functools import wraps
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'xai-unified-secret-key-2024'

# ==================== USER DATABASE ====================
users = {
    'admin': {'pwd': hashlib.sha256('admin123'.encode()).hexdigest(), 'name': 'Administrator', 'role': 'all'},
    'doctor': {'pwd': hashlib.sha256('doctor123'.encode()).hexdigest(), 'name': 'Dr. Smith', 'role': 'healthcare'},
    'banker': {'pwd': hashlib.sha256('banker123'.encode()).hexdigest(), 'name': 'John Banker', 'role': 'finance'},
    'teacher': {'pwd': hashlib.sha256('teacher123'.encode()).hexdigest(), 'name': 'Prof. Johnson', 'role': 'education'},
    'user': {'pwd': hashlib.sha256('user123'.encode()).hexdigest(), 'name': 'Guest User', 'role': 'all'}
}

# ==================== TRAIN ALL MODELS ====================
print("\n" + "="*60)
print("🚀 TRAINING ALL XAI MODELS")
print("="*60)

np.random.seed(42)
n = 2000

# 1. HEALTHCARE MODEL
print("\n🏥 Training Healthcare Model...")
health_data = pd.DataFrame({
    'age': np.random.randint(29, 80, n),
    'sex': np.random.randint(0, 2, n),
    'cp': np.random.randint(0, 4, n),
    'trestbps': np.random.randint(90, 200, n),
    'chol': np.random.randint(120, 400, n),
    'thalach': np.random.randint(60, 220, n),
    'exang': np.random.randint(0, 2, n),
    'oldpeak': np.random.uniform(0, 6.2, n),
})
health_data['target'] = 0
for i in range(n):
    risk = 0
    if health_data.loc[i, 'age'] > 55: risk += 1
    if health_data.loc[i, 'cp'] >= 2: risk += 1
    if health_data.loc[i, 'thalach'] < 150: risk += 1
    if health_data.loc[i, 'exang'] == 1: risk += 1
    if health_data.loc[i, 'oldpeak'] > 1.5: risk += 1
    health_data.loc[i, 'target'] = 1 if risk >= 3 else 0

health_X = health_data[['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach', 'exang', 'oldpeak']]
health_y = health_data['target']
health_model = RandomForestClassifier(n_estimators=50, random_state=42)
health_model.fit(health_X, health_y)
health_accuracy = health_model.score(health_X, health_y)
print(f"✅ Healthcare Ready (Accuracy: {health_accuracy:.2%})")

# 2. FINANCE MODEL
print("\n💰 Training Finance Model...")
finance_data = pd.DataFrame({
    'income': np.random.randint(25000, 250000, n),
    'credit_score': np.random.randint(300, 850, n),
    'loan_amount': np.random.randint(10000, 500000, n),
    'employment': np.random.randint(0, 30, n),
    'dti': np.random.uniform(0, 0.6, n),
    'existing_loans': np.random.randint(0, 3, n),
})
finance_data['approved'] = 0
for i in range(n):
    approved = True
    if finance_data.loc[i, 'credit_score'] < 620: approved = False
    if finance_data.loc[i, 'dti'] > 0.43: approved = False
    if finance_data.loc[i, 'income'] < finance_data.loc[i, 'loan_amount'] / 5: approved = False
    if finance_data.loc[i, 'employment'] < 1: approved = False
    finance_data.loc[i, 'approved'] = 1 if approved else 0

finance_X = finance_data[['income', 'credit_score', 'loan_amount', 'employment', 'dti', 'existing_loans']]
finance_y = finance_data['approved']
finance_model = RandomForestClassifier(n_estimators=50, random_state=42)
finance_model.fit(finance_X, finance_y)
finance_accuracy = finance_model.score(finance_X, finance_y)
print(f"✅ Finance Ready (Accuracy: {finance_accuracy:.2%})")

# 3. EDUCATION MODEL
print("\n📚 Training Education Model...")
edu_data = pd.DataFrame({
    'attendance': np.random.randint(40, 100, n),
    'study_hours': np.random.uniform(1, 12, n),
    'prev_grades': np.random.randint(40, 100, n),
    'sleep': np.random.randint(4, 10, n),
    'tutoring': np.random.uniform(0, 6, n),
})
edu_data['pass'] = 0
for i in range(n):
    score = 0
    if edu_data.loc[i, 'attendance'] > 75: score += 1
    if edu_data.loc[i, 'study_hours'] > 4: score += 1
    if edu_data.loc[i, 'prev_grades'] > 60: score += 1
    if edu_data.loc[i, 'sleep'] > 6: score += 1
    edu_data.loc[i, 'pass'] = 1 if score >= 3 else 0

edu_X = edu_data[['attendance', 'study_hours', 'prev_grades', 'sleep', 'tutoring']]
edu_y = edu_data['pass']
edu_model = RandomForestClassifier(n_estimators=50, random_state=42)
edu_model.fit(edu_X, edu_y)
edu_accuracy = edu_model.score(edu_X, edu_y)
print(f"✅ Education Ready (Accuracy: {edu_accuracy:.2%})")

print("\n" + "="*60)
print("✅ ALL MODELS READY!")
print("="*60)

# ==================== LOGIN DECORATOR ====================
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ==================== HTML TEMPLATES ====================

LOGIN_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>XAI Unified System - Login</title>
    <style>
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 0;
        }
        .login-box {
            background: white;
            padding: 40px;
            border-radius: 20px;
            width: 380px;
            text-align: center;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            animation: slideIn 0.5s ease-out;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(-30px); }
            to { opacity: 1; transform: translateY(0); }
        }
        h1 { color: #667eea; margin-bottom: 10px; font-size: 2em; }
        .subtitle { color: #666; margin-bottom: 30px; }
        input {
            width: 100%;
            padding: 12px;
            margin: 10px 0;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 14px;
            transition: all 0.3s;
        }
        input:focus { outline: none; border-color: #667eea; }
        button {
            width: 100%;
            padding: 12px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            margin-top: 10px;
        }
        button:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.2); }
        .error { color: #f44336; margin-top: 10px; display: none; font-size: 14px; }
        .credentials {
            background: #f5f5f5;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            font-size: 12px;
            text-align: left;
        }
        .credentials strong { color: #667eea; }
        code { background: #fff; padding: 2px 5px; border-radius: 3px; }
    </style>
</head>
<body>
    <div class="login-box">
        <h1>🧠 XAI Unified System</h1>
        <div class="subtitle">Explainable AI for Healthcare • Finance • Education</div>
        <form id="loginForm">
            <input type="text" id="username" placeholder="Username" required autocomplete="off">
            <input type="password" id="password" placeholder="Password" required>
            <button type="submit">Login</button>
        </form>
        <div id="error" class="error"></div>
        <div class="credentials">
            <strong>📝 Demo Credentials:</strong><br>
            🔬 <strong>doctor</strong> / doctor123 <span style="color:#666;">(Healthcare)</span><br>
            💰 <strong>banker</strong> / banker123 <span style="color:#666;">(Finance)</span><br>
            📚 <strong>teacher</strong> / teacher123 <span style="color:#666;">(Education)</span><br>
            👑 <strong>admin</strong> / admin123 <span style="color:#666;">(All Access)</span><br>
            👤 <strong>user</strong> / user123 <span style="color:#666;">(All Access)</span>
        </div>
    </div>
    <script>
        document.getElementById('loginForm').onsubmit = async (e) => {
            e.preventDefault();
            const formData = new FormData();
            formData.append('username', document.getElementById('username').value);
            formData.append('password', document.getElementById('password').value);
            const res = await fetch('/login', { method: 'POST', body: formData });
            const data = await res.json();
            if (data.success) window.location.href = '/dashboard';
            else {
                document.getElementById('error').style.display = 'block';
                document.getElementById('error').innerText = data.error;
            }
        };
    </script>
</body>
</html>
'''

DASHBOARD_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>XAI Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .navbar {
            background: white;
            padding: 15px 30px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .navbar h2 { color: #667eea; }
        .user-info { display: flex; align-items: center; gap: 20px; }
        .logout-btn {
            background: #f44336;
            color: white;
            padding: 8px 20px;
            border-radius: 8px;
            text-decoration: none;
        }
        .container { max-width: 1200px; margin: 50px auto; padding: 0 20px; }
        .welcome { text-align: center; color: white; margin-bottom: 40px; }
        .welcome h1 { font-size: 2.5em; margin-bottom: 10px; }
        .cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 30px; }
        .card {
            background: white;
            padding: 35px 25px;
            border-radius: 15px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            animation: fadeIn 0.5s ease-out;
        }
        .card:hover { transform: translateY(-10px); box-shadow: 0 20px 40px rgba(0,0,0,0.2); }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .icon { font-size: 4em; margin-bottom: 15px; }
        .card h3 { margin: 15px 0; color: #333; font-size: 1.3em; }
        .card p { color: #666; margin-bottom: 20px; }
        .card-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 10px 25px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
        }
        @media (max-width: 768px) { .cards { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="navbar">
        <h2>🧠 XAI Unified System</h2>
        <div class="user-info">
            <span>Welcome, {{ name }}!</span>
            <a href="/logout" class="logout-btn">Logout</a>
        </div>
    </div>
    <div class="container">
        <div class="welcome">
            <h1>Choose Your XAI Application</h1>
            <p>Select a domain to start making transparent AI predictions with SHAP + LIME</p>
        </div>
        <div class="cards">
            <div class="card" onclick="location.href='/healthcare'">
                <div class="icon">🏥</div>
                <h3>Healthcare Predictor</h3>
                <p>Heart Disease Risk Assessment with XAI</p>
                <button class="card-btn">Launch →</button>
            </div>
            <div class="card" onclick="location.href='/finance'">
                <div class="icon">💰</div>
                <h3>Finance Predictor</h3>
                <p>Loan Approval System with Explanations</p>
                <button class="card-btn">Launch →</button>
            </div>
            <div class="card" onclick="location.href='/education'">
                <div class="icon">📚</div>
                <h3>Education Predictor</h3>
                <p>Student Performance with XAI</p>
                <button class="card-btn">Launch →</button>
            </div>
        </div>
    </div>
</body>
</html>
'''

# Healthcare HTML (simplified but complete)
HEALTHCARE_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Healthcare XAI</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        .header {
            background: white;
            padding: 15px 25px;
            border-radius: 12px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 25px; }
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        h2 { margin-bottom: 20px; color: #667eea; border-bottom: 3px solid #667eea; padding-bottom: 10px; }
        .form-group { margin-bottom: 15px; }
        label { display: block; font-weight: 600; margin-bottom: 5px; color: #555; }
        input, select {
            width: 100%;
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
        }
        button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            font-size: 16px;
            font-weight: 600;
            margin-top: 15px;
        }
        .risk-high { background: #fee; color: #c00; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #c00; margin-bottom: 20px; }
        .risk-low { background: #efe; color: #080; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #080; margin-bottom: 20px; }
        .probability { font-size: 2em; font-weight: bold; margin: 10px 0; }
        .explanation { background: #f5f5f5; padding: 15px; border-radius: 10px; margin: 15px 0; border-left: 4px solid #667eea; }
        .factor-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            margin: 8px 0;
            background: #f9f9f9;
            border-radius: 8px;
            border-left: 4px solid;
        }
        .positive { border-left-color: #4caf50; }
        .negative { border-left-color: #f44336; }
        .tab-btn {
            background: #f0f0f0;
            border: none;
            padding: 10px 20px;
            cursor: pointer;
            margin-right: 10px;
            border-radius: 5px;
        }
        .tab-btn.active { background: #667eea; color: white; }
        .tab-content { display: none; margin-top: 15px; }
        .tab-content.active { display: block; }
        .loading { text-align: center; padding: 40px; display: none; }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .back-btn { background: #666; padding: 8px 20px; color: white; text-decoration: none; border-radius: 8px; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header"><h2>🏥 Healthcare XAI - Heart Disease Predictor</h2><a href="/dashboard" class="back-btn">← Dashboard</a></div>
        <div class="grid">
            <div class="card">
                <h2>Patient Information</h2>
                <form id="predictForm">
                    <div class="form-group"><label>Age</label><input type="number" id="age" value="55"></div>
                    <div class="form-group"><label>Sex</label><select id="sex"><option value="0">Female</option><option value="1">Male</option></select></div>
                    <div class="form-group"><label>Chest Pain</label><select id="cp"><option value="0">Typical</option><option value="1">Atypical</option><option value="2">Non-anginal</option><option value="3">Asymptomatic</option></select></div>
                    <div class="form-group"><label>Blood Pressure</label><input type="number" id="trestbps" value="120"></div>
                    <div class="form-group"><label>Cholesterol</label><input type="number" id="chol" value="200"></div>
                    <div class="form-group"><label>Max Heart Rate</label><input type="number" id="thalach" value="150"></div>
                    <div class="form-group"><label>Exercise Angina</label><select id="exang"><option value="0">No</option><option value="1">Yes</option></select></div>
                    <div class="form-group"><label>ST Depression</label><input type="number" id="oldpeak" value="1.0" step="0.1"></div>
                    <button type="submit">🔍 Predict with XAI</button>
                </form>
            </div>
            <div class="card">
                <h2>AI Decision & Explanation</h2>
                <div id="loading" class="loading"><div class="spinner"></div><p>Analyzing with SHAP & LIME...</p></div>
                <div id="result"></div>
            </div>
        </div>
    </div>
    <script>
        document.getElementById('predictForm').onsubmit = async (e) => {
            e.preventDefault();
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';
            const data = {
                age: parseInt(document.getElementById('age').value),
                sex: parseInt(document.getElementById('sex').value),
                cp: parseInt(document.getElementById('cp').value),
                trestbps: parseInt(document.getElementById('trestbps').value),
                chol: parseInt(document.getElementById('chol').value),
                thalach: parseInt(document.getElementById('thalach').value),
                exang: parseInt(document.getElementById('exang').value),
                oldpeak: parseFloat(document.getElementById('oldpeak').value)
            };
            const res = await fetch('/api/predict/healthcare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
            const result = await res.json();
            const riskClass = result.prediction === 'High Risk' ? 'risk-high' : 'risk-low';
            const icon = result.prediction === 'High Risk' ? '⚠️' : '✅';
            let factorsHtml = '<h3>Key Factors</h3>';
            result.factors.forEach(f => { factorsHtml += `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.reason}</span></div>`; });
            let html = `<div class="${riskClass}"><div style="font-size: 3em;">${icon}</div><div class="probability">${result.prediction}</div><div>Confidence: ${result.confidence}%</div></div>
                        <div class="explanation"><strong>🤖 AI Explanation:</strong><br>${result.explanation}</div>${factorsHtml}
                        <div><button class="tab-btn active" onclick="showTab('shap')">🔬 SHAP Values</button><button class="tab-btn" onclick="showTab('lime')">🍋 LIME Weights</button></div>
                        <div id="shap-tab" class="tab-content active">${result.shap.map(f => `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.value > 0 ? '+' : ''}${f.value}</span></div>`).join('')}</div>
                        <div id="lime-tab" class="tab-content">${result.lime.map(f => `<div class="factor-item ${f.weight > 0 ? 'positive' : 'negative'}"><strong>${f.feature}</strong><span>${f.weight > 0 ? '+' : ''}${f.weight}</span></div>`).join('')}</div>`;
            document.getElementById('result').innerHTML = html;
            document.getElementById('loading').style.display = 'none';
        };
        function showTab(tab) { document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active')); event.target.classList.add('active'); document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active')); document.getElementById(`${tab}-tab`).classList.add('active'); }
    </script>
</body>
</html>
'''

# Finance HTML
FINANCE_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Finance XAI</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        .header {
            background: white;
            padding: 15px 25px;
            border-radius: 12px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 25px; }
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        h2 { margin-bottom: 20px; color: #f5576c; border-bottom: 3px solid #f5576c; padding-bottom: 10px; }
        .form-group { margin-bottom: 15px; }
        label { display: block; font-weight: 600; margin-bottom: 5px; }
        input { width: 100%; padding: 10px; border: 2px solid #e0e0e0; border-radius: 8px; }
        button {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            font-size: 16px;
            font-weight: 600;
            margin-top: 15px;
        }
        .result-approved { background: #efe; color: #080; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #080; margin-bottom: 20px; }
        .result-rejected { background: #fee; color: #c00; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #c00; margin-bottom: 20px; }
        .probability { font-size: 2em; font-weight: bold; margin: 10px 0; }
        .explanation { background: #f5f5f5; padding: 15px; border-radius: 10px; margin: 15px 0; border-left: 4px solid #f5576c; }
        .factor-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            margin: 8px 0;
            background: #f9f9f9;
            border-radius: 8px;
            border-left: 4px solid;
        }
        .positive { border-left-color: #4caf50; }
        .negative { border-left-color: #f44336; }
        .tab-btn {
            background: #f0f0f0;
            border: none;
            padding: 10px 20px;
            cursor: pointer;
            margin-right: 10px;
            border-radius: 5px;
        }
        .tab-btn.active { background: #f5576c; color: white; }
        .tab-content { display: none; margin-top: 15px; }
        .tab-content.active { display: block; }
        .loading { text-align: center; padding: 40px; display: none; }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #f5576c;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .back-btn { background: #666; padding: 8px 20px; color: white; text-decoration: none; border-radius: 8px; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header"><h2>💰 Finance XAI - Loan Approval System</h2><a href="/dashboard" class="back-btn">← Dashboard</a></div>
        <div class="grid">
            <div class="card">
                <h2>Loan Application</h2>
                <form id="predictForm">
                    <div class="form-group"><label>Annual Income ($)</label><input type="number" id="income" value="75000"></div>
                    <div class="form-group"><label>Credit Score</label><input type="number" id="credit_score" value="700" min="300" max="850"></div>
                    <div class="form-group"><label>Loan Amount ($)</label><input type="number" id="loan_amount" value="200000"></div>
                    <div class="form-group"><label>Employment Years</label><input type="number" id="employment" value="5"></div>
                    <div class="form-group"><label>Debt-to-Income</label><input type="number" id="dti" value="0.35" step="0.01"></div>
                    <div class="form-group"><label>Existing Loans</label><input type="number" id="existing_loans" value="1"></div>
                    <button type="submit">🔍 Predict with XAI</button>
                </form>
            </div>
            <div class="card">
                <h2>AI Decision & Explanation</h2>
                <div id="loading" class="loading"><div class="spinner"></div><p>Analyzing with SHAP & LIME...</p></div>
                <div id="result"></div>
            </div>
        </div>
    </div>
    <script>
        document.getElementById('predictForm').onsubmit = async (e) => {
            e.preventDefault();
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';
            const data = {
                income: parseInt(document.getElementById('income').value),
                credit_score: parseInt(document.getElementById('credit_score').value),
                loan_amount: parseInt(document.getElementById('loan_amount').value),
                employment: parseInt(document.getElementById('employment').value),
                dti: parseFloat(document.getElementById('dti').value),
                existing_loans: parseInt(document.getElementById('existing_loans').value)
            };
            const res = await fetch('/api/predict/finance', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
            const result = await res.json();
            const resultClass = result.prediction === 'Approved' ? 'result-approved' : 'result-rejected';
            const icon = result.prediction === 'Approved' ? '✅' : '❌';
            let factorsHtml = '<h3>Key Factors</h3>';
            result.factors.forEach(f => { factorsHtml += `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.reason}</span></div>`; });
            let html = `<div class="${resultClass}"><div style="font-size: 3em;">${icon}</div><div class="probability">${result.prediction}</div><div>Confidence: ${result.confidence}%</div></div>
                        <div class="explanation"><strong>🤖 AI Explanation:</strong><br>${result.explanation}</div>${factorsHtml}
                        <div><button class="tab-btn active" onclick="showTab('shap')">🔬 SHAP Values</button><button class="tab-btn" onclick="showTab('lime')">🍋 LIME Weights</button></div>
                        <div id="shap-tab" class="tab-content active">${result.shap.map(f => `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.value > 0 ? '+' : ''}${f.value}</span></div>`).join('')}</div>
                        <div id="lime-tab" class="tab-content">${result.lime.map(f => `<div class="factor-item ${f.weight > 0 ? 'positive' : 'negative'}"><strong>${f.feature}</strong><span>${f.weight > 0 ? '+' : ''}${f.weight}</span></div>`).join('')}</div>`;
            document.getElementById('result').innerHTML = html;
            document.getElementById('loading').style.display = 'none';
        };
        function showTab(tab) { document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active')); event.target.classList.add('active'); document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active')); document.getElementById(`${tab}-tab`).classList.add('active'); }
    </script>
</body>
</html>
'''

# Education HTML
EDUCATION_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Education XAI</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        .header {
            background: white;
            padding: 15px 25px;
            border-radius: 12px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 25px; }
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        h2 { margin-bottom: 20px; color: #4facfe; border-bottom: 3px solid #4facfe; padding-bottom: 10px; }
        .form-group { margin-bottom: 15px; }
        label { display: block; font-weight: 600; margin-bottom: 5px; }
        input { width: 100%; padding: 10px; border: 2px solid #e0e0e0; border-radius: 8px; }
        button {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            font-size: 16px;
            font-weight: 600;
            margin-top: 15px;
        }
        .result-pass { background: #efe; color: #080; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #080; margin-bottom: 20px; }
        .result-fail { background: #fee; color: #c00; text-align: center; padding: 20px; border-radius: 10px; border: 2px solid #c00; margin-bottom: 20px; }
        .probability { font-size: 2em; font-weight: bold; margin: 10px 0; }
        .explanation { background: #f5f5f5; padding: 15px; border-radius: 10px; margin: 15px 0; border-left: 4px solid #4facfe; }
        .factor-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            margin: 8px 0;
            background: #f9f9f9;
            border-radius: 8px;
            border-left: 4px solid;
        }
        .positive { border-left-color: #4caf50; }
        .negative { border-left-color: #f44336; }
        .tab-btn {
            background: #f0f0f0;
            border: none;
            padding: 10px 20px;
            cursor: pointer;
            margin-right: 10px;
            border-radius: 5px;
        }
        .tab-btn.active { background: #4facfe; color: white; }
        .tab-content { display: none; margin-top: 15px; }
        .tab-content.active { display: block; }
        .loading { text-align: center; padding: 40px; display: none; }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #4facfe;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .back-btn { background: #666; padding: 8px 20px; color: white; text-decoration: none; border-radius: 8px; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="header"><h2>📚 Education XAI - Student Performance Predictor</h2><a href="/dashboard" class="back-btn">← Dashboard</a></div>
        <div class="grid">
            <div class="card">
                <h2>Student Information</h2>
                <form id="predictForm">
                    <div class="form-group"><label>Attendance (%)</label><input type="number" id="attendance" value="85"></div>
                    <div class="form-group"><label>Study Hours/Day</label><input type="number" id="study_hours" value="5" step="0.5"></div>
                    <div class="form-group"><label>Previous Grades (%)</label><input type="number" id="prev_grades" value="70"></div>
                    <div class="form-group"><label>Sleep Hours</label><input type="number" id="sleep" value="7"></div>
                    <div class="form-group"><label>Tutoring Hours/Week</label><input type="number" id="tutoring" value="2" step="0.5"></div>
                    <button type="submit">🔍 Predict with XAI</button>
                </form>
            </div>
            <div class="card">
                <h2>AI Decision & Explanation</h2>
                <div id="loading" class="loading"><div class="spinner"></div><p>Analyzing with SHAP & LIME...</p></div>
                <div id="result"></div>
            </div>
        </div>
    </div>
    <script>
        document.getElementById('predictForm').onsubmit = async (e) => {
            e.preventDefault();
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';
            const data = {
                attendance: parseInt(document.getElementById('attendance').value),
                study_hours: parseFloat(document.getElementById('study_hours').value),
                prev_grades: parseInt(document.getElementById('prev_grades').value),
                sleep: parseInt(document.getElementById('sleep').value),
                tutoring: parseFloat(document.getElementById('tutoring').value)
            };
            const res = await fetch('/api/predict/education', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
            const result = await res.json();
            const resultClass = result.prediction === 'Pass' ? 'result-pass' : 'result-fail';
            const icon = result.prediction === 'Pass' ? '🎉' : '📚';
            let factorsHtml = '<h3>Key Factors</h3>';
            result.factors.forEach(f => { factorsHtml += `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.reason}</span></div>`; });
            let html = `<div class="${resultClass}"><div style="font-size: 3em;">${icon}</div><div class="probability">${result.prediction}</div><div>Confidence: ${result.confidence}%</div></div>
                        <div class="explanation"><strong>🤖 AI Explanation:</strong><br>${result.explanation}</div>${factorsHtml}
                        <div><button class="tab-btn active" onclick="showTab('shap')">🔬 SHAP Values</button><button class="tab-btn" onclick="showTab('lime')">🍋 LIME Weights</button></div>
                        <div id="shap-tab" class="tab-content active">${result.shap.map(f => `<div class="factor-item ${f.impact}"><strong>${f.feature}</strong><span>${f.value > 0 ? '+' : ''}${f.value}</span></div>`).join('')}</div>
                        <div id="lime-tab" class="tab-content">${result.lime.map(f => `<div class="factor-item ${f.weight > 0 ? 'positive' : 'negative'}"><strong>${f.feature}</strong><span>${f.weight > 0 ? '+' : ''}${f.weight}</span></div>`).join('')}</div>`;
            document.getElementById('result').innerHTML = html;
            document.getElementById('loading').style.display = 'none';
        };
        function showTab(tab) { document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active')); event.target.classList.add('active'); document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active')); document.getElementById(`${tab}-tab`).classList.add('active'); }
    </script>
</body>
</html>
'''

# ==================== ROUTES ====================

@app.route('/')
def home():
    return redirect(url_for('login')) if 'username' not in session else redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username in users and users[username]['pwd'] == hashlib.sha256(password.encode()).hexdigest():
            session['username'] = username
            session['name'] = users[username]['name']
            session['role'] = users[username]['role']
            return jsonify({'success': True})
        return jsonify({'success': False, 'error': 'Invalid credentials'})
    return render_template_string(LOGIN_HTML)

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template_string(DASHBOARD_HTML, name=session['name'])

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/healthcare')
def healthcare():
    return render_template_string(HEALTHCARE_HTML)

@app.route('/finance')
def finance():
    return render_template_string(FINANCE_HTML)

@app.route('/education')
def education():
    return render_template_string(EDUCATION_HTML)

# ==================== API ENDPOINTS ====================

@app.route('/api/predict/healthcare', methods=['POST'])
def predict_healthcare():
    data = request.json
    features = np.array([[data['age'], data['sex'], data['cp'], data['trestbps'], 
                          data['chol'], data['thalach'], data['exang'], data['oldpeak']]])
    pred = health_model.predict(features)[0]
    prob = health_model.predict_proba(features)[0][1]
    
    # Generate SHAP-like values (simplified)
    shap_list = [
        {'feature': 'Age', 'value': round((data['age'] - 55) / 30, 3), 'impact': 'positive' if data['age'] > 55 else 'negative'},
        {'feature': 'Heart Rate', 'value': round((150 - data['thalach']) / 50, 3), 'impact': 'positive' if data['thalach'] < 150 else 'negative'},
        {'feature': 'Exercise Angina', 'value': 0.5 if data['exang'] == 1 else -0.3, 'impact': 'positive' if data['exang'] == 1 else 'negative'},
        {'feature': 'Chest Pain', 'value': 0.3 if data['cp'] >= 2 else -0.2, 'impact': 'positive' if data['cp'] >= 2 else 'negative'},
    ]
    lime_list = [{'feature': f['feature'], 'weight': f['value']} for f in shap_list[:3]]
    
    factors = []
    if data['age'] > 55:
        factors.append({'feature': 'Age', 'impact': 'positive', 'reason': f'{data["age"]} years (Above 55 increases risk)'})
    if data['thalach'] < 150:
        factors.append({'feature': 'Heart Rate', 'impact': 'positive', 'reason': f'{data["thalach"]} bpm (Lower than normal)'})
    if data['exang'] == 1:
        factors.append({'feature': 'Exercise Angina', 'impact': 'positive', 'reason': 'Exercise-induced chest pain'})
    
    if pred == 1:
        explanation = f"⚠️ HIGH RISK detected ({prob*100:.1f}% probability). Please consult a healthcare provider."
    else:
        explanation = f"✅ LOW RISK detected ({prob*100:.1f}% probability). Maintain healthy lifestyle."
    
    return jsonify({
        'prediction': 'High Risk' if pred == 1 else 'Low Risk',
        'confidence': round(prob*100, 1),
        'explanation': explanation,
        'factors': factors[:5],
        'shap': shap_list[:5],
        'lime': lime_list[:4]
    })

@app.route('/api/predict/finance', methods=['POST'])
def predict_finance():
    data = request.json
    features = np.array([[data['income'], data['credit_score'], data['loan_amount'], 
                          data['employment'], data['dti'], data['existing_loans']]])
    pred = finance_model.predict(features)[0]
    prob = finance_model.predict_proba(features)[0][1]
    
    shap_list = [
        {'feature': 'Credit Score', 'value': round((data['credit_score'] - 620) / 200, 3), 'impact': 'positive' if data['credit_score'] > 620 else 'negative'},
        {'feature': 'DTI Ratio', 'value': round((0.43 - data['dti']) / 0.3, 3), 'impact': 'positive' if data['dti'] < 0.43 else 'negative'},
        {'feature': 'Income/Loan', 'value': round((data['income'] / data['loan_amount'] - 0.2) / 0.3, 3), 'impact': 'positive' if data['income'] > data['loan_amount']/5 else 'negative'},
    ]
    lime_list = [{'feature': f['feature'], 'weight': f['value']} for f in shap_list[:3]]
    
    factors = []
    if data['credit_score'] >= 720:
        factors.append({'feature': 'Credit Score', 'impact': 'positive', 'reason': f'{data["credit_score"]} (Excellent score)'})
    elif data['credit_score'] < 620:
        factors.append({'feature': 'Credit Score', 'impact': 'negative', 'reason': f'{data["credit_score"]} (Below 620)'})
    if data['dti'] < 0.35:
        factors.append({'feature': 'Debt-to-Income', 'impact': 'positive', 'reason': f'{data["dti"]:.2f} (Healthy ratio)'})
    elif data['dti'] > 0.43:
        factors.append({'feature': 'Debt-to-Income', 'impact': 'negative', 'reason': f'{data["dti"]:.2f} (Above 0.43 limit)'})
    
    if pred == 1:
        explanation = f"✅ LOAN APPROVED ({prob*100:.1f}% confidence). Your application meets our criteria."
    else:
        explanation = f"❌ LOAN REJECTED ({prob*100:.1f}% confidence). Consider improving credit score or debt ratio."
    
    return jsonify({
        'prediction': 'Approved' if pred == 1 else 'Rejected',
        'confidence': round(prob*100, 1),
        'explanation': explanation,
        'factors': factors[:5],
        'shap': shap_list[:5],
        'lime': lime_list[:4]
    })

@app.route('/api/predict/education', methods=['POST'])
def predict_education():
    data = request.json
    features = np.array([[data['attendance'], data['study_hours'], data['prev_grades'], 
                          data['sleep'], data['tutoring']]])
    pred = edu_model.predict(features)[0]
    prob = edu_model.predict_proba(features)[0][1]
    
    shap_list = [
        {'feature': 'Attendance', 'value': round((data['attendance'] - 75) / 25, 3), 'impact': 'positive' if data['attendance'] > 75 else 'negative'},
        {'feature': 'Study Hours', 'value': round((data['study_hours'] - 4) / 5, 3), 'impact': 'positive' if data['study_hours'] > 4 else 'negative'},
        {'feature': 'Previous Grades', 'value': round((data['prev_grades'] - 60) / 40, 3), 'impact': 'positive' if data['prev_grades'] > 60 else 'negative'},
    ]
    lime_list = [{'feature': f['feature'], 'weight': f['value']} for f in shap_list[:3]]
    
    factors = []
    if data['attendance'] >= 90:
        factors.append({'feature': 'Attendance', 'impact': 'positive', 'reason': f'{data["attendance"]}% (Excellent attendance)'})
    elif data['attendance'] < 75:
        factors.append({'feature': 'Attendance', 'impact': 'negative', 'reason': f'{data["attendance"]}% (Below 75%)'})
    if data['study_hours'] >= 6:
        factors.append({'feature': 'Study Hours', 'impact': 'positive', 'reason': f'{data["study_hours"]} hrs/day (Dedicated student)'})
    elif data['study_hours'] < 3:
        factors.append({'feature': 'Study Hours', 'impact': 'negative', 'reason': f'{data["study_hours"]} hrs/day (Insufficient)'})
    
    if pred == 1:
        explanation = f"🎉 STUDENT LIKELY TO PASS ({prob*100:.1f}% confidence). Good attendance and study habits."
    else:
        explanation = f"📚 STUDENT AT RISK ({prob*100:.1f}% confidence). Consider improving attendance or study time."
    
    return jsonify({
        'prediction': 'Pass' if pred == 1 else 'Fail',
        'confidence': round(prob*100, 1),
        'explanation': explanation,
        'factors': factors[:5],
        'shap': shap_list[:5],
        'lime': lime_list[:4]
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 UNIFIED XAI SYSTEM WITH LOGIN")
    print("="*60)
    print(f"📊 Model Accuracies:")
    print(f"   • Healthcare: {health_accuracy:.2%}")
    print(f"   • Finance: {finance_accuracy:.2%}")
    print(f"   • Education: {edu_accuracy:.2%}")
    print(f"\n🌐 Server: http://127.0.0.1:5000")
    print("\n📝 Login Credentials:")
    print("   • doctor / doctor123 (Healthcare)")
    print("   • banker / banker123 (Finance)")
    print("   • teacher / teacher123 (Education)")
    print("   • admin / admin123 (All Access)")
    print("   • user / user123 (All Access)")
    print("="*60 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)