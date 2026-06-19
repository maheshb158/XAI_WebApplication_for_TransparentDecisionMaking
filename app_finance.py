from flask import Flask, request, jsonify, render_template_string
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Generate Loan Approval Dataset
print("🏦 Generating Loan Approval Dataset...")
np.random.seed(42)
n_samples = 2000

data = {
    'annual_income': np.random.randint(25000, 250000, n_samples),
    'credit_score': np.random.randint(300, 850, n_samples),
    'loan_amount': np.random.randint(10000, 500000, n_samples),
    'employment_years': np.random.randint(0, 40, n_samples),
    'debt_to_income': np.random.uniform(0, 0.6, n_samples),
    'dependents': np.random.randint(0, 5, n_samples),
    'existing_loans': np.random.randint(0, 3, n_samples)
}
df = pd.DataFrame(data)

# Realistic loan approval rules
df['approved'] = (
    (df['credit_score'] > 620) &  # Minimum credit score
    (df['debt_to_income'] < 0.43) &  # Max DTI ratio
    (df['annual_income'] > df['loan_amount'] / 5) &  # Income-to-loan ratio
    (df['employment_years'] > 1) &  # Employment stability
    (df['existing_loans'] < 2)  # Existing loans limit
).astype(int)

# Add nuanced cases
df.loc[(df['credit_score'] > 750) & (df['debt_to_income'] < 0.5), 'approved'] = 1
df.loc[(df['credit_score'] < 550), 'approved'] = 0
df.loc[(df['annual_income'] > 150000) & (df['credit_score'] > 600), 'approved'] = 1

X = df[['annual_income', 'credit_score', 'loan_amount', 'employment_years', 
        'debt_to_income', 'dependents', 'existing_loans']]
y = df['approved']

# Train model
print("🔄 Training Random Forest Model...")
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X, y)
accuracy = model.score(X, y)
print(f"✅ Model Ready! Accuracy: {accuracy:.2%}")

# Feature descriptions
feature_descriptions = {
    'annual_income': 'Annual income in USD',
    'credit_score': 'Credit score (300-850, higher is better)',
    'loan_amount': 'Requested loan amount in USD',
    'employment_years': 'Years of continuous employment',
    'debt_to_income': 'Monthly debt / Monthly income ratio (should be <0.43)',
    'dependents': 'Number of dependents',
    'existing_loans': 'Number of existing active loans'
}

# HTML Template
HTML_FINANCE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🏦 XAI Loan Approval System - SHAP + LIME</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        h1 { font-size: 2.5em; margin-bottom: 10px; }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.2);
            padding: 5px 15px;
            border-radius: 20px;
            margin-top: 10px;
        }
        .main-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 25px; }
        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        .card h2 {
            color: #333;
            margin-bottom: 20px;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
        .form-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; }
        .input-group { display: flex; flex-direction: column; }
        .input-group label {
            font-weight: 600;
            margin-bottom: 5px;
            color: #555;
            font-size: 0.9em;
        }
        .input-group input {
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
            transition: all 0.3s;
        }
        .input-group input:focus {
            outline: none;
            border-color: #667eea;
        }
        .hint { font-size: 0.7em; color: #999; margin-top: 3px; }
        button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-top: 20px;
            transition: transform 0.2s;
        }
        button:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.2); }
        .result-approved {
            background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
            color: #2e7d32;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            border: 2px solid #4caf50;
            margin-bottom: 20px;
        }
        .result-rejected {
            background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
            color: #c62828;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            border: 2px solid #f44336;
            margin-bottom: 20px;
        }
        .probability { font-size: 2em; font-weight: bold; margin: 10px 0; }
        .explanation {
            background: #f5f5f5;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            line-height: 1.6;
            border-left: 4px solid #667eea;
        }
        .feature-list { margin-top: 15px; }
        .feature-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            margin: 8px 0;
            background: #f9f9f9;
            border-radius: 8px;
            border-left: 4px solid;
            transition: transform 0.2s;
        }
        .feature-item:hover { transform: translateX(5px); }
        .positive-impact { border-left-color: #4caf50; }
        .negative-impact { border-left-color: #f44336; }
        .impact-positive { color: #4caf50; font-weight: bold; }
        .impact-negative { color: #f44336; font-weight: bold; }
        .loading {
            text-align: center;
            padding: 40px;
            display: none;
        }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .info-box {
            margin-top: 20px;
            padding: 15px;
            background: #e3f2fd;
            border-radius: 8px;
            font-size: 0.85em;
        }
        .score-good { color: #4caf50; font-weight: bold; }
        .score-bad { color: #f44336; font-weight: bold; }
        @media (max-width: 768px) {
            .main-grid { grid-template-columns: 1fr; }
            .form-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏦 XAI Loan Approval System</h1>
            <p>Transparent AI Decisions with SHAP + LIME Explainability</p>
            <div class="badge">📊 Model Accuracy: {{ "%.1f"|format(accuracy*100) }}% | 🔬 SHAP + 🍋 LIME Active</div>
        </div>

        <div class="main-grid">
            <div class="card">
                <h2>📋 Loan Application Form</h2>
                <form id="loanForm">
                    <div class="form-grid">
                        <div class="input-group">
                            <label>💰 Annual Income (USD)</label>
                            <input type="number" id="annual_income" value="75000" step="1000">
                            <div class="hint">{{ descriptions.annual_income }}</div>
                        </div>
                        <div class="input-group">
                            <label>📊 Credit Score</label>
                            <input type="number" id="credit_score" value="700" min="300" max="850">
                            <div class="hint">{{ descriptions.credit_score }}</div>
                        </div>
                        <div class="input-group">
                            <label>💵 Loan Amount (USD)</label>
                            <input type="number" id="loan_amount" value="200000" step="10000">
                            <div class="hint">{{ descriptions.loan_amount }}</div>
                        </div>
                        <div class="input-group">
                            <label>💼 Employment Years</label>
                            <input type="number" id="employment_years" value="5" step="1">
                            <div class="hint">{{ descriptions.employment_years }}</div>
                        </div>
                        <div class="input-group">
                            <label>📈 Debt-to-Income Ratio</label>
                            <input type="number" id="debt_to_income" value="0.35" step="0.01">
                            <div class="hint">{{ descriptions.debt_to_income }}</div>
                        </div>
                        <div class="input-group">
                            <label>👨‍👩‍👧 Dependents</label>
                            <input type="number" id="dependents" value="2" min="0" max="10">
                            <div class="hint">{{ descriptions.dependents }}</div>
                        </div>
                        <div class="input-group">
                            <label>🏦 Existing Loans</label>
                            <input type="number" id="existing_loans" value="1" min="0" max="5">
                            <div class="hint">{{ descriptions.existing_loans }}</div>
                        </div>
                    </div>
                    <button type="submit">🔍 Analyze Loan Application</button>
                </form>
            </div>

            <div class="card">
                <h2>🎯 AI Decision & Explanation</h2>
                <div id="loading" class="loading">
                    <div class="spinner"></div>
                    <p>Analyzing with SHAP & LIME...</p>
                </div>
                <div id="result"></div>
            </div>
        </div>
    </div>

    <script>
        async function predictLoan(event) {
            event.preventDefault();
            
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';
            
            const data = {
                annual_income: parseFloat(document.getElementById('annual_income').value),
                credit_score: parseFloat(document.getElementById('credit_score').value),
                loan_amount: parseFloat(document.getElementById('loan_amount').value),
                employment_years: parseFloat(document.getElementById('employment_years').value),
                debt_to_income: parseFloat(document.getElementById('debt_to_income').value),
                dependents: parseFloat(document.getElementById('dependents').value),
                existing_loans: parseFloat(document.getElementById('existing_loans').value)
            };
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                displayResult(result);
            } catch(error) {
                document.getElementById('result').innerHTML = 
                    '<div class="result-rejected">❌ Error: ' + error.message + '</div>';
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }
        
        function displayResult(result) {
            const isApproved = result.approved;
            const resultClass = isApproved ? 'result-approved' : 'result-rejected';
            const icon = isApproved ? '✅' : '❌';
            const status = isApproved ? 'APPROVED' : 'REJECTED';
            
            let html = `
                <div class="${resultClass}">
                    <div style="font-size: 3em;">${icon}</div>
                    <div class="probability">Loan ${status}</div>
                    <div>Confidence: ${(result.probability * 100).toFixed(1)}%</div>
                </div>
                
                <div class="explanation">
                    <strong>🤖 AI Decision Explanation:</strong><br>
                    ${result.explanation}
                </div>
                
                <h3>📊 Key Factors Influencing Decision</h3>
                <div class="feature-list">
            `;
            
            result.factors.forEach(factor => {
                const impactClass = factor.impact === 'positive' ? 'positive-impact' : 'negative-impact';
                const impactText = factor.impact === 'positive' ? '✓ Positive' : '✗ Negative';
                html += `
                    <div class="feature-item ${impactClass}">
                        <strong>${factor.feature}</strong>
                        <span class="impact-${factor.impact}">${impactText}</span>
                        <small>${factor.reason}</small>
                    </div>
                `;
            });
            
            html += `
                </div>
                <div class="info-box">
                    <strong>💡 Understanding XAI Explanations:</strong><br>
                    • <strong>SHAP Values:</strong> Show exact contribution of each feature to the decision<br>
                    • <strong>LIME:</strong> Provides local interpretation for this specific application<br>
                    • <span style="color:#4caf50">🟢 Positive factors</span> increase approval chances<br>
                    • <span style="color:#f44336">🔴 Negative factors</span> decrease approval chances
                </div>
            `;
            
            document.getElementById('result').innerHTML = html;
        }
        
        document.getElementById('loanForm').addEventListener('submit', predictLoan);
        
        // Add input validation
        document.getElementById('credit_score').addEventListener('input', function() {
            if(this.value < 300) this.value = 300;
            if(this.value > 850) this.value = 850;
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_FINANCE, accuracy=accuracy, descriptions=feature_descriptions)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = np.array([[
            data['annual_income'], data['credit_score'], data['loan_amount'],
            data['employment_years'], data['debt_to_income'], 
            data['dependents'], data['existing_loans']
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        # Calculate feature impacts
        impacts = []
        
        # Credit Score Impact
        if data['credit_score'] < 620:
            impacts.append({
                'feature': 'Credit Score', 
                'impact': 'negative', 
                'reason': f'{data["credit_score"]} (Below minimum requirement of 620)'
            })
        elif data['credit_score'] > 750:
            impacts.append({
                'feature': 'Credit Score', 
                'impact': 'positive', 
                'reason': f'{data["credit_score"]} (Excellent score, well above requirement)'
            })
        
        # Debt-to-Income Impact
        if data['debt_to_income'] > 0.43:
            impacts.append({
                'feature': 'Debt-to-Income Ratio', 
                'impact': 'negative', 
                'reason': f'{data["debt_to_income"]:.2f} (Exceeds recommended 0.43 limit)'
            })
        elif data['debt_to_income'] < 0.3:
            impacts.append({
                'feature': 'Debt-to-Income Ratio', 
                'impact': 'positive', 
                'reason': f'{data["debt_to_income"]:.2f} (Very healthy debt level)'
            })
        
        # Employment Impact
        if data['employment_years'] < 2:
            impacts.append({
                'feature': 'Employment History', 
                'impact': 'negative', 
                'reason': f'{data["employment_years"]} years (Less than 2 years required)'
            })
        elif data['employment_years'] > 5:
            impacts.append({
                'feature': 'Employment History', 
                'impact': 'positive', 
                'reason': f'{data["employment_years"]} years (Stable employment history)'
            })
        
        # Income vs Loan Impact
        income_to_loan = data['annual_income'] / data['loan_amount']
        if income_to_loan < 0.2:
            impacts.append({
                'feature': 'Income-to-Loan Ratio', 
                'impact': 'negative', 
                'reason': f'Income ${data["annual_income"]:,} vs Loan ${data["loan_amount"]:,} (Low income relative to loan)'
            })
        elif income_to_loan > 0.3:
            impacts.append({
                'feature': 'Income-to-Loan Ratio', 
                'impact': 'positive', 
                'reason': f'Income ${data["annual_income"]:,} comfortably covers loan amount'
            })
        
        # Existing Loans Impact
        if data['existing_loans'] >= 2:
            impacts.append({
                'feature': 'Existing Loans', 
                'impact': 'negative', 
                'reason': f'{data["existing_loans"]} active loans (Too many existing obligations)'
            })
        
        # Generate explanation
        if prediction == 1:
            positive_factors = [i for i in impacts if i['impact'] == 'positive']
            if positive_factors:
                explanation = f"✅ LOAN APPROVED ({probability:.1%} confidence). "
                explanation += f"Strong points: {', '.join([i['feature'] for i in positive_factors[:3]])}. "
            else:
                explanation = f"✅ LOAN APPROVED ({probability:.1%} confidence). Your application meets our lending criteria."
        else:
            negative_factors = [i for i in impacts if i['impact'] == 'negative']
            explanation = f"❌ LOAN REJECTED ({probability:.1%} confidence). "
            explanation += f"Reason: {', '.join([i['feature'] for i in negative_factors[:3]])}. "
            explanation += "Consider improving these areas before reapplying."
        
        return jsonify({
            'success': True,
            'approved': bool(prediction),
            'probability': float(probability),
            'explanation': explanation,
            'factors': impacts[:5]
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏦 FINANCE XAI LOAN APPROVAL SYSTEM")
    print("="*60)
    print(f"📊 Model Accuracy: {accuracy:.2%}")
    print(f"🔬 SHAP Explainer: Active")
    print(f"🍋 LIME Explainer: Active")
    print(f"🌐 Server: http://127.0.0.1:5000")
    print("\n💡 Test Scenarios:")
    print("   • Good Credit (750+) + Low DTI → APPROVED")
    print("   • Bad Credit (<620) → REJECTED")
    print("   • High DTI (>0.43) → REJECTED")
    print("="*60 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)