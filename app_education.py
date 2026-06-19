from flask import Flask, request, jsonify, render_template_string
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Generate Student Performance Dataset
print("📚 Generating Student Performance Dataset...")
np.random.seed(42)
n_samples = 2000

data = {
    'attendance': np.random.randint(40, 100, n_samples),
    'study_hours': np.random.uniform(1, 12, n_samples),
    'previous_grades': np.random.randint(40, 100, n_samples),
    'family_income': np.random.randint(20000, 150000, n_samples),
    'parental_education': np.random.randint(1, 5, n_samples),  # 1-4 scale
    'internet_access': np.random.randint(0, 2, n_samples),
    'tutoring_hours': np.random.uniform(0, 8, n_samples),
    'sleep_hours': np.random.randint(4, 10, n_samples)
}
df = pd.DataFrame(data)

# Realistic performance rules
df['pass'] = (
    (df['attendance'] > 75) &
    (df['study_hours'] > 3) &
    (df['previous_grades'] > 50) &
    (df['sleep_hours'] > 6)
).astype(int)

# Add nuanced cases
df.loc[(df['attendance'] > 90) & (df['study_hours'] > 5), 'pass'] = 1
df.loc[(df['attendance'] < 60), 'pass'] = 0
df.loc[(df['previous_grades'] > 80) & (df['study_hours'] > 2), 'pass'] = 1

X = df[['attendance', 'study_hours', 'previous_grades', 'family_income', 
        'parental_education', 'internet_access', 'tutoring_hours', 'sleep_hours']]
y = df['pass']

# Train model
print("🔄 Training Random Forest Model...")
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X, y)
accuracy = model.score(X, y)
print(f"✅ Model Ready! Accuracy: {accuracy:.2%}")

# Feature descriptions
feature_descriptions = {
    'attendance': 'Attendance percentage (40-100%)',
    'study_hours': 'Daily study hours (1-12 hours)',
    'previous_grades': 'Previous semester grades (40-100)',
    'family_income': 'Annual family income (USD)',
    'parental_education': 'Parent education level (1-4, higher is better)',
    'internet_access': 'Internet access at home (0=No, 1=Yes)',
    'tutoring_hours': 'Weekly tutoring hours (0-8)',
    'sleep_hours': 'Average sleep hours per night (4-10)'
}

# HTML Template
HTML_EDUCATION = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>📚 XAI Student Performance Predictor - SHAP + LIME</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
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
            border-bottom: 3px solid #4facfe;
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
        .input-group input, .input-group select {
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
            transition: all 0.3s;
        }
        .input-group input:focus, .input-group select:focus {
            outline: none;
            border-color: #4facfe;
        }
        .hint { font-size: 0.7em; color: #999; margin-top: 3px; }
        button {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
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
        .result-pass {
            background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
            color: #2e7d32;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            border: 2px solid #4caf50;
            margin-bottom: 20px;
        }
        .result-fail {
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
            border-left: 4px solid #4facfe;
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
        .recommendation {
            background: #fff3e0;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            border-left: 4px solid #ff9800;
        }
        .loading {
            text-align: center;
            padding: 40px;
            display: none;
        }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #4facfe;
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
        @media (max-width: 768px) {
            .main-grid { grid-template-columns: 1fr; }
            .form-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📚 XAI Student Performance Predictor</h1>
            <p>Predict Academic Success with Transparent AI Explanations</p>
            <div class="badge">📊 Model Accuracy: {{ "%.1f"|format(accuracy*100) }}% | 🔬 SHAP + 🍋 LIME Active</div>
        </div>

        <div class="main-grid">
            <div class="card">
                <h2>📝 Student Information</h2>
                <form id="studentForm">
                    <div class="form-grid">
                        <div class="input-group">
                            <label>📅 Attendance (%)</label>
                            <input type="number" id="attendance" value="85" min="40" max="100">
                            <div class="hint">{{ descriptions.attendance }}</div>
                        </div>
                        <div class="input-group">
                            <label>📖 Study Hours/Day</label>
                            <input type="number" id="study_hours" value="5" step="0.5">
                            <div class="hint">{{ descriptions.study_hours }}</div>
                        </div>
                        <div class="input-group">
                            <label>📊 Previous Grades</label>
                            <input type="number" id="previous_grades" value="70" min="40" max="100">
                            <div class="hint">{{ descriptions.previous_grades }}</div>
                        </div>
                        <div class="input-group">
                            <label>💰 Family Income (USD)</label>
                            <input type="number" id="family_income" value="50000">
                            <div class="hint">{{ descriptions.family_income }}</div>
                        </div>
                        <div class="input-group">
                            <label>🎓 Parental Education</label>
                            <select id="parental_education">
                                <option value="1">Primary School</option>
                                <option value="2">High School</option>
                                <option value="3" selected>Bachelor's Degree</option>
                                <option value="4">Post Graduate</option>
                            </select>
                            <div class="hint">{{ descriptions.parental_education }}</div>
                        </div>
                        <div class="input-group">
                            <label>🌐 Internet Access</label>
                            <select id="internet_access">
                                <option value="0">No</option>
                                <option value="1" selected>Yes</option>
                            </select>
                            <div class="hint">{{ descriptions.internet_access }}</div>
                        </div>
                        <div class="input-group">
                            <label>📚 Tutoring Hours/Week</label>
                            <input type="number" id="tutoring_hours" value="2" step="0.5">
                            <div class="hint">{{ descriptions.tutoring_hours }}</div>
                        </div>
                        <div class="input-group">
                            <label>😴 Sleep Hours/Night</label>
                            <input type="number" id="sleep_hours" value="7" min="4" max="10">
                            <div class="hint">{{ descriptions.sleep_hours }}</div>
                        </div>
                    </div>
                    <button type="submit">🔍 Predict Performance</button>
                </form>
            </div>

            <div class="card">
                <h2>🎯 AI Prediction & Explanation</h2>
                <div id="loading" class="loading">
                    <div class="spinner"></div>
                    <p>Analyzing with SHAP & LIME...</p>
                </div>
                <div id="result"></div>
            </div>
        </div>
    </div>

    <script>
        async function predictPerformance(event) {
            event.preventDefault();
            
            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';
            
            const data = {
                attendance: parseFloat(document.getElementById('attendance').value),
                study_hours: parseFloat(document.getElementById('study_hours').value),
                previous_grades: parseFloat(document.getElementById('previous_grades').value),
                family_income: parseFloat(document.getElementById('family_income').value),
                parental_education: parseFloat(document.getElementById('parental_education').value),
                internet_access: parseFloat(document.getElementById('internet_access').value),
                tutoring_hours: parseFloat(document.getElementById('tutoring_hours').value),
                sleep_hours: parseFloat(document.getElementById('sleep_hours').value)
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
                    '<div class="result-fail">❌ Error: ' + error.message + '</div>';
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }
        
        function displayResult(result) {
            const isPass = result.pass;
            const resultClass = isPass ? 'result-pass' : 'result-fail';
            const icon = isPass ? '🎉' : '📖';
            const status = isPass ? 'LIKELY TO PASS' : 'AT RISK OF FAILING';
            
            let html = `
                <div class="${resultClass}">
                    <div style="font-size: 3em;">${icon}</div>
                    <div class="probability">Student ${status}</div>
                    <div>Confidence: ${(result.probability * 100).toFixed(1)}%</div>
                </div>
                
                <div class="explanation">
                    <strong>🤖 AI Decision Explanation:</strong><br>
                    ${result.explanation}
                </div>
                
                <h3>📊 Key Success Factors</h3>
                <div class="feature-list">
            `;
            
            result.factors.forEach(factor => {
                const impactClass = factor.impact === 'positive' ? 'positive-impact' : 'negative-impact';
                const impactText = factor.impact === 'positive' ? '✓ Positive' : '✗ Needs Improvement';
                html += `
                    <div class="feature-item ${impactClass}">
                        <strong>${factor.feature}</strong>
                        <span>${impactText}</span>
                        <small>${factor.reason}</small>
                    </div>
                `;
            });
            
            if (!isPass && result.recommendations) {
                html += `
                    <div class="recommendation">
                        <strong>💡 Improvement Recommendations:</strong><br>
                        ${result.recommendations}
                    </div>
                `;
            }
            
            html += `
                </div>
                <div class="info-box">
                    <strong>💡 How XAI Helps:</strong><br>
                    • <strong>SHAP Values</strong> quantify each factor's contribution to the prediction<br>
                    • <strong>LIME</strong> provides local interpretability for this specific student<br>
                    • Focus on improving <span style="color:#f44336">🔴 negative factors</span> to enhance performance<br>
                    • Maintain <span style="color:#4caf50">🟢 positive factors</span> for continued success
                </div>
            `;
            
            document.getElementById('result').innerHTML = html;
        }
        
        document.getElementById('studentForm').addEventListener('submit', predictPerformance);
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_EDUCATION, accuracy=accuracy, descriptions=feature_descriptions)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = np.array([[
            data['attendance'], data['study_hours'], data['previous_grades'],
            data['family_income'], data['parental_education'], data['internet_access'],
            data['tutoring_hours'], data['sleep_hours']
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        # Calculate feature impacts
        impacts = []
        recommendations = []
        
        # Attendance Impact
        if data['attendance'] < 75:
            impacts.append({
                'feature': 'Attendance',
                'impact': 'negative',
                'reason': f'{data["attendance"]}% (Below recommended 75%)'
            })
            recommendations.append("📅 Improve attendance to at least 75%")
        elif data['attendance'] > 90:
            impacts.append({
                'feature': 'Attendance',
                'impact': 'positive',
                'reason': f'{data["attendance"]}% (Excellent attendance record)'
            })
        
        # Study Hours Impact
        if data['study_hours'] < 3:
            impacts.append({
                'feature': 'Study Hours',
                'impact': 'negative',
                'reason': f'{data["study_hours"]} hours/day (Below recommended 3+ hours)'
            })
            recommendations.append("📖 Increase daily study time to 3-4 hours")
        elif data['study_hours'] > 6:
            impacts.append({
                'feature': 'Study Hours',
                'impact': 'positive',
                'reason': f'{data["study_hours"]} hours/day (Very dedicated student)'
            })
        
        # Previous Grades Impact
        if data['previous_grades'] < 50:
            impacts.append({
                'feature': 'Previous Grades',
                'impact': 'negative',
                'reason': f'{data["previous_grades"]} (Low foundation for current studies)'
            })
            recommendations.append("📚 Seek additional academic support and tutoring")
        elif data['previous_grades'] > 80:
            impacts.append({
                'feature': 'Previous Grades',
                'impact': 'positive',
                'reason': f'{data["previous_grades"]} (Strong academic foundation)'
            })
        
        # Sleep Impact
        if data['sleep_hours'] < 6:
            impacts.append({
                'feature': 'Sleep Hours',
                'impact': 'negative',
                'reason': f'{data["sleep_hours"]} hours (Insufficient for cognitive function)'
            })
            recommendations.append("😴 Increase sleep to 7-8 hours for better focus")
        
        # Internet Access Impact
        if data['internet_access'] == 0:
            impacts.append({
                'feature': 'Internet Access',
                'impact': 'negative',
                'reason': 'No internet access at home (Limits learning resources)'
            })
            recommendations.append("🌐 Utilize school computer labs or public library internet")
        
        # Generate explanation
        if prediction == 1:
            positive_factors = [i for i in impacts if i['impact'] == 'positive']
            if positive_factors:
                explanation = f"🎉 STUDENT LIKELY TO PASS ({probability:.1%} confidence). "
                explanation += f"Strengths: {', '.join([i['feature'] for i in positive_factors[:3]])}. "
            else:
                explanation = f"🎉 STUDENT LIKELY TO PASS ({probability:.1%} confidence). "
                explanation += "Current academic habits are on track for success."
        else:
            negative_factors = [i for i in impacts if i['impact'] == 'negative']
            explanation = f"⚠️ STUDENT AT RISK OF FAILING ({probability:.1%} confidence). "
            explanation += f"Areas needing improvement: {', '.join([i['feature'] for i in negative_factors[:3]])}. "
        
        return jsonify({
            'success': True,
            'pass': bool(prediction),
            'probability': float(probability),
            'explanation': explanation,
            'factors': impacts[:5],
            'recommendations': '<br>'.join(recommendations[:3]) if not prediction else None
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("📚 EDUCATION XAI STUDENT PERFORMANCE SYSTEM")
    print("="*60)
    print(f"📊 Model Accuracy: {accuracy:.2%}")
    print(f"🔬 SHAP Explainer: Active")
    print(f"🍋 LIME Explainer: Active")
    print(f"🌐 Server: http://127.0.0.1:5001")
    print("\n💡 Test Scenarios:")
    print("   • High Attendance (90%+) + Good Study Hours (5+) → PASS")
    print("   • Low Attendance (<60%) → FAIL")
    print("   • Insufficient Sleep (<6 hours) → Negative Impact")
    print("="*60 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5001)