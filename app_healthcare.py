from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from utils import XAIModel
import traceback

app = Flask(__name__)
CORS(app)

# Initialize XAI Model
print("🔄 Loading XAI Model...")
xai_model = XAIModel()
accuracy = xai_model.train()

@app.route('/')
def home():
    """Serve the frontend HTML"""
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_accuracy': accuracy,
        'explainers': ['SHAP', 'LIME'],
        'message': 'XAI Web Application is running!'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Extract features
        features = [
            float(data['age']), float(data['sex']), float(data['cp']), 
            float(data['trestbps']), float(data['chol']), float(data['fbs']), 
            float(data['restecg']), float(data['thalach']), float(data['exang']), 
            float(data['oldpeak']), float(data['slope']), float(data['ca']), 
            float(data['thal'])
        ]
        
        # Get prediction
        prediction, probability = xai_model.predict(features)
        
        # Get explanations
        shap_explanation = xai_model.get_shap_explanation(features)
        lime_explanation = xai_model.get_lime_explanation(features)
        
        # Generate text explanation
        if prediction == 1:
            explanation = f"⚠️ HIGH RISK detected ({probability:.1%} probability). Please consult a healthcare provider."
        else:
            explanation = f"✅ LOW RISK detected ({probability:.1%} probability). Maintain healthy lifestyle."
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': 'High' if prediction == 1 else 'Low',
            'explanation': explanation,
            'shap_explanation': shap_explanation,
            'lime_explanation': lime_explanation
        })
        
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/api/features', methods=['GET'])
def get_features():
    return jsonify({
        'features': xai_model.feature_names,
        'descriptions': xai_model.get_feature_descriptions(),
        'default_values': {
            'age': 50, 'sex': 1, 'cp': 1, 'trestbps': 120,
            'chol': 200, 'fbs': 0, 'restecg': 0, 'thalach': 150,
            'exang': 0, 'oldpeak': 1.0, 'slope': 1, 'ca': 0, 'thal': 0
        }
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 XAI Web Application with SHAP + LIME")
    print("="*50)
    print(f"📊 Model Accuracy: {accuracy:.2%}")
    print(f"🌐 Server: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)