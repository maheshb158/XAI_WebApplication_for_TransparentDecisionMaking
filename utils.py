import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

class XAIModel:
    def __init__(self):
        self.model = None
        self.shap_explainer = None
        self.lime_explainer = None
        self.feature_names = None
        self.X_train = None
        
    def generate_data(self, n_samples=800):
        """Generate synthetic medical dataset"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(29, 80, n_samples),
            'sex': np.random.randint(0, 2, n_samples),
            'cp': np.random.randint(0, 4, n_samples),
            'trestbps': np.random.randint(90, 200, n_samples),
            'chol': np.random.randint(120, 400, n_samples),
            'fbs': np.random.randint(0, 2, n_samples),
            'restecg': np.random.randint(0, 3, n_samples),
            'thalach': np.random.randint(60, 220, n_samples),
            'exang': np.random.randint(0, 2, n_samples),
            'oldpeak': np.random.uniform(0, 6.2, n_samples),
            'slope': np.random.randint(0, 3, n_samples),
            'ca': np.random.randint(0, 4, n_samples),
            'thal': np.random.randint(0, 3, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate target based on health rules
        target = []
        for i in range(n_samples):
            risk = 0
            if df.loc[i, 'age'] > 55: risk += 1
            if df.loc[i, 'cp'] >= 2: risk += 1
            if df.loc[i, 'thalach'] < 150: risk += 1
            if df.loc[i, 'exang'] == 1: risk += 1
            if df.loc[i, 'oldpeak'] > 1.5: risk += 1
            if df.loc[i, 'ca'] >= 2: risk += 1
            if df.loc[i, 'thal'] >= 2: risk += 1
            target.append(1 if risk >= 3 else 0)
        
        df['target'] = target
        return df
    
    def train(self):
        """Train model and initialize explainers"""
        print("🔄 Generating dataset...")
        df = self.generate_data()
        
        self.feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                              'restecg', 'thalach', 'exang', 'oldpeak', 
                              'slope', 'ca', 'thal']
        
        X = df[self.feature_names]
        y = df['target']
        
        print("🔄 Training Random Forest model...")
        self.model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)
        self.model.fit(X, y)
        
        # Store training data
        self.X_train = X.values[:100]
        
        print("🔄 Initializing SHAP explainer...")
        try:
            background = shap.sample(X, 50)
            self.shap_explainer = shap.TreeExplainer(self.model, background)
        except Exception as e:
            print(f"SHAP init warning: {e}")
            self.shap_explainer = None
        
        print("🔄 Initializing LIME explainer...")
        try:
            self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                self.X_train,
                feature_names=self.feature_names,
                class_names=['No Disease', 'Heart Disease'],
                mode='classification'
            )
        except Exception as e:
            print(f"LIME init warning: {e}")
            self.lime_explainer = None
        
        accuracy = self.model.score(X, y)
        print(f"✅ Model trained! Accuracy: {accuracy:.2%}")
        return accuracy
    
    def predict(self, features):
        """Make prediction"""
        features_array = np.array([features])
        prediction = self.model.predict(features_array)[0]
        probability = self.model.predict_proba(features_array)[0][1]
        return prediction, probability
    
    def get_shap_explanation(self, features):
        """Get SHAP values"""
        if self.shap_explainer is None:
            return []
        
        try:
            features_array = np.array([features])
            shap_values = self.shap_explainer.shap_values(features_array)
            
            if isinstance(shap_values, list):
                shap_values_class1 = shap_values[1][0]
            else:
                shap_values_class1 = shap_values[0]
            
            contributions = []
            for i, feature in enumerate(self.feature_names):
                contributions.append({
                    'feature': feature,
                    'shap_value': float(shap_values_class1[i]),
                    'impact': 'positive' if shap_values_class1[i] > 0 else 'negative'
                })
            
            contributions.sort(key=lambda x: abs(x['shap_value']), reverse=True)
            return contributions[:10]
        except Exception as e:
            print(f"SHAP error: {e}")
            return []
    
    def get_lime_explanation(self, features):
        """Get LIME explanation"""
        if self.lime_explainer is None:
            return []
        
        try:
            features_array = np.array([features])
            explanation = self.lime_explainer.explain_instance(
                features_array[0], 
                self.model.predict_proba,
                num_features=len(self.feature_names)
            )
            
            lime_weights = []
            for feature, weight in explanation.as_list():
                feature_name = feature.split(' ')[0] if ' ' in feature else feature
                lime_weights.append({
                    'feature': feature_name,
                    'weight': float(weight),
                    'impact': 'positive' if weight > 0 else 'negative'
                })
            
            return lime_weights
        except Exception as e:
            print(f"LIME error: {e}")
            return []
    
    def get_feature_descriptions(self):
        """Return feature descriptions"""
        return {
            'age': 'Age in years',
            'sex': '0=Female, 1=Male',
            'cp': 'Chest pain type (0-3)',
            'trestbps': 'Resting blood pressure',
            'chol': 'Cholesterol level',
            'fbs': 'Fasting blood sugar >120',
            'restecg': 'Resting ECG results',
            'thalach': 'Maximum heart rate',
            'exang': 'Exercise induced angina',
            'oldpeak': 'ST depression',
            'slope': 'ST segment slope',
            'ca': 'Number of major vessels',
            'thal': 'Thalassemia'
        }