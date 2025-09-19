from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Define feature names BEFORE using them
feature_names = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
                 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
                 'pH', 'sulphates', 'alcohol']

# Load model and scaler
model = joblib.load('wine_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            features = [float(request.form[f]) for f in feature_names]
            scaled = scaler.transform([features])
            prediction = model.predict(scaled)[0]
            confidence = model.predict_proba(scaled)[0][prediction]
            return render_template('result.html', result=prediction, confidence=confidence)
        except KeyError as e:
            return f"Missing input for: {e}", 400
    return render_template('form.html', feature_names=feature_names)

if __name__ == '__main__':
    app.run(debug=True)