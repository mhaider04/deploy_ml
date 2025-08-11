from flask import Flask, request, jsonify
import joblib
import pandas as pd

# 1. Load the trained model pipeline
model = joblib.load('rf_optimized.joblib')

# 2. Define Flask
app = Flask(__name__)

# 3. Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    """
    Expects JSON of form:
    {"data": [
        {"AgeInYear": 65, "CLEjectionFraction": 40, "RA_OtherFeature": 1, ...},
        {...}
    ]}
    """
    payload = request.get_json(force=True)
    df = pd.DataFrame(payload['data'])
    
    # 4. Run model
    probs = model.predict_proba(df)[:, 1].tolist()
    preds = model.predict(df).tolist()
    
    return jsonify({
        'predictions': preds,
        'probabilities': probs
    })

# 5. Run
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)