import os
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

with open(os.path.join(MODEL_DIR, 'model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'rb') as f:
    label_encoders = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'meta.json')) as f:
    meta = json.load(f)

FEATURES = meta['features']
CATEGORIES = meta['categories']

@app.route('/')
def index():
    return render_template('index.html', categories=CATEGORIES, meta=meta)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        row = []
        for feat in FEATURES:
            val = data.get(feat)
            if val is None:
                return jsonify({'error': f'Missing field: {feat}'}), 400

            if feat in label_encoders:
                le = label_encoders[feat]
                if val not in le.classes_:
                    return jsonify({'error': f'Unknown value "{val}" for {feat}'}), 400
                val = int(le.transform([val])[0])
            else:
                val = float(val)
            row.append(val)

        X = scaler.transform([row])
        pred_days = float(model.predict(X)[0])
        pred_days = max(1, round(pred_days))

        if pred_days <= 14:
            tier, color = 'Mild – Quick Recovery', '#22c55e'
        elif pred_days <= 35:
            tier, color = 'Moderate – Structured Rehab', '#f59e0b'
        elif pred_days <= 60:
            tier, color = 'Severe – Extended Recovery', '#ef4444'
        else:
            tier, color = 'Critical – Long-Term Rehab', '#7c3aed'

        weeks = pred_days // 7
        extra_days = pred_days % 7

        return jsonify({
            'recovery_days': pred_days,
            'weeks': weeks,
            'extra_days': extra_days,
            'tier': tier,
            'color': color,
            'tips': get_tips(data.get('injury_type'), data.get('diet_quality'), pred_days)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_tips(injury_type, diet_quality, days):
    tips = []
    if injury_type == 'Fracture':
        tips.append("Ensure adequate calcium and Vitamin D intake to support bone healing.")
    elif injury_type in ('Sprain', 'Strain'):
        tips.append("RICE protocol (Rest, Ice, Compression, Elevation) in the first 72 hours.")
    elif injury_type == 'Tendinitis':
        tips.append("Eccentric strengthening exercises are highly effective for tendinitis recovery.")

    if diet_quality == 'Poor':
        tips.append("Improving nutrition quality can significantly reduce recovery time — consult a sports dietitian.")
    elif diet_quality == 'Excellent':
        tips.append("Your excellent diet is a major asset — maintain high protein and micronutrient intake.")

    if days > 60:
        tips.append("Consider psychological support alongside physical rehab for extended recoveries.")

    tips.append("Regular physiotherapy sessions are key — don't skip scheduled appointments.")
    return tips

@app.route('/about')
def about():
    return render_template('about.html', meta=meta)

if __name__ == '__main__':
    app.run(debug=True, port=5000)