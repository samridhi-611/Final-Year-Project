import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pickle
import os
import json

# ── Load Dataset ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'injury1.csv')
MODEL_DIR = os.path.join(BASE_DIR)

df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ── Feature Engineering ───────────────────────────────────────
FEATURES = [
    'age', 'gender', 'sport', 'injury_type', 'injury_severity',
    'injury_location', 'previous_injuries', 'fitness_level',
    'diet_quality', 'protein_intake_g', 'calories_per_day',
    'sleep_hours', 'physiotherapy_sessions_per_week'
]
TARGET = 'recovery_days'

df = df.dropna(subset=FEATURES + [TARGET])

# Encode categoricals
categorical_cols = ['gender', 'sport', 'injury_type', 'injury_severity',
                    'injury_location', 'fitness_level', 'diet_quality']

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

X = df[FEATURES]
y = df[TARGET]

# ── Train / Test Split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Model Comparison ──────────────────────────────────────────
models = {
    'Linear Regression':    LinearRegression(),
    'Random Forest':        RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting':    GradientBoostingRegressor(n_estimators=200, random_state=42),
}

best_model, best_name, best_r2 = None, '', -np.inf

print("\n── Model Evaluation ──────────────────────────────")
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    r2  = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    cv  = cross_val_score(model, scaler.transform(X), y, cv=5, scoring='r2').mean()
    print(f"{name:25s}  R²={r2:.3f}  MAE={mae:.1f}d  RMSE={rmse:.1f}d  CV-R²={cv:.3f}")
    if r2 > best_r2:
        best_r2, best_model, best_name = r2, model, name

print(f"\n✅ Best model: {best_name} (R²={best_r2:.3f})")

# ── Save Artifacts ────────────────────────────────────────────
with open(os.path.join(MODEL_DIR, 'model.pkl'), 'wb') as f:
    pickle.dump(best_model, f)

with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

with open(os.path.join(MODEL_DIR, 'label_encoders.pkl'), 'wb') as f:
    pickle.dump(label_encoders, f)

# Save feature list and category options for the web form
meta = {
    'features': FEATURES,
    'categorical_cols': categorical_cols,
    'categories': {col: list(label_encoders[col].classes_) for col in categorical_cols},
    'best_model': best_name,
    'r2_score': round(best_r2, 3),
}
with open(os.path.join(MODEL_DIR, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print("\n✅ model.pkl, scaler.pkl, label_encoders.pkl, meta.json saved to model/")