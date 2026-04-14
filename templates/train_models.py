"""
╔══════════════════════════════════════════════════════════╗
║         MindScan — Model Training Script                 ║
║  Run this ONCE to generate the 3 .joblib model files     ║
║                                                          ║
║  Requirements:                                           ║
║    - DASS.csv must be in the same folder as this file    ║
║    - Run: py -m pip install scikit-learn xgboost         ║
║            catboost imbalanced-learn joblib numpy pandas ║
║                                                          ║
║  Output:                                                 ║
║    models/best_stress_model.joblib                       ║
║    models/best_anxiety_model.joblib                      ║
║    models/best_depression_model.joblib                   ║
╚══════════════════════════════════════════════════════════╝
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  XGBoost not installed — skipping XGBoost model")

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False
    print("⚠️  CatBoost not installed — skipping CatBoost model")

try:
    from imblearn.over_sampling import BorderlineSMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("⚠️  imbalanced-learn not installed — skipping SMOTE oversampling")

# ──────────────────────────────────────────
#  LOAD DATASET
# ──────────────────────────────────────────
print("\n" + "="*60)
print("  MindScan Model Trainer")
print("="*60)

CSV_PATH = "DASS.csv"

if not os.path.exists(CSV_PATH):
    print(f"\n❌ ERROR: '{CSV_PATH}' not found!")
    print("   Please place DASS.csv in the same folder as this script.")
    print("   Folder:", os.getcwd())
    exit(1)

df = pd.read_csv(CSV_PATH)
print(f"\n✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Columns: {list(df.columns[:10])} ...")

# ──────────────────────────────────────────
#  FEATURE SETUP (matches your notebook)
# ──────────────────────────────────────────
stress_features     = [f"Q3_{i}_S{i}"      for i in range(1, 8)]
anxiety_features    = [f"Q3_{i}_A{i-7}"    for i in range(8, 15)]
depression_features = [f"Q3_{i}_D{i-14}"   for i in range(15, 22)]
all_features        = stress_features + anxiety_features + depression_features

# Verify columns exist
missing = [c for c in all_features if c not in df.columns]
if missing:
    print(f"\n⚠️  Some expected columns not found: {missing[:5]} ...")
    print("   Auto-detecting feature columns from dataset...")
    # Fallback: use first 21 numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_features = numeric_cols[:21]
    print(f"   Using columns: {all_features}")

df["Total_Score"] = df[all_features].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)

targets = {
    "Stress":     "Stress_Level",
    "Anxiety":    "Anxiety_Level",
    "Depression": "Depression_Level"
}

# Verify target columns exist
for name, col in targets.items():
    if col not in df.columns:
        print(f"\n❌ ERROR: Target column '{col}' not found in dataset!")
        print(f"   Available columns: {list(df.columns)}")
        exit(1)

# ──────────────────────────────────────────
#  NOISE AUGMENTATION
# ──────────────────────────────────────────
def augment_with_noise(X, y, factor=0.05):
    noise = np.random.normal(0, factor, X.shape)
    return np.vstack([X, X + noise]), np.hstack([y, y])

# ──────────────────────────────────────────
#  TRAIN FUNCTION
# ──────────────────────────────────────────
def train_and_save(target_name, target_column):
    print(f"\n{'='*60}")
    print(f"  Training: {target_name.upper()}")
    print(f"{'='*60}")

    # Prepare X, y
    X = df[all_features + ["Total_Score"]].apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df[target_column].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"  Classes: {list(le.classes_)}")
    print(f"  Samples: {len(y)}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    # SMOTE oversampling
    if HAS_SMOTE:
        try:
            sm = BorderlineSMOTE(random_state=42)
            X_train, y_train = sm.fit_resample(X_train, y_train)
            print(f"  After SMOTE: {len(y_train)} samples")
        except Exception as e:
            print(f"  ⚠️  SMOTE failed ({e}), using original data")

    # Noise injection
    X_train, y_train = augment_with_noise(np.array(X_train), np.array(y_train))
    print(f"  After noise augmentation: {len(y_train)} samples")

    # ── Define models ──
    models = {
        "Decision Tree": (
            Pipeline([('clf', DecisionTreeClassifier(random_state=42, class_weight='balanced'))]),
            {'clf__max_depth': [None, 10, 15]}
        ),
        "Random Forest": (
            Pipeline([('clf', RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced'))]),
            {'clf__max_depth': [None, 10, 20]}
        ),
        "SVM": (
            Pipeline([
                ('scaler', StandardScaler()),
                ('clf', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42))
            ]),
            {'clf__C': [1, 5, 10], 'clf__gamma': ['scale', 0.01, 0.1]}
        ),
        "MLP": (
            Pipeline([
                ('scaler', StandardScaler()),
                ('clf', MLPClassifier(max_iter=2000, random_state=42))
            ]),
            {
                'clf__hidden_layer_sizes': [(100,), (200,), (200, 100)],
                'clf__activation': ['relu', 'tanh'],
                'clf__solver': ['adam'],
                'clf__learning_rate_init': [0.001, 0.0005],
                'clf__alpha': [0.0001, 0.001]
            }
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = (
            Pipeline([('clf', XGBClassifier(eval_metric='mlogloss', random_state=42))]),
            {'clf__n_estimators': [100, 200], 'clf__max_depth': [3, 6]}
        )

    if HAS_CAT:
        models["CatBoost"] = (
            Pipeline([('clf', CatBoostClassifier(verbose=0, auto_class_weights='Balanced', random_state=42))]),
            {'clf__iterations': [200], 'clf__depth': [4, 6]}
        )

    # ── Train each model ──
    best_f1   = -1
    best_pipe = None
    best_name = ""

    for name, (pipe, grid) in models.items():
        print(f"\n  🔍 Training {name}...")
        try:
            rs = RandomizedSearchCV(
                pipe, grid, n_iter=8,
                cv=3, scoring='f1_weighted',
                n_jobs=-1, random_state=42
            )
            rs.fit(X_train, y_train)
            model = rs.best_estimator_
        except Exception as e:
            print(f"     ⚠️  RandomSearch failed ({e}), fitting directly...")
            model = pipe.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='weighted')
        print(f"     Accuracy: {acc*100:.2f}%  |  F1: {f1*100:.2f}%")

        if f1 > best_f1:
            best_f1   = f1
            best_pipe = model
            best_name = name

    # ── Save best model ──
    os.makedirs("models", exist_ok=True)
    save_path = f"models/best_{target_name.lower()}_model.joblib"
    joblib.dump(best_pipe, save_path)

    print(f"\n  🏆 Best: {best_name} — F1: {best_f1*100:.2f}%")
    print(f"  💾 Saved → {save_path}")

# ──────────────────────────────────────────
#  RUN TRAINING FOR ALL 3 TARGETS
# ──────────────────────────────────────────
for target, label in targets.items():
    train_and_save(target, label)

# ──────────────────────────────────────────
#  DONE
# ──────────────────────────────────────────
print("\n" + "="*60)
print("  ✅ ALL MODELS TRAINED AND SAVED!")
print("="*60)
print("\n  Files created:")
for f in ["models/best_stress_model.joblib",
          "models/best_anxiety_model.joblib",
          "models/best_depression_model.joblib"]:
    exists = "✅" if os.path.exists(f) else "❌"
    print(f"  {exists}  {f}")

print("\n  Now run:  python app.py")
print("  Then open: http://127.0.0.1:5000\n")