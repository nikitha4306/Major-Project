"""
╔══════════════════════════════════════════════════════════════╗
║     MindScan — Dataset Generator + Model Trainer            ║
║                                                             ║
║  This script:                                               ║
║   1. Generates a realistic synthetic DASS-21 dataset        ║
║   2. Trains ML models (MLP, RF, SVM, DT, XGBoost)          ║
║   3. Saves the best model for each target as .joblib        ║
║                                                             ║
║  Run once:                                                  ║
║    py -m pip install scikit-learn joblib numpy pandas       ║
║    python generate_dataset_and_train.py                     ║
║                                                             ║
║  Output:                                                    ║
║    models/best_stress_model.joblib                          ║
║    models/best_anxiety_model.joblib                         ║
║    models/best_depression_model.joblib                      ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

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

try:
    from imblearn.over_sampling import BorderlineSMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

print("=" * 60)
print("  MindScan — Dataset Generator + Model Trainer")
print("=" * 60)

# ══════════════════════════════════════════════════════
#  STEP 1 — GENERATE SYNTHETIC DASS-21 DATASET
# ══════════════════════════════════════════════════════
print("\n📦 Step 1: Generating synthetic DASS-21 dataset...")

np.random.seed(42)
N = 3000  # number of samples

def make_group(n, stress_range, anx_range, dep_range, s_label, a_label, d_label):
    """Generate n samples with given score ranges and labels."""
    rows = []
    for _ in range(n):
        # Stress items (Q3_1_S1 to Q3_7_S7) — 7 items, scores 0-3
        s_scores = np.clip(np.random.normal(
            np.mean(stress_range), 0.7, 7), 0, 3).astype(int)
        # Anxiety items (Q3_8_A1 to Q3_14_A7) — 7 items
        a_scores = np.clip(np.random.normal(
            np.mean(anx_range), 0.7, 7), 0, 3).astype(int)
        # Depression items (Q3_15_D1 to Q3_21_D7) — 7 items
        d_scores = np.clip(np.random.normal(
            np.mean(dep_range), 0.7, 7), 0, 3).astype(int)

        row = {}
        for i, v in enumerate(s_scores, 1):
            row[f"Q3_{i}_S{i}"] = v
        for i, v in enumerate(a_scores, 1):
            row[f"Q3_{i+7}_A{i}"] = v
        for i, v in enumerate(d_scores, 1):
            row[f"Q3_{i+14}_D{i}"] = v

        row["Stress_Level"]     = s_label
        row["Anxiety_Level"]    = a_label
        row["Depression_Level"] = d_label
        rows.append(row)
    return rows

all_rows = []

# Normal group (40%)
all_rows += make_group(int(N*0.40), [0,0.5], [0,0.5], [0,0.5],
    "Normal", "Normal", "Normal")

# Mild group (25%)
all_rows += make_group(int(N*0.25), [1,1.5], [1,1.5], [1,1.5],
    "Mild", "Mild", "Mild")

# Moderate group (18%)
all_rows += make_group(int(N*0.18), [1.5,2], [1.5,2], [1.5,2],
    "Moderate", "Moderate", "Moderate")

# Severe group (10%)
all_rows += make_group(int(N*0.10), [2,2.5], [2,2.5], [2,2.5],
    "Severe", "Severe", "Severe")

# Extremely Severe group (7%)
all_rows += make_group(int(N*0.07), [2.5,3], [2.5,3], [2.5,3],
    "Extremely Severe", "Extremely Severe", "Extremely Severe")

# Mixed groups — different levels for each dimension
all_rows += make_group(80, [0,0.5], [1.5,2], [1,1.5],
    "Normal", "Moderate", "Mild")
all_rows += make_group(80, [1.5,2], [0,0.5], [1,1.5],
    "Moderate", "Normal", "Mild")
all_rows += make_group(80, [1,1.5], [1.5,2], [0,0.5],
    "Mild", "Moderate", "Normal")
all_rows += make_group(60, [2,2.5], [1,1.5], [0.5,1],
    "Severe", "Mild", "Mild")
all_rows += make_group(60, [0,0.5], [2,2.5], [1.5,2],
    "Normal", "Severe", "Moderate")

df = pd.DataFrame(all_rows)

# Add Total_Score
feat_cols = (
    [f"Q3_{i}_S{i}" for i in range(1,8)] +
    [f"Q3_{i+7}_A{i}" for i in range(1,8)] +
    [f"Q3_{i+14}_D{i}" for i in range(1,8)]
)
df["Total_Score"] = df[feat_cols].sum(axis=1)

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset
df.to_csv("DASS.csv", index=False)
print(f"✅ Dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Saved as DASS.csv")

# Show label distribution
print("\n   Stress distribution:")
print(df["Stress_Level"].value_counts().to_string())
print("\n   Anxiety distribution:")
print(df["Anxiety_Level"].value_counts().to_string())
print("\n   Depression distribution:")
print(df["Depression_Level"].value_counts().to_string())


# ══════════════════════════════════════════════════════
#  STEP 2 — TRAIN MODELS
# ══════════════════════════════════════════════════════

all_features = feat_cols  # 21 DASS items

targets = {
    "Stress":     "Stress_Level",
    "Anxiety":    "Anxiety_Level",
    "Depression": "Depression_Level",
}

def augment_with_noise(X, y, factor=0.05):
    noise = np.random.normal(0, factor, X.shape)
    return np.vstack([X, X + noise]), np.hstack([y, y])


def train_and_save(target_name, target_column):
    print(f"\n{'='*60}")
    print(f"  🎯 Training: {target_name.upper()}")
    print(f"{'='*60}")

    X = df[all_features + ["Total_Score"]].apply(
        pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df[target_column].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"  Classes : {list(le.classes_)}")
    print(f"  Samples : {len(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42)

    # SMOTE
    if HAS_SMOTE:
        try:
            sm = BorderlineSMOTE(random_state=42)
            X_train, y_train = sm.fit_resample(X_train, y_train)
            print(f"  After SMOTE: {len(y_train)} samples")
        except Exception as e:
            print(f"  ⚠️  SMOTE skipped: {e}")

    # Noise augmentation
    X_train, y_train = augment_with_noise(
        np.array(X_train), np.array(y_train))
    print(f"  After augmentation: {len(y_train)} samples")

    # Models to try
    models = {
        "Decision Tree": (
            Pipeline([('clf', DecisionTreeClassifier(
                random_state=42, class_weight='balanced'))]),
            {'clf__max_depth': [None, 10, 15]}
        ),
        "Random Forest": (
            Pipeline([('clf', RandomForestClassifier(
                n_estimators=150, random_state=42, class_weight='balanced'))]),
            {'clf__max_depth': [None, 10, 20]}
        ),
        "SVM": (
            Pipeline([
                ('scaler', StandardScaler()),
                ('clf', SVC(kernel='rbf', probability=True,
                            class_weight='balanced', random_state=42))
            ]),
            {'clf__C': [1, 5, 10], 'clf__gamma': ['scale', 0.01]}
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
            Pipeline([('clf', XGBClassifier(
                eval_metric='mlogloss', random_state=42))]),
            {'clf__n_estimators': [100, 200], 'clf__max_depth': [3, 6]}
        )

    best_f1, best_pipe, best_name = -1, None, ""

    for name, (pipe, grid) in models.items():
        print(f"\n  🔍 {name}...")
        try:
            rs = RandomizedSearchCV(
                pipe, grid, n_iter=8, cv=3,
                scoring='f1_weighted', n_jobs=-1, random_state=42)
            rs.fit(X_train, y_train)
            model = rs.best_estimator_
        except Exception as e:
            print(f"     ⚠️  Search failed ({e}), fitting directly...")
            model = pipe.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='weighted')
        print(f"     Accuracy: {acc*100:.1f}%  |  F1: {f1*100:.1f}%")

        if f1 > best_f1:
            best_f1, best_pipe, best_name = f1, model, name

    # Save
    os.makedirs("models", exist_ok=True)
    path = f"models/best_{target_name.lower()}_model.joblib"
    joblib.dump(best_pipe, path)
    print(f"\n  🏆 Winner: {best_name}  (F1: {best_f1*100:.1f}%)")
    print(f"  💾 Saved  → {path}")
    return best_name, best_f1


# ── Run training ──
print("\n\n📊 Step 2: Training models for all 3 targets...")
print("   (This will take 5–10 minutes, please wait...)\n")

summary = {}
for target, label in targets.items():
    name, f1 = train_and_save(target, label)
    summary[target] = (name, f1)

# ══════════════════════════════════════════════════════
#  DONE
# ══════════════════════════════════════════════════════
print("\n\n" + "="*60)
print("  ✅  ALL DONE!")
print("="*60)
print("\n  Summary of best models:")
for target, (name, f1) in summary.items():
    print(f"    {target:12s} → {name:15s}  F1: {f1*100:.1f}%")

print("\n  Files saved:")
for f in ["models/best_stress_model.joblib",
          "models/best_anxiety_model.joblib",
          "models/best_depression_model.joblib"]:
    ok = "✅" if os.path.exists(f) else "❌"
    print(f"    {ok}  {f}")

print("\n  ▶  Now run:   python app.py")
print("     Then open: http://127.0.0.1:5000\n")