import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os

print("Training started...")

# === 1️⃣ Load Data ===
# Update this path to your actual CSV if needed
DATA_PATH = "CSVs/"
files = [f for f in os.listdir(DATA_PATH) if f.endswith(".csv")]

if not files:
    raise FileNotFoundError("❌ No CSV files found in the CSVs/ folder.")

# Load and concatenate all CSVs
# Read CSVs with fallback encoding and low_memory to avoid parser errors on large/mixed-type files
dfs = []
for f in files:
    fp = os.path.join(DATA_PATH, f)
    try:
        dfs.append(pd.read_csv(fp, low_memory=False))
    except UnicodeDecodeError:
        # try a permissive encoding
        dfs.append(pd.read_csv(fp, encoding='latin1', low_memory=False))
    except Exception as e:
        print(f"Warning: failed to read {f}: {e}")
        continue
if not dfs:
    raise FileNotFoundError("❌ No readable CSV files found in the CSVs/ folder.")
df = pd.concat(dfs, ignore_index=True)
print(f"Loaded {len(df)} rows from {len(dfs)} readable CSV files (out of {len(files)} found).")
print("Starting preprocessing...")

# === 2️⃣ Basic Preprocessing ===
# Drop missing values
df = df.dropna()
print(f"After dropna: {len(df)} rows remain")

# Encode categorical columns
for col in df.select_dtypes(include=['object']).columns:
    df[col] = LabelEncoder().fit_transform(df[col])
print("Categorical encoding complete")

# Define features (X) and label (y)
y_col_candidates = [c for c in df.columns if 'label' in c.lower() or 'attack' in c.lower() or 'class' in c.lower()]
if not y_col_candidates:
    raise ValueError("❌ No label column found! Make sure your dataset has a column like 'Label' or 'Attack'.")
y_col = y_col_candidates[0]
X = df.drop(columns=[y_col])
y = df[y_col]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train/test split: {len(X_train)} train rows, {len(X_test)} test rows")

# Normalize numeric columns
scaler = StandardScaler()
# Replace infinite and very large/small values, and fill remaining NaNs
# Coerce non-numeric columns to numeric, forcing errors to NaN
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Replace infinite values and NaNs with column medians
X_train = X_train.replace([float('inf'), float('-inf')], pd.NA)
X_test = X_test.replace([float('inf'), float('-inf')], pd.NA)
for col in X_train.columns:
    median = X_train[col].median()
    if pd.isna(median):
        median = 0
    X_train[col].fillna(median, inplace=True)
    if col in X_test.columns:
        X_test[col].fillna(median, inplace=True)

# Clip extreme values to a reasonable range to avoid overflow during scaling
CLIP_MIN, CLIP_MAX = -1e6, 1e6
X_train = X_train.clip(lower=CLIP_MIN, upper=CLIP_MAX)
X_test = X_test.clip(lower=CLIP_MIN, upper=CLIP_MAX)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# === 3️⃣ Train Multiple Models ===
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "SVM": SVC()
}

best_model = None
best_score = 0

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    print(f"Predicting with {name}...")
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    print(f"{name} → Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
    if f1 > best_score:
        best_model = model
        best_score = f1

# === 4️⃣ Save Best Model ===
if best_model:
    joblib.dump(best_model, "best_model.pkl")
    print(f"Best model saved as 'best_model.pkl' (F1={best_score:.4f})")
else:
    print("No model was trained successfully.")
