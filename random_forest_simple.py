# ---------------------------------------------------------
# Random Forest - Mental Health Treatment Prediction
# ---------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. LOAD DATA ---------------------------------------------
df = pd.read_csv("survey.csv")
df = df.drop(columns=["Timestamp", "comments"])      # not useful for prediction
df = df.replace("NA", np.nan)

# 2. CLEANING (missing values) -----------------------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])  # text  -> most common value
    else:
        df[col] = df[col].fillna(df[col].median())   # number -> median

df = df[(df["Age"] >= 18) & (df["Age"] <= 75)]       # remove unrealistic ages

# 3. FEATURE SELECTION -------------------------------------
features = ["Age", "Gender", "family_history", "benefits", "care_options",
            "work_interfere", "seek_help", "wellness_program",
            "mental_health_consequence", "supervisor"]
target = "treatment"
df = df[features + [target]]

# 4. ENCODING (text -> numbers) ----------------------------
encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le                           # saved for later predictions

# 5. SPLIT INTO X, y AND TRAIN / TEST ----------------------
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 6. TRAIN RANDOM FOREST -----------------------------------
forest = RandomForestClassifier(
    n_estimators=100,        # number of trees
    max_depth=4,             # limit tree depth (avoid overfitting)
    min_samples_split=20,
    min_samples_leaf=10,
    max_features="sqrt",     # each split looks at a random subset of columns
    bootstrap=True,          # each tree gets a random sample of rows
    random_state=42)
forest.fit(X_train, y_train)

# 7. EVALUATE ----------------------------------------------
pred = forest.predict(X_test)
print("Accuracy :", accuracy_score(y_test, pred))
print("\nConfusion Matrix\n", confusion_matrix(y_test, pred))
print("\nClassification Report\n", classification_report(y_test, pred))

# 8. FEATURE IMPORTANCE ------------------------------------
importance = pd.DataFrame({"Feature": features,
                           "Importance": forest.feature_importances_})
importance = importance.sort_values("Importance", ascending=False)
print(importance)

plt.barh(importance["Feature"], importance["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.show()

# 9. PREDICT FOR A NEW PERSON ------------------------------
new_person = {"Age": 30, "Gender": "Male", "family_history": "Yes",
              "benefits": "Yes", "care_options": "Not sure",
              "work_interfere": "Sometimes", "seek_help": "Yes",
              "wellness_program": "No", "mental_health_consequence": "No",
              "supervisor": "Yes"}

row = []
for f in features:
    value = new_person[f]
    if f in encoders:                                # encode text with the SAME encoder
        value = encoders[f].transform([value])[0]
    row.append(value)

row = pd.DataFrame([row], columns=features)
result = forest.predict(row)[0]
prob = forest.predict_proba(row)[0]
label = encoders[target].inverse_transform([result])[0]

print("\nPrediction  :", label)
print(f"P(No) = {prob[0]*100:.1f}%   P(Yes) = {prob[1]*100:.1f}%")
