"""
Roman Urdu Sentiment Analyzer - Training Script
Steps: Data load -> Cleaning -> TF-IDF -> 3 Models compare -> Best model save
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# ---------------------------------------------------------------
# STEP 1: DATA LOAD
# UCI "Roman Urdu Data Set" ki CSV mein header nahi hota:
# column 0 = text, column 1 = sentiment, column 2 = khali
# ---------------------------------------------------------------
DATA_FILE = "Roman Urdu DataSet.csv"

df = pd.read_csv(DATA_FILE, header=None, encoding="utf-8", on_bad_lines="skip")
df = df.iloc[:, :2]
df.columns = ["text", "sentiment"]

# Dataset mein spelling ki ghalti hai ("Neative"), usay theek karo
df["sentiment"] = df["sentiment"].astype(str).str.strip().replace({"Neative": "Negative"})
df = df[df["sentiment"].isin(["Positive", "Negative", "Neutral"])]
df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])

print("Total rows:", len(df))
print(df["sentiment"].value_counts(), "\n")

# ---------------------------------------------------------------
# STEP 2: TEXT CLEANING
# Roman Urdu ki khaas problems: spelling variation (bohat/bht/buhat),
# repeated letters (zabardasttt), emojis, links
# ---------------------------------------------------------------
from train_utils import clean_text   # same cleaning app mein bhi use hogi

df["clean"] = df["text"].apply(clean_text)
df = df[df["clean"].str.strip() != ""]

# ---------------------------------------------------------------
# STEP 3: TRAIN / TEST SPLIT (80 / 20)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
)

# ---------------------------------------------------------------
# STEP 4: FEATURES (TF-IDF)
# Word n-grams + character n-grams. Character n-grams Roman Urdu ki
# spelling variation ko handle karne mein madad karte hain.
# ---------------------------------------------------------------
def make_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)),
    ])

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Linear SVM": LinearSVC(),
}

# ---------------------------------------------------------------
# STEP 5: TEEN MODELS TRAIN KARO AUR COMPARE KARO
# ---------------------------------------------------------------
results = {}
pipelines = {}
for name, clf in models.items():
    pipe = Pipeline([("features", make_features()), ("clf", clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, pred)
    results[name] = acc
    pipelines[name] = pipe
    print(f"===== {name}: Accuracy = {acc:.2%} =====")
    print(classification_report(y_test, pred))

# Accuracy comparison chart (report mein lagane ke liye)
plt.figure(figsize=(7, 4))
plt.bar(results.keys(), [v * 100 for v in results.values()], color=["#6c8ebf", "#82b366", "#d79b00"])
plt.ylabel("Accuracy (%)")
plt.title("Model Comparison")
for i, v in enumerate(results.values()):
    plt.text(i, v * 100 + 0.5, f"{v:.1%}", ha="center")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)

# ---------------------------------------------------------------
# STEP 6: BEST MODEL SAVE + CONFUSION MATRIX
# ---------------------------------------------------------------
best_name = max(results, key=results.get)
best = pipelines[best_name]
print(f"\nBest model: {best_name} ({results[best_name]:.2%})")

ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

joblib.dump({"model": best, "name": best_name}, "sentiment_model.pkl")
print("Model saved: sentiment_model.pkl")

# Quick test
for s in ["yeh product bohat zabardast hai", "bakwas service, paise zaya ho gaye", "order kal aayega"]:
    print(f"{s!r} -> {best.predict([clean_text(s)])[0]}")
