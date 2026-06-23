import json
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ── Text preprocessing ─────────────────────────────────────────────────────
def preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)   # remove punctuation
    return text

# ── Load intents ───────────────────────────────────────────────────────────
with open("intents.json", "r") as f:
    data = json.load(f)

patterns, tags = [], []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(preprocess(pattern))
        tags.append(intent["tag"])

print(f"Training on {len(patterns)} patterns across {len(set(tags))} intents.")

# ── Pipeline: TF-IDF + Logistic Regression ────────────────────────────────
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),          # unigrams + bigrams
        min_df=1,
        sublinear_tf=True,           # dampen high-frequency terms
        analyzer="word"
    )),
    ("model", LogisticRegression(
        max_iter=2000,
        C=3.0,                       # slightly stronger regularisation
        solver="lbfgs"
    ))
])

pipeline.fit(patterns, tags)

# Save the whole pipeline as a single file
joblib.dump(pipeline, "pipeline.pkl")

print("Model trained and saved to pipeline.pkl")