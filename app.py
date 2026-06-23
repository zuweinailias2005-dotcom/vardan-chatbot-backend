import re
import json
import random
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Load pipeline & intents ────────────────────────────────────────────────
pipeline = joblib.load("pipeline.pkl")

with open("intents.json", "r") as f:
    intents = json.load(f)

# ── Helpers ────────────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

def get_response(tag: str) -> str:
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I couldn't understand that."

# ── Route ──────────────────────────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"response": "Please type a message."})

    cleaned = preprocess(user_message)

    # predict_proba works directly on the pipeline
    probabilities = pipeline.predict_proba([cleaned])[0]
    max_prob = max(probabilities)

    # Raise threshold to 0.40 — only answer when confident
    CONFIDENCE_THRESHOLD = 0.40

    if max_prob < CONFIDENCE_THRESHOLD:
        response = (
            "I can assist with Vardan Fintech services, loan enquiries, "
            "DSA partnerships, and contact details. "
            "Please rephrase your question or contact our team at "
            "+91 90040 61164."
        )
    else:
        predicted_tag = pipeline.predict([cleaned])[0]
        response = get_response(predicted_tag)

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)