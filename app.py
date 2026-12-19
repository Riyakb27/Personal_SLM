"""
app.py - web interface for your personal SLM. Runs fully offline on your own computer.
Start:  python app.py      then open  http://127.0.0.1:5000
"""
import json
import os
import threading

import torch
from flask import Flask, jsonify, request, send_from_directory

from tokenizer import CharTokenizer
from model import load_trained_model
from evaluation import answer_question

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
lock = threading.Lock()                     # the model answers one question at a time

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_trained_model(HERE, device)
tok = CharTokenizer.load(os.path.join(HERE, "tokenizer_vocab.json"))
with open(os.path.join(HERE, "personal_info.json"), encoding="utf-8") as f:
    info = json.load(f)


@app.get("/")
def home():
    return send_from_directory(os.path.join(HERE, "templates"), "index.html")


@app.get("/api/profile")
def profile():
    ed = info.get("education", {})
    return jsonify({
        "name": info.get("name", ""), "summary": info.get("summary", ""),
        "location": info.get("location", ""), "college": ed.get("college", ""),
        "degree": f"{ed.get('degree', '')} {ed.get('branch', '')}".strip(),
        "skills": info.get("skills", []), "interests": info.get("interests", []),
        "default_confidence": model.confidence_threshold,
        "params": model.num_params()})


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()[:200]
    if not question:
        return jsonify({"error": "Empty question"}), 400
    min_conf = data.get("min_confidence")
    with lock:
        answer, conf = answer_question(
            model, tok, question, device, return_confidence=True,
            min_confidence=float(min_conf) if min_conf is not None else None)
    return jsonify({"answer": answer, "confidence": round(conf, 3)})


if __name__ == "__main__":
    print("\nOpen http://127.0.0.1:5000 in your browser (Ctrl+C to stop)\n")
    app.run(host="127.0.0.1", port=5000, debug=False)