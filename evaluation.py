"""
evaluation.py - answer generation + metrics (exact match and token-level F1).

Run on its own after training:   python evaluation.py
"""
import collections
import json
import math
import os
import re
import string

import torch

from tokenizer import CharTokenizer, format_prompt, UNKNOWN_ANSWER
from model import load_trained_model


def normalize_text(s):
    """Lowercase, remove punctuation, collapse spaces - so 'Python.' == 'python'."""
    s = s.lower()
    drop = set(string.punctuation) - set("+#")      # keep + and # so C++ and C# stay different
    s = "".join(ch for ch in s if ch not in drop)
    return re.sub(r"\s+", " ", s).strip()


def exact_match(pred, gold):
    """1 if the answers are identical after normalising, else 0."""
    return int(normalize_text(pred) == normalize_text(gold))


def token_f1(pred, gold):
    """Word-level F1: how many words overlap (balances precision and recall)."""
    p, g = normalize_text(pred).split(), normalize_text(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


@torch.no_grad()
def answer_question(model, tokenizer, question, device, temperature=0.0,
                    min_confidence=None, return_confidence=False):
    """Turn a question into an answer string using the trained model.
    If the model is not confident enough, it says it does not know."""
    model.eval()
    ids = tokenizer.encode(format_prompt(question[:200]), add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out, logprobs = model.generate(idx, max_new_tokens=model.cfg.block_size,
                                   eos_id=tokenizer.eos_id, temperature=temperature,
                                   return_logprobs=True)
    answer = tokenizer.decode(out[0, len(ids):].tolist()).strip()
    # confidence = the probability of the LEAST certain character the model wrote (0..1).
    # One shaky character (a guess or a misspelling) is a better warning sign than the average.
    confidence = math.exp(min(logprobs)) if logprobs else 0.0
    if min_confidence is None:
        min_confidence = getattr(model, "confidence_threshold", 0.0)
    if not answer or confidence < min_confidence:
        answer = UNKNOWN_ANSWER
    return (answer, confidence) if return_confidence else answer


def evaluate(model, tokenizer, data, device, num_samples=8, verbose=True, name="TEST"):
    """data = list of {"question":..., "answer":...}."""
    results, em_sum, f1_sum = [], 0, 0.0
    for ex in data:
        pred, conf = answer_question(model, tokenizer, ex["question"], device,
                                     return_confidence=True)
        em, f1 = exact_match(pred, ex["answer"]), token_f1(pred, ex["answer"])
        em_sum += em
        f1_sum += f1
        results.append({"question": ex["question"], "expected": ex["answer"],
                        "predicted": pred, "exact_match": em, "f1": round(f1, 4),
                        "confidence": round(conf, 3),
                        "is_unknown": ex.get("fact_id") == "unknown"})
    n = max(len(data), 1)
    metrics = {"total_questions": len(data), "correct_answers": em_sum,
               "exact_match_accuracy_pct": round(100 * em_sum / n, 2),
               "token_f1_pct": round(100 * f1_sum / n, 2)}
    # break the score into "questions it knows" and "questions it should refuse"
    unk = [r for r in results if r["is_unknown"]]
    kn = [r for r in results if not r["is_unknown"]]
    metrics["known_questions"] = len(kn)
    metrics["known_correct"] = sum(r["exact_match"] for r in kn)
    metrics["unknown_questions"] = len(unk)
    metrics["unknown_refused"] = sum(r["exact_match"] for r in unk)
    metrics["known_wrongly_refused"] = sum(r["predicted"] == UNKNOWN_ANSWER for r in kn
                                           if r["expected"] != UNKNOWN_ANSWER)
    if verbose:
        print(f"\n===== {name} RESULTS =====")
        print(f"Total questions     : {metrics['total_questions']}")
        print(f"Correct (exact)     : {metrics['correct_answers']}")
        print(f"Exact-match accuracy: {metrics['exact_match_accuracy_pct']}%")
        print(f"Token-level F1      : {metrics['token_f1_pct']}%")
        print(f"Questions about the profile : {metrics['known_correct']}/{metrics['known_questions']} correct")
        print(f"Out-of-scope questions      : {metrics['unknown_refused']}/{metrics['unknown_questions']} correctly refused")
        print(f"Profile questions wrongly refused ('I don't know'): {metrics['known_wrongly_refused']}")
        print(f"\n--- sample predictions ({name}) ---")
        step = max(len(results) // num_samples, 1)
        for r in results[::step][:num_samples]:
            mark = "OK " if r["exact_match"] else "BAD"
            print(f"[{mark}] Q: {r['question']}\n      expected : {r['expected']}\n"
                  f"      predicted: {r['predicted']}  (F1={r['f1']}, confidence={r['confidence']})")
    return metrics, results


if __name__ == "__main__":
    folder = os.path.dirname(os.path.abspath(__file__))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = load_trained_model(folder, dev)
    tok = CharTokenizer.load(os.path.join(folder, "tokenizer_vocab.json"))
    with open(os.path.join(folder, "data", "test_qa.json"), encoding="utf-8") as f:
        test = json.load(f)
    evaluate(mdl, tok, test, dev)
