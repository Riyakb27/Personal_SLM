"""
main.py - chat with your trained personal SLM in the terminal. Works fully OFFLINE.
It only LOADS config.json, tokenizer_vocab.json and model_weights.pth.
It never trains and never downloads anything.
"""
import argparse
import os
import sys

import torch

from tokenizer import CharTokenizer
from model import load_trained_model
from evaluation import answer_question

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED = ["config.json", "tokenizer_vocab.json", "model_weights.pth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = most likely answer (default); try 0.5 for variety")
    ap.add_argument("--min_confidence", type=float, default=None,
                    help="below this the bot says it does not know. Default: value saved in "
                         "config.json. Lower it (e.g. 0.3) if it refuses too often, "
                         "raise it (e.g. 0.8) if it still gives wrong answers.")
    args = ap.parse_args()

    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        sys.exit(f"Missing files: {', '.join(missing)}. Copy them from Colab into this folder.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained_model(HERE, device)
    tok = CharTokenizer.load(os.path.join(HERE, "tokenizer_vocab.json"))
    print(f"Personal SLM loaded ({model.num_params():,} parameters, running on {device}).")
    thr = args.min_confidence if args.min_confidence is not None else model.confidence_threshold
    print(f"Minimum confidence to answer: {thr}")
    print("Ask me about the person in personal_info.json. Type 'exit' to quit.\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not q:
            continue
        print("Bot:", answer_question(model, tok, q, device, args.temperature,
                                      min_confidence=args.min_confidence), "\n")


if __name__ == "__main__":
    main()
