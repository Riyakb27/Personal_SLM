# Personal SLM - a tiny GPT trained from scratch

A small decoder-only Transformer (about 0.8 M parameters) that learns facts from
`personal_info.json` and answers questions about them. Everything is trained from
**random weights**. No pretrained model, no fine-tuning, no RAG, no embeddings
from other models, no external APIs.

## Files

| File | Purpose |
|------|---------|
| `personal_info.json` | Your facts (edit this!) |
| `tokenizer.py` | Character-level tokenizer built from the training text |
| `model.py` | GPT: token + position embeddings, masked self-attention, feed-forward, output layer |
| `train.py` | Builds train/val/test Q&A, trains with early stopping, saves files, evaluates |
| `evaluation.py` | Answer generation, exact-match and token-level F1 |
| `main.py` | Terminal chat, runs offline |
| `config.json`, `tokenizer_vocab.json`, `model_weights.pth` | Created by training |
| `requirements.txt` | Python dependency (`torch`) |

## 1. Train on Google Colab (GPU)
1. Open `personal_slm_colab.ipynb` in Colab, then **Runtime > Change runtime type > T4 GPU**.
2. Edit the `personal_info.json` cell with your own details (keep the same keys).
3. Run all cells. The training cell prints train/validation loss; evaluation prints
   accuracy, F1 and sample predictions.
4. The last cell zips the project and downloads `personal_slm_model.zip`.
   (Or open the folder icon on the left, right-click the files, Download.)

## 2. Run locally on Windows (VS Code)
```powershell
# unzip personal_slm_model.zip, open the folder in VS Code, then in its terminal:
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
python main.py
```
Type a question, or `exit` to quit. No internet is needed after installing PyTorch.
`python evaluation.py` re-runs the test evaluation locally.

## 3. Using your own data
Edit `personal_info.json` and re-train (Colab or locally: `python train.py`).
`train.py` reads these keys: `name, summary, location, education{degree, branch,
college, graduation_year, cgpa}, skills[], projects[{name, description,
technologies[]}], experience[{role, company, duration, description}], interests[]`.
To teach new kinds of facts, add them in `build_facts()` in `train.py` with
**at least 7 different wordings** per fact.

## How the data is split (no leakage)
Each fact has several question wordings. Wordings are divided between train
(~60 %), validation (~12 %) and test (~25 %), so no question sentence appears in
two splits. A guard in `train.py` double-checks this after lower-casing and
removing punctuation. Extra casual versions (lowercase, polite prefixes) are
added to the training split only.

## Changing your data later
The model does not re-read `personal_info.json` when you chat. Facts are stored in the
trained weights, so after editing the JSON you must **train again** and replace
`model_weights.pth`, `config.json` and `tokenizer_vocab.json`.

## "I don't know" behaviour
Two things work together:
1. Training includes out-of-scope questions (general knowledge, maths, private details,
   skills you do not have) whose answer is "Sorry, I don't have information about that."
2. While answering, the model measures its own least-certain character. If that is below
   `confidence_threshold` (chosen automatically on validation data and stored in
   `config.json`), the answer is replaced by the refusal.
Tune it without retraining: `python main.py --min_confidence 0.3` (refuses less) or
`--min_confidence 0.8` (refuses more). It is a trade-off: stricter means fewer wrong
answers but more valid questions refused. It is not a guarantee.

## Limitations (please read)
- The model memorises a small, fixed set of facts. It **cannot** know things that
  are not in `personal_info.json`, and it may confidently answer a question about
  something it was never taught (e.g. "Do you know Java?" gets a made-up answer).
- The test set checks **new wordings of known facts**, not new knowledge. With about
  50 test questions, one question is 2 percentage points, so scores are noisy
  and change with the random seed.
- Exact match is strict (any wrong character fails). Token F1 gives partial credit
  but cannot tell whether a wrong answer is harmless or misleading.
- Long answers are generated character by character, so a tiny model may
  garble spellings. Train longer or add more wordings if that happens.
