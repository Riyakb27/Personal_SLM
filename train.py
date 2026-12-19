"""
train.py - builds the Q&A dataset, the tokenizer, and TRAINS the GPT from random weights.

Steps:  1) read personal_info.json -> facts
        2) write many question wordings per fact, split them into train / val / test
        3) build tokenizer from the TRAIN text only
        4) train with next-token prediction + cross-entropy (early stopping)
        5) save weights, config, vocabulary, then evaluate on the test set
Run:    python train.py
"""
import argparse
import copy
import json
import math
import os
import random
import time

import torch

from tokenizer import CharTokenizer, format_prompt, UNKNOWN_ANSWER
from model import GPT, GPTConfig, config_to_dict
from evaluation import evaluate, normalize_text, answer_question, exact_match

HERE = os.path.dirname(os.path.abspath(__file__))

# Questions the model can NOT know. We teach it to answer UNKNOWN_ANSWER for these.
UNKNOWN_QUESTIONS = [
    "What is the capital of France?", "Who is the president of the USA?",
    "Who invented the telephone?", "How tall is Mount Everest?",
    "What is the largest planet?", "Who wrote Romeo and Juliet?",
    "What is the population of India?", "When did World War 2 end?",
    "What is the speed of light?", "Who is the prime minister of India?",
    "What is 5 plus 7?", "What is 12 times 12?", "Solve 25 divided by 5.",
    "What is the square root of 81?", "What is the weather today?",
    "What time is it now?", "What is today's date?", "Will it rain tomorrow?",
    "Tell me a joke.", "Sing me a song.", "Tell me a story.",
    "Who is your favourite actor?", "What is your favourite movie?",
    "What is your favourite food?", "Which cricket team do you support?",
    "Who won the last cricket world cup?", "What is your phone number?",
    "What is your email address?", "How old are you?", "What is your salary?",
    "Are you married?", "What is your blood group?", "What is your father's name?",
    "Do you have a girlfriend?", "What is your home address?", "What is your religion?",
    "What is your password?", "Do you have a car?", "What is your height?",
    "How do I install Python?", "Explain how neural networks work.",
    "What is the best programming language?", "How does the internet work?",
    "What is blockchain?", "Write a Python program to add two numbers.",
    "Who is Elon Musk?", "Who is Mahatma Gandhi?", "Tell me about Albert Einstein.",
    "Who is Virat Kohli?", "Translate hello to Spanish.", "Give me a recipe for pasta.",
    "How do I lose weight?", "Where can I buy a laptop?", "What is the meaning of life?",
    "Recommend a good book.", "What is the price of gold?", "Book a flight for me.",
    "Play some music.", "asdf qwer zxcv", "blah blah blah",
    "What is your opinion on politics?", "Do you believe in God?",
    "How many languages do you speak?", "Who created you?", "What is your IQ?",
    "What did you eat for breakfast?", "Where did you go on your last vacation?",
    "What is the tallest building in the world?", "Who is the richest person?",
]

# Skills the person does NOT have -> the model learns to say "No".
OTHER_SKILLS = ["Java", "C++", "C#", "Rust", "Go", "Kotlin", "Swift", "PHP", "Ruby",
                "MATLAB", "TensorFlow", "Docker", "Kubernetes", "AWS", "MongoDB",
                "Angular", "Vue", "Photoshop", "Linux", "Django", "JavaScript",
                "HTML", "CSS", "TypeScript"]


def skill_questions(s):
    return [f"Do you know {s}?", f"Is {s} one of your skills?", f"Are you skilled in {s}?",
            f"Have you worked with {s}?", f"Can you use {s}?",
            f"Do you have experience with {s}?", f"Are you familiar with {s}?"]



# --------------------------------------------------------------------------
# PART 1: from personal_info.json to question/answer examples
# --------------------------------------------------------------------------
def join_words(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def build_facts(info):
    """Every fact = one answer + MANY different ways of asking for it."""
    facts = []

    def add(fid, answer, questions):
        facts.append({"id": fid, "answer": answer, "questions": questions})

    n = info["name"]
    add("name", f"My name is {n}.", [
        "What is your name?", "Who are you?", "Tell me your name.", "May I know your name?",
        "What should I call you?", "Can you introduce yourself?", "What is your full name?",
        "Please tell me who you are.", "Name please?"])
    add("summary", info["summary"], [
        "Tell me about yourself.", "Describe yourself.", "Give me a short introduction.",
        "Who are you and what do you do?", "Can you tell me something about yourself?",
        "What is your background?", "Introduce yourself briefly.", "Say something about you."])
    add("location", f"I live in {info['location']}.", [
        "Where do you live?", "What is your location?", "Which city are you from?",
        "Where are you based?", "Where is your home?", "What is your current city?",
        "Tell me where you stay.", "Where do you stay?"])

    ed = info["education"]
    add("college", f"My college is {ed['college']}.", [
        "Which college do you study in?", "What is your college name?", "Where do you study?",
        "Which institution are you from?", "Name your college.", "Tell me about your college.",
        "Where are you studying?", "Which college do you attend?", "What college are you in?"])
    add("degree", f"I am pursuing {ed['degree']} in {ed['branch']}.", [
        "What is your degree?", "What are you studying?", "Which course are you doing?",
        "What is your branch?", "What is your major?", "Which department are you in?",
        "What degree are you pursuing?", "Tell me about your education.",
        "What is your field of study?"])
    add("graduation", f"I will graduate in {ed['graduation_year']}.", [
        "When will you graduate?", "What is your graduation year?",
        "Which year do you finish your degree?", "When do you complete your course?",
        "In which year will you pass out?", "What is your passing out year?",
        "When does your degree end?", "Graduation year?"])
    add("cgpa", f"My CGPA is {ed['cgpa']}.", [
        "What is your CGPA?", "What is your GPA?", "How much did you score?",
        "Tell me your CGPA.", "What are your academic marks?", "What is your academic score?",
        "How good are your grades?", "What CGPA do you have?"])

    skills = info["skills"]
    add("skills", f"My skills are {join_words(skills)}.", [
        "What are your skills?", "List your skills.", "What technical skills do you have?",
        "Tell me your skills.", "What can you do?", "Which technologies do you know?",
        "What is your skill set?", "Which programming languages and tools do you know?",
        "What are you good at?"])
    for s in skills:
        add(f"skill_{s}", f"Yes, {s} is one of my skills.", skill_questions(s))
    # negative examples: skills the person does not have
    have = {s.lower() for s in skills}
    for s in [x for x in OTHER_SKILLS if x.lower() not in have][:16]:
        add(f"noskill_{s}", f"No, {s} is not one of my skills.", skill_questions(s))

    projects = info["projects"]
    add("projects", f"My projects are {join_words([p['name'] for p in projects])}.", [
        "What projects have you done?", "List your projects.", "Tell me about your projects.",
        "What have you built?", "What are your major projects?",
        "Which projects did you work on?", "Show me your project list.",
        "Do you have any projects?"])
    for p in projects:
        nm = p["name"]
        add(f"project_{nm}", p["description"], [
            f"What is the {nm} project?", f"Tell me about {nm}.", f"Explain your project {nm}.",
            f"What does {nm} do?", f"Describe {nm}.", f"Can you tell me about your {nm} project?",
            f"Give me details of {nm}.", f"What is {nm} about?"])
        add(f"tech_{nm}", f"In {nm}, I used {join_words(p['technologies'])}.", [
            f"What technologies did you use in {nm}?", f"Which tech stack did {nm} use?",
            f"What tools were used for {nm}?", f"Which languages did you use in {nm}?",
            f"What is the tech stack of {nm}?", f"Tell me the technologies in {nm}.",
            f"What did you use to build {nm}?"])

    exps = info["experience"]
    add("experience", f"I have worked at {join_words([e['company'] for e in exps])}.", [
        "What is your work experience?", "Where have you worked?",
        "Tell me about your experience.", "Do you have any work experience?",
        "List your internships or jobs.", "What are your previous jobs?",
        "Which companies have you worked for?", "What professional experience do you have?"])
    for e in exps:
        c = e["company"]
        add(f"exp_{c}",
            f"I worked as {e['role']} at {c} for {e['duration']}. {e['description']}", [
                f"Tell me about your experience at {c}.", f"What did you do at {c}?",
                f"What was your role at {c}?", f"What work did you do at {c}?",
                f"Describe your time at {c}.", f"How long did you work at {c}?",
                f"What was your job at {c}?", f"Tell me about {c}."])

    add("interests", f"My interests are {join_words(info['interests'])}.", [
        "What are your interests?", "What are your hobbies?", "What do you like to do?",
        "What do you do in your free time?", "Tell me about your hobbies.",
        "What are you interested in?", "What do you enjoy?", "Which topics interest you?"])
    add("greeting", f"Hello! I can answer questions about {n}.", [
        "Hi", "Hello", "Hey", "Hi there", "Good morning", "Good evening",
        "How are you?", "Hey there"])
    # teach the model to admit it does not know
    add("unknown", UNKNOWN_ANSWER, UNKNOWN_QUESTIONS)
    return facts


POLITE_PREFIXES = ["Please answer: ", "Hey, ", "Quick question: ", "Tell me, ", "Hi! "]


def make_variant(q):
    """Extra TRAIN-only wording: lowercase and no punctuation (how people type fast)."""
    return "".join(ch for ch in q.lower() if ch not in "?.!,").strip()


def build_datasets(info, seed=42):
    """
    NO-LEAKAGE SPLIT: for every fact we shuffle its question wordings and give
    ~60% to train, ~12% to validation, ~25% to test. A question sentence therefore
    never appears in two splits. The test set checks: 'does the model understand a
    NEW wording of a fact it was taught?'  (A model cannot know facts it never saw.)
    """
    rng = random.Random(seed)
    train, val, test = [], [], []
    for fact in build_facts(info):
        qs = list(dict.fromkeys(fact["questions"]))
        rng.shuffle(qs)
        n_test = max(1, round(0.25 * len(qs)))
        n_val = max(1, round(0.12 * len(qs)))
        parts = {"test": qs[:n_test], "val": qs[n_test:n_test + n_val],
                 "train": qs[n_test + n_val:]}
        for split, target in (("train", train), ("val", val), ("test", test)):
            for q in parts[split]:
                target.append({"question": q, "answer": fact["answer"], "fact_id": fact["id"]})

    # train-only augmentation (more wordings = a sturdier model). Val/test get none.
    for ex in list(train):
        train.append({**ex, "question": make_variant(ex["question"]), "aug": True})
        train.append({**ex, "question": rng.choice(POLITE_PREFIXES) + ex["question"], "aug": True})

    # leakage guard: drop val/test questions that equal a train question after normalising
    seen = {normalize_text(e["question"]) for e in train}
    val = [e for e in val if normalize_text(e["question"]) not in seen]
    seen |= {normalize_text(e["question"]) for e in val}
    test = [e for e in test if normalize_text(e["question"]) not in seen]

    # safety: one question must never map to two different answers
    owner = {}
    for e in train + val + test:
        key = normalize_text(e["question"])
        if owner.setdefault(key, e["answer"]) != e["answer"]:
            raise ValueError(f"Ambiguous question in different facts: {e['question']}")
    return train, val, test


# --------------------------------------------------------------------------
# PART 2: turn examples into tensors
# --------------------------------------------------------------------------
def encode_example(tok, question, answer):
    """ids    = <bos> Q: ...\\nA: <answer> <eos>
       labels = same, but the question part is -100 (ignored): we only want the model
                to be graded on producing the ANSWER."""
    prompt = tok.encode(format_prompt(question), add_bos=True)
    ans = tok.encode(answer, add_eos=True)
    return prompt + ans, [-100] * len(prompt) + ans


def make_batch(examples, idxs, pad_id, device):
    seqs = [examples[i] for i in idxs]
    L = max(len(ids) for ids, _ in seqs) - 1
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), L), -100, dtype=torch.long)
    for r, (ids, labels) in enumerate(seqs):
        n = len(ids) - 1
        x[r, :n] = torch.tensor(ids[:-1])      # input  = tokens 0..n-1
        y[r, :n] = torch.tensor(labels[1:])    # target = the NEXT token at each position
    return x.to(device), y.to(device)


@torch.no_grad()
def dataset_loss(model, examples, pad_id, device, batch_size=32):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(examples), batch_size):
        x, y = make_batch(examples, range(i, min(i + batch_size, len(examples))), pad_id, device)
        _, loss = model(x, y)
        k = (y != -100).sum().item()
        total += loss.item() * k
        count += k
    return total / max(count, 1)


def calibrate_threshold(model, tok, val, device):
    """Pick the minimum confidence from VALIDATION data only.
    Answers whose confidence is below it are replaced by 'I don't have information
    about that'. We try every possible cut-off and keep the one that keeps the most
    correct answers while rejecting the most wrong ones."""
    good, bad = [], []
    for ex in val:
        pred, c = answer_question(model, tok, ex["question"], device,
                                  min_confidence=0.0, return_confidence=True)
        if pred == UNKNOWN_ANSWER:
            continue                      # already a refusal, the threshold is not needed
        correct = ex["fact_id"] != "unknown" and exact_match(pred, ex["answer"])
        (good if correct else bad).append(c)
    if not good:
        return 0.0
    if not bad:                           # nothing to separate: just trim the weakest 5 %
        return round(sorted(good)[int(0.05 * len(good))] * 0.8, 3)
    best_thr, best_score = 0.0, -1.0
    for thr in sorted(set(good + bad)):
        score = (sum(c >= thr for c in good) / len(good)
                 + sum(c < thr for c in bad) / len(bad))
        if score > best_score + 1e-9:
            best_thr, best_score = thr, score
    return round(min(best_thr, 0.8), 3)   # never reject answers the model is >80 % sure of


# --------------------------------------------------------------------------
# PART 3: the training loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience (epochs)")
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=5)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # ---- data ----
    with open(os.path.join(HERE, "personal_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    train, val, test = build_datasets(info, args.seed)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for name, data in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(HERE, "data", f"{name}_qa.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Examples -> train: {len(train)}  validation: {len(val)}  test: {len(test)}")
    tr_q = {normalize_text(e["question"]) for e in train}
    assert not tr_q & {normalize_text(e["question"]) for e in val + test}, "LEAKAGE!"
    print("Leakage check passed: no validation/test question appears in the training set.")

    # ---- tokenizer (built from TRAIN text only) ----
    tok = CharTokenizer.train([format_prompt(e["question"]) + e["answer"] for e in train])
    tok.save(os.path.join(HERE, "tokenizer_vocab.json"))
    print(f"Tokenizer vocabulary size: {tok.vocab_size}")

    enc_train = [encode_example(tok, e["question"], e["answer"]) for e in train]
    enc_val = [encode_example(tok, e["question"], e["answer"]) for e in val]
    longest = max(len(ids) for ids, _ in enc_train + enc_val)
    block_size = int(math.ceil((longest + 32) / 32) * 32)

    # ---- model (random weights) ----
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"Model parameters: {model.num_params():,}  (randomly initialised)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(enc_train) / args.batch_size)
    total_steps, warmup = args.epochs * steps_per_epoch, 50

    def lr_at(step):  # warm-up, then cosine decay
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best_val, best_state, best_epoch, bad, step = float("inf"), None, 0, 0, 0
    t0 = time.time()
    print("\nStarting training...\n")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(enc_train)))
        random.shuffle(order)
        tot, cnt = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            x, y = make_batch(enc_train, order[i:i + args.batch_size], tok.pad_id, device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            _, loss = model(x, y)            # forward pass: predict next tokens, get loss
            opt.zero_grad(set_to_none=True)
            loss.backward()                  # backward pass: compute gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()                       # update the weights
            k = (y != -100).sum().item()
            tot += loss.item() * k
            cnt += k
            step += 1
        train_loss = tot / max(cnt, 1)
        val_loss = dataset_loss(model, enc_val, tok.pad_id, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_val - 1e-3
        if improved:
            best_val, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if epoch == 1 or epoch % args.log_every == 0 or improved and epoch < 10:
            print(f"epoch {epoch:4d}/{args.epochs} | train loss {train_loss:.4f} | "
                  f"val loss {val_loss:.4f} | lr {lr_at(step):.5f} | "
                  f"{time.time() - t0:5.0f}s" + ("  <- best" if improved else ""))
        if bad >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}: no validation improvement for "
                  f"{args.patience} epochs.")
            break

    print(f"\nBest validation loss {best_val:.4f} at epoch {best_epoch}. "
          f"Training time {time.time() - t0:.0f}s")
    model.load_state_dict(best_state)
    model.confidence_threshold = calibrate_threshold(model, tok, val, device)
    print(f"Confidence threshold chosen on validation data: {model.confidence_threshold}")

    # ---- save everything needed for local use ----
    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(HERE, "model_weights.pth"))
    with open(os.path.join(HERE, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": config_to_dict(cfg),
                   "training": {**vars(args), "best_epoch": best_epoch,
                                "best_val_loss": best_val},
                   "inference": {"confidence_threshold": model.confidence_threshold}},
                  f, indent=2)
    with open(os.path.join(HERE, "training_history.json"), "w") as f:
        json.dump(history, f)
    print("Saved: model_weights.pth, config.json, tokenizer_vocab.json, training_history.json")

    # ---- evaluation ----
    with open(os.path.join(HERE, "data", "test_qa.json"), encoding="utf-8") as f:
        test_data = json.load(f)
    metrics, results = evaluate(model, tok, test_data, device, name="TEST")
    # sanity check on a sample of TRAIN questions (NOT a test - only shows memorisation)
    originals = [e for e in train if not e.get("aug")]
    sample = random.Random(0).sample(originals, min(30, len(originals)))
    tr_metrics, _ = evaluate(model, tok, sample, device, verbose=False)
    print(f"\n(Sanity check on 30 TRAIN questions, not a test: exact match "
          f"{tr_metrics['exact_match_accuracy_pct']}%, F1 {tr_metrics['token_f1_pct']}%)")
    with open(os.path.join(HERE, "evaluation_results.json"), "w", encoding="utf-8") as f:
        json.dump({"test_metrics": metrics, "train_sample_metrics": tr_metrics,
                   "predictions": results}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
