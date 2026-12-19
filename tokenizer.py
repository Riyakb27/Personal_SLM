"""
tokenizer.py - a tiny character-level tokenizer, built from scratch.

WHAT IS TOKENIZATION? (simple words)
A neural network only understands numbers, not letters. A tokenizer is a
lookup table that gives every symbol an ID number:
    "H" -> 17, "i" -> 31 ...   so   "Hi"  ->  [17, 31]
Decoding is the same table used backwards.

We use CHARACTERS as tokens. The vocabulary stays tiny (~70 symbols), and
any new word typed by the user can still be read letter by letter.

We also add 4 special tokens:
    <pad>  filler used to make short sequences as long as the longest one
    <bos>  "beginning of sequence"
    <eos>  "end of sequence" - the model emits it when the answer is finished
    <unk>  "unknown" - used for a character never seen during training
"""
import json

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


# What the model says when it does not know the answer
UNKNOWN_ANSWER = "Sorry, I don't have information about that."


def format_prompt(question):
    """The text layout the model sees. The answer is generated after 'A: '."""
    return f"Q: {question.strip()}\nA: "


class CharTokenizer:
    def __init__(self, chars=None):
        self.chars = list(chars) if chars else []
        self.itos = SPECIAL_TOKENS + self.chars                  # id -> token
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}  # token -> id
        self.pad_id = self.stoi[PAD]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]

    @classmethod
    def train(cls, texts):
        """'Training' a tokenizer = collecting every distinct character."""
        return cls(sorted(set("".join(texts))))

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.unk_id:
                out.append("?")
            elif i >= len(SPECIAL_TOKENS):          # skip pad/bos/eos
                out.append(self.itos[i])
        return "".join(out)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"special_tokens": SPECIAL_TOKENS, "chars": self.chars},
                      f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"])
