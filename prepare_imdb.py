# prepare_imdb.py
# Run once from the project root to generate the preprocessed IMDB text files.
#
#   pip install datasets
#   python prepare_imdb.py

import os
import nltk
from collections import Counter
from datasets import load_dataset

SAVE_DIR = "./files/data/IMDB/preprocessed_data"
VOCAB_SIZE = 10000
MAX_LENGTH = 400

os.makedirs(SAVE_DIR, exist_ok=True)

# ── Download NLTK tokeniser data ──────────────────────────────────────────────
nltk.download("punkt")
nltk.download("punkt_tab")
from nltk.tokenize import word_tokenize

# ── Load raw IMDB from HuggingFace ────────────────────────────────────────────
print("Downloading IMDB dataset...")
dataset = load_dataset("imdb")

# ── Build vocabulary from training set ───────────────────────────────────────
print("Building vocabulary...")
counter = Counter()
for review in dataset["train"]["text"]:
    counter.update(word_tokenize(review.lower()))

# 0 = <pad>, 1 = <unk>, then most common words up to VOCAB_SIZE
vocab = {"<pad>": 0, "<unk>": 1}
for word, _ in counter.most_common(VOCAB_SIZE - 2):
    vocab[word] = len(vocab)

# Save vocab — UTF-8 required, IMDB reviews contain non-ASCII characters
with open(os.path.join(SAVE_DIR, "vocab.txt"), "w", encoding="utf-8") as f:
    for word in vocab:
        f.write(word + "\n")
print(f"Vocab saved ({len(vocab)} words).")

# ── Tokenise and save splits ──────────────────────────────────────────────────
def tokenise_split(split_name):
    lines = []
    reviews = dataset[split_name]["text"]
    for i, review in enumerate(reviews):
        tokens = word_tokenize(review.lower())[:MAX_LENGTH]
        ids = [min(vocab.get(t, 1), VOCAB_SIZE - 1) for t in tokens]
        lines.append(" ".join(map(str, ids)))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(reviews)} reviews tokenised...")
    return lines

print("Tokenising train split (25,000 reviews)...")
train_lines = tokenise_split("train")

print("Tokenising test split (25,000 reviews)...")
test_lines = tokenise_split("test")

# UTF-8 encoding here too — the token IDs are integers so no encoding issue,
# but keeping it explicit and consistent is good practice on Windows.
with open(os.path.join(SAVE_DIR, "imdb_train.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(train_lines))

with open(os.path.join(SAVE_DIR, "imdb_test.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(test_lines))

print(f"\nDone. Files saved to {SAVE_DIR}/")
print("  imdb_train.txt")
print("  imdb_test.txt")
print("  vocab.txt")