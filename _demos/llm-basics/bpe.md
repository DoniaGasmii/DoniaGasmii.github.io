---
title: BPE tokenization
date: 2026-12-17
description: How byte-pair encoding builds a vocabulary, a worked example, a 50-line implementation and interview questions.
---

*Part of [How LLMs work](/demos/how-llms-work/).*

## What is tokenization?

A neural network can't read text, only numbers. **Tokenization** is the very first step of an LLM: it cuts the text into pieces called **tokens** and replaces each piece by its id in a fixed vocabulary. It's also the very last step, in reverse: the model predicts token ids, and the tokenizer turns them back into text.

![Where the tokenizer sits: first step and last step](/assets/images/llm-basics/bpe/tokenizer-in-pipeline.svg)

A few things worth knowing from the start:

- The tokenizer is **built from a large sample of text before the model is trained**, and then **frozen**. People call this step "training", but there are no weights and no gradients: BPE just counts which pieces of text appear next to each other most often.
- The model and its tokenizer are a **tightly coupled pair**. The model learns one embedding vector per id (e.g. "id 3797 = cat"). Swap in a new tokenizer where 3797 means "ization", and every time the text contains "ization", the model looks up id 3797 and gets the embedding vector it learned for "cat". (Adding a few new tokens, like chat special tokens, is fine: they just get new vectors, learned from scratch during fine-tuning.)
- **Everything is counted in tokens**: context length, training data size ("15T tokens"), API pricing, and generation speed.
- The model's **entire view of the world** goes through this lens: it sees the pieces, never the letters inside them. If a word is cut into odd pieces, those odd pieces are all the model gets (more on that below).

## Ways to split text: words, characters or subwords?

- **Words**: the vocabulary explodes (every typo, name and verb form is a new word), and any word not in the list becomes `<unknown>`.
- **Characters**: tiny vocabulary, but sequences get very long, and attention costs grow with the square of the length (every token is compared with every other token).
- **Subwords**: the middle ground. Frequent words are one token ("the"), rare words are split into pieces ("tokenization" → "token" + "ization").

![The same text as words, characters and subwords](/assets/images/llm-basics/bpe/words-chars-subwords.svg)

**BPE** (byte-pair encoding) is the most common way to pick those subwords. It started as a 1994 compression algorithm and was brought to NLP by [Sennrich et al. (2016)](https://arxiv.org/abs/1508.07909). GPT-2, Llama, Qwen and friends all use a version of it.

## How BPE works

Instead of guessing how to split words, BPE starts with individual characters (or bytes) and repeatedly merges the most frequent adjacent pair of tokens, until the vocabulary reaches the size you want. Frequent words end up as a single token (`"the"`), while rarer words are built from a few pieces (`"token"` + `"ization"`).

**Why is nothing ever unknown? (byte-level BPE)** Since GPT-2, BPE starts from the **256 possible bytes**, not characters. Any text (emoji and Chinese included) is a sequence of bytes, and merges only *add* tokens, so the 256 bytes are always in the vocabulary. An unseen word is simply split into smaller known pieces, down to single bytes if needed. GPT-2's vocabulary: 50,257 = 256 bytes + 50,000 merges + 1 end-of-text token.

<h3 class="pink">A tiny worked example</h3>

A corpus of five words with their counts (real tokenizers first split text into words, so merges never cross a space):

`hug` ×10, `pug` ×5, `pun` ×12, `bun` ×4, `hugs` ×5

Start from characters. Count adjacent pairs, weighted by word counts:

| Pair | Where | Count |
| --- | --- | --- |
| u g | hug, pug, hugs | 10 + 5 + 5 = **20** |
| p u | pug, pun | 5 + 12 = 17 |
| u n | pun, bun | 12 + 4 = 16 |
| h u | hug, hugs | 10 + 5 = 15 |
| g s | hugs | 5 |
| b u | bun | 4 |

**Merge 1: `u g` → `ug`** (20). Words become `h ug`, `p ug`, `p u n`, `b u n`, `h ug s`.

Recount: `u n` = 16, `h ug` = 15, `p u` = 12, `p ug` = 5, `ug s` = 5, `b u` = 4.

**Merge 2: `u n` → `un`** (16). Words: `h ug`, `p ug`, `p un`, `b un`, `h ug s`.

Recount: `h ug` = 15, `p un` = 12, `p ug` = 5, `ug s` = 5, `b un` = 4.

**Merge 3: `h ug` → `hug`** (15). And so on.

Notice `p u` was the second most frequent pair at the start, but after `u` got used up by `ug` and `un`, it dropped. That's why you **recount after every merge**.

## Building the tokenizer ("training")

This is the textbook version ([Sennrich et al.](https://arxiv.org/abs/1508.07909)), and exactly what the worked example does: split the text into words, cut each word into characters, and only merge inside a word. Real tokenizers like GPT-2's change two details: they start from **bytes** instead of characters (so nothing is ever unknown, see above), and they glue the space to the front of the next word (`" cat"`) instead of keeping it separate.

```python
from collections import Counter

def merge_pair(symbols, pair):
    """Replace every `pair` in `symbols` with one merged token, left to right.
    ['h', 'u', 'g'], ('u', 'g') -> ['h', 'ug']"""
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2                                   # skip both halves of the pair
        else:
            out.append(symbols[i])
            i += 1
    return out

def train_bpe(text, num_merges):
    # 1. split into words, count them, cut each word into characters
    #    {('h', 'u', 'g'): 10, ('p', 'u', 'g'): 5, ...}
    words = Counter(tuple(word) for word in text.split())
    merges = []
    for _ in range(num_merges):
        # 2. count neighbouring pairs, weighted by how often each word appears
        pairs = Counter()
        for word, freq in words.items():
            for pair in zip(word, word[1:]):
                pairs[pair] += freq
        if not pairs:
            break                                    # every word is already one token
        # 3. merge the most frequent pair, in every word
        best = max(pairs, key=pairs.get)
        merges.append(best)
        words = Counter({tuple(merge_pair(list(w), best)): freq for w, freq in words.items()})
    return merges
```

Counting each distinct word once, weighted by its count, is what makes this fast on real data: " the" appears billions of times, but its pairs are counted once.

The output is an **ordered list of merges**. That list *is* the tokenizer. Why return the merges and not the vocab? Because the same text can often be cut in several ways with the same pieces: "hugs" could be `hug + s` or `h + ug + s` or `h + u + g + s`. Replaying the merges in order always gives the split the model saw in training.

The model still needs numbers, so we give every token an id: the characters seen in training, then one new token per merge (plus a space and an "unknown" token, used below).

```python
def build_vocab(text, merges):
    """token -> id: unknown, space, every character seen in training, then one token per merge."""
    chars = sorted(set("".join(text.split())))
    tokens = ["<unk>", " "] + chars + [a + b for a, b in merges]
    return {tok: i for i, tok in enumerate(dict.fromkeys(tokens))}
```

On the worked example this gives `<unk>` = 0, space = 1, `b g h n p s u` = 2 to 8, then `ug` = 9, `un` = 10, `hug` = 11.

## Using the tokenizer: encoding and decoding

![Encoding replays the merges; decoding is a lookup](/assets/images/llm-basics/bpe/encode-decode.svg)

### Encoding: text → ids

To cut new text, **replay the merges in the order they were learned**:

1. Split the text into words, and each word into characters.
2. Go through the merges in training order, and apply each one everywhere in the word.
3. Look up the id of each token. Put a space token between words.

With the three merges from the example (1: `u g → ug`, 2: `u n → un`, 3: `h ug → hug`), encoding **"hugs"**:

| Merge (in order) | Tokens after it |
| --- | --- |
| start | `h u g s` |
| 1: `u g → ug` | `h ug s` |
| 2: `u n → un` | `h ug s` (no `u n` here) |
| 3: `h ug → hug` | `hug s` |

Result: `hug + s`, so ids `[11, 7]`. A word never seen in training works the same way: "hun" → `h u n` → `h un` (merge 2), so `h + un`.

Why the training order? Merges build on each other: `h ug → hug` only makes sense after `ug` exists. Replaying them in order cuts the text exactly the way training did, so the model always sees the same pieces for the same text.

```python
def encode(text, merges, vocab):
    ids = []
    for n, word in enumerate(text.split()):
        if n > 0:
            ids.append(vocab[" "])                   # a space token between words
        symbols = list(word)                         # start from characters
        for pair in merges:                          # replay the merges, in training order
            symbols = merge_pair(symbols, pair)
        ids += [vocab.get(s, vocab["<unk>"]) for s in symbols]
    return ids
```

### Decoding: ids → text

Decoding is the easy direction: look up the token of each id and glue them together. The space tokens put the spaces back.

```python
def decode(ids, vocab):
    id_to_token = {i: tok for tok, i in vocab.items()}
    return "".join(id_to_token[i] for i in ids)
```

Putting it together, on the corpus from the worked example:

```python
# Demo
corpus = "hug " * 10 + "pug " * 5 + "pun " * 12 + "bun " * 4 + "hugs " * 5
merges = train_bpe(corpus, num_merges=3)
vocab = build_vocab(corpus, merges)
print(merges)                       # [('u', 'g'), ('u', 'n'), ('h', 'ug')]

ids = encode("hun bug", merges, vocab)
print(ids)                          # [4, 10, 1, 2, 9] = h + un + " " + b + ug
print(decode(ids, vocab))           # hun bug

print(decode(encode("hugz", merges, vocab), vocab))   # hug<unk>
```

"hun" and "bug" never appear in the training text, but they're still cut into pieces the tokenizer knows. "z" was never seen at all, so it becomes `<unk>` and is lost for good. That's the weak spot of starting from characters, and exactly what byte-level BPE fixes: with all 256 bytes in the vocabulary, any text can be encoded and decoded back perfectly.

## Why tokenization causes weird LLM behaviour

- **Counting letters** ("how many r's in strawberry?"): in GPT-4o's tokenizer, " strawberry" (with its leading space) is **one single token**, and "strawberry" alone is `st` + `raw` + `berry`. Either way, the model never sees ten letters.
- **Arithmetic**: numbers get split inconsistently ("1234" might be `12` + `34`, "1235" might be `123` + `5`). Llama 3 and others split digits into groups to help.
- **Non-English text** often needs many more tokens for the same meaning, so it's slower, more expensive, and the model sees less of it per context window.
- **Glitch tokens**: tokens that existed in the tokenizer's training data but almost never in the model's, so their embeddings are barely trained (the famous "SolidGoldMagikarp").
- **Trailing spaces matter**: " cat" and "cat" are different tokens, which is why prompt templates are picky.

## Practice

- [Tiktokenizer](https://tiktokenizer.vercel.app/): paste any text and see exactly how GPT-4o, Llama 3 and others cut it. Try numbers, code, another language, and words with and without a leading space.
- [minbpe](https://github.com/karpathy/minbpe) by Andrej Karpathy: the same algorithm as above, step by step, up to a GPT-4-style tokenizer. A good exercise is to rewrite `train_bpe` and `encode` yourself without looking, then compare.

## Quick-fire interview questions

<details markdown="1">
<summary>answers</summary>

- *What does vocabulary size trade off?* Bigger vocab → shorter sequences (cheaper attention) but a bigger embedding matrix and LM head, and rarer tokens that are less trained.
- *BPE vs WordPiece vs Unigram?* BPE merges the most frequent pair; WordPiece (BERT) merges the pair that most increases the likelihood of the data; Unigram (SentencePiece option) starts big and prunes tokens that matter least.
- *What's SentencePiece?* A library that treats the raw text, spaces included (as `▁`), as the input, so no language-specific pre-splitting is needed. It can run BPE or Unigram. Llama 2 used it.
- *What are special tokens?* Tokens like `<|endoftext|>` or `<|im_start|>` that are added by hand, never produced by merges, and used for chat templates. In [SFT](/demos/sft/), getting them right is half the battle.
- *You train BPE only on English, then use it on Python code or Arabic. What happens?* Nothing crashes (bytes are always there), but there are few useful merges for that text, so it falls back to small pieces: many more tokens per word, so longer, slower, more expensive, and usually a weaker model on that language.
- *Why can an LLM write a sonnet but struggle to spell "strawberry" backwards?* It never sees letters, only tokens like `st` + `raw` + `berry`. To reverse a word it has to *know* the spelling inside each token, which it only learned indirectly. Ask it to spell the word out first (one letter per token), and it gets much better.
- *Why isn't the tokenizer learned end-to-end with the model?* Choosing where to cut is a discrete decision, so there's no gradient to backpropagate through it. And the model's embedding table needs fixed ids from the very first training step.
- *Why encode by merge order and not by "longest matching token"?* Both give valid splits, but only merge order reproduces how the training text was cut. Longest-match can produce token sequences the model rarely saw (that's WordPiece's rule, not BPE's).
</details>

## In one sentence

BPE starts from bytes and keeps merging the most frequent adjacent pair; the ordered list of merges is the tokenizer, and applying it in order encodes any text.

← back to [How LLMs work](/demos/how-llms-work/)