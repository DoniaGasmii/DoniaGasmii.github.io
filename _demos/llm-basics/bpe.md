---
title: BPE tokenization
date: 2026-12-17
description: How byte-pair encoding builds a vocabulary, a worked example, a 40-line implementation and interview questions.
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

This is the version to know for interviews: byte-level, with no pre-splitting into words (so it can merge across spaces, unlike production tokenizers).

```python
from collections import Counter

def get_pair_counts(ids):
    """[1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}"""
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2                          # skip both halves of the pair
        else:
            out.append(ids[i])
            i += 1
    return out

def train_bpe(text, vocab_size):
    ids = list(text.encode("utf-8"))        # start from raw bytes: ids 0..255
    # (id, id) -> new id, in order of creation
    merges = {}
    for new_id in range(256, vocab_size):
        counts = get_pair_counts(ids)
        if not counts:
            break
        pair = max(counts, key=counts.get)  # most frequent pair wins
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges
```

The output is an **ordered list of merges**. That list *is* the tokenizer. Why return the merges and not the vocab? Because the same text can often be cut in several ways with the same pieces: "hugs" could be `hug + s` or `h + ug + s` or `h + u + g + s`. Replaying the merges in order always gives the split the model saw in training, and the vocab can be rebuilt from the merges anyway (256 bytes, plus `a + b` for each merge).

## Using the tokenizer: encoding and decoding

![Encoding replays the merges; decoding is a lookup](/assets/images/llm-basics/bpe/encode-decode.svg)

### Encoding: text → ids

To cut new text, **replay the merges in the order they were learned**:

1. Split the text into bytes.
2. Look at every pair of neighbouring tokens, and keep only those that are merges.
3. If there are none, stop.
4. Otherwise apply the one that was learned **earliest** (the lowest new id), everywhere.
5. Go back to 2.

With the three merges from the example (1: `u g → ug`, 2: `u n → un`, 3: `h ug → hug`), encoding **"hugs"**:

| Tokens | Pairs that are merges | Apply |
| --- | --- | --- |
| `h u g s` | `(u, g)` = merge 1 | merge 1 |
| `h ug s` | `(h, ug)` = merge 3 | merge 3 |
| `hug s` | none: `(hug, s)` was never learned | **stop** |

Result: `hug + s`. A word never seen in training works the same way: "hun" → `h u n` → `h un` (merge 2) → stop, so `h + un`.

Why the training order? Merges build on each other: `h ug → hug` only makes sense after `ug` exists. Replaying them in order cuts the text exactly the way training did, so the model always sees the same pieces for the same text.

```python
def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = set(zip(ids, ids[1:]))
        # the pair learned EARLIEST (lowest new id); non-merges get infinity
        pair = min(pairs, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break                           # nothing left to merge
        ids = merge(ids, pair, merges[pair])
    return ids
```

### Decoding: ids → text

Decoding is the easy direction, just a lookup:

1. Ids 0 to 255 are single bytes.
2. Go through the merges **in order**: each new id stands for the bytes of `a` followed by the bytes of `b`. (In order, because `hug` needs `ug` to exist first.) This rebuilt table *is* the vocabulary.
3. Replace each id by its bytes, glue them together, and decode the bytes as UTF-8.

```python
def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    # dicts keep insertion order, so parents come first
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

`errors="replace"`: a model can generate ids that cut a multi-byte character in half (an emoji is 4 bytes), which isn't valid UTF-8. This prints � instead of crashing.

Putting it together:

```python
# Demo
text = "the cat sat on the mat. the dog sat on the log. " * 10
merges = train_bpe(text, vocab_size=270)       # 14 merges
# first merges: t+h -> "th", th+e -> "the", the+" " -> "the ", a+t -> "at"

encode("the cat", merges)    # 7 bytes -> 3 tokens: "the " + "c" + "at"
encode("the rat", merges)    # never seen, still 3 tokens: "the " + "r" + "at"

s = "unseen zebra 🦓"
len(encode(s, merges))                 # 17: no useful merges, so one token per byte
decode(encode(s, merges), merges) == s  # True
```

"the rat" never appears in the training text, but it's still cut into pieces the tokenizer knows. Text with nothing in common with the training data falls back to single bytes: long, but it still decodes perfectly.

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