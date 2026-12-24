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

- The tokenizer is **built from a sample of text before the model is trained**, then **frozen**. People call this "training", but there are no weights or gradients: BPE just counts which pieces of text appear together most often.
- The model and its tokenizer are a **tightly coupled pair**: the model learns one embedding vector per id. If id 3797 meant "cat" in training and a new tokenizer uses it for "ization", every "ization" gets the "cat" vector. (Adding new tokens, like chat special tokens, is fine: their vectors are learned during fine-tuning.)
- **Everything is counted in tokens**: context length, training data ("15T tokens"), API pricing, generation speed.
- The model **only sees the pieces**, never the letters inside them. If a word is cut into odd pieces, that's all the model gets (more on that below).

## Ways to split text: words, characters or subwords?

- **Words**: the vocabulary explodes (every typo, name and verb form is a new word), and any word not in the list becomes `<unknown>`.
- **Characters**: tiny vocabulary, but sequences get very long, and attention costs grow with the square of the length (every token is compared with every other token).
- **Subwords**: the middle ground. Frequent words are one token ("the"), rare words are split into pieces ("tokenization" → "token" + "ization").

![The same text as words, characters and subwords](/assets/images/llm-basics/bpe/words-chars-subwords.svg)

**BPE** (byte-pair encoding) is the most common way to pick those subwords. It started as a 1994 compression algorithm and was brought to NLP by [Sennrich et al. (2016)](https://arxiv.org/abs/1508.07909). GPT-2, Llama, Qwen and friends all use a version of it.

## How BPE works

Instead of guessing how to split words, BPE starts with individual characters (or bytes) and repeatedly merges the most frequent adjacent pair of tokens, until the vocabulary reaches the size you want. Frequent words end up as a single token (`"the"`), while rarer words are built from a few pieces (`"token"` + `"ization"`).

**Why is nothing ever unknown? (byte-level BPE)** Since GPT-2, BPE starts from the **256 possible bytes**, not characters. Any text (emoji and Chinese included) is a sequence of bytes, and merges only *add* tokens, so the 256 bytes are always in the vocabulary. An unseen word is simply split into smaller known pieces, down to single bytes if needed. GPT-2's vocabulary: 50,257 = 256 bytes + 50,000 merges + 1 end-of-text token.

<div class="box" markdown="1">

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

</div>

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

class BPETokenizer:
    def __init__(self):
        self.merges = []          # ordered list of pairs: this IS the tokenizer
        self.vocab = {}           # token -> id
        self.id_to_token = {}     # id -> token

    def train(self, text, num_merges):
        # 1. split into words, count them, cut each word into characters
        #    {('h', 'u', 'g'): 10, ('p', 'u', 'g'): 5, ...}
        words = Counter(tuple(word) for word in text.split())
        self.merges = []
        for _ in range(num_merges):
            # 2. count neighbouring pairs, weighted by how often each word appears
            pairs = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += freq
            if not pairs:
                break                                # every word is already one token
            # 3. merge the most frequent pair, in every word
            best = max(pairs, key=pairs.get)
            self.merges.append(best)
            words = Counter({tuple(merge_pair(list(w), best)): freq for w, freq in words.items()})

        # 4. give every token an id: unknown, space, the characters, then one per merge
        chars = sorted(set("".join(text.split())))
        tokens = ["<unk>", " "] + chars + [a + b for a, b in self.merges]
        self.vocab = {tok: i for i, tok in enumerate(dict.fromkeys(tokens))}
        self.id_to_token = {i: tok for tok, i in self.vocab.items()}
```

Why count the words first (step 1)? A real corpus has billions of words but only a few million different ones. If "the" appears a billion times, each round counts its pairs once and adds a billion (`pairs[("t", "h")] += 1_000_000_000`), instead of counting them a billion times. Same result, far less work. It's exactly what the worked example does with `hug ×10`.

The key result is `self.merges`, an **ordered list of merges**: that list *is* the tokenizer. The vocab alone isn't enough to encode, because the same word can be cut in several ways from the same pieces: "hugs" could be `hug + s`, `h + ug + s` or `h + u + g + s`. Replaying the merges in the order they were learned (they build on each other: `h ug → hug` needs `ug` first) always reproduces the cut made in training, so the model always sees the same pieces for the same text.

The model needs numbers, so step 4 gives every token an id. A space token and an "unknown" token are added for encoding (below). On the worked example: `<unk>` = 0, space = 1, `b g h n p s u` = 2 to 8, then `ug` = 9, `un` = 10, `hug` = 11.

## Using the tokenizer: encoding and decoding

![Encoding replays the merges; decoding is a lookup](/assets/images/llm-basics/bpe/encode-decode.svg)

### Encoding: text → ids

To cut new text, **replay the merges in the order they were learned**:

1. Split the text into words, and each word into characters.
2. Go through the merges in training order, and apply each one everywhere in the word.
3. Look up the id of each token. Put a space token between words.

The diagram above shows it on "hugs", and on "hun", a word never seen in training that still gets known pieces.

```python
# class BPETokenizer, continued
    def encode(self, text):
        ids = []
        for n, word in enumerate(text.split()):
            if n > 0:
                ids.append(self.vocab[" "])          # a space token between words
            symbols = list(word)                     # start from characters
            for pair in self.merges:                 # replay the merges, in training order
                symbols = merge_pair(symbols, pair)
            ids += [self.vocab.get(s, self.vocab["<unk>"]) for s in symbols]
        return ids
```

### Decoding: ids → text

Decoding is the easy direction: look up the token of each id and glue them together. The space tokens put the spaces back.

```python
# class BPETokenizer, continued
    def decode(self, ids):
        return "".join(self.id_to_token[i] for i in ids)
```

Putting it together, on the corpus from the worked example:

```python
# Demo
corpus = "hug " * 10 + "pug " * 5 + "pun " * 12 + "bun " * 4 + "hugs " * 5
tok = BPETokenizer()
tok.train(corpus, num_merges=3)     # 3 merges = 3 new tokens (GPT-2 learned 50,000)
print(tok.merges)                   # [('u', 'g'), ('u', 'n'), ('h', 'ug')]

ids = tok.encode("hun bug")
print(ids)                          # [4, 10, 1, 2, 9] = h + un + " " + b + ug
print(tok.decode(ids))              # hun bug

print(tok.decode(tok.encode("hugz")))   # hug<unk>
```

"hun" and "bug" never appear in the training text, but they're still cut into pieces the tokenizer knows. "z" was never seen at all, so it becomes `<unk>` and is lost for good. That's the weak spot of starting from characters, and exactly what byte-level BPE fixes: with all 256 bytes in the vocabulary, any text can be encoded and decoded back perfectly.

## Why tokenization causes weird LLM behaviour

- **Counting letters**: ask "how many r's are in strawberry?" and models famously answered 2 (it's 3). The model never sees the letters: in GPT-4o's tokenizer, " strawberry" is **a single token** (and `st` + `raw` + `berry` without the leading space). To count the r's, it has to remember how that token is spelled.
- **Arithmetic**: in GPT-2's tokenizer, numbers are cut by how common the pieces were, so `1020` is `10` + `20`, `1120` is `1` + `120`, `1002` is `100` + `2`, and `1000` is one token. Units and tens never sit in the same place, so the model can't line digits up to add them. GPT-4 and Llama 3 fix this by cutting numbers into chunks of at most 3 digits before BPE runs: `1234567` is always `123` + `456` + `7`.
- **Non-English text**: the context window, speed and price are all counted in tokens, so a language that needs more tokens for the same meaning gets less text in the window, slower generation and a bigger bill. One sentence in GPT-2's English-heavy tokenizer: 17 tokens in English, 45 in Arabic, 81 in Hindi. GPT-4o's tokenizer, trained on many more languages, needs about 16 for all three.
- **Glitch tokens**: a token's embedding only gets trained when the token shows up in the model's training data. " SolidGoldMagikarp", a Reddit username, was frequent enough in the tokenizer's data to become one token in GPT-2/GPT-3, but almost absent from the model's data, so its embedding stayed nearly untrained. Asked to repeat it, models answered "distribute" or refused. The fix: train the tokenizer on the same kind of data as the model.
- **Trailing spaces matter**: the space belongs to the next word (`" Paris"` is one token). End a prompt with "The capital of France is " and the last token is a lone `" "`, so the model must continue with `"Paris"` without a space, a token it rarely saw there, and answers get worse. Chat templates are picky for the same reason: one extra space or missing newline gives tokens the model never saw in fine-tuning.

## Practice

- [Tiktokenizer](https://tiktokenizer.vercel.app/): paste any text and see exactly how GPT-4o, Llama 3 and others cut it. Try numbers, code, another language, and words with and without a leading space.
- [minbpe](https://github.com/karpathy/minbpe) by Andrej Karpathy: the same algorithm as above, step by step, up to a GPT-4-style tokenizer. A good exercise is to rewrite `train` and `encode` yourself without looking, then compare.

## Quick-fire interview questions

Answer out loud before opening.

<details markdown="1">
<summary>theory questions</summary>

**What does vocabulary size trade off?** A bigger vocabulary means more words fit in one token, so sequences are shorter: attention is cheaper and more text fits in the context window. But the embedding matrix and the LM head both have one row per token, so they grow (at 128k tokens × 4096 dimensions, that's 0.5B parameters each). And with more tokens, each one appears less often in training, so rare tokens get worse embeddings. Typical sizes today: 32k to 256k.

**BPE vs WordPiece vs Unigram?** All three build a subword vocabulary; they differ in how they pick tokens. BPE merges the pair that appears **most often**. WordPiece (BERT) merges the pair whose parts appear together more than you'd expect by chance (count of `ab` divided by count of `a` × count of `b`), so it prefers pairs that really belong together, not just frequent letters. Unigram goes the other way: it starts with a huge vocabulary and repeatedly **removes** the tokens whose loss hurts the data's likelihood the least, until it reaches the target size.

**What's SentencePiece?** A tokenizer library (by Google) that works on raw text directly. It doesn't split on spaces first: the space is just another character, written `▁`, so `"the cat"` becomes `▁the ▁cat`. That makes it work the same way for languages without spaces between words, like Chinese or Japanese. It can run BPE or Unigram. Llama 2 used it; Llama 3 switched to a tiktoken-style byte-level BPE.

**What are special tokens?** Tokens like `<|endoftext|>`, `<|im_start|>` or `<|im_end|>` that are added to the vocabulary by hand, never created by merges. They mark structure: where a document ends, where each chat turn starts and who's speaking. During [SFT](/demos/sft/) the model learns what they mean, so the chat template must use exactly the same ones at inference. One subtlety: they must never be produced from user text. If a user types `<|im_end|>`, it should be encoded as ordinary characters, otherwise the user can fake the end of their turn.

**You train BPE only on English, then use it on Python code or Arabic. What happens?** Nothing crashes: with byte-level BPE every byte is in the vocabulary, so any text can be encoded. But almost none of the merges fit that text, so it's cut into tiny pieces, often single bytes. More tokens per word means less text in the context window, slower generation, a higher price, and a weaker model on that language, because each token carries so little meaning. (The "Non-English text" bullet above shows the numbers.) For code there's another classic problem: runs of spaces for indentation each become separate tokens unless the tokenizer has merges for them.

**Why can an LLM write a sonnet but struggle to spell "strawberry" backwards?** Writing a sonnet works at the level of words and meaning, which is what tokens carry. Reversing a word needs its letters, and the model never sees letters, only tokens like `st` + `raw` + `berry`. It only knows a token's spelling from having seen it spelled out somewhere in training, which is indirect and unreliable. Ask it to first write the word with spaces between letters (`s t r a w b e r r y`): now each letter is its own token, and reversing that list is easy.

**Why isn't the tokenizer learned end-to-end with the model?** Training a model means following gradients: small changes to the weights that lower the loss. But "where do I cut this word" is a yes/no decision, not a smooth number, so there's no gradient to follow. And the model needs fixed ids from the very first step: its embedding table has one row per id, and if the meaning of the ids kept changing, everything learned so far would point to the wrong rows. So the tokenizer is built first, frozen, and the model is trained on top.

**Why encode by merge order and not by "longest matching token"?** Both give a valid split, but they can disagree, and only merge order cuts new text the way the training text was cut. The model learned from the tokens training produced; a different split of the same word gives it token sequences it rarely saw, so it does worse. Longest-match is WordPiece's rule, not BPE's.
</details>

<details markdown="1">
<summary>coding questions (follow-ups after you write the class)</summary>

**What's the time complexity of `train`, and how would you speed it up?** Each round recounts every pair in every distinct word, then rewrites every word: O(W) per round, where W is the total length of the distinct words, so O(num_merges × W) overall. Real implementations only update what changed: they keep, for each pair, the words that contain it, and after merging `(a, b)` they only recount those words. A heap (priority queue) gives the most frequent pair without scanning them all.

**And `encode`?** It loops over every merge for every word: O(num_merges × word length) per word, too slow with 50,000 merges. The standard fix: store each merge's rank (`{('u', 'g'): 0, ('u', 'n'): 1, ...}`), and in each step, merge only the pair in the word with the lowest rank, until none of its pairs is a merge. Also, **cache** each word's result: "the" is encoded once and reused.

**Does `decode(encode(text)) == text` always hold for your code?** No, for two reasons. `text.split()` drops the exact whitespace, so double spaces, tabs and newlines all come back as a single space (`"hug  pug\nhug"` → `"hug pug hug"`). And any character never seen in training becomes `<unk>` and is lost. Byte-level BPE with a pre-split that keeps whitespace fixes both, and that's how GPT-2 guarantees a perfect round trip.

**How do you break ties when two pairs have the same count?** `max` returns the first one it finds, which depends on dictionary order (the order words were first seen). That works, but it's fragile: change the order of the training text and you get a different tokenizer. For reproducibility, make the tie-break explicit, e.g. `max(pairs, key=lambda p: (pairs[p], p))` to pick the alphabetically largest pair.

**What's wrong with counting pairs in "aaa"?** The pair `(a, a)` is counted twice (positions 0-1 and 1-2), but merging it can only happen once: `merge_pair` gives `aa + a`, because once the first two `a`s are merged, the middle one is used up. So overlapping pairs are slightly over-counted. Most implementations accept this; it rarely changes which pair wins.

**How would you make it byte-level?** Start each word from `list(word.encode("utf-8"))` (numbers 0 to 255) instead of `list(word)`, give the merge result a new integer id (256, 257, …) instead of the string `a + b`, and decode by gluing bytes and calling `.decode("utf-8", errors="replace")`. The `errors="replace"` matters: a model can output ids that cut a multi-byte character (an emoji is 4 bytes) in half, which isn't valid UTF-8.

**How would you add special tokens?** Give them ids after the merges. In `encode`, first split the text on the special-token strings, map each one directly to its id, and run BPE only on the text in between, so merges never break a special token apart. Add a flag so user input can't produce them: `<|endoftext|>` typed by a user should be encoded as plain characters.

**What happens if `num_merges` is bigger than possible?** At some point every word is a single token, so there are no pairs left: `pairs` is empty and the loop stops (`if not pairs: break`). Without that check, `max` of an empty dictionary crashes.
</details>

## In one sentence

BPE starts from bytes and keeps merging the most frequent adjacent pair; the ordered list of merges is the tokenizer, and applying it in order encodes any text.

← back to [How LLMs work](/demos/how-llms-work/)