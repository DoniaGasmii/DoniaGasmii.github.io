---
title: Quantization
date: 2026-12-17
description: Storing an LLM in 8 or 4 bits. Absmax, zero-point, per-channel, groups, the outlier problem, GPTQ/AWQ/QLoRA, with code and interview questions.
---

*Part of [How LLMs work](/demos/how-llms-work/), and the last step of the [post-training map](/demos/post-training/): once the model is trained, make it small.*

## Why bother

A 7B model in 16-bit floats is **14 GB** of weights (7B × 2 bytes): too big for most laptops. In 8 bits it's 7 GB, in 4 bits 3.5 GB. Smaller weights mean **less storage and faster generation**, because generating text is mostly limited by how fast the weights can be read from memory.

**Post-training quantization (PTQ)** compresses a model that's already trained, with no retraining. The goal: use as few bits as possible while keeping the model's accuracy. It's one of the most effective ways to shrink a model: you trade a little precision in each weight (think 3.19 stored as 3) for a model several times smaller that answers almost the same. That's why it's everywhere in production AI, from models running on your phone to large inference clusters.

## The core idea: a ruler with 256 marks

An int8 number can only take 256 values. Quantizing maps each float weight onto one of them, in three steps:

1. pick a **scale** $$s$$: how much real value one integer step is worth;
2. **quantize**: divide by $$s$$ and round, $$q = \mathrm{round}(w / s)$$, and store $$q$$ in 8 bits;
3. **dequantize** when you need the weight: $$\hat{w} = q \cdot s$$. It's close to $$w$$ but not equal: that's the rounding error.

The two classic ways differ in how they lay the ruler over the weights:

![Absmax vs zero-point quantization on the same weights](/assets/images/llm-basics/quantization/absmax-vs-zeropoint.svg)

**Absmax (symmetric).** Keep 0 at 0 and stretch the ruler so the biggest weight (in absolute value) lands on 127:

$$s = \frac{\max\lvert w \rvert}{127}, \qquad q = \mathrm{round}(w / s), \qquad \hat{w} = q \cdot s$$

Simple, but if the weights aren't centred around 0, part of the ruler covers values that never occur (the grey zone above).

**Zero-point (asymmetric).** Shift and stretch the ruler so the smallest weight lands on 0 and the largest on 255. The **zero-point** $$z$$ is the integer where the real 0 ends up:

$$s = \frac{\max w - \min w}{255}, \qquad z = \mathrm{round}(-\min w / s), \qquad q = \mathrm{round}(w / s) + z, \qquad \hat{w} = (q - z)\, s$$

No marks wasted, so finer steps. Weights are usually centred around 0, so they use absmax; activations (often mostly positive, e.g. after a ReLU) use zero-point.

<h3 class="pink">A tiny worked example</h3>

$$w = [0.5,\; -1.2,\; 0.03,\; 2.4,\; -0.7]$$

**Absmax:** $$s = 2.4 / 127 = 0.0189$$. Then $$q = [26, -64, 2, 127, -37]$$, and back: $$\hat{w} = [0.491, -1.209, 0.038, 2.400, -0.699]$$. Every weight is off by at most $$s/2 \approx 0.009$$.

**Zero-point:** $$s = 3.6 / 255 = 0.0141$$, $$z = 85$$. Then $$q = [120, 0, 87, 255, 35]$$, and back: $$[0.494, -1.200, 0.028, 2.400, -0.706]$$. Smaller steps, because no marks are wasted on $$[-2.4, -1.2]$$ where there's no data.

```python
import torch

def quantize_absmax(w, bits=8):
    # 127 for int8, 7 for int4
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale

def dequantize_absmax(q, scale):
    return q.float() * scale

def quantize_zeropoint(w, bits=8):
    qmax = 2 ** bits - 1                             # 255 for uint8
    scale = (w.max() - w.min()) / qmax
    zero_point = torch.round(-w.min() / scale)
    q = torch.clamp(torch.round(w / scale) + zero_point, 0, qmax).to(torch.uint8)
    return q, scale, zero_point

def dequantize_zeropoint(q, scale, zero_point):
    return (q.float() - zero_point) * scale
```

## The outlier problem (the whole story of LLM quantization)

One scale for a whole matrix (**per-tensor**) works if all weights are similar in size. But LLMs have **outliers**: a few values much bigger than the rest. Since the scale is set by the max, one outlier stretches the ruler, and all the normal weights get squeezed onto a handful of marks.

![One outlier ruins per-tensor quantization; per-channel and group-wise fix it](/assets/images/llm-basics/quantization/outlier.png)
<p class="caption">A 256×512 matrix of small weights (std 0.02) plus <b>one</b> weight at 1.0. Left: with per-tensor int8, only about 25 of the 255 levels are used. Right: error vs bits. At 4 bits and below, per-tensor rounds almost every weight to 0 (the flat part).</p>

The fix: **use more scales**.

- **Per-channel**: one scale per row (output channel). The outlier only hurts its own row.
- **Group-wise**: one scale per group of, say, 64 or 128 consecutive weights. Even more local. This is the standard for 4-bit (GPTQ, AWQ, llama.cpp formats). Cost: the scales themselves (one fp16 per 64 weights is +0.25 bits per weight).

On the matrix in the figure, at 4 bits, per-tensor error is about **80× higher** than group-wise.

```python
def quantize_groupwise(w, bits=4, group_size=64):
    """Absmax with one scale per group of `group_size` weights in each row. Returns dequantized weights."""
    out_f, in_f = w.shape
    # (rows, groups, group)
    g = w.reshape(out_f, in_f // group_size, group_size)
    qmax = 2 ** (bits - 1) - 1
    # (rows, groups, 1)
    scale = g.abs().amax(dim=-1, keepdim=True) / qmax
    q = torch.clamp(torch.round(g / scale), -qmax, qmax)
    return (q * scale).reshape(out_f, in_f)
```

Activations are worse than weights. [LLM.int8()](https://arxiv.org/abs/2208.07339) (Dettmers et al., 2022) found that beyond about 6.7B parameters, a few **feature dimensions** carry huge activation values across almost all tokens. Their fix: do the matmul for those few dimensions in fp16, everything else in int8.

## An int8 linear layer

Putting it together: a drop-in replacement for `nn.Linear` that stores its weights in int8, with one scale per output row (per-channel). This is the [TorchCode](https://github.com/duoan/TorchCode) int8 quantization exercise.

```python
import torch
import torch.nn as nn

class Int8Linear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        # one scale per output row (per-channel absmax)
        scale = weight.abs().amax(dim=1, keepdim=True) / 127.0
        # buffers: saved with the model, but not trained
        self.register_buffer('weight_int8',
            torch.round(weight / (scale + 1e-10)).clamp(-128, 127).to(torch.int8))
        self.register_buffer('scale', scale)
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None

    def forward(self, x):
        w = self.weight_int8.float() * self.scale    # dequantize on the fly
        out = x @ w.T
        if self.bias is not None:
            out = out + self.bias
        return out

# Demo
w = torch.randn(8, 4)
q = Int8Linear(w)
print('Output:', q(torch.randn(2, 4)).shape)     # Output: torch.Size([2, 8])
print('Weight dtype:', q.weight_int8.dtype)      # Weight dtype: torch.int8
print('Compression: float32 -> int8 = 4x')
```

This is **weight-only** quantization: the weights are stored in 8 bits, but the matmul still runs in float after dequantizing. On a real `nn.Linear(512, 256)`, the outputs differ from the original by less than 0.01.

## The methods you'll hear about

| Method | What it quantizes | Key idea |
| --- | --- | --- |
| Round-to-nearest (RTN) | weights | the code above, nothing more. The baseline. |
| [LLM.int8()](https://arxiv.org/abs/2208.07339) | weights + activations, 8 bit | outlier feature dimensions kept in fp16 |
| [GPTQ](https://arxiv.org/abs/2210.17323) | weights, 3–4 bit | quantize one column at a time and **adjust the remaining weights** to compensate for the error, using second-order information from a small calibration set |
| [AWQ](https://arxiv.org/abs/2306.00978) | weights, 4 bit | about 1% of weight channels matter most (the ones that see big activations); scale those up before quantizing to protect them |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | weights + activations, 8 bit (W8A8) | move the outlier "difficulty" from activations to weights with a per-channel scale, controlled by $$\alpha$$ |
| [QLoRA](https://arxiv.org/abs/2305.14314) | weights, 4 bit, **for fine-tuning** | freeze the base model in **NF4** (4-bit levels placed for normally distributed weights), train small LoRA adapters in 16 bit on top |

**Weight-only vs W8A8.** Weight-only (W4, W8) saves memory and speeds up memory-bound generation; the matmul still runs in fp16 after dequantizing. Quantizing activations too (W8A8) lets the matmul itself run in int8, which helps compute-bound workloads like big batches.

## From my course project

In our EPFL Modern NLP project (a 0.6B Qwen turned into a STEM tutor, the one from the [post-training intro](/demos/post-training/)), we tried most of these on the same model:

- **8-bit was basically free**: weight-only int8 and W8A8 (GPTQ + SmoothQuant, best $$\alpha = 0.5$$) both matched the full-precision model on our STEM MMLU subset (about 0.46 accuracy), with a model file about a third smaller (717 MB instead of 1.1 GB).
- **4-bit depended on the method**: simple 4-bit rounding with bitsandbytes dropped to 0.34, while GPTQ at 4 bits stayed at 0.45. Smarter rounding matters more when you have fewer marks on the ruler.

## Quick-fire interview questions

<details markdown="1">
<summary>answers</summary>

- *What's the maximum rounding error of absmax int8?* Half a step: $$\max\lvert w \rvert / 254$$.
- *Symmetric or zero-point?* Symmetric for weights (centred on 0). Zero-point for values that aren't centred, like post-ReLU activations, where symmetric would waste half its levels.
- *Why does one outlier hurt so much?* The scale is set by the max, so one big value spreads the levels out and the normal weights share just a few of them. More scales (per-channel, per-group) contain the damage.
- *In a true int8 matmul (W8A8), why can the scales be pulled out of the sum?* Because they're constant along the dimension being summed: per-row scales for activations, per-output-channel for weights. And you accumulate in int32, since adding thousands of products up to $$127^2$$ overflows int8.
- *Memory for a 70B model's weights?* About 140 GB in fp16, 70 GB in int8, 35 GB in int4 (plus about 1 GB of scales with groups of 128). Then add the KV cache, which grows with context length and batch size.
- *PTQ vs QAT?* Post-training quantization: quantize a finished model (maybe with calibration data). Quantization-aware training: simulate quantization during training so the model learns to cope; better at very low bits, much more expensive.
- *What's calibration data for?* Methods like GPTQ, AWQ and SmoothQuant need to see real activations to decide what matters. A few hundred samples from a similar distribution.
- *How do you backprop through `round`?* You don't, really: the straight-through estimator pretends its gradient is 1.
- *Why is 4-bit inference faster if the matmul runs in fp16?* Generation is memory-bound: loading 4× fewer bytes of weights matters more than the dequantization cost.
- *What's NF4?* A 4-bit format whose 16 levels are placed at quantiles of a normal distribution, so each level is used about equally for normally distributed weights.
</details>

## In one sentence

Quantization maps weights onto a small set of integers with a scale; the whole game is choosing scales (per-channel, per-group) and rounding (GPTQ, AWQ) so that outliers don't wreck everyone else's precision.

← back to [How LLMs work](/demos/how-llms-work/) · [the post-training map](/demos/post-training/)