---
title: 1D convolution
date: 2026-12-21
description: Slide a small filter along a sequence and take dot products. Output length, channels, padding, stride, and the loop version from scratch.
---

## The idea

Slide a small filter (the **kernel**) along a sequence. At each position, multiply the overlapping numbers and add them up:

$$y_t = \sum_{i=0}^{K-1} w_i\, x_{t+i}$$

The same few weights are reused at every position, so the filter finds its pattern **wherever** it appears. Used on audio, sensor data, text and DNA.

![A kernel of size 3 sliding over 6 numbers](/assets/images/ml-basics/conv1d/sliding.svg)
<p class="caption">The kernel [1, 0, -1] computes "left minus right", so it reacts to changes. Here 6 inputs and K = 3 give 4 outputs.</p>

## From scratch: one channel

```python
def conv1d_simple(x, w):
    K = len(w)
    return [sum(w[i] * x[t + i] for i in range(K))
            for t in range(len(x) - K + 1)]

conv1d_simple([1, 2, 3, 1, 0, 2], [1, 0, -1])   # [-2, 1, 3, -1]
```

## Padding, stride and output length

- **Padding** $$P$$: add $$P$$ zeros on each side, so the edges count too and the output doesn't shrink.
- **Stride** $$S$$: move $$S$$ steps at a time. $$S = 2$$ roughly halves the length.

$$L_{\text{out}} = \left\lfloor \frac{L + 2P - K}{S} \right\rfloor + 1$$

To keep the same length with stride 1 and odd $$K$$, use $$P = (K - 1) / 2$$.

**Quick check:** $$L = 6$$, $$K = 3$$. No padding gives $$3 + 1 = 4$$. With $$P = 1$$: $$5 + 1 = 6$$, same as the input. Add $$S = 2$$: $$\lfloor 5/2 \rfloor + 1 = 3$$.

## From scratch: with channels

Real inputs have several numbers per time step (stereo audio = 2 channels, a token embedding = hundreds). Each filter covers **all** input channels, and gives **one** output channel.

```python
import numpy as np

def conv1d(x, w, b=None, stride=1, padding=0):
    # x: (C_in, L)   w: (C_out, C_in, K)   b: (C_out,)
    C_out, C_in, K = w.shape
    x = np.pad(x, ((0, 0), (padding, padding)))        # pad the length only
    L_out = (x.shape[1] - K) // stride + 1

    y = np.zeros((C_out, L_out))
    for t in range(L_out):
        window = x[:, t * stride : t * stride + K]     # (C_in, K)
        y[:, t] = (w * window).sum(axis=(1, 2))        # one number per filter
    if b is not None:
        y += b[:, None]
    return y

x = np.array([[1., 2, 3, 1, 0, 2]])                    # 1 channel, length 6
w = np.array([[[1., 0, -1]]])                          # 1 filter
conv1d(x, w)              # [[-2, 1, 3, -1]]
conv1d(x, w, padding=1)   # [[-2, -2, 1, 3, -1, 0]]
```

**The line to understand:** `w * window` broadcasts (C_out, C_in, K) against (C_in, K), so every filter is applied to the window at once.

**Cost:** $$O(L_{\text{out}} \cdot C_{\text{out}} \cdot C_{\text{in}} \cdot K)$$. **Parameters:** $$C_{\text{out}} \cdot (C_{\text{in}} \cdot K + 1)$$, which doesn't depend on the length.

## With a library

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

conv = nn.Conv1d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
conv(torch.randn(32, 1, 100)).shape           # (32, 8, 100)

# or with your own weights
F.conv1d(torch.tensor(x)[None], torch.tensor(w))   # [[[-2, 1, 3, -1]]]
```

**Shape trap:** PyTorch wants (batch, **channels, length**). Text embeddings usually come as (batch, length, dim), so call `x.transpose(1, 2)` first.

**See it move:** the [convolution visualizer](https://ezyang.github.io/convolution-visualizer/) lets you play with kernel size, padding, stride and dilation. It's in 2D, but the arithmetic is the same along each axis.

## Two useful variants

- **Dilated**: leave gaps between the kernel's inputs to see further with the same number of weights. With dilation $$D$$, replace $$K$$ by $$D(K - 1) + 1$$ in the length formula.
- **Causal**: pad only on the left, with $$K - 1$$ zeros, so $$y_t$$ never sees the future. [WaveNet](https://arxiv.org/abs/1609.03499) generates audio with causal, dilated convolutions.

## In one sentence

A 1D convolution is the same small dot product repeated at every position, with $$\lfloor (L + 2P - K)/S \rfloor + 1$$ outputs.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Is this really a convolution?* Strictly, it's cross-correlation: a true convolution flips the kernel first. The weights are learned, so it makes no difference. But `np.convolve` does flip: use `np.correlate(x, w, mode="valid")` to match.
- *Convolution vs fully connected layer?* A conv only looks at $$K$$ neighbours and shares its weights across positions, so it has far fewer parameters and works on any length ≥ $$K$$.
- *What does kernel size 1 do?* Mixes the channels at each position, like the same linear layer applied at every time step.
- *Receptive field of n stacked layers (stride 1)?* $$1 + n(K - 1)$$. Doubling the dilation at each layer makes it grow exponentially: $$1 + (K - 1)(2^n - 1)$$.
- *Shift the input, what happens?* The output shifts too (away from the edges, stride 1). That's translation **equivariance**. Pooling then adds some *in*variance.
- *How would you remove the loop over t?* Build all the windows with `np.lib.stride_tricks.sliding_window_view(x, K, axis=1)`, then use one `einsum`.

</details>
