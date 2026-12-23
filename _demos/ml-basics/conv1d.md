---
title: 1D and 2D convolution
date: 2026-12-21
description: Slide a small filter along a sequence (or an image) and take dot products. Output size, channels, padding, stride, and both versions from scratch.
---

Honestly, before reading this, go watch 3Blue1Brown's [But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA). It explains the idea better than I ever could, and you might not even need to come back. (All of his videos are brilliant, by the way.) If you do come back, this page has from-scratch code for 1D and 2D and the PyTorch version, plus the padding, stride and shape details you'll need to actually use it.

## The idea

Slide a small filter (the **kernel**) along a sequence. At each position, multiply the overlapping numbers and add them up:

$$y_t = \sum_{i=0}^{K-1} w_i\, x_{t+i}$$

The same few weights are reused at every position, so the filter finds its pattern **wherever** it appears. In 2D it's the workhorse of computer vision (images). In 1D it's used on audio, sensor data, text and DNA.

![A kernel of size 3 sliding over 6 numbers](/assets/images/ml-basics/conv1d/sliding.svg)
<p class="caption">The kernel [1, 0, -1] computes "left minus right", so it reacts to changes. Here 6 inputs and K = 3 give 4 outputs.</p>

In general, $$L$$ inputs and a kernel of size $$K$$ give $$L - K + 1$$ outputs: that's how many places the kernel fits fully inside the sequence. Keeping only the full overlaps like this is called **valid**. If you want more outputs, pad the input with zeros first: just enough and the output is the **same** length as the input; pad all the way and you get every partial overlap, $$L + K - 1$$ outputs (**full**). These are the `mode` names in `np.correlate` and `np.convolve`. More on this in the padding section below.

## From scratch: one channel

```python
def conv1d_simple(x, w):
    K = len(w)
    return [sum(w[i] * x[t + i] for i in range(K))
            for t in range(len(x) - K + 1)]

conv1d_simple([1, 2, 3, 1, 0, 2], [1, 0, -1])   # [-2, 1, 3, -1]
```

## Hand-made kernels vs learned ones

Before deep learning, people picked kernels by hand. Here are three classics run on a step up and back down, `x = [0, 0, 0, 8, 8, 8, 8, 0, 0]`:

| Kernel | Output | What it does | In images |
|---|---|---|---|
| `[1/3, 1/3, 1/3]` | `[0, 2.7, 5.3, 8, 8, 5.3, 2.7]` | average of neighbours: smooths the steps | blur |
| `[1, 0, -1]` | `[0, -8, -8, 0, 0, 8, 8]` | left minus right: zero where flat, big at the steps | edge detection |
| `[-1, 2, -1]` | `[0, -8, 8, 0, 0, 8, -8]` | fires at the corners of the steps | sharpening |

A CNN doesn't get these kernels from anyone: the weights start random and are **learned** by gradient descent, just like the weights of a linear layer. Whatever the loss rewards decides what they become. After training they're fixed, and every input goes through the same kernels. Early layers often rediscover edge detectors anyway. Deeper layers combine those into patterns no one would design by hand.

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

## 2D: the same thing, in two directions

For images, the kernel is a small grid that slides right **and** down. At each spot, multiply the overlapping numbers and add them up, same as before:

$$y_{r,c} = \sum_{i=0}^{K_H-1} \sum_{j=0}^{K_W-1} w_{i,j}\, x_{r+i,\,c+j}$$

The length formula applies to each axis separately: one for the height, one for the width.

**Tiny example:** a 4×6 image that's dark on the left and bright on the right, and a 3×3 kernel that does "left minus right" on every row (the 2D version of `[1, 0, -1]`):

```
image                  kernel         output (2×4)
0 0 0 9 9 9            1 0 -1         0 -27 -27  0
0 0 0 9 9 9            1 0 -1         0 -27 -27  0
0 0 0 9 9 9            1 0 -1
0 0 0 9 9 9
```

The output is zero over the flat parts and large where the window covers the edge: a vertical edge detector. Transpose the kernel and it finds horizontal edges instead (here, all zeros).

### From scratch, without loops

This version is adapted from [TorchCode](https://github.com/duoan/TorchCode/blob/master/solutions/22_conv2d_solution.ipynb), a great set of exercises for writing PyTorch stuff from scratch:

```python
import torch
import torch.nn.functional as F

def my_conv2d(x, weight, bias=None, stride=1, padding=0):
    # x: (B, C_in, H, W)   weight: (C_out, C_in, kH, kW)
    if padding > 0:
        x = F.pad(x, [padding] * 4)                  # left, right, top, bottom
    C_out, _, kH, kW = weight.shape
    patches = x.unfold(2, kH, stride).unfold(3, kW, stride)
    # patches: (B, C_in, H_out, W_out, kH, kW)
    out = torch.einsum('bihwjk,oijk->bohw', patches, weight)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out

x = torch.randn(1, 3, 8, 8)
w = torch.randn(16, 3, 3, 3)
my_conv2d(x, w).shape                                    # (1, 16, 6, 6)
torch.allclose(my_conv2d(x, w), F.conv2d(x, w), atol=1e-4)   # True
```

**The two lines to understand:**

- `x.unfold(dim, size, step)` cuts windows along one axis and puts them in a new last axis. Doing it along the height, then along the width, gives every kH×kW patch, ready to use: (1, 3, 8, 8) → (1, 3, 6, 8, 3) → (1, 3, 6, 6, 3, 3).
- The `einsum` reads like the formula: for each image `b`, output channel `o` and position `h, w`, multiply the patch by the kernel and sum over the input channels `i` and the kernel grid `j, k`.

Same trick works in 1D: `x.unfold(-1, K, stride)` gives all the windows, then one `einsum`.

## In one sentence

A convolution is the same small dot product repeated at every position, with $$\lfloor (L + 2P - K)/S \rfloor + 1$$ outputs along each axis.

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
