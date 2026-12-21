---
title: Batch normalization
date: 2026-12-21
description: Normalise each feature over the batch, then let the network rescale it. Train vs eval, from scratch to match PyTorch, and why LLMs use LayerNorm instead.
---

## The idea

Activations can drift to very different scales from layer to layer, which makes training slow and touchy. **Batch norm** gives each feature mean 0 and variance 1 over the batch, then lets the network choose its own scale and shift.

For one feature, over a batch of $$N$$ examples:

$$\mu = \frac{1}{N}\sum_i x_i, \qquad \sigma^2 = \frac{1}{N}\sum_i (x_i - \mu)^2$$

$$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_i = \gamma\, \hat{x}_i + \beta$$

$$\gamma$$ and $$\beta$$ are learned, one pair per feature. $$\epsilon$$ avoids dividing by 0.

![Batch norm normalises each column of the batch](/assets/images/ml-basics/batch-norm/batch-norm.svg)
<p class="caption">4 examples, 3 features (γ = 1, β = 0). Features 1 and 2 were 50× apart in scale; after batch norm they're identical.</p>

## Train vs eval: the classic trap

- **Training**: use the mean and variance of the **current batch**, and update a running average of both.
- **Eval**: use the **running averages**. A prediction shouldn't depend on which other examples are in the batch, and with a batch of 1 there'd be nothing to average.

Forgetting `model.eval()` is one of the most common PyTorch bugs.

## From scratch

```python
import torch

class BatchNorm1d:
    def __init__(self, d, eps=1e-5, momentum=0.1):
        self.gamma = torch.ones(d, requires_grad=True)    # learned scale
        self.beta = torch.zeros(d, requires_grad=True)    # learned shift
        self.running_mean = torch.zeros(d)                # not learned
        self.running_var = torch.ones(d)
        self.eps, self.momentum = eps, momentum
        self.training = True

    def __call__(self, x):                                # x: (N, d)
        if self.training:
            mean = x.mean(dim=0)                          # one per feature
            var = x.var(dim=0, unbiased=False)            # divide by N
            with torch.no_grad():
                m, n = self.momentum, len(x)
                self.running_mean = (1 - m) * self.running_mean + m * mean
                # PyTorch stores the unbiased variance (divide by N - 1)
                self.running_var = (1 - m) * self.running_var + m * var * n / (n - 1)
        else:
            mean, var = self.running_mean, self.running_var

        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta

x = torch.tensor([[2., 100., 0.], [4., 200., 0.], [6., 300., 1.], [8., 400., 1.]])
bn = BatchNorm1d(3)
bn(x)     # first column: [-1.34, -0.45, 0.45, 1.34]
```

**The line to understand:** `dim=0` averages over the *examples*, so you get one mean per feature. With `dim=1` you'd have layer norm.

## With a library

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(3, 64, bias=False),   # beta already does the bias's job
    nn.BatchNorm1d(64),
    nn.ReLU(),
)
model.train()   # batch statistics
model.eval()    # running statistics
```

For images, `nn.BatchNorm2d(C)` averages over the batch **and** all pixels: `x.mean(dim=(0, 2, 3))` on an (N, C, H, W) tensor. One mean per channel.

## Why it helps

It allows larger learning rates and makes training less sensitive to the initialisation. *Why* is still debated: the [original paper](https://arxiv.org/abs/1502.03167) (2015) said it reduces "internal covariate shift" (each layer's inputs moving during training), but [later work](https://arxiv.org/abs/1805.11604) (2018) found that it mostly makes the loss surface smoother. The noise from random batches also regularises a little.

## Batch norm vs layer norm

| | batch norm | layer norm |
| --- | --- | --- |
| averages over | the batch, per feature | the features, per example |
| depends on other examples | yes, in training | no |
| train and eval differ | yes | no |
| typical use | CNNs | transformers |

LLMs use layer norm (or its cheaper cousin RMSNorm) because sequences have different lengths, batches can be tiny, and generation often runs one sequence at a time.

## In one sentence

Normalise each feature with the batch's mean and variance, rescale with learned $$\gamma$$ and $$\beta$$, and switch to running averages at eval time.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *How many parameters for d features?* $$2d$$ learned ($$\gamma$$, $$\beta$$), plus $$2d$$ running statistics that are stored but not learned.
- *Why have γ and β at all?* So the layer can still represent any scale and shift, including undoing the normalisation if that's best.
- *Before or after the activation?* The paper puts it before. Both are used in practice.
- *Batch size 1 in training?* On (N, d) inputs the variance is 0, so every output is just $$\beta$$. PyTorch raises an error instead. Use layer norm or group norm.
- *Small batches?* Noisy statistics, worse results. Same fix: group norm or layer norm. Or sync the statistics across GPUs (SyncBatchNorm).
- *Good in training, bad in eval?* Either `model.eval()` is missing, or the running statistics don't match the data (batches too small, or a different distribution).
- *Do gradients flow through μ and σ²?* Yes, in training they're part of the graph. That's why only the running averages are inside `no_grad`.

</details>
