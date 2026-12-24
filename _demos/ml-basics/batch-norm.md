---
title: Batch normalization
date: 2026-12-21
description: Normalise each feature over the batch, then let the network rescale it. Train vs eval, from scratch to match PyTorch, and why LLMs use LayerNorm instead.
---

## Start with something familiar

You may have already **standardised your data** before training: for each feature, subtract the mean and divide by the standard deviation. Say you predict house prices from the number of rooms (1 to 8) and the surface in cm² (up to millions). Without standardising:

- **One feature dominates**: the surface drowns out the rooms, just because of its unit.
- **Training is unstable**: the gradient of a weight grows with the size of its input. So the weight of the surface gets huge gradients and the weight of the rooms tiny ones. A learning rate small enough for the first is far too small for the second.

![Raw features give a stretched loss where gradient descent zig-zags; standardised features give a round loss](/assets/images/ml-basics/batch-norm/scales.svg)
<p class="caption">Top: the two feature ranges, to scale. Bottom: the loss as a function of the two weights, and 8 steps of gradient descent. With raw features, the loss is a narrow valley. The learning rate must stay small enough not to overshoot across it, so progress along it is slow. After standardising, the loss is round and every direction moves at the same pace.</p>

(Standardising means mean 0 and std 1. It's sometimes called normalising, which can also mean squashing into [0, 1]. Batch norm does the first.)

But this only fixes the *input* of the network. After the first layer, the numbers have been multiplied by weights, and those weights change at every training step. The scales can drift apart again, and the imbalance can grow from layer to layer, until activations and gradients explode or vanish.

**Batch norm applies the same idea inside the network**: instead of standardising once, at the input, it standardises the outputs of every layer, before they go into the next one.

![Without batch norm, neuron outputs drift apart with depth; with batch norm between every layer, they stay on the same scale](/assets/images/ml-basics/batch-norm/every-layer.svg)
<p class="caption">Circle size = typical size of a neuron's output. With only the input standardised, some neurons blow up and others die out as you go deeper. Batch norm resets the scale before every layer.</p>

Two differences with preprocessing:

- The mean and std can't be computed once and for all, since the weights keep changing. So they're recomputed on **each batch**, hence the name.
- The network then **rescales** the result, with two numbers per feature, $$\gamma$$ (scale) and $$\beta$$ (shift). They're **learned** by gradient descent, like the weights, not hyperparameters you pick: the network finds the scale that works best for each layer.

![Standardising happens once on the data, batch norm happens inside the network at every step](/assets/images/ml-basics/batch-norm/where.svg)
<p class="caption">Zoom on one layer: batch norm usually sits between the linear layer and the activation, as in the original paper. After the activation also works.</p>

## The formula, step by step

Take one feature (the output of one neuron) for a batch of $$N = 4$$ examples: $$x = [2, 4, 6, 8]$$.

**0. Measure** the mean and the variance over the batch. Here $$\mu = 5$$ and $$\sigma^2 = 5$$, so $$\sigma \approx 2.24$$.

$$\mu = \frac{1}{N}\sum_i x_i, \qquad \sigma^2 = \frac{1}{N}\sum_i (x_i - \mu)^2$$

**1 and 2. Centre and scale**: subtract the mean, divide by the std. The result has mean 0 and std 1. $$\epsilon$$ is a tiny number that avoids dividing by 0.

$$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

**3. Rescale** with $$\gamma$$ and $$\beta$$, which are learned like any other weight. They start at 1 and 0, so at first this step changes nothing.

$$y_i = \gamma\, \hat{x}_i + \beta$$

![The four values after each step, on a number line](/assets/images/ml-basics/batch-norm/steps.svg)
<p class="caption">The order and the relative spacing never change, only the position and the spread.</p>

**Doesn't step 3 undo step 2?** It can, if that's what works best, but the scale is now set differently. Before, it was a side effect of all the earlier weights. Now it's set by two numbers: the output has mean $$\beta$$ and std $$\gamma$$ (in size), whatever the earlier layers do. If the batch became [20, 40, 60, 80], $$y$$ would be the same.

**With several features**, do this separately for each one, so for each column:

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

It allows larger learning rates and makes training less sensitive to the initialisation. Each step costs a bit more (extra computations per layer), but far fewer steps are needed, so it usually reaches the same accuracy sooner. *Why* is still debated: the [original paper](https://arxiv.org/abs/1502.03167) (2015) said it reduces "internal covariate shift" (each layer's inputs moving during training), but [later work](https://arxiv.org/abs/1805.11604) (2018) found that it mostly makes the loss surface smoother. The noise from random batches also regularises a little.

## Batch norm vs layer norm vs RMSNorm

| | batch norm | layer norm | RMSNorm |
| --- | --- | --- | --- |
| averages over | the batch, per feature (columns) | the features, per example (rows) | the features, per example (rows) |
| subtracts the mean | yes | yes | no |
| learned | $$\gamma$$, $$\beta$$ | $$\gamma$$, $$\beta$$ | $$\gamma$$ |
| depends on other examples | yes, in training | no | no |
| train and eval differ | yes | no | no |
| typical use | CNNs | BERT, GPT-2 | Llama, Mistral |

### The three in code

Batch norm is shown in training mode only; the class above adds the running averages.

```python
import torch
import torch.nn.functional as F

def batch_norm(x, gamma, beta, eps=1e-5):              # x: (N, d)
    mean = x.mean(dim=0, keepdim=True)                 # (1, d): one per feature
    var = x.var(dim=0, keepdim=True, unbiased=False)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    return gamma * x_norm + beta

def layer_norm(x, gamma, beta, eps=1e-5):              # x: (..., d)
    mean = x.mean(dim=-1, keepdim=True)                # (..., 1): one per row
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    return gamma * x_norm + beta

def rms_norm(x, gamma, eps=1e-6):                      # x: (..., d)
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return gamma * x / rms                             # no mean, no beta

# check against PyTorch
x = torch.randn(4, 8)
gamma, beta = torch.ones(8), torch.zeros(8)

bn_ref = F.batch_norm(x, None, None, gamma, beta, training=True)
ln_ref = F.layer_norm(x, [8], gamma, beta)
rms_ref = F.rms_norm(x, [8], gamma, eps=1e-6)

torch.allclose(batch_norm(x, gamma, beta), bn_ref, atol=1e-4)   # True
torch.allclose(layer_norm(x, gamma, beta), ln_ref, atol=1e-4)   # True
torch.allclose(rms_norm(x, gamma), rms_ref, atol=1e-4)          # True
```

**The line to understand:** batch norm and layer norm are the same code except for `dim`. `dim=0` goes down the columns, `dim=-1` goes along the rows. [RMSNorm](https://arxiv.org/abs/1910.07467) is layer norm without the mean: a bit cheaper, and it works about as well in practice.

### Why transformers normalise rows, not columns

For one sequence, the input is a table with one **row per token** and one **column per embedding dimension**:

```
         dim 1   dim 2   dim 3   dim 4
"the"     0.2    -1.0     0.5     0.3
"cat"     1.1     0.4    -0.7     0.9     <- layer norm: "cat" uses only this row
"sat"    -0.3     0.8     0.1    -1.2
           ^
           batch norm: mixes all the tokens, in every sequence of the batch
```

Along a row, each token is normalised using only its own numbers. Down a column, its result would depend on the other tokens, which causes trouble:

- **Leaking the future**: in training, a column's mean includes later tokens. "the" would carry information about "sat", which the model is supposed to predict.
- **Padding**: sequences have different lengths, so short ones are filled with dummy tokens that would pollute the statistics.
- **Generation**: tokens come one at a time, often for a single sequence, so there's hardly a column to average over. You'd rely on running averages from training, which may not match.

Rows have none of these problems: a token always has all of its $$d$$ numbers, whatever the batch size or sequence length.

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
