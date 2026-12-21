---
title: Training a perceptron
date: 2026-12-21
description: The first neuron. A weighted sum, a hard yes/no, and a one-line learning rule that only fires on mistakes. From scratch, with the XOR problem.
---

## The idea

A perceptron is a linear classifier: a weighted sum, then a hard yes/no.

$$\hat{y} = \mathrm{sign}(w \cdot x + b)$$

The labels are $$y \in \{-1, +1\}$$. The boundary $$w \cdot x + b = 0$$ is a line in 2D, and $$w$$ is the arrow perpendicular to it, pointing to the + side.

## The learning rule

Go through the points one at a time. If the prediction is right, do nothing. If it's wrong:

$$w \leftarrow w + \eta\, y\, x, \qquad b \leftarrow b + \eta\, y$$

So $$w$$ turns **towards** a missed + point and **away** from a missed − point. $$\eta$$ is the learning rate.

![One perceptron update, and why XOR is impossible](/assets/images/ml-basics/perceptron/update.svg)
<p class="caption">Left: a + point (circled) is on the wrong side. Middle: one update moves the line and fixes it. Right: XOR, where no single line works.</p>

**The update in the picture.** $$w = (0.5, 1)$$, $$b = 0$$, and the missed point is $$x = (1.5, -1)$$ with $$y = +1$$.

- Score before: $$0.75 - 1 = -0.25$$. Negative, so wrong.
- Update with $$\eta = 1$$: $$w = (0.5, 1) + (1.5, -1) = (2, 0)$$ and $$b = 1$$.
- Score after: $$3 + 0 + 1 = 4$$. Positive, so right.

**See it move:** [this perceptron demo](https://dmccreary.github.io/linear-algebra/sims/perceptron-decision-boundary) lets you drag the weight vector yourself, or press Run and watch it learn. It has an XOR preset too.

## From scratch

```python
import numpy as np

def train_perceptron(X, y, lr=1.0, epochs=100):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        mistakes = 0
        for x_i, y_i in zip(X, y):             # y_i is -1 or +1
            if y_i * (w @ x_i + b) <= 0:       # wrong side (or on the line)
                w += lr * y_i * x_i
                b += lr * y_i
                mistakes += 1
        if mistakes == 0:                      # a full clean pass: done
            break
    return w, b

def predict(X, w, b):
    return np.where(X @ w + b > 0, 1, -1)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([-1, -1, -1, 1])                  # logical AND
w, b = train_perceptron(X, y)                  # w = [3, 2], b = -4
predict(X, w, b)                               # [-1, -1, -1, 1]
```

**The line to understand:** $$y\,(w \cdot x + b)$$ is positive exactly when the prediction and the label agree. The `<=` matters: we start at $$w = 0$$, where every score is 0, so with `<` it would never learn anything.

**With 0/1 labels** the same rule is written $$w \leftarrow w + \eta\,(y - \hat{y})\,x$$. The error is 0 when you're right and ±1 when you're wrong.

## With a library

```python
from sklearn.linear_model import Perceptron

clf = Perceptron(random_state=0).fit(X, y)
clf.coef_, clf.intercept_, clf.predict(X)
```

## When does it stop?

- **Separable data** (some line splits the classes): it's guaranteed to stop, after at most $$(R / \gamma)^2$$ mistakes. $$R$$ is the largest $$\lVert x \rVert$$ and $$\gamma$$ is the margin, the distance from the best line to the closest point (counting the bias as an extra input fixed to 1). Wider gap, fewer mistakes.
- **Not separable**: it never settles. Cap the epochs, and keep the best weights seen so far (the *pocket* algorithm) or average them.

**XOR** is the famous failure: no single line separates it. The fix is a hidden layer with a nonlinearity. But the step function has zero gradient almost everywhere, so you can't train that with backprop. Hence smooth [activation functions](/demos/activation-functions/).

## In one sentence

Predict with the sign of $$w \cdot x + b$$, and when you're wrong, add $$y\,x$$ to the weights.

## Quick-fire questions

<details markdown="1">
<summary>answers</summary>

- *Why do we need the bias?* Without it, the line has to go through the origin.
- *Does the learning rate matter?* Not when starting from zero: it just scales $$w$$ and $$b$$ together, and the sign doesn't change (up to floating-point rounding).
- *Perceptron vs logistic regression?* Same linear boundary. Logistic regression outputs a probability and learns from every point through the gradient. The perceptron only reacts to mistakes.
- *Perceptron vs SVM?* The perceptron stops at any line that works. The SVM looks for the one with the widest margin.
- *What loss is it minimising?* $$\max(0,\, -y\,(w \cdot x + b))$$, one point at a time (SGD).
- *Does the order of the points matter?* Yes, it can give a different final line. Shuffle each epoch.
- *Cost?* $$O(n \cdot d)$$ per epoch.

</details>
