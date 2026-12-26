"""A small convolutional neural network implemented from scratch in NumPy.

Layers: Conv2D (im2col) -> ReLU -> MaxPool2D -> Conv2D -> ReLU ->
MaxPool2D -> Flatten -> Dense -> ReLU -> Dense -> Softmax.
Loss: cross-entropy. Optimiser: Adam. No deep-learning framework.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- layers
class Conv2D:
    """2D convolution, stride 1, zero padding, via im2col."""

    def __init__(self, n_filters, kernel, in_channels, rng, pad=1):
        scale = np.sqrt(2.0 / (kernel * kernel * in_channels))
        self.W = rng.normal(0, scale,
                            (n_filters, kernel, kernel, in_channels)
                            ).astype(np.float64)
        self.b = np.zeros(n_filters)
        self.pad = pad
        self.kernel = kernel

    def _im2col(self, X):
        n, h, w, c = X.shape
        k = self.kernel
        Xp = np.pad(X, ((0, 0), (self.pad, self.pad),
                        (self.pad, self.pad), (0, 0)))
        cols = np.empty((n, h, w, k, k, c))
        for i in range(k):
            for j in range(k):
                cols[:, :, :, i, j, :] = Xp[:, i:i + h, j:j + w, :]
        return cols.reshape(n * h * w, k * k * c)

    def forward(self, X):
        self.X_shape = X.shape
        n, h, w, _ = X.shape
        self.cols = self._im2col(X)
        wcol = self.W.reshape(self.W.shape[0], -1).T  # (k*k*c, F)
        out = self.cols @ wcol + self.b
        return out.reshape(n, h, w, self.W.shape[0])

    def backward(self, dout):
        n, h, w, f = dout.shape
        dout2 = dout.reshape(n * h * w, f)
        wcol = self.W.reshape(f, -1).T
        self.dW = (self.cols.T @ dout2).T.reshape(self.W.shape)
        self.db = dout2.sum(axis=0)
        dcols = (dout2 @ wcol.T).reshape(n, h, w, self.kernel,
                                         self.kernel, self.X_shape[3])
        dXp = np.zeros((n, h + 2 * self.pad, w + 2 * self.pad,
                        self.X_shape[3]))
        k = self.kernel
        for i in range(k):
            for j in range(k):
                dXp[:, i:i + h, j:j + w, :] += dcols[:, :, :, i, j, :]
        p = self.pad
        return dXp[:, p:p + h, p:p + w, :] if p else dXp


class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dout):
        return dout * self.mask


class MaxPool2D:
    """2x2 max pooling, stride 2."""

    def forward(self, X):
        n, h, w, c = X.shape
        self.X_shape = X.shape
        X_reshaped = X.reshape(n, h // 2, 2, w // 2, 2, c)
        self.argmax = X_reshaped.max(axis=(2, 4), keepdims=True)
        out = self.argmax[:, :, 0, :, 0, :]
        self.mask = (X_reshaped == self.argmax)
        return out

    def backward(self, dout):
        n, h, w, c = self.X_shape
        d = np.zeros((n, h // 2, 2, w // 2, 2, c))
        d[:] = dout[:, :, None, :, None, :] / np.maximum(
            self.mask.sum(axis=(2, 4), keepdims=True), 1)
        return (d * self.mask).reshape(self.X_shape)


class Dense:
    def __init__(self, in_features, out_features, rng):
        scale = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0, scale, (in_features, out_features))
        self.b = np.zeros(out_features)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dout):
        self.dW = self.X.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------- model
class SimpleCNN:
    """32x32x1 -> Conv(8) -> Pool -> Conv(16) -> Pool -> Dense(64) -> 4."""

    def __init__(self, n_classes=4, seed=0):
        rng = np.random.default_rng(seed)
        self.conv1 = Conv2D(8, 3, 1, rng)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D()
        self.conv2 = Conv2D(16, 3, 8, rng)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D()
        self.fc1 = Dense(8 * 8 * 16, 64, rng)
        self.relu3 = ReLU()
        self.fc2 = Dense(64, n_classes, rng)
        self.n_classes = n_classes
        self._adam_state = {}
        self._adam_t = 0

    # -- parameter plumbing -------------------------------------------
    def _params(self):
        return [("conv1.W", self.conv1.W), ("conv1.b", self.conv1.b),
                ("conv2.W", self.conv2.W), ("conv2.b", self.conv2.b),
                ("fc1.W", self.fc1.W), ("fc1.b", self.fc1.b),
                ("fc2.W", self.fc2.W), ("fc2.b", self.fc2.b)]

    def _grads(self):
        return [self.conv1.dW, self.conv1.db, self.conv2.dW, self.conv2.db,
                self.fc1.dW, self.fc1.db, self.fc2.dW, self.fc2.db]

    # -- forward / backward -------------------------------------------
    def forward(self, X):
        x = self.pool1.forward(self.relu1.forward(self.conv1.forward(X)))
        x = self.pool2.forward(self.relu2.forward(self.conv2.forward(x)))
        self.flat_shape = x.shape
        x = x.reshape(len(X), -1)
        x = self.relu3.forward(self.fc1.forward(x))
        return self.fc2.forward(x)  # logits

    def loss_and_backward(self, X, y):
        logits = self.forward(X)
        probs = softmax(logits)
        n = len(y)
        loss = -np.log(np.maximum(probs[np.arange(n), y], 1e-12)).mean()
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        d = self.fc2.backward(dlogits)
        d = self.fc1.backward(self.relu3.backward(d))
        d = d.reshape(self.flat_shape)
        d = self.conv2.backward(self.relu2.backward(
            self.pool2.backward(d)))
        self.conv1.backward(self.relu1.backward(self.pool1.backward(d)))
        return float(loss)

    def predict_proba(self, X):
        return softmax(self.forward(X))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    # -- training ------------------------------------------------------
    def _adam_step(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self._adam_t += 1
        for (name, param), grad in zip(self._params(), self._grads()):
            state = self._adam_state.setdefault(
                name, {"m": np.zeros_like(param), "v": np.zeros_like(param)})
            state["m"] = beta1 * state["m"] + (1 - beta1) * grad
            state["v"] = beta2 * state["v"] + (1 - beta2) * grad ** 2
            m_hat = state["m"] / (1 - beta1 ** self._adam_t)
            v_hat = state["v"] / (1 - beta2 ** self._adam_t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X, y, epochs=12, batch_size=32, lr=0.001, seed=1,
            X_val=None, y_val=None, verbose=False):
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            epoch_loss, seen = 0.0, 0
            for start in range(0, len(y), batch_size):
                idx = order[start:start + batch_size]
                loss = self.loss_and_backward(X[idx], y[idx])
                self._adam_step(lr=lr)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            entry = {"epoch": epoch + 1, "loss": epoch_loss / seen}
            if X_val is not None:
                entry["val_accuracy"] = float(
                    (self.predict(X_val) == y_val).mean())
            history.append(entry)
            if verbose:
                msg = f"epoch {entry['epoch']:2d}  loss {entry['loss']:.4f}"
                if "val_accuracy" in entry:
                    msg += f"  val_acc {entry['val_accuracy']:.3f}"
                print(msg)
        return history

    # -- persistence ---------------------------------------------------
    def save(self, path):
        np.savez(path, **{name: p for name, p in self._params()})

    @classmethod
    def load(cls, path, n_classes=4):
        model = cls(n_classes=n_classes)
        data = np.load(path)
        for name, param in model._params():
            param[...] = data[name]
        return model
