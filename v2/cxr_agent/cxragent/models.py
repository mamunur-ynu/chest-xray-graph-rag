"""Linear models on frozen image features."""
import numpy as np
import torch


def unit(x):
    """Each row gets length 1."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit_linear(X, Y, l2, max_iter=300):
    """One logistic regression per column of Y. Same loss as scikit-learn with C = 1 / (2 * l2)."""
    X, Y = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), torch.from_numpy(np.array(Y, dtype=np.float32))
    W = torch.zeros(X.shape[1], Y.shape[1], requires_grad=True)
    b = torch.zeros(Y.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, line_search_fn="strong_wolfe", tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ W + b, Y, reduction="sum") / len(X)
        loss = loss + l2 / len(X) * W.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


class Head:
    """A linear model plus the feature scaling and score scaling learned on training images."""

    def __init__(self, W, b, centre=None, scale=1.0):
        self.W, self.b, self.centre, self.scale = W, b, centre, float(scale)
        self.mean = self.std = None

    def raw(self, features):
        z = unit(features)
        if self.centre is not None:
            z = (z - self.centre) / self.scale
        return z @ self.W + self.b

    def set_reference(self, train_features):
        s = self.raw(train_features)
        self.mean, self.std = s.mean(0), s.std(0)
        return self

    def standard(self, features):
        return (self.raw(features) - self.mean) / self.std


def fit_head(X, Y, l2, train_features, centred):
    """centred=False: unit features as they are (MedCLIP). centred=True: minus the training mean (RAD-DINO)."""
    if not centred:
        return Head(*fit_linear(unit(X), Y, l2)).set_reference(train_features)
    t = unit(train_features)
    centre = t.mean(0)
    scale = np.sqrt(((t - centre) ** 2).sum(1).mean())
    return Head(*fit_linear((unit(X) - centre) / scale, Y, l2), centre, scale).set_reference(train_features)
