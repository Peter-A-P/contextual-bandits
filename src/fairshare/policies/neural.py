"""Neural-linear Thompson sampling (Riquelme, Tucker and Snoek, 2018), on CPU.

A small network learns a representation of the context; a Bayesian linear head per action
on that representation supplies the posterior, sampled as in linear Thompson sampling. The
network is retrained on everything seen so far at rounds that double (``first_fit``, then
twice that, and so on), and after each retraining the head is rebuilt from the whole history
in the new representation, so the posterior always matches the features it is applied to.
Before the first fit the representation is the raw context.

Every source of randomness is seeded, and torch runs on one thread so that a seed gives the
same decisions on any machine.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from fairshare.ope.feedback import Float
from fairshare.policies.base import Decision, draw, sampled_argmax_distribution
from fairshare.policies.linear import RidgeArms
from fairshare.policies.thompson import check_draws


class NeuralLinearThompson:
    """Thompson sampling on a linear head over a learned representation."""

    def __init__(
        self,
        n_actions: int,
        n_features: int,
        *,
        v: float,
        seed: int,
        hidden: tuple[int, ...] = (32, 16),
        first_fit: int = 500,
        epochs: int = 20,
        batch_size: int = 256,
        learning_rate: float = 1e-2,
        n_draws: int = 256,
        ridge: float = 1.0,
    ) -> None:
        """A neural-linear policy; ``hidden`` ends with the representation's width."""
        check_draws(n_draws)
        if v <= 0:
            msg = f"v must be positive, got {v}"
            raise ValueError(msg)
        torch.set_num_threads(1)
        self.n_actions = n_actions
        self.n_features = n_features
        self.v = v
        self.n_draws = n_draws
        self.ridge = ridge
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.next_fit = first_fit
        self.fits = 0
        self._rng = np.random.default_rng(seed)
        self._torch = torch.Generator().manual_seed(seed)
        # The initial weights come from the seed, without touching torch's global generator.
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            layers: list[nn.Module] = []
            width = n_features
            for h in hidden:
                layers += [nn.Linear(width, h), nn.ReLU()]
                width = h
            self.body = nn.Sequential(*layers).double()
            self.train_head = nn.Linear(width, n_actions).double()
        self.width = width
        self.head = RidgeArms(n_actions, n_features, ridge)
        self._x: list[Float] = []
        self._a: list[int] = []
        self._r: list[float] = []

    def _represent(self, x: Float) -> Float:
        if self.fits == 0:
            return np.asarray(x, dtype=np.float64).ravel()
        with torch.no_grad():
            z = self.body(torch.from_numpy(np.asarray(x, dtype=np.float64).reshape(1, -1)))
        return np.asarray(z.numpy()[0], dtype=np.float64)

    def act(self, context: Float) -> Decision:
        """Sample each action's score from the head's posterior at the representation."""
        z = self.head.features(self._represent(context))
        mean = self.head.mean(z)
        sd = self.v * np.sqrt(self.head.variance(z))
        samples = mean + sd * self._rng.standard_normal((self.n_draws, self.n_actions))
        return draw(sampled_argmax_distribution(samples), self._rng)

    def update(self, context: Float, action: int, reward: float) -> None:
        """Record, update the head, and retrain the network when a fit is due."""
        x = np.asarray(context, dtype=np.float64).ravel()
        self._x.append(x)
        self._a.append(action)
        self._r.append(reward)
        self.head.update(self.head.features(self._represent(x)), action, reward)
        if len(self._x) >= self.next_fit:
            self._fit()
            self.next_fit *= 2

    def _fit(self) -> None:
        x = torch.from_numpy(np.vstack(self._x))
        a = torch.tensor(self._a, dtype=torch.int64)
        r = torch.tensor(self._r, dtype=torch.float64)
        params = list(self.body.parameters()) + list(self.train_head.parameters())
        optimiser = torch.optim.Adam(params, lr=self.learning_rate)
        n = x.shape[0]
        for _ in range(self.epochs):
            order = torch.randperm(n, generator=self._torch)
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                predicted = self.train_head(self.body(x[idx])).gather(1, a[idx, None])[:, 0]
                loss = torch.mean((predicted - r[idx]) ** 2)
                optimiser.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                optimiser.step()
        self.fits += 1
        with torch.no_grad():
            z = self.body(x).numpy()
        self.head = RidgeArms(self.n_actions, self.width, self.ridge)
        for zi, ai, ri in zip(z, self._a, self._r, strict=True):
            self.head.update(self.head.features(zi), ai, ri)
