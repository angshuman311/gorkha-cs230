"""World object with the map model for sample surveys."""
from __future__ import annotations

import math

import world3_setup as W3

P = W3.planner()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tnp  # noqa: E402
import world2_rule as R2  # noqa: E402
import world3_tnp_noise as TN  # noqa: E402

GPU_STEP = 64                       # width step of the attention table on a GPU (memory blocks are used again)
CPU_STEP = 16                       # width step on the CPU


def sample_precision(houses, sample) -> np.ndarray:
    """The input channel `prec` of a surveyed ward with the sample `sample` of its `houses`. Shape (N,), float32.

    The value is sqrt((n - m) / (n - 1)) / sqrt(m). It is 0 for an exact survey (m >= n)."""
    houses = np.asarray(houses, dtype="float64")
    sample = np.asarray(sample, dtype="float64")
    return TN.precision(sample, houses, np.ones(houses.shape, dtype=bool))


class World(R2.World2):
    """world2_rule.World2 with the map model for sample surveys (tnp_full_v3n.pt).

    World(theta) loads the model. World(theta, like=world) makes a second object that shares the model, the
    area and each cache of `world`."""

    def __init__(self, theta: dict = None, like=None, **kw):
        if like is not None:
            if not isinstance(like, World):
                raise SystemExit("STOP. world3_model.World(like=...) needs an object of world3_model.World")
            super().__init__(theta, like=like, **kw)
            return
        super().__init__(theta, **kw)
        if getattr(self.area, "w3", False) is not True:
            raise SystemExit("STOP. the area is not the area of the third world (world3_setup must start the process)")
        model = TN.load_model(W3.MAP_MODEL_FILE).to(self.device)
        if not isinstance(model, TN.TNPNoise):
            raise SystemExit(f"STOP. {W3.MAP_MODEL_FILE} is not a model of the class TNPNoise")
        self.model = model
        self.map_model_file = W3.MAP_MODEL_FILE
        self.prec_open = float(TN.PREC_UNSURVEYED)
        self.set_sample(self.area.n, getattr(self.area, "sample", None))

    def set_sample(self, houses, sample=None) -> None:
        """Set the sample size of each ward. None gives m = min(20, houses) (rule S2, orders fix 8).

        The campaign code does not call this function. A test calls it with other house counts."""
        houses = np.asarray(houses, dtype="float64")
        sample = W3.sample_size(houses) if sample is None else np.asarray(sample, dtype="int64")
        assert houses.shape == (self.n,) and sample.shape == (self.n,) and (sample >= 1).all()
        self.sample_np = sample.copy()
        self.sample_houses = houses.copy()
        prec = sample_precision(houses, np.minimum(sample, houses))
        self.prec_known = torch.as_tensor(prec, dtype=torch.float32, device=self.device)      # (N,)
        self.exact_ward = self.prec_known <= 0.0                                              # (N,) m = houses

    # ----- map model -----

    def _tokens(self, y_obs: torch.Tensor, known: torch.Tensor) -> tuple:
        """The clean inputs of the model. Returns (y, known, prec). A value of y_obs on a ward that is not
        known becomes 0, so the result does not depend on it."""
        known = torch.as_tensor(known, device=self.device).bool()
        y = torch.as_tensor(y_obs, device=self.device).to(torch.float32)
        assert y.shape == known.shape and y.ndim == 2 and y.shape[1] == self.n
        y = torch.where(known, y, torch.zeros_like(y))
        prec = torch.where(known, self.prec_known.expand_as(y), torch.full_like(y, self.prec_open))
        return y, known, prec

    @torch.no_grad()
    def belief_reference(self, y_obs: torch.Tensor, known: torch.Tensor) -> tuple:
        """The estimate with the plain forward pass of TNPNoise. As world3_tnp_noise.NoiseBelief.belief."""
        y, known, prec = self._tokens(y_obs, known)
        mean, std = self.model(self.x.unsqueeze(0).expand(len(y), -1, -1), y, known, torch.ones_like(known), prec)
        exact = known & self.exact_ward
        return torch.where(exact, y, mean), torch.where(exact, torch.zeros_like(std), std)

    @torch.no_grad()
    def belief(self, y_obs: torch.Tensor, known: torch.Tensor) -> tuple:
        """The same estimate as belief_reference() with less work. The same weights and the same mathematics.

        This is the fast path of planner.World.belief with the input channel `prec`. The function gathers the
        surveyed wards of each map first. The attention table then has (count of surveyed wards) columns."""
        model = self.model
        y, known, prec = self._tokens(y_obs, known)
        b, n = known.shape
        flag = known.to(torch.float32)
        token = torch.cat([self.x.unsqueeze(0).expand(b, -1, -1), y.unsqueeze(-1), flag.unsqueeze(-1),
                           prec.unsqueeze(-1)], -1)
        h = model.embed(token)
        count = known.sum(1)
        m = int(count.max()) if b else 0
        step = GPU_STEP if h.is_cuda else CPU_STEP
        m = min(n, step * ((m + step - 1) // step))
        if m > 0:
            order = torch.argsort(known.int(), dim=1, descending=True, stable=True)[:, :m]     # the surveyed wards first
            valid = (torch.arange(m, device=known.device)[None] < count[:, None])[:, None, None, :]   # (B, 1, 1, m)
        for layer in model.layers:
            att = layer.attention
            d = h.shape[-1]
            heads, hd = att.heads, d // att.heads
            if m > 0:
                qkv = att.qkv(h).view(b, n, 3, heads, hd)
                q = qkv[:, :, 0].permute(0, 2, 1, 3)                                           # (B, heads, N, hd)
                kv = qkv[:, :, 1:].gather(1, order[:, :, None, None, None].expand(-1, -1, 2, heads, hd))
                k, v = kv[:, :, 0].permute(0, 2, 1, 3), kv[:, :, 1].permute(0, 2, 1, 3)         # (B, heads, m, hd)
                score = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
                attn = torch.nan_to_num(torch.softmax(score.masked_fill(~valid, float("-inf")), dim=-1), nan=0.0)
                a = att.out((attn @ v).transpose(1, 2).reshape(b, n, d))
            else:
                a = att.out.bias.expand(b, n, d)                                               # no surveyed ward
            h = layer.norm1(h + a)
            h = layer.norm2(h + layer.ff(h))
        out = model.head(h)
        mean, std = torch.sigmoid(out[..., 0]), F.softplus(out[..., 1]) + tnp.T["sigma_min"]
        exact = known & self.exact_ward
        return torch.where(exact, y, mean), torch.where(exact, torch.zeros_like(std), std)

    def belief_np(self, y_obs, known, chunk: int = 64) -> tuple:
        """belief() for numpy arrays. Returns (mean, std) as float64 arrays (B, N)."""
        y_obs, known = np.asarray(y_obs), np.asarray(known, dtype=bool)
        mean, std = np.zeros(known.shape), np.zeros(known.shape)
        for s in range(0, len(known), int(chunk)):
            e = slice(s, s + int(chunk))
            a, c = self.belief(torch.as_tensor(np.where(known[e], y_obs[e], 0.0), dtype=torch.float32),
                               torch.as_tensor(known[e]))
            mean[e], std[e] = a.cpu().numpy(), c.cpu().numpy()
        return mean, std
