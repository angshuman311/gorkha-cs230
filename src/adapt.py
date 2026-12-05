"""Damage estimators updated during a campaign."""

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from pykrige.ok import OrdinaryKriging
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
A = CFG["campaign_learning"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRETRAINED = PROCESSED / "trend_net.pt"


def trend_net(x_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(x_dim, A["trend_hidden"]), nn.Tanh(), nn.Linear(A["trend_hidden"], 1))


def pretrain_trend(area) -> None:
    """Train the small networks on the mean of the simulated maps: a sensible map before any survey."""
    maps = np.load(PROCESSED / "synthetic2_train.npy")
    target = torch.as_tensor(maps.mean(axis=0), dtype=torch.float32)
    x = torch.as_tensor(area.x, dtype=torch.float32)
    w = torch.as_tensor(area.n / area.n.mean(), dtype=torch.float32)
    states = []
    for m in range(A["trend_members"]):
        torch.manual_seed(CFG["seed"] + m)
        net = trend_net(x.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(1500):
            loss = (w * (torch.sigmoid(net(x).squeeze(-1)) - target) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        states.append(copy.deepcopy(net.state_dict()))
    torch.save({"states": states, "x_dim": x.shape[1], "fit_mse": float(loss)}, PRETRAINED)


class NeuralKriging:
    """Estimator 2: an average of small neural networks as the trend, plus ordinary kriging of the residuals."""

    def __init__(self, area, prior: np.ndarray):
        ck = torch.load(PRETRAINED, map_location="cpu")
        self.x = torch.as_tensor(area.x, dtype=torch.float32)
        self.n, self.xy = area.n, area.xy_km
        self.dist = cdist(area.xy_km, area.xy_km)
        self.init = ck["states"]
        self.nets = [trend_net(ck["x_dim"]) for _ in self.init]
        for net, s in zip(self.nets, self.init):
            net.load_state_dict(s)
        self.prior = np.asarray(prior, dtype="float64")
        self.params = self.prior.copy()
        self._trend()

    def _trend(self) -> None:
        with torch.no_grad():
            p = torch.stack([torch.sigmoid(net(self.x).squeeze(-1)) for net in self.nets]).numpy().astype("float64")
        self.trend, self.trend_var = p.mean(axis=0), p.var(axis=0)

    def fit(self, surveyed: np.ndarray, y: np.ndarray, seed: int = 0) -> None:
        """Train the networks again on the surveyed wards, each one from its pretrained weights.

        Two penalties hold the networks back: one keeps the weights near the pretrained weights, and
        one (L1 on the input weights) removes inputs that do not help. The penalties get weaker as the
        number of surveyed wards grows.
        """
        k = len(surveyed)
        if k < A["trend_fit_min_surveys"]:              # with few surveys the pretrained trend is better (tuned on simulated maps)
            return
        rng = np.random.default_rng(seed)
        xs = self.x[surveyed]
        ys = torch.as_tensor(y, dtype=torch.float32)
        ws = torch.as_tensor(self.n[surveyed] / self.n[surveyed].mean(), dtype=torch.float32)
        hold = A["penalty_scale"] / k
        for net, s0 in zip(self.nets, self.init):
            net.load_state_dict(s0)
            ref = [p.detach().clone() for p in net.parameters()]
            boot = torch.as_tensor(rng.integers(0, k, size=k))                 # bootstrap sample of the surveyed wards
            opt = torch.optim.Adam(net.parameters(), lr=A["trend_lr"])
            for _ in range(A["trend_steps"]):
                pred = torch.sigmoid(net(xs[boot]).squeeze(-1))
                loss = (ws[boot] * (pred - ys[boot]) ** 2).mean()
                loss = loss + hold * A["l2_to_pretrained"] * sum(((p - r) ** 2).sum() for p, r in zip(net.parameters(), ref))
                loss = loss + hold * A["l1_inputs"] * net[0].weight.abs().mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self._trend()

    def input_weights(self) -> np.ndarray:
        """Mean absolute weight of each input in the first layer (for the report on dropped inputs)."""
        return np.mean([net[0].weight.detach().abs().mean(dim=0).numpy() for net in self.nets], axis=0)

    def predict(self, surveyed: np.ndarray, y: np.ndarray) -> tuple:
        from kriging import variogram
        k = len(surveyed)
        if k == 0:
            return np.clip(self.trend, 0, 1), np.sqrt(self.prior[0] + self.prior[2] + self.trend_var)
        resid = y - self.trend[surveyed]
        if k >= CFG["gdif"]["min_surveys_for_variogram"]:
            try:
                ok = OrdinaryKriging(self.xy[surveyed, 0], self.xy[surveyed, 1], resid, variogram_model="exponential", nlags=6)
                self.params = np.asarray(ok.variogram_model_parameters, dtype="float64")
            except Exception:
                pass
        g = -variogram(self.dist[np.ix_(surveyed, surveyed)], self.params)
        np.fill_diagonal(g, 0.0)
        a = np.zeros((k + 1, k + 1))
        a[:k, :k] = g
        a[k, :k] = a[:k, k] = 1.0
        b = np.ones((len(self.n), k + 1))
        b[:, :k] = -variogram(self.dist[:, surveyed], self.params)
        b[:, :k][self.dist[:, surveyed] <= 1e-10] = 0.0
        w = np.linalg.solve(a, b.T).T
        mean = np.clip(self.trend + w[:, :k] @ resid, 0.0, 1.0)
        std = np.sqrt(np.maximum(-(w * b).sum(axis=1), 0.0) + self.trend_var)
        mean[surveyed], std[surveyed] = y, 0.0
        return mean, std


def finetune_tnp(model, area, surveyed: np.ndarray, y_all: np.ndarray, seed: int):
    """Train a copy of the transformer on the surveyed wards: predict a part of them from the other part."""
    from tnp import weighted_nll
    k = len(surveyed)
    if k < A["min_surveys"]:
        return model
    new = copy.deepcopy(model)
    for p in new.parameters():
        p.requires_grad_(True)
    new.train()
    opt = torch.optim.Adam(new.parameters(), lr=A["tnp_lr"])
    rng = np.random.default_rng(seed)
    n = len(area.n)
    x = torch.as_tensor(np.broadcast_to(area.x, (A["tnp_batch"], n, area.x.shape[1])).copy(), device=DEVICE)
    yt = torch.as_tensor(np.broadcast_to(y_all.astype("float32"), (A["tnp_batch"], n)).copy(), device=DEVICE)
    wt = torch.as_tensor(np.broadcast_to(area.n.astype("float32"), (A["tnp_batch"], n)).copy(), device=DEVICE)
    valid = torch.ones((A["tnp_batch"], n), dtype=torch.bool, device=DEVICE)
    for _ in range(A["tnp_steps"]):
        ctx = np.zeros((A["tnp_batch"], n), dtype=bool)
        tgt = np.zeros((A["tnp_batch"], n), dtype=bool)
        for i in range(A["tnp_batch"]):
            m = rng.integers(max(1, k // 2), k)                      # 50% to almost all of the surveyed wards as context
            pick = rng.permutation(surveyed)
            ctx[i, pick[:m]] = True
            tgt[i, pick[m:]] = True
        ctx_t = torch.as_tensor(ctx, device=DEVICE)
        mean, std = new(x, yt, ctx_t, valid)
        loss = weighted_nll(mean, std, yt, wt, torch.as_tensor(tgt, device=DEVICE)).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(new.parameters(), 1.0)
        opt.step()
    new.eval()
    for p in new.parameters():
        p.requires_grad_(False)
    return new


def tnp_predict(model, area, surveyed: np.ndarray, y_all: np.ndarray) -> tuple:
    import tnp
    mask = np.zeros((1, len(area.n)), dtype=bool)
    mask[0, surveyed] = True
    mean, std = tnp.predict(model, area.x[np.newaxis], (y_all * mask[0])[np.newaxis].astype("float32"), mask, np.ones_like(mask))
    return mean[0], std[0]


class CampaignLearner:
    """The two estimators of one campaign, their training during the campaign, and the selection between them."""

    def __init__(self, area, tnp_model, prior: np.ndarray, factor: float, seed: int):
        self.area, self.tnp, self.nk = area, tnp_model, NeuralKriging(area, prior)
        self.factor, self.seed = factor, seed
        self.choice = "TNP"
        self.next_update = float(A["update_hours"])
        self.log = []

    def predict(self, surveyed: np.ndarray, y_all: np.ndarray) -> tuple:
        if self.choice == "TNP":
            return tnp_predict(self.tnp, self.area, surveyed, y_all)
        return self.nk.predict(surveyed, y_all[surveyed])

    def maybe_update(self, hour: float, surveyed: np.ndarray, y_all: np.ndarray) -> bool:
        """At an update moment: train the two estimators again and select the better one on held-back surveyed wards."""
        if hour + 1e-9 < self.next_update or len(surveyed) < A["min_surveys"]:
            return False
        from multi import house_error
        while self.next_update <= hour + 1e-9:
            self.next_update += float(A["update_hours"])
        rng = np.random.default_rng([self.seed, len(surveyed)])
        pick = rng.permutation(surveyed)
        n_hold = max(3, int(A["holdout_share"] * len(pick)))
        hold, fit = pick[:n_hold], pick[n_hold:]
        open_h = np.zeros(len(self.area.n), dtype=bool)
        open_h[hold] = True
        # Selection: each estimator learns from the other surveyed wards and predicts the held-back wards.
        t_try = finetune_tnp(self.tnp, self.area, fit, y_all, self.seed)
        m, s = tnp_predict(t_try, self.area, fit, y_all)
        e_tnp = float(house_error(y_all, m, s, self.area.n_score, open_h, self.factor))
        self.nk.fit(fit, y_all[fit], self.seed)
        m, s = self.nk.predict(fit, y_all[fit])
        e_nk = float(house_error(y_all, m, s, self.area.n_score, open_h, self.factor))
        self.choice = "TNP" if e_tnp <= e_nk else "Neural kriging"
        # Then the two estimators learn from all surveyed wards.
        self.tnp = finetune_tnp(self.tnp, self.area, surveyed, y_all, self.seed + 1)
        self.nk.fit(surveyed, y_all[surveyed], self.seed + 1)
        self.log.append({"hour": hour, "surveyed": len(surveyed), "held_back": n_hold, "error_tnp": e_tnp, "error_nk": e_nk,
                         "choice": self.choice})
        return True
