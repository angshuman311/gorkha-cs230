"""The campaign loop."""
from __future__ import annotations

import time

import numpy as np
import torch

import greedy as GR
import score as SC

EPS = 1e-9
START, SURVEY_END, MISSED_BLOCK = "start", "survey end", "missed block"
WAIT_END, OTHER = "end of a wait", "other"
CAUSES = (START, SURVEY_END, MISSED_BLOCK)        # the causes of rule C4
ALL_CAUSES = CAUSES + (WAIT_END, OTHER)
EVENT_FREE, EVENT_BLOCK = 0, 2                    # the values of the key event of the quote
WHY_WAIT = 3                                      # the value of env.why() for a team that ends a wait (campaign)


def cause_of(env, Q: dict, rows: np.ndarray, first: np.ndarray) -> list:
    """The cause of the decision of the deciding team in the campaigns `rows`. A list of names."""
    event = np.asarray(Q["event"]) if "event" in Q else np.zeros(env.b, dtype="int64")
    why = np.asarray(env.why()) if hasattr(env, "why") else None
    n = env.done_at.shape[1]
    out = []
    for i in rows:
        k = int(env.team[i])
        pos, now = int(env.pos[i, k]), float(env.now[i])
        if int(event[i]) == EVENT_BLOCK:
            out.append(MISSED_BLOCK)
        elif first[i, k] and now <= EPS:
            out.append(START)
        elif pos < n and abs(float(env.done_at[i, pos]) - now) <= 1e-6:
            out.append(SURVEY_END)
        elif why is not None and int(why[i]) == WHY_WAIT:
            out.append(WAIT_END)
        else:
            out.append(OTHER)
    return out


@torch.no_grad()
def run(world, env, policy, info, greedy: bool = True, stop_hour: float = None, hook=None, max_steps: int = None,
        store=None, keep: bool = False, state: dict = None) -> dict:
    """Run the campaigns of `env` with the policy. Returns a dictionary."""
    GR.check_campaign(env)
    dev, b, n = world.device, env.b, world.n
    if info is None or not hasattr(info, "model_input"):
        raise SystemExit("STOP. the loop of the campaign world needs a surveys.Info")
    if state is None:
        mean, std = torch.zeros(b, n, device=dev), torch.zeros(b, n, device=dev)
        have = np.zeros((b, n), dtype=bool)                # the surveyed wards of the estimate of each campaign
        valid = np.zeros(b, dtype=bool)                    # the campaign has an estimate
        store = SC.Store(b) if store is None else store
        lists = [[] for _ in range(b)]
        first = np.ones((b, env.K), dtype=bool)
        decisions, passes, flights = np.zeros(b, dtype="int64"), np.zeros(b, dtype="int64"), np.zeros(b, dtype="int64")
        causes = {name: np.zeros(b, dtype="int64") for name in ALL_CAUSES}
        timing = {"map model": 0.0, "inputs": 0.0, "policy": 0.0, "step": 0.0, "belief_calls": 0}
        step, records = 0, []
    else:
        mean, std, have, valid = state["mean"], state["std"], state["have"], state["valid"]
        store, lists, first = state["store"], state["lists"], state["first"]
        decisions, passes, flights, causes = state["decisions"], state["passes"], state["flights"], state["causes"]
        timing, step, records = state["timing"], state["steps"], state.get("records", [])
    known = have.copy()
    steps_now = 0

    def tick(part, t0):
        timing[part] += time.perf_counter() - t0

    while env.live.any():
        live = env.live.copy()
        go = live.copy() if stop_hour is None else live & (env.now < stop_hour - EPS)
        if not go.any() or (max_steps is not None and steps_now >= max_steps):
            break
        t0 = time.perf_counter()
        now = np.where(np.isfinite(env.now), env.now, env.T).astype("float64")
        y_in, known = info.model_input(now, env.done_at)   # sample shares of the surveyed wards, 0 on the others
        need = live & (~valid | (known != have).any(axis=1))
        if need.any():
            rows = np.nonzero(need)[0]
            idx = torch.as_tensor(rows, device=dev)
            m1, s1 = world.belief(torch.as_tensor(y_in[rows], dtype=torch.float32, device=dev),
                                  torch.as_tensor(known[rows], device=dev))
            mean[idx], std[idx] = m1, s1
            store.add(now[rows], known[rows], m1, s1, rows)
            have[rows], valid[rows] = known[rows], True
            passes[rows] += 1
            timing["belief_calls"] += 1
        rev = torch.as_tensor(known, device=dev)
        units_rev = world.units(env, ~known)
        tick("map model", t0)
        t0 = time.perf_counter()
        view = info.view(now, env.done_at)
        world.set_view(view, now.copy())
        obs, full = world.observe(env, mean, std, rev, units_rev)
        tick("inputs", t0)
        t0 = time.perf_counter()
        act = policy.act(world, obs, full, greedy)
        ward, transport = act["ward"].cpu().numpy().copy(), act["transport"].cpu().numpy().copy()
        tick("policy", t0)
        Q = full.get("Q_world", full["Q"])                 # the quote of the campaign
        r_go = np.nonzero(go)[0]
        if not Q["ok"][r_go, transport[r_go], ward[r_go]].all():
            raise RuntimeError("a decision asks for a ward and a transport that the world does not permit")
        if (transport[r_go] > 1).any():
            raise RuntimeError("a decision asks for a join. the campaign world has no shared flight (rule H2)")
        cause = cause_of(env, Q, r_go, first)
        if hook is not None:
            hook({"env": env, "step": step, "now": now, "known": known, "mean": mean, "std": std, "view": view,
                  "obs": obs, "full": full, "act": act, "ward": ward, "transport": transport, "go": go, "rev": rev,
                  "units_rev": units_rev, "cause": cause, "need": need, "y_in": y_in})
        t0 = time.perf_counter()
        team, hour = env.team.copy(), env.now.copy()
        if keep:
            import policy_net as WP
            il = torch.as_tensor(r_go, device=dev)
            rec = WP.batch_of(obs, act, il)
            rec["wdyn"], rec["qfeat"] = rec["wdyn"].half(), rec["qfeat"].half()
            rec.update({"row": il, "step": torch.full((len(il),), step, dtype=torch.long, device=dev),
                        "hour": torch.as_tensor(hour[r_go], dtype=torch.float32, device=dev),
                        "team": torch.as_tensor(team[r_go], dtype=torch.long, device=dev)})
            records.append(rec)
        ends = np.asarray(Q["W"])[r_go, transport[r_go], ward[r_go]] + np.asarray(world.area.survey)[ward[r_go]]
        env.live = go                                      # a campaign at or after stop_hour does not step
        env.step(ward, transport)                          # the step selects the next team and sets env.live again
        for i, name, end in zip(r_go, cause, ends):
            lists[i].append((float(hour[i]), int(team[i]), int(ward[i]), int(transport[i]), name, float(end)))
            causes[name][i] += 1
            first[i, team[i]] = False
        decisions += go
        flights[r_go] += transport[r_go] == 1
        tick("step", t0)
        step += 1
        steps_now += 1
    if not env.live.any() and hasattr(env, "finish"):
        env.finish()                                       # a campaign with no team that decides has no open event
    out = {"env": env, "store": store, "lists": lists, "decisions": decisions, "causes": causes, "flights": flights,
           "passes": passes, "steps": step, "timing": timing, "mean": mean, "std": std, "known": have.copy(),
           "have": have, "valid": valid, "first": first}
    if keep:
        out["records"] = records
    return out


def decision_rewards(out: dict, reward) -> list:
    """The reward of each decision of run(), from the reward of each ward (score.rewards_of, key reward)."""
    reward = np.asarray(reward, dtype="float64")
    res = []
    for i, rows in enumerate(out["lists"]):
        r = np.zeros(len(rows))
        last = {}
        for d, item in enumerate(rows):
            last[item[2]] = d
        for w, d in last.items():
            r[d] = reward[i, w]
        res.append(r)
    return res




