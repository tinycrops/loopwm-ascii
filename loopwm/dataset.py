from __future__ import annotations

"""
Precompute + cache a dataset of world transitions.

The falling-sand CA is a Python loop (intentionally: it is the ground-truth
"physics"), so we materialise a fixed set of transitions once and cache them.
Each record is (state, action, next_state, label, difficulty), with difficulty =
ground-truth CA sweep count -- the ruler for the adaptive-depth analysis.

Action mix is SETTLE-heavy (the variable-difficulty flagship) with the easy ops
(TICK / NUDGE / ERASE) for contrast.
"""

import os
from pathlib import Path

import numpy as np

from world import World, SETTLE, TICK, NUDGE_L, NUDGE_R, ERASE, N_ACTIONS

DATA_DIR = Path(os.environ.get("LOOPWM_DATA",
                               str(Path(__file__).resolve().parent.parent / "data")))

# action -> sampling weight
MIX = {SETTLE: 0.50, TICK: 0.15, NUDGE_L: 0.125, NUDGE_R: 0.125, ERASE: 0.10}


def build(n_train=6000, n_val=1500, seed=0, force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"transitions_{n_train}_{n_val}_s{seed}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}, list(z["label_names"])

    w = World(seed=seed)
    sp = w.spec()
    acts = np.array(list(MIX.keys()))
    probs = np.array(list(MIX.values()))
    probs = probs / probs.sum()

    def gen(n, rng):
        S = np.zeros((n, sp.H, sp.W), dtype=np.int16)
        Snx = np.zeros_like(S)
        A = np.zeros(n, dtype=np.int64)
        Y = np.zeros(n, dtype=np.int64)
        D = np.zeros(n, dtype=np.int64)
        for i in range(n):
            a = int(rng.choice(acts, p=probs))
            s, _, nx, label, diff = w.sample_transition(action=a, rich=True)
            S[i], Snx[i], A[i], Y[i], D[i] = s, nx, a, label, diff
        return S, Snx, A, Y, D

    w.rng = np.random.default_rng(seed)
    Str, Snxtr, Atr, Ytr, Dtr = gen(n_train, w.rng)
    w.rng = np.random.default_rng(seed + 999)
    Sva, Snxva, Ava, Yva, Dva = gen(n_val, w.rng)

    out = dict(
        S_train=Str, Snx_train=Snxtr, A_train=Atr, Y_train=Ytr, D_train=Dtr,
        S_val=Sva, Snx_val=Snxva, A_val=Ava, Y_val=Yva, D_val=Dva,
        H=sp.H, W=sp.W, vocab_size=sp.vocab_size, n_actions=sp.n_actions,
        n_labels=len(sp.label_names),
        label_names=np.asarray(sp.label_names, dtype=object),
    )
    np.savez_compressed(cache, **out)
    print(f"  cached {n_train}+{n_val} transitions -> {cache}")
    return out, sp.label_names


if __name__ == "__main__":
    d, names = build(
        n_train=int(os.environ.get("NTRAIN", "6000")),
        n_val=int(os.environ.get("NVAL", "1500")),
        force=bool(int(os.environ.get("FORCE", "0"))),
    )
    print("labels:", names)
    print("train", d["S_train"].shape, "val", d["S_val"].shape,
          "| vocab", int(d["vocab_size"]))
    Dtr = d["D_train"]
    Atr = d["A_train"]
    import collections
    print("action counts:", collections.Counter(Atr.tolist()))
    settle_d = Dtr[Atr == SETTLE]
    print(f"SETTLE difficulty: min {settle_d.min()} max {settle_d.max()} "
          f"mean {settle_d.mean():.1f}")
