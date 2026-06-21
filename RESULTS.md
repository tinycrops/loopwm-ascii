# Reference run — findings

One reference run on the ASCII falling-sand world. Model `d=128`, `μ=8`, 2000
training steps; matched fixed-depth-8 baseline, 1500 steps; ink-weight 6. Artifacts
in [`runs/`](runs/) (`reference_run.json`, `reference_samples.txt`,
`reference_checkpoint.pt`). The metric is **ink occupancy F1** on the predicted next
grid — raw cell accuracy is reported but is background-dominated and misleading
(see below).

> The honest bottom line: of LoopWM's claims, **parameter efficiency** and
> **difficulty-dependent depth scaling** reproduce cleanly at this small scale, and
> the **spectral stability** guarantee holds by construction. But the **learned
> adaptive exit gate did *not* emerge** — it failed to allocate depth by difficulty.

## 1. Parameter efficiency — ✅ clean positive

The looped (weight-shared) core matches an 8-layer **unshared** core at **8× fewer
core parameters** and equal quality:

| model | core params | SETTLE ink-F1 | meaning acc |
|---|---|---|---|
| **LoopWM** (shared block, looped) | **198,656** | **0.9312** | 1.000 |
| Fixed-depth-8 baseline (unshared) | 1,586,176 (**8.0×**) | 0.9316 | 1.000 |

Same predictive quality, one-eighth the dynamics-core parameters. This is the core
LoopWM efficiency claim, reproduced (modestly, at small scale).

## 2. Depth scaling — ✅ modest positive (the flagship test)

SETTLE ink-F1 as a function of inference loop count `T`, split by ground-truth CA
difficulty (settle-sweep terciles):

| difficulty | T=1 | T=2 | T=4 | T=6 | T=8 | T=16 | gain (T1→plateau) | plateaus at |
|---|---|---|---|---|---|---|---|---|
| easy (diff 10.5) | 0.908 | 0.923 | 0.934 | 0.934 | 0.934 | 0.933 | **+0.026** | T≈2–4 |
| med  (diff 12.5) | 0.890 | 0.911 | 0.927 | 0.929 | 0.929 | 0.929 | **+0.039** | T≈4–6 |
| hard (diff 14.3) | 0.875 | 0.906 | 0.927 | 0.930 | 0.933 | 0.932 | **+0.058** | T≈6–8 |

Three things all point the same way — *iterative latent depth scales with difficulty*:

1. **At a single loop (T=1), harder transitions are worse** (0.908 → 0.890 → 0.875),
   monotone in difficulty.
2. **Extra loops help harder transitions more** (gain +0.026 → +0.039 → +0.058).
3. **Harder transitions need more loops to plateau** (easy by T≈2, hard by T≈8).

The effect is real but small in absolute F1 — this is a tiny model on a small world,
not a scaling-law claim.

## 3. Spectral stability — ✅ holds by construction

`ρ(Ā) = 0.513 < 1` throughout training, and rolling the model's own predictions
forward 24 `TICK` steps grows the latent norm only **1.11×**. The contraction
guarantee does what it promises: long rollouts stay bounded with no clipping or
tuning.

## 4. Art + meaning from one latent — ✅ (with a caveat)

The shared looped latent decodes to both the next grid (**ink-F1 0.931**,
precision 0.889 / recall 0.978; exact per-cell glyph accuracy on ink cells 0.694)
and the sprite category (**meaning acc 1.000**). The sample renders
(`runs/reference_samples.txt`) show the model predicting a genuinely settled pile
(occupancy is excellent; exact glyph identities of individual grains are only ~69%,
and exact whole-grid match is ~0 — settling is chaotic at the single-grain level).

Caveat: only 3 coarse apehex categories survive the sprite box, so "meaning" is an
easy 3-way problem here (solved perfectly, hence uninformative). A richer label set
is the obvious next experiment.

## 5. Learned adaptive exit gate — ❌ negative

This is the one claim that did **not** reproduce. The exit gate, trained on a
convergence target, ended up running to near-max depth on everything
(**mean depth 15.3** of a 24 cap) and its chosen depth **anti-correlates** weakly
with true difficulty: **corr(depth, difficulty) = −0.25**.

So: the *benefit* of difficulty-proportional depth is real (§2), but the model did
**not** learn to *automatically* allocate it. The convergence-based gate signal was
too weak/uninformative here. Making adaptive depth actually emerge — e.g. a
ponder-cost (ACT) objective, or training the gate against held-out per-depth loss
rather than self-convergence — is the most interesting open thread.

## The metric trap (why ink-F1, not cell accuracy)

An earlier run without ink-weighting reported **88% "cell accuracy"** and looked
fine — but the predicted grids were **blank**. ~88% of cells are empty, so predicting
all-empty scores 88%. Both the loss and the naive metric were dominated by
background. Ink-weighted loss + occupancy F1 fixed it (and only then did the
depth-scaling structure appear). Reported here as a cautionary data point: on sparse
ASCII grids, headline cell accuracy is a trap.

## Reproduce

```bash
python loopwm/sprites.py && python loopwm/dataset.py
python loopwm/train.py --device cuda --d 128 --steps 2000 --baseline-steps 1500 \
    --bs 64 --mu 8 --ink-weight 6 --out-dir runs
# CPU: same command with --device cpu (≈10 min; smaller --d/--steps recommended)
```

Numbers will vary a little run-to-run (sprite-bank category yield depends on the
apehex download; difficulty terciles are recomputed per run).
