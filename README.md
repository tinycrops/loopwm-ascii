# LoopWM-ASCII — a looped world model over ASCII art, for both *art* and *meaning*

A small, self-contained, from-scratch implementation of **Looped World Models**
(the looped/recurrent-depth-transformer-as-world-model idea, arXiv:2606.18208),
adapted to a domain where you can actually *test* its central claim: hand-drawn
ASCII art evolving under a falling-sand cellular automaton.

It is written in a deliberately **skeptical** style. The source paper makes large
claims (≈100× parameter efficiency, beating frontier LLMs) on a setup that doesn't
hold together. This repo keeps only the *mechanism* and measures what it actually
buys you on a task with **ground-truth difficulty**.

```bash
pip install -r requirements.txt
python loopwm/sprites.py        # build the labelled apehex sprite bank (downloads once)
python loopwm/dataset.py        # cache 6000+1500 world transitions
python loopwm/train.py --device cuda --out-dir runs   # train + evaluate (use --device cpu if no GPU)
```

Everything is tiny (a ~1M-param model trains in minutes on one GPU, or ~10 min on CPU).

---

## What LoopWM actually is

Stripped of marketing, LoopWM = three known ideas composed for world-modelling:

1. **A weight-shared transformer block iterated `T` times** as the dynamics core —
   *effective depth* (compute) is decoupled from *parameter count* (Universal
   Transformer / recurrent-depth).
2. **A spectrally-stable residual update** (Parcae):

   ```
   h^{t+1} = Ā ⊙ h^t  +  B̄ ⊙ e  +  R̄(h^t, e)
   Ā = exp(−Δ · exp(a)),   learnable a, Δ>0   ⟹   every Ā entry ∈ (0,1)
   ```

   The linear retention is a **strict contraction by construction**, so the
   recurrence (and long rollouts) can't blow up for *any* number of loops — no
   clipping, no tuning. (This is the S4/Mamba `A = −exp(·)` trick used as a
   stability guarantee.)
3. **Adaptive depth** — train with `T ~ Poisson(μ)` and truncated backprop; at
   inference a learned **exit gate** halts early on easy transitions and keeps
   looping on hard ones. Claim: *iterative latent depth scales to difficulty.*

We discard the source paper's scoreboard (a convolutional/Dreamer-style world
model in §3 cannot be the thing scored by BLEU/EM vs. LLMs in §4; ~40 result
tables are empty; the "Broader Impacts" section argues *for withholding results*).
We keep the mechanism and test claim #3 honestly.

## The world: ASCII falling sand (`loopwm/world.py`)

Claim #3 is only testable if difficulty is **known and variable**, so we build a
world where we control it:

- **State** = a 16×24 grid of glyph ids (`0` = empty). Grains carry the original
  hand-drawn character of the [apehex/ascii-art](https://huggingface.co/datasets/apehex/ascii-art)
  sprite they came from, so both the **art** (per-cell glyph) and the **meaning**
  (which sprite category) live on the canvas.
- **Dynamics** = a falling-sand cellular automaton. One CA *sweep* is a purely
  local rule. The flagship action `SETTLE` runs the CA to its fixpoint; the number
  of sweeps it takes (recorded as `difficulty`) depends on the configuration and
  **cannot be short-cut** as a single fixed translation — grains spread, stack and
  topple. To force genuinely non-rigid settling, each sprite drops onto an *uneven
  floor of scattered grains*. Other actions (`TICK`, `NUDGE_L/R`, `ERASE`) are the
  easy/trivial contrast cases.

This is the key design decision: a dense block falling as a unit is a rigid shift a
fixed-depth net learns in one shot, which would make the depth claim vacuous. Sand
on an uneven floor is irreducibly iterative.

## The model (`loopwm/model.py`)

```
grid ─encode─┐
action ──────┤
             ▼  Prelude (2 layers) ─LayerNorm─► e        (conditioning)
             ▼  loop T×, SHARED weights:  h ← Ā⊙h + B̄⊙e + R̄(h+e)   (spectral retention)
             ▼  Coda (2 layers)
              ├─► ArtHead     : per-cell next-glyph logits   (ASCII art)
              ├─► MeaningHead : pooled → sprite category      (meaning)
              └─► ExitGate    : per-loop halting probability  (adaptive depth)
```

- The latent is **spatial** (one token per cell, bidirectional attention) — a field,
  not a sequence.
- **One shared latent, two decoders** = "mastery over both meaning and ASCII art":
  the same refined `h` must roll the canvas forward *and* stay semantically
  decodable.
- The **exit gate is trained on a convergence target** (has the looped latent stopped
  moving? — a Pappone-style ‖Δh‖ signal), which is *independent of the CA difficulty*.
  So any measured depth↔difficulty correlation is **earned, not wired in**.
- **Matched baseline** (`FixedDepthWM`): identical encoder/heads but the core is `D`
  *unshared* layers applied once — the conventional fixed-depth world model. Isolates
  the effect of sharing + looping + spectral stability.

## Training (`loopwm/train.py`)

- `T ~ Poisson(μ)` per step; truncated BPTT window `⌈μ/2⌉`.
- **Ink-weighted** next-grid cross-entropy (grains upweighted vs. empty background —
  *essential*: without it the model collapses to predicting all-empty, which scores
  ~88% raw cell accuracy because the canvas is mostly empty) + meaning CE + exit-gate
  BCE.
- Spectral constraint is automatic; `ρ(Ā)` is logged (always < 1).

## Evaluations

Raw cell accuracy is reported but is misleading (background-dominated), so the honest
metric is **ink occupancy F1** (and glyph accuracy on ink cells):

1. **Ink F1 / precision / recall** of the predicted next grid.
2. **Depth scaling (flagship):** SETTLE ink-F1 vs. number of inference loops
   `T ∈ {1..16}`, split into easy/med/hard difficulty terciles — *does harder need
   more loops?*
3. **Parameter efficiency:** looped core params vs. matched fixed-depth baseline.
4. **Meaning accuracy:** sprite-category decoding from the shared latent.
5. **Adaptive depth:** correlation between the learned exit gate's chosen depth and
   ground-truth CA difficulty.
6. **Stability:** roll `TICK` 24× through the model's own predictions; the spectral
   constraint should keep the latent bounded.

## Results

Full findings in [`RESULTS.md`](RESULTS.md); reference artifacts in [`runs/`](runs/).
Bottom line from the reference run:

- ✅ **Parameter efficiency** — looped core (199k params) matches an unshared
  fixed-depth-8 core (1.59M, **8×**) at equal quality (SETTLE ink-F1 0.931 vs 0.932).
- ✅ **Depth scaling** — more loops help, and **help harder transitions more**
  (gain +0.026 easy → +0.058 hard); harder transitions need more loops to plateau.
- ✅ **Spectral stability** — ρ(Ā)=0.51, latent grows only 1.11× over a 24-step rollout.
- ❌ **Learned adaptive exit** — did *not* track difficulty (corr −0.25); ran near max
  depth. The depth *benefit* is real, but the automatic gate to exploit it didn't emerge.

## Repo layout

```
loopwm/
  sprites.py   labelled apehex sprite bank (downloads + caches)
  world.py     ASCII falling-sand world + ground-truth dynamics
  dataset.py   cached transition dataset
  model.py     LoopWM core (spectral looped block) + heads + fixed-depth baseline
  train.py     training + the honest evaluations
RESULTS.md     reference-run findings
```

## Honest caveats

- Only a few apehex categories survive the small sprite box, so the "meaning" axis is
  coarse; a richer label set is an obvious next step.
- The world is deterministic and fully observed — this isolates the depth/stability
  questions but is easier than a stochastic, partially-observed RL world.
- "Difficulty" here is CA settle-count: one clean ruler, but one specific notion.

## Attribution

Sprites: [apehex/ascii-art](https://huggingface.co/datasets/apehex/ascii-art)
(hand-drawn, CC). Method inspiration: Looped World Models (arXiv:2606.18208),
Universal Transformers, Geiping et al. recurrent-depth, Parcae spectral stability,
Pappone et al. convergence-based exit. MIT licensed.
