from __future__ import annotations

"""
ASCII falling-sand world for the Looped World Model.

Why falling sand?  LoopWM's central claim is that *iterative latent depth* should
scale with a transition's difficulty.  To test that honestly we need a world
whose transitions have a ground-truth, variable, genuinely-iterative cost.  A
falling-sand cellular automaton is exactly that:

  * one CA "sweep" is a purely local rule (a grain drops one row if it can);
  * settling a configuration to its fixpoint takes a number of sweeps that
    depends on the configuration (roughly the max fall height) and **cannot** be
    short-cut as a single fixed translation -- grains spread, stack and topple.

So `settle` gives us transitions of controllable difficulty with a known answer
(`n_steps`), which is the ruler we hold the model's adaptive depth against.

State : an (H, W) grid of glyph ids (0 = empty).  Grains carry the original
        hand-drawn character of the apehex sprite they came from, so the *art*
        (per-cell glyph) and the *meaning* (which sprite/category) both live in
        the canvas.
Action: TICK (one sweep), SETTLE (to fixpoint), NUDGE_L/R (shift grains),
        ERASE (clear).  Each has a natural-language description for the meaning
        side.
"""

from dataclasses import dataclass

import numpy as np

from sprites import build_bank, SPR_H, SPR_W

H, W = 16, 24                       # canvas
EMPTY = 0                           # id 0 == empty cell

# Actions
TICK, SETTLE, NUDGE_L, NUDGE_R, ERASE = range(5)
ACTIONS = [TICK, SETTLE, NUDGE_L, NUDGE_R, ERASE]
ACTION_TEXT = {
    TICK:    "let the sand fall one step",
    SETTLE:  "let the sand settle to rest",
    NUDGE_L: "push the sand to the left",
    NUDGE_R: "push the sand to the right",
    ERASE:   "wipe the canvas clean",
}
N_ACTIONS = len(ACTIONS)


# --------------------------------------------------------------------------- #
# Vocabulary: id 0 = empty; remaining ids = glyphs present in the sprite bank.
# --------------------------------------------------------------------------- #
def build_vocab(grids: np.ndarray):
    chars = set()
    for g in grids:
        for o in np.unique(g):
            if o != ord(" "):
                chars.add(int(o))
    chars = sorted(chars)
    id_of = {ord(" "): EMPTY}
    char_of = {EMPTY: ord(" ")}
    for i, o in enumerate(chars, start=1):
        id_of[o] = i
        char_of[i] = o
    return id_of, char_of


@dataclass
class WorldSpec:
    H: int
    W: int
    n_actions: int
    vocab_size: int
    label_names: list


class World:
    def __init__(self, force_bank: bool = False, seed: int = 0):
        grids, labels, names = build_bank(force=force_bank)
        self.bank = grids                     # uint8 [N, SPR_H, SPR_W]
        self.bank_labels = labels             # int [N]
        self.label_names = names
        self.id_of, self.char_of = build_vocab(grids)
        self.vocab_size = len(self.char_of)
        # sprites as id grids
        self._spr_ids = np.zeros_like(grids, dtype=np.int64)
        for n in range(len(grids)):
            for r in range(SPR_H):
                for c in range(SPR_W):
                    self._spr_ids[n, r, c] = self.id_of[int(grids[n, r, c])]
        # index sprites by label for uniform-label sampling
        self.by_label = [np.where(labels == li)[0] for li in range(len(names))]
        self.rng = np.random.default_rng(seed)

    def spec(self) -> WorldSpec:
        return WorldSpec(H, W, N_ACTIONS, self.vocab_size, self.label_names)

    # ---- rendering -------------------------------------------------------- #
    def render(self, grid: np.ndarray) -> str:
        return "\n".join(
            "".join(chr(self.char_of[int(v)]) for v in row).rstrip()
            for row in grid
        )

    # ---- dynamics --------------------------------------------------------- #
    @staticmethod
    def sand_step(grid: np.ndarray) -> np.ndarray:
        """One bottom-up falling-sand sweep. Local rule, deterministic.

        A grain falls straight down if empty below, else slides down-left then
        down-right.  Operates on a working copy scanning rows bottom-up so a grain
        moves at most one row per sweep.
        """
        g = grid.copy()
        Hh, Ww = g.shape
        for r in range(Hh - 2, -1, -1):
            for c in range(Ww):
                v = g[r, c]
                if v == EMPTY:
                    continue
                if g[r + 1, c] == EMPTY:
                    g[r + 1, c] = v
                    g[r, c] = EMPTY
                elif c > 0 and g[r + 1, c - 1] == EMPTY:
                    g[r + 1, c - 1] = v
                    g[r, c] = EMPTY
                elif c < Ww - 1 and g[r + 1, c + 1] == EMPTY:
                    g[r + 1, c + 1] = v
                    g[r, c] = EMPTY
        return g

    @classmethod
    def settle(cls, grid: np.ndarray, max_steps: int = 64):
        """Iterate sand_step to a fixpoint. Returns (settled, n_steps)."""
        g = grid
        for k in range(1, max_steps + 1):
            nxt = cls.sand_step(g)
            if np.array_equal(nxt, g):
                return g, k - 1
            g = nxt
        return g, max_steps

    @staticmethod
    def nudge(grid: np.ndarray, d: int) -> np.ndarray:
        """Shift all grains horizontally by d, clipping at the walls."""
        g = np.full_like(grid, EMPTY)
        Hh, Ww = grid.shape
        for r in range(Hh):
            for c in range(Ww):
                v = grid[r, c]
                if v == EMPTY:
                    continue
                nc = c + d
                if 0 <= nc < Ww:
                    g[r, nc] = v
        return g

    def apply(self, grid: np.ndarray, action: int):
        """Return (next_grid, difficulty) where difficulty is the ground-truth
        number of local CA sweeps the transition is worth."""
        if action == TICK:
            return self.sand_step(grid), 1
        if action == SETTLE:
            nxt, n = self.settle(grid)
            return nxt, n
        if action == NUDGE_L:
            return self.nudge(grid, -1), 1
        if action == NUDGE_R:
            return self.nudge(grid, +1), 1
        if action == ERASE:
            return np.full_like(grid, EMPTY), 0
        raise ValueError(action)

    # ---- scene construction ---------------------------------------------- #
    def place(self, label: int | None = None, lift: int | None = None,
              col: int | None = None):
        """Drop a sprite (of the given label) onto an empty canvas, floating with
        its top row at `lift`. Returns (grid, sprite_index, label)."""
        if label is None:
            label = int(self.rng.integers(len(self.label_names)))
        idx = int(self.rng.choice(self.by_label[label]))
        spr = self._spr_ids[idx]
        if col is None:
            col = int(self.rng.integers(0, W - SPR_W + 1))
        max_lift = H - SPR_H
        if lift is None:
            lift = int(self.rng.integers(0, max_lift + 1))
        grid = np.full((H, W), EMPTY, dtype=np.int64)
        grid[lift:lift + SPR_H, col:col + SPR_W] = spr
        return grid, idx, label

    def scatter_floor(self, grid: np.ndarray, n: int):
        """Sprinkle `n` loose grains low on the canvas to build an uneven floor.

        This is what makes SETTLE genuinely iterative rather than a rigid block
        translation: grains have to stack to per-column heights that depend on
        the whole configuration, so the outcome cannot be short-cut as one fixed
        shift -- it must be simulated."""
        glyphs = list(self.char_of.keys() - {EMPTY})
        for _ in range(n):
            c = int(self.rng.integers(0, W))
            r = int(self.rng.integers(H // 2, H))     # lower half
            if grid[r, c] == EMPTY:
                grid[r, c] = int(self.rng.choice(glyphs))
        return grid

    def scene(self, label: int | None = None, floor: int | None = None):
        """A SETTLE-ready scene: a floating sprite above an uneven loose floor."""
        grid, idx, label = self.place(label=label, lift=int(self.rng.integers(0, 4)))
        if floor is None:
            floor = int(self.rng.integers(8, 28))
        grid = self.scatter_floor(grid, floor)
        return grid, idx, label

    def sample_transition(self, action: int | None = None, rich: bool = True):
        """One (state, action, next_state, label, difficulty) tuple.

        `rich=True` uses the uneven-floor scene (the interesting SETTLE testbed);
        otherwise a clean single sprite (used for TICK/NUDGE rollouts)."""
        if action is None:
            action = int(self.rng.integers(N_ACTIONS))
        if rich and action == SETTLE:
            grid, _, label = self.scene()
        else:
            grid, _, label = self.place()
        nxt, diff = self.apply(grid, action)
        return grid, action, nxt, label, diff


if __name__ == "__main__":
    w = World(seed=1)
    sp = w.spec()
    print("spec:", sp.H, "x", sp.W, "| vocab", sp.vocab_size,
          "| actions", sp.n_actions, "| labels", sp.label_names)
    # demo a SETTLE on an uneven floor (the non-rigid testbed)
    grid, idx, label = w.scene(label=0)
    nxt, n = w.settle(grid)
    print(f"\nSETTLE of an '{w.label_names[label]}' (sprite #{idx}) on a floor: {n} sweeps\n")
    print("--- initial ---")
    print(w.render(grid))
    print("\n--- settled ---")
    print(w.render(nxt))
    # difficulty histogram over SETTLE
    diffs = []
    for _ in range(400):
        _, _, _, _, d = w.sample_transition(action=SETTLE)
        diffs.append(d)
    diffs = np.array(diffs)
    print(f"\nSETTLE difficulty (sweeps): min {diffs.min()} max {diffs.max()} "
          f"mean {diffs.mean():.1f} | distribution {np.bincount(diffs).tolist()}")
