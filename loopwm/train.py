from __future__ import annotations

"""
Train + honestly evaluate the Looped World Model on the ASCII falling-sand world.

This is written in the lab's skeptical style: we don't assert LoopWM's claims, we
test them and report what happens.

Trained jointly:
  * art head     -> next-grid per-cell prediction (the dynamics)
  * meaning head -> sprite category (semantics)
  * exit gate    -> a *convergence* target (has the prediction stopped changing?),
                    which is independent of the ground-truth CA difficulty, so the
                    depth/difficulty correlation we measure later is earned.

Evaluations:
  1. cell accuracy + exact-grid rate (overall and per ground-truth difficulty)
  2. depth scaling: accuracy vs #inference loops, bucketed by difficulty
                    -> the flagship "harder transitions need more depth" test
  3. parameter efficiency vs a matched UNshared fixed-depth baseline
  4. meaning accuracy
  5. adaptive depth: does the learned exit allocate loops ~ difficulty?
  6. stability: long TICK rollout under the spectral constraint (rho(A_bar)<1)
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset import build
from model import LoopWM, FixedDepthWM, LoopWMConfig, count_params
from world import SETTLE, TICK


def get_device(arg):
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n - bs + 1, bs):
        yield idx[i:i + bs]


class Data:
    def __init__(self, d, device):
        t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
        self.S_tr = t(d["S_train"], torch.long); self.Snx_tr = t(d["Snx_train"], torch.long)
        self.A_tr = t(d["A_train"], torch.long); self.Y_tr = t(d["Y_train"], torch.long)
        self.D_tr = t(d["D_train"], torch.long)
        self.S_va = t(d["S_val"], torch.long); self.Snx_va = t(d["Snx_val"], torch.long)
        self.A_va = t(d["A_val"], torch.long); self.Y_va = t(d["Y_val"], torch.long)
        self.D_va = t(d["D_val"], torch.long)
        self.n_tr = self.S_tr.shape[0]; self.n_va = self.S_va.shape[0]


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_loopwm(model, data, device, steps, bs, mu, lam_m, lam_gate, class_weight=None, log_every=100):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)
    bwd = max(1, (int(round(mu)) + 1) // 2)
    T_max_gate = max(int(round(mu)) + 6, 14)
    model.train()
    it = iter_inf(data.n_tr, bs, rng)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.as_tensor(next(it), device=device)
        s, snx, a, y = data.S_tr[idx], data.Snx_tr[idx], data.A_tr[idx], data.Y_tr[idx]
        T = max(1, int(rng.poisson(mu)))
        art, meaning, h, gates = model(s, a, T=T, bwd_window=bwd, collect_gates=True)
        loss_art = F.cross_entropy(art.reshape(-1, art.shape[-1]), snx.reshape(-1),
                                   weight=class_weight)
        loss_mean = F.cross_entropy(meaning, y)
        loss = loss_art + lam_m * loss_mean

        # exit-gate convergence target (self-supervised, no_grad rollout)
        loss_gate = torch.tensor(0.0, device=device)
        if lam_gate > 0:
            tgt, g_at = gate_convergence_target(model, s, a, T_max_gate)
            loss_gate = F.binary_cross_entropy(g_at.clamp(1e-5, 1 - 1e-5), tgt)
            loss = loss + lam_gate * loss_gate

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % log_every == 0 or step == 1:
            rho = model.ret.spectral_radius()
            print(f"  step {step:5d}/{steps} | art {loss_art.item():.3f} "
                  f"mean {loss_mean.item():.3f} gate {float(loss_gate):.3f} "
                  f"| T={T} rho(A)={rho:.3f} | {(time.time()-t0):.0f}s")
    return model


def iter_inf(n, bs, rng):
    while True:
        for idx in batches(n, bs, rng):
            yield idx


@torch.no_grad()
def gate_convergence_target(model, s, a, T_max):
    """Target_t = 1 once the looped latent has stopped moving, i.e. the relative
    step size ||h_t - h_{t-1}|| / ||h_1 - h_0|| has fallen below a threshold
    (a Pappone-style convergence signal on the residual stream). This is cheap
    (no decode per step) and means 'the loop has converged', NOT 'difficulty' --
    so any depth~difficulty correlation we later measure is earned, not wired in."""
    e = model.condition(s, a)
    h = torch.zeros_like(e)
    A, Bb = model.ret.A_bar(), model.ret.B_bar()
    gates, hs = [], []
    prev = h
    steps = []
    for t in range(T_max):
        h = A * h + Bb * e + model.recur(h + e)
        gates.append(torch.sigmoid(model.exit_gate(model.ln_h(h)).mean(dim=1).squeeze(-1)))
        steps.append((h - prev).flatten(1).norm(dim=1))      # ||Δh_t|| per sample
        prev = h
    step = torch.stack(steps, dim=1)                          # [B, T]
    ref = step[:, 0:1].clamp_min(1e-6)
    converged = (step / ref) < 0.12                           # [B, T] bool
    # target = 1 from the first converged step onward (cumulative-or)
    tgt = (torch.cumsum(converged.long(), dim=1) > 0).float()
    g_at = torch.stack(gates, dim=1)
    return tgt, g_at


def train_baseline(model, data, device, steps, bs, lam_m, class_weight=None, log_every=200):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(1)
    model.train()
    it = iter_inf(data.n_tr, bs, rng)
    for step in range(1, steps + 1):
        idx = torch.as_tensor(next(it), device=device)
        s, snx, a, y = data.S_tr[idx], data.Snx_tr[idx], data.A_tr[idx], data.Y_tr[idx]
        art, meaning, _ = model(s, a)
        loss = F.cross_entropy(art.reshape(-1, art.shape[-1]), snx.reshape(-1),
                               weight=class_weight) \
            + lam_m * F.cross_entropy(meaning, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % log_every == 0 or step == 1:
            print(f"  [base] step {step:5d}/{steps} | loss {loss.item():.3f}")
    return model


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_acc(model, data, device, T=None, bs=256, mask_action=None):
    """Per-cell accuracy + exact-grid rate over val, optionally restricted to one
    action. For LoopWM pass T (loops); for baseline T is ignored."""
    model.eval()
    cell_ok = cell_tot = exact_ok = exact_tot = 0
    for i in range(0, data.n_va, bs):
        sl = slice(i, min(i + bs, data.n_va))
        a = data.A_va[sl]
        if mask_action is not None:
            m = a == mask_action
            if m.sum() == 0:
                continue
        s, snx = data.S_va[sl], data.Snx_va[sl]
        out = model(s, a, T=T) if isinstance(model, LoopWM) else model(s, a)
        pred = out[0].argmax(-1).reshape(snx.shape)
        if mask_action is not None:
            s, snx, pred = s[m], snx[m], pred[m]
        ok = (pred == snx)
        cell_ok += int(ok.sum()); cell_tot += int(ok.numel())
        exact = ok.reshape(ok.shape[0], -1).all(dim=1)
        exact_ok += int(exact.sum()); exact_tot += int(exact.shape[0])
    return cell_ok / max(cell_tot, 1), exact_ok / max(exact_tot, 1)


def _ink_stats(pred, tgt):
    """Occupancy precision/recall/F1 (cell is 'ink' if id != 0) plus glyph
    accuracy on the cells that are ink in the target. Returns summed counts."""
    p_ink = pred != 0
    t_ink = tgt != 0
    tp = int((p_ink & t_ink).sum())
    fp = int((p_ink & ~t_ink).sum())
    fn = int((~p_ink & t_ink).sum())
    glyph_ok = int(((pred == tgt) & t_ink).sum())
    return tp, fp, fn, glyph_ok, int(t_ink.sum())


@torch.no_grad()
def eval_ink(model, data, device, T=None, bs=256, mask_action=None):
    """Ink-aware next-grid quality: occupancy F1 + glyph accuracy on ink cells.
    This is the honest metric -- raw cell accuracy is dominated by empty space."""
    model.eval()
    TP = FP = FN = G = NT = 0
    for i in range(0, data.n_va, bs):
        sl = slice(i, min(i + bs, data.n_va))
        a = data.A_va[sl]
        if mask_action is not None:
            m = a == mask_action
            if m.sum() == 0:
                continue
        s, snx = data.S_va[sl], data.Snx_va[sl]
        out = model(s, a, T=T) if isinstance(model, LoopWM) else model(s, a)
        pred = out[0].argmax(-1).reshape(snx.shape)
        if mask_action is not None:
            snx, pred = snx[m], pred[m]
        tp, fp, fn, g, nt = _ink_stats(pred, snx)
        TP += tp; FP += fp; FN += fn; G += g; NT += nt
    prec = TP / max(TP + FP, 1)
    rec = TP / max(TP + FN, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"ink_precision": prec, "ink_recall": rec, "ink_f1": f1,
            "ink_glyph_acc": G / max(NT, 1)}


@torch.no_grad()
def eval_meaning(model, data, device, T=None, bs=256):
    model.eval()
    ok = tot = 0
    for i in range(0, data.n_va, bs):
        sl = slice(i, min(i + bs, data.n_va))
        s, a, y = data.S_va[sl], data.A_va[sl], data.Y_va[sl]
        out = model(s, a, T=T) if isinstance(model, LoopWM) else model(s, a)
        pred = out[1].argmax(-1)
        ok += int((pred == y).sum()); tot += int(y.shape[0])
    return ok / max(tot, 1)


@torch.no_grad()
def depth_scaling(model, data, device, T_list, bs=256, cap=400):
    """SETTLE-only cell accuracy at each inference depth, split into difficulty
    buckets (easy/med/hard by terciles of ground-truth sweep count)."""
    model.eval()
    m = data.A_va == SETTLE
    s, snx, d = data.S_va[m][:cap], data.Snx_va[m][:cap], data.D_va[m][:cap]
    a = data.A_va[m][:cap]
    q1, q2 = torch.quantile(d.float(), torch.tensor([0.33, 0.66], device=device)).tolist()
    bucket = torch.where(d <= q1, 0, torch.where(d <= q2, 1, 2))
    res = {"thresholds": [q1, q2], "T_list": T_list, "by_bucket": {}}
    for b, name in enumerate(["easy", "med", "hard"]):
        bm = bucket == b
        f1s = []
        sb, snxb, ab = s[bm], snx[bm], a[bm]
        for T in T_list:
            TP = FP = FN = 0
            for i in range(0, sb.shape[0], bs):
                out = model(sb[i:i+bs], ab[i:i+bs], T=T)
                pred = out[0].argmax(-1).reshape(snxb[i:i+bs].shape)
                tp, fp, fn, _, _ = _ink_stats(pred, snxb[i:i+bs])
                TP += tp; FP += fp; FN += fn
            prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1)
            f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
        res["by_bucket"][name] = {"n": int(bm.sum()),
                                  "mean_difficulty": float(d[bm].float().mean()),
                                  "ink_f1_vs_T": f1s}
    return res


@torch.no_grad()
def eval_adaptive(model, data, device, tau, T_max, bs=256):
    """Learned-exit depth vs ground-truth difficulty on SETTLE."""
    model.eval()
    m = data.A_va == SETTLE
    cap = 400
    s, a, d, snx = data.S_va[m][:cap], data.A_va[m][:cap], data.D_va[m][:cap], data.Snx_va[m][:cap]
    used_all = []
    cell_ok = 0; cell_tot = 0
    for i in range(0, s.shape[0], bs):
        art, _, used = model.infer_adaptive(s[i:i+bs], a[i:i+bs], tau=tau, T_max=T_max)
        used_all.append(used)
        pred = art.argmax(-1).reshape(snx[i:i+bs].shape)
        cell_ok += int((pred == snx[i:i+bs]).sum()); cell_tot += int(pred.numel())
    used = torch.cat(used_all).float()
    dd = d.float()
    # Pearson corr between used depth and ground-truth difficulty
    if used.std() > 0 and dd.std() > 0:
        corr = float(((used - used.mean()) * (dd - dd.mean())).mean() / (used.std() * dd.std()))
    else:
        corr = float("nan")
    return {"mean_used_depth": float(used.mean()), "mean_difficulty": float(dd.mean()),
            "corr_depth_difficulty": corr, "adaptive_cell_acc": cell_ok / max(cell_tot, 1),
            "tau": tau}


@torch.no_grad()
def eval_stability(model, data, device, n=64, k=24):
    """Roll TICK k times through the model's own predictions; track latent norm
    and prediction validity. The spectral constraint should keep this bounded."""
    model.eval()
    s = data.S_va[:n].clone()
    norms = []
    for _ in range(k):
        art, _, h = model(s, torch.full((s.shape[0],), TICK, device=device), T=6)
        norms.append(float(h.norm(dim=-1).mean()))
        s = art.argmax(-1).reshape(s.shape)
    return {"rho_A_bar": model.ret.spectral_radius(),
            "latent_norm_trace": norms,
            "norm_growth_ratio": norms[-1] / max(norms[0], 1e-6)}


# --------------------------------------------------------------------------- #
def render_samples(model, data, device, world_names, out_path, n=4):
    from world import World
    w = World(seed=123)
    model.eval()
    m = (data.A_va == SETTLE)
    idx = torch.where(m)[0][:n]
    lines = []
    with torch.no_grad():
        for j in idx.tolist():
            s = data.S_va[j:j+1]; a = data.A_va[j:j+1]
            art, meaning, used = model.infer_adaptive(s, a, tau=0.5, T_max=20)
            pred = art.argmax(-1).reshape(16, 24).cpu().numpy()
            true = data.Snx_va[j].cpu().numpy()
            inp = data.S_va[j].cpu().numpy()
            lbl = world_names[int(data.Y_va[j])]
            plbl = world_names[int(meaning.argmax(-1))]
            lines.append(f"=== SETTLE | label={lbl} pred_meaning={plbl} "
                         f"| true_difficulty={int(data.D_va[j])} adaptive_depth={int(used)} ===")
            lines.append("INPUT".ljust(26) + "PREDICTED".ljust(26) + "TRUE")
            ri = w.render(inp).split("\n"); rp = w.render(pred).split("\n"); rt = w.render(true).split("\n")
            H = max(len(ri), len(rp), len(rt))
            for r in range(H):
                li = (ri[r] if r < len(ri) else "").ljust(24)[:24]
                lp = (rp[r] if r < len(rp) else "").ljust(24)[:24]
                lt = (rt[r] if r < len(rt) else "")[:24]
                lines.append(f"{li}  {lp}  {lt}")
            lines.append("")
    Path(out_path).write_text("\n".join(lines))
    return "\n".join(lines[:40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--baseline-steps", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--mu", type=float, default=8.0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--lam-meaning", type=float, default=0.5)
    ap.add_argument("--lam-gate", type=float, default=1.0)
    ap.add_argument("--baseline-depth", type=int, default=8)
    ap.add_argument("--ink-weight", type=float, default=6.0,
                    help="loss upweight for non-empty (grain) cells vs background")
    ap.add_argument("--mem-frac", type=float, default=float(__import__("os").environ.get("LAB_CUDA_MEMORY_FRACTION", "0.5")))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--out-dir", default="runs", help="where to write results/samples/checkpoint")
    ap.add_argument("--tag", default="loopwm")
    args = ap.parse_args()

    if args.quick:
        args.steps, args.baseline_steps = 120, 100

    # CPU courtesy: never hog the host and starve Gary's CPU-side services.
    n_threads = int(os.environ.get("LOOPWM_THREADS", "6"))
    torch.set_num_threads(n_threads)
    print(f"torch threads capped at {n_threads}")

    device = get_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(0)
    print(f"device={device} steps={args.steps} mu={args.mu} d={args.d}")

    d, names = build()
    data = Data(d, device)
    cfg = LoopWMConfig(H=int(d["H"]), W=int(d["W"]), vocab_size=int(d["vocab_size"]),
                       n_actions=int(d["n_actions"]), n_labels=int(d["n_labels"]),
                       d=args.d, mu_rec=args.mu)
    print(f"world: {cfg.H}x{cfg.W} vocab={cfg.vocab_size} labels={names}")

    # ink-weighted class weights: fight background (empty) dominance
    cw = torch.ones(cfg.vocab_size, device=device)
    cw[1:] = args.ink_weight
    print(f"ink class weight: empty=1.0 grains={args.ink_weight}")

    model = LoopWM(cfg).to(device)
    print(f"LoopWM params: total {count_params(model):,} | looped core {count_params(model, True):,}")
    train_loopwm(model, data, device, args.steps, args.bs, args.mu,
                 args.lam_meaning, args.lam_gate, class_weight=cw)

    results = {"tag": args.tag, "device": str(device), "config": vars(args),
               "world": {"H": cfg.H, "W": cfg.W, "vocab": cfg.vocab_size, "labels": names},
               "loopwm_params_total": count_params(model),
               "loopwm_core_params": count_params(model, True)}

    # 1+2 accuracy & depth scaling
    Tg = int(round(args.mu)) + 4
    acc_settle = eval_acc(model, data, device, T=Tg, mask_action=SETTLE)
    acc_all = eval_acc(model, data, device, T=Tg)
    results["acc_settle_cell_exact@T"] = {"T": Tg, "cell": acc_settle[0], "exact": acc_settle[1]}
    results["acc_all_cell_exact@T"] = {"T": Tg, "cell": acc_all[0], "exact": acc_all[1]}
    T_list = [1, 2, 4, 6, 8, 12, 16]
    results["depth_scaling"] = depth_scaling(model, data, device, T_list)
    results["ink_settle@T"] = eval_ink(model, data, device, T=Tg, mask_action=SETTLE)
    results["ink_all@T"] = eval_ink(model, data, device, T=Tg)
    results["meaning_acc"] = eval_meaning(model, data, device, T=Tg)
    results["adaptive"] = eval_adaptive(model, data, device, tau=0.5, T_max=24)
    results["stability"] = eval_stability(model, data, device)

    ink = results["ink_settle@T"]
    print("\n=== LoopWM ===")
    print(f"SETTLE @T={Tg}: cell {acc_settle[0]:.4f} (exact {acc_settle[1]:.3f}) BUT "
          f"that's mostly background -> ink F1 {ink['ink_f1']:.4f} "
          f"(P {ink['ink_precision']:.3f} R {ink['ink_recall']:.3f}) "
          f"ink-glyph-acc {ink['ink_glyph_acc']:.4f}")
    print(f"all-action cell {acc_all[0]:.4f} | ink F1 {results['ink_all@T']['ink_f1']:.4f}")
    print(f"meaning acc: {results['meaning_acc']:.4f}")
    print("depth scaling (SETTLE ink-F1 vs T) -- does harder need more loops?:")
    for nm, v in results["depth_scaling"]["by_bucket"].items():
        f1s = " ".join(f"{x:.3f}" for x in v["ink_f1_vs_T"])
        print(f"  {nm:4s} (n={v['n']}, mean_diff {v['mean_difficulty']:.1f}): T={T_list} -> {f1s}")
    ad = results["adaptive"]
    print(f"adaptive: mean depth {ad['mean_used_depth']:.1f} vs mean difficulty "
          f"{ad['mean_difficulty']:.1f} | corr(depth,difficulty)={ad['corr_depth_difficulty']:.3f}")
    print(f"stability: rho(A_bar)={results['stability']['rho_A_bar']:.3f} "
          f"norm growth x{results['stability']['norm_growth_ratio']:.2f}")

    # 3 baseline
    if not args.no_baseline:
        base = FixedDepthWM(cfg, depth=args.baseline_depth).to(device)
        print(f"\nBaseline (fixed depth {args.baseline_depth}) params: total "
              f"{count_params(base):,} | core {count_params(base, True):,}")
        train_baseline(base, data, device, args.baseline_steps, args.bs, args.lam_meaning,
                       class_weight=cw)
        b_settle = eval_acc(base, data, device, mask_action=SETTLE)
        b_ink = eval_ink(base, data, device, mask_action=SETTLE)
        b_mean = eval_meaning(base, data, device)
        ratio = count_params(base, True) / max(count_params(model, True), 1)
        results["baseline"] = {
            "depth": args.baseline_depth, "params_total": count_params(base),
            "core_params": count_params(base, True),
            "acc_settle_cell": b_settle[0], "ink_settle": b_ink, "meaning_acc": b_mean,
            "core_param_ratio_baseline_over_loop": ratio}
        print(f"baseline (fixed depth {args.baseline_depth}, {ratio:.1f}x core params): "
              f"SETTLE ink F1 {b_ink['ink_f1']:.4f} (vs LoopWM {ink['ink_f1']:.4f}) | "
              f"meaning {b_mean:.4f}")
        results["core_param_ratio_baseline_over_loop"] = ratio

    # samples + save
    res_dir = Path(args.out_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sample_txt = res_dir / f"samples_{stamp}.txt"
    preview = render_samples(model, data, device, names, sample_txt)
    out = res_dir / f"{stamp}_{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))
    torch.save({"model": model.state_dict(), "cfg": vars(cfg)},
               res_dir / f"loopwm_{stamp}.pt")
    print(f"\nsaved: {out}\nsamples: {sample_txt}\n")
    print(preview)


if __name__ == "__main__":
    main()
