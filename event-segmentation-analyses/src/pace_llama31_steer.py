"""Activation steering on Llama-3.1-8B-Instruct for the Zacks et al. (2009) dimensions.

Tests whether a dimension the probe can read is one the model uses: adds the probe
direction to the residual stream at one layer and measures how far the zero-shot P(Yes)
moves, against a random direction and a shuffled-label probe. Prompts and readout match
pace_llama31_zeroshot.py.

Extracts its own activations from the Instruct model rather than reading
llama31_8b_hidden_and_shifts.npz, which is from base Llama-3.1-8B. Touches no other
script's files.

    python pace_llama31_steer.py --source source.tsv --out-dir out_steer
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

STORIES = ["A", "B", "C", "D"]
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]

LABEL_DEFS = {
    "Time": "Does the target clause contain an explicit temporal reference or a shift/passage in narrative time (e.g., 'later', 'then', 'that morning', 'after a while', or a jump in time)?",
    "SpaceNew": "Does a character change spatial location or move into a new room/place/setting in the target clause relative to the immediately preceding narrative?",
    "ObjectNew": "Does a character start interacting with a new physical object or tool that they were not interacting with in the immediately preceding clause?",
    "CharacterNew": "Does the target clause shift focus to a different character (or introduce a new character/agent) compared to the immediately preceding clause?",
    "Cause": "Is the event in the target clause NOT directly caused by the immediately preceding clause (i.e., a causal discontinuity or new causal chain)?",
    "Goal": "Does a character initiate a new goal, plan, or intention in the target clause that differs from their previous goal?",
}

SYSTEM_MSG = (
    "You are a precise cognitive-science annotator coding narrative clauses according to "
    "Zacks et al. (2009) Event Indexing criteria. Reply with only Yes or No."
)


def build_prompt(tokenizer, target_clause: str, label: str) -> str:
    user_msg = (
        f"Target narrative clause (no prior context provided):\n\"{target_clause}\"\n\n"
        f"Situation dimension: {label}\n"
        f"Question: {LABEL_DEFS[label]}\n"
        f"Answer with a single word: Yes or No."
    )
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def align_story_clauses(clauses: list[str], tokenizer):
    """Map each clause to a contiguous token span [l, r) of the full passage."""
    pieces, char_spans, pos = [], [], 0
    for c in clauses:
        text = re.sub(r"\s+", " ", c).strip()
        start = pos
        if pieces:
            pos += 1
            start = pos
        pieces.append(text)
        pos += len(text)
        char_spans.append((start, pos))

    enc = tokenizer(" ".join(pieces), add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    ends = [e for _, e in enc["offset_mapping"]]
    assert all(a <= b for a, b in zip(ends, ends[1:])), "Non-monotonic token offsets"

    tok_spans, assigned = [], 0
    for start, end in char_spans:
        l = min(bisect.bisect_right(ends, start), assigned)
        r = bisect.bisect_right(ends, end)
        assert l < r, f"Empty token span for ({start}, {end})"
        tok_spans.append((l, r))
        assigned = r
    assert assigned == len(input_ids), f"Unassigned tokens: {assigned} vs {len(input_ids)}"
    return input_ids, tok_spans


def resid_block(model, layer: int):
    """The module whose output is hidden_states[layer]. layer>=1."""
    assert layer >= 1, "Layer 0 is the embedding output; steer at layer >= 1"
    return model.model.layers[layer - 1]


@torch.inference_mode()
def extract_clause_states(model, tokenizer, src: pd.DataFrame, layer: int, device: str) -> np.ndarray:
    """Causal end-of-clause hidden states at `layer`, from the same model that will be steered."""
    bos_id = tokenizer.bos_token_id or tokenizer.eos_token_id
    out = np.zeros((len(src), model.config.hidden_size), dtype=np.float32)
    row = 0
    for story in STORIES:
        sub = src[src["Story"] == story]
        clauses = [re.sub(r"\s+", " ", x).strip() for x in sub["Text"].astype(str).tolist()]
        ids, spans = align_story_clauses(clauses, tokenizer)
        x = torch.tensor([[bos_id] + ids], device=device)
        hs = model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[layer]
        for (_, r) in spans:
            out[row] = hs[0, r].float().cpu().numpy()  # +1 for BOS, -1 for last token of span
            row += 1
    assert row == len(src)
    return out


def fit_direction(X: np.ndarray, y: np.ndarray, stories: np.ndarray, c_val: float, seed: int,
                  method: str = "diffmeans", shuffle: bool = False):
    """Unit-norm direction for a label, with a leave-one-story-out AUC.

    In-sample AUC is useless here: 4096 dimensions and 757 clauses are always linearly
    separable, so a probe fit on shuffled labels also scores 1.0. Only held-out AUC
    distinguishes a direction that carries the label from an arbitrary hyperplane.
    """
    yy = y.copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(yy)

    def fit(Xf, yf):
        if method == "diffmeans":
            w = Xf[yf == 1].mean(0) - Xf[yf == 0].mean(0)
        else:
            sd = Xf.std(0) + 1e-6
            clf = LogisticRegression(C=c_val, class_weight="balanced",
                                     max_iter=5000).fit((Xf - Xf.mean(0)) / sd, yf)
            w = clf.coef_[0] / sd
        return w / (np.linalg.norm(w) + 1e-12)

    held = np.full(len(yy), np.nan)
    for s in np.unique(stories):
        te = stories == s
        if yy[~te].min() == yy[~te].max():
            continue
        held[te] = X[te] @ fit(X[~te], yy[~te])
    ok = ~np.isnan(held)
    auc = (float(roc_auc_score(yy[ok], held[ok]))
           if ok.any() and yy[ok].min() != yy[ok].max() else float("nan"))
    return fit(X, yy), auc


def make_hook(vec: torch.Tensor, scale: float, mask: dict):
    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        m = mask["m"].to(hs.dtype).unsqueeze(-1)
        hs = hs + scale * m * vec.to(hs.dtype).view(1, 1, -1)
        if isinstance(output, tuple):
            return (hs,) + tuple(output[1:])
        return hs
    return hook


@torch.inference_mode()
def score(model, tokenizer, prompts: list[str], yes_id: int, no_id: int, batch_size: int,
          device: str, layer: int, vec=None, scale: float = 0.0, positions: str = "all") -> np.ndarray:
    """P(Yes) for each prompt, optionally with `scale * vec` added at `layer`."""
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    p_yes = np.zeros(len(prompts), dtype=np.float32)
    mask_holder = {"m": None}
    handle = None
    if vec is not None and scale != 0.0:
        handle = resid_block(model, layer).register_forward_hook(make_hook(vec, scale, mask_holder))
    try:
        for b in range(0, len(order), batch_size):
            idxs = order[b : b + batch_size]
            enc = tokenizer([prompts[k] for k in idxs], return_tensors="pt", padding=True,
                            truncation=True, max_length=4096, add_special_tokens=False).to(device)
            am = enc["attention_mask"]
            if positions == "last":
                m = torch.zeros_like(am)
                m[:, -1] = 1  # left padding: the final column is always a real token
                mask_holder["m"] = m
            else:
                mask_holder["m"] = am
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            d = (logits[:, yes_id] - logits[:, no_id])
            v = torch.sigmoid(d).cpu().numpy()
            for bi, k in enumerate(idxs):
                p_yes[k] = v[bi]
    finally:
        if handle is not None:
            handle.remove()
    return p_yes


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per-prompt change in P(Yes) against the unsteered run, averaged by direction/alpha/label."""
    key = ["story", "clause", "label"]
    base = df[df.direction == "none"].set_index(key)["p_yes"]
    assert base.index.is_unique, "Duplicate baseline rows"
    eff = df[df.direction != "none"].copy()
    eff["delta"] = eff["p_yes"].to_numpy() - base.reindex(
        pd.MultiIndex.from_frame(eff[key])).to_numpy()
    assert eff["delta"].notna().all(), "Steered rows with no matching baseline"
    out = (eff.groupby(["direction", "alpha", "label"])["delta"]
             .agg(mean_delta="mean", sd="std", n="size").reset_index())
    out["se"] = out["sd"] / np.sqrt(out["n"])
    out["ci_lo"] = out["mean_delta"] - 1.96 * out["se"]
    out["ci_hi"] = out["mean_delta"] + 1.96 * out["se"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--steer-labels", type=str, default="Goal,Time")
    ap.add_argument("--alphas", type=str, default="-0.4,-0.2,-0.1,-0.05,0.05,0.1,0.2,0.4",
                    help="fractions of the mean activation norm at --layer; keep these small, "
                         "a perturbation near 1.0 overwrites the activation instead of nudging it")
    ap.add_argument("--positions", type=str, default="last,all")
    ap.add_argument("--max-clauses", type=int, default=0, help="0 = all 757")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--probe-c", type=float, default=1.0)
    ap.add_argument("--direction-method", type=str, default="diffmeans",
                    choices=["diffmeans", "logistic"])
    ap.add_argument("--min-held-out-auc", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    src = pd.read_csv(a.source, sep="\t")
    src = pd.concat([src[src["Story"] == s] for s in STORIES], ignore_index=True)
    assert len(src) == 757, f"Expected 757 clauses, got {len(src)}"

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    ).eval()
    print(f"Loaded {a.model} in {time.time()-t0:.1f}s", flush=True)

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    # Directions come from the model being steered, not from the base-model cache.
    X = extract_clause_states(model, tokenizer, src, a.layer, device)
    ref_norm = float(np.linalg.norm(X, axis=1).mean())
    print(f"Layer {a.layer} states {X.shape}, mean norm {ref_norm:.2f} ({time.time()-t0:.1f}s)", flush=True)

    stories = src["Story"].to_numpy()
    steer_labels = [s for s in a.steer_labels.split(",") if s]
    dirs, probe_rows = {}, []
    for lab in steer_labels:
        v, auc = fit_direction(X, src[lab].to_numpy(int), stories, a.probe_c, a.seed,
                               a.direction_method)
        dirs[lab] = v
        probe_rows.append({"direction": lab, "kind": "probe", "held_out_auc": round(auc, 4)})
    v, auc = fit_direction(X, src[steer_labels[0]].to_numpy(int), stories, a.probe_c, a.seed,
                           a.direction_method, shuffle=True)
    dirs["shuffled"] = v
    probe_rows.append({"direction": "shuffled", "kind": "control", "held_out_auc": round(auc, 4)})
    r = rng.standard_normal(X.shape[1])
    dirs["random"] = r / np.linalg.norm(r)
    probe_rows.append({"direction": "random", "kind": "control", "held_out_auc": None})
    pd.DataFrame(probe_rows).to_csv(a.out_dir / "steer_directions.csv", index=False)
    print(pd.DataFrame(probe_rows).to_string(index=False), flush=True)

    bad = [r_["direction"] for r_ in probe_rows
           if r_["kind"] == "probe" and not (r_["held_out_auc"] >= a.min_held_out_auc)]
    assert not bad, (f"held-out AUC below {a.min_held_out_auc} for {bad}: these directions do not "
                     "carry the label, so steering along them would test nothing")
    sh = [r_["held_out_auc"] for r_ in probe_rows if r_["direction"] == "shuffled"][0]
    assert sh < 0.60, (f"shuffled-label control reached held-out AUC {sh}, so the fitting procedure "
                       "is recovering structure from noise")

    cos = [{"a": p, "b": q, "cosine": round(float(dirs[p] @ dirs[q]), 4)}
           for i, p in enumerate(dirs) for q in list(dirs)[i + 1:]]
    pd.DataFrame(cos).to_csv(a.out_dir / "steer_direction_cosines.csv", index=False)

    if a.max_clauses and a.max_clauses < len(src):
        keep = []
        for story in STORIES:
            ix = np.where(src["Story"].to_numpy() == story)[0]
            n = max(1, round(a.max_clauses * len(ix) / len(src)))
            keep.extend(rng.choice(ix, size=min(n, len(ix)), replace=False).tolist())
        keep = np.sort(np.array(keep))
    else:
        keep = np.arange(len(src))
    sub = src.iloc[keep].reset_index(drop=True)
    print(f"Measuring on {len(sub)} clauses x {len(LABELS)} labels", flush=True)

    jobs = [{"story": sub["Story"].iloc[i], "clause": sub["Clause"].iloc[i], "label": lab,
             "actual": int(sub[lab].iloc[i])}
            for i in range(len(sub)) for lab in LABELS]
    prompts = [build_prompt(tokenizer, re.sub(r"\s+", " ", str(sub["Text"].iloc[i])).strip(), lab)
               for i in range(len(sub)) for lab in LABELS]

    alphas = [float(x) for x in a.alphas.split(",") if x]
    modes = [m for m in a.positions.split(",") if m]
    assert set(modes) <= {"last", "all"}, modes
    conditions = ([(m, "none", 0.0) for m in modes]
                  + [(m, d, al) for m in modes for d in dirs for al in alphas])
    print(f"{len(conditions)} conditions x {len(prompts)} prompts", flush=True)

    rows, health = [], []
    for ci, (mode, dname, al) in enumerate(conditions):
        vec = None if dname == "none" else torch.tensor(dirs[dname], device=device)
        p = score(model, tokenizer, prompts, yes_id, no_id, a.batch_size, device,
                  a.layer, vec, al * ref_norm, mode)
        for k, j in enumerate(jobs):
            rows.append({**j, "positions": mode, "direction": dname, "alpha": al,
                         "p_yes": float(p[k])})
        sat = float(np.mean((p < 0.02) | (p > 0.98)))
        health.append({"positions": mode, "direction": dname, "alpha": al,
                       "mean_p_yes": float(p.mean()), "frac_saturated": sat})
        print(f"  [{ci+1}/{len(conditions)}] {mode:4s} {dname:9s} alpha={al:+.3f} "
              f"mean_p_yes={p.mean():.4f} saturated={sat:.3f} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / "steer_raw.csv", index=False)
    pd.DataFrame(health).round(4).to_csv(a.out_dir / "steer_health.csv", index=False)

    parts = []
    for mode in modes:
        s = summarise(df[df.positions == mode].drop(columns="positions"))
        s.insert(0, "positions", mode)
        parts.append(s)
    summary = pd.concat(parts, ignore_index=True)
    summary.round(5).to_csv(a.out_dir / "steer_summary.csv", index=False)

    meta = {"model": a.model, "layer": a.layer, "positions": modes,
            "direction_method": a.direction_method,
            "ref_norm": round(ref_norm, 3), "n_clauses": len(sub),
            "n_prompts_per_condition": len(prompts), "n_conditions": len(conditions),
            "alphas": alphas, "directions": list(dirs),
            "held_out_auc": {r_["direction"]: r_["held_out_auc"] for r_ in probe_rows},
            "elapsed_s": round(time.time() - t0, 1)}
    (a.out_dir / "steer_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    hl = pd.DataFrame(health)
    print("\nfraction of prompts pinned at 0 or 1 (above ~0.5 means the model is broken, "
          "not steered):", flush=True)
    print(hl.pivot_table(index=["positions", "direction"], columns="alpha",
                         values="frac_saturated").round(3).to_string(), flush=True)
    for mode in modes:
        print(f"\nmean change in P(Yes), steering at {mode} positions:", flush=True)
        print(summary[summary.positions == mode]
              .pivot_table(index=["direction", "alpha"], columns="label",
                           values="mean_delta").round(4).to_string(), flush=True)
    print("[DONE]", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
