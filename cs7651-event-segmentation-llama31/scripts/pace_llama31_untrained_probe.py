"""
PACE GPU Script: Pretrained vs. Untrained (Randomly Initialized) Llama-3.1-8B Linear Probe Control.

Uses the EXACT same architecture config, tokenizer, strictly causal clause alignment,
11 probe layers [0, 3, 6, 9, 12, 16, 20, 24, 28, 30, 32], pooling (h_mean, h_end),
and 4-passage Leave-One-Passage-Out (LOPO) LogisticRegression protocol as
pace_llama31_extract.py + run_llama31_analysis.py.

Evaluates:
  - Pretrained Meta-Llama-3.1-8B (from existing out_llama/llama31_8b_hidden_and_shifts.npz)
  - Untrained (randomly initialized) Llama-3.1-8B across multiple seeds (default: 42, 43, 44)
    via AutoModelForCausalLM.from_config(config) — zero weight download required.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)

STORIES = ["A", "B", "C", "D"]
EXPECTED_COUNTS = {"A": 178, "B": 192, "C": 172, "D": 215}
LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
PROBE_LAYERS = [0, 3, 6, 9, 12, 16, 20, 24, 28, 30, 32]


def align_story_clauses(clauses: list[str], tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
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

    full_text = " ".join(pieces)
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    ends = [e for _, e in enc["offset_mapping"]]
    assert all(a <= b for a, b in zip(ends, ends[1:])), "Non-monotonic token offsets"

    tok_spans, assigned = [], 0
    for start, end in char_spans:
        l = bisect.bisect_right(ends, start)
        r = bisect.bisect_right(ends, end)
        if l > assigned:
            l = assigned
        assert l < r, f"Empty token span for char span ({start}, {end})"
        tok_spans.append((l, r))
        assigned = r
    assert assigned == len(input_ids), f"Unassigned tokens: {assigned} vs {len(input_ids)}"
    return input_ids, tok_spans


@torch.inference_mode()
def check_causality(model, tokenizer, device: str) -> float:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 128000
    a = tokenizer("The boy walked into the room and saw a dog.", add_special_tokens=False)["input_ids"]
    b = tokenizer("The boy walked into the room and ate pizza tomorrow!", add_special_tokens=False)["input_ids"]
    x1 = torch.tensor([[bos_id] + a], device=device)
    x2 = torch.tensor([[bos_id] + b], device=device)
    h1 = model(input_ids=x1, output_hidden_states=True, use_cache=False).hidden_states[-1]
    h2 = model(input_ids=x2, output_hidden_states=True, use_cache=False).hidden_states[-1]
    diff = float((h1[0, :6] - h2[0, :6]).abs().max().item())
    assert diff < 1e-3, f"Causality drift too large: {diff}"
    return diff


@torch.inference_mode()
def extract_untrained(config_dir: Path, src: pd.DataFrame, seed: int, device: str, run_causality: bool):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = AutoConfig.from_pretrained(config_dir, local_files_only=True)
    # Match base Llama-3.1-8B single EOS if config came from Instruct
    cfg.eos_token_id = 128001
    cfg.bos_token_id = 128000
    tokenizer = AutoTokenizer.from_pretrained(config_dir, local_files_only=True)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 128000

    # Initialize directly on GPU (~1s on H100 instead of ~270s on CPU)
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    model.eval()
    emb_std = float(model.model.embed_tokens.weight.float().std().item())
    w_sample = float(model.model.layers[0].self_attn.q_proj.weight[0, 0].float().item())
    print(f"[seed={seed}] Random-init Llama-3.1-8B ready in {time.time()-t0:.1f}s "
          f"(emb_std={emb_std:.5f}, L0_q00={w_sample:.6f})", flush=True)

    caus_diff = None
    if run_causality:
        caus_diff = check_causality(model, tokenizer, device)
        print(f"[seed={seed}] Causality check PASS (max_hid_diff={caus_diff:.2e})", flush=True)

    n_total = len(src)
    hidden_dim = cfg.hidden_size
    h_end = np.zeros((n_total, len(PROBE_LAYERS), hidden_dim), dtype=np.float16)
    h_mean = np.zeros((n_total, len(PROBE_LAYERS), hidden_dim), dtype=np.float16)

    global_idx = 0
    for story in STORIES:
        sub = src[src["Story"] == story].reset_index(drop=True)
        assert len(sub) == EXPECTED_COUNTS[story]
        clauses = sub["Text"].astype(str).tolist()
        input_ids, tok_spans = align_story_clauses(clauses, tokenizer)
        if seed == 42:
            print(f"  Story {story}: {len(clauses)} clauses, {len(input_ids)} tokens", flush=True)

        seq = torch.tensor([[bos_id] + input_ids], dtype=torch.long, device=device)
        out = model(input_ids=seq, output_hidden_states=True, use_cache=False)
        hs_cpu = [out.hidden_states[lay][0, 1:, :].float().cpu() for lay in PROBE_LAYERS]
        del out, seq
        torch.cuda.empty_cache()

        for l, r in tok_spans:
            for pi in range(len(PROBE_LAYERS)):
                h_end[global_idx, pi] = hs_cpu[pi][r - 1].numpy().astype(np.float16)
                h_mean[global_idx, pi] = hs_cpu[pi][l:r].mean(dim=0).numpy().astype(np.float16)
            global_idx += 1

    assert global_idx == n_total
    del model
    torch.cuda.empty_cache()
    print(f"[seed={seed}] Extracted h_end/h_mean {h_mean.shape} in {time.time()-t0:.1f}s", flush=True)
    return h_end, h_mean, {"seed": seed, "emb_std": round(emb_std, 6), "L0_q00": round(w_sample, 6), "causality_diff": caus_diff}


def _fit_one(Xtr, ytr, Xte, yte, story, lab, c_val):
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    return {
        "test_story": story,
        "label": lab,
        "ap": float(average_precision_score(yte, p)),
        "roc_auc": float(roc_auc_score(yte, p)),
        "f1_05": float(f1_score(yte, p >= 0.5, zero_division=0)),
    }


def eval_lopo_embeddings(X: np.ndarray, y: np.ndarray, stories_arr: np.ndarray, c_val: float = 1.0, n_jobs: int = 8):
    """Exact match to run_llama31_analysis.py make_blocks + evaluate_lopo_blocks, parallelized across folds/labels."""
    tasks = []
    x64 = X.astype(np.float64, copy=False)
    for story in STORIES:
        te = np.flatnonzero(stories_arr == story)
        tr = np.flatnonzero(stories_arr != story)
        mean = x64[tr].mean(axis=0)
        Xtr = normalize(x64[tr] - mean)
        Xte = normalize(x64[te] - mean)
        for j, lab in enumerate(LABELS):
            tasks.append((Xtr, y[tr, j], Xte, y[te, j], story, lab, c_val))
    rows = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_fit_one)(*t) for t in tasks)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--config-dir", type=Path, required=True)
    ap.add_argument("--pretrained-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--save-npz-first", action="store_true")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_all = time.time()

    src = pd.read_csv(a.source, sep="\t")
    src = pd.concat([src[src["Story"] == s] for s in STORIES], ignore_index=True)
    assert len(src) == 757, f"Expected 757 clauses, got {len(src)}"
    clause_ids = src["Clause"].astype(str).to_numpy()
    stories_arr = src["Story"].astype(str).to_numpy()
    y = src[LABELS].to_numpy(dtype=int)

    # 1. Load & evaluate pretrained baseline for 100% identical verification
    with np.load(a.pretrained_npz, allow_pickle=False) as pz:
        assert pz["clause_ids"].astype(str).tolist() == clause_ids.tolist()
        assert pz["probe_layers"].tolist() == PROBE_LAYERS
        pre_end = pz["h_end"]
        pre_mean = pz["h_mean"]

    summary_rows = []
    label_rows = []
    seed_metas = []

    print("Evaluating pretrained Llama-3.1-8B baseline across 11 layers...", flush=True)
    for pi, lay in enumerate(PROBE_LAYERS):
        for variant, arr in [("h_mean", pre_mean[:, pi, :]), ("h_end", pre_end[:, pi, :])]:
            df = eval_lopo_embeddings(arr, y, stories_arr, c_val=1.0)
            m = df.groupby("test_story")[["ap", "roc_auc", "f1_05"]].mean().mean()
            summary_rows.append({
                "model_type": "pretrained",
                "seed": -1,
                "layer": lay,
                "variant": variant,
                "macro_f1_05": float(m["f1_05"]),
                "macro_ap": float(m["ap"]),
                "macro_auc": float(m["roc_auc"]),
            })
            for lab, g in df.groupby("label"):
                label_rows.append({
                    "model_type": "pretrained",
                    "seed": -1,
                    "layer": lay,
                    "variant": variant,
                    "label": lab,
                    "f1_05": float(g["f1_05"].mean()),
                    "ap": float(g["ap"].mean()),
                    "roc_auc": float(g["roc_auc"].mean()),
                })
    pre_l12 = [r for r in summary_rows if r["layer"] == 12 and r["variant"] == "h_mean"][0]
    print(f"[CHECK] Pretrained L12 h_mean: F1={pre_l12['macro_f1_05']:.4f}, "
          f"AP={pre_l12['macro_ap']:.4f}, AUC={pre_l12['macro_auc']:.4f}", flush=True)

    # 2. Extract & evaluate untrained (random-init) models across seeds
    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()]
    for si, seed in enumerate(seeds):
        u_end, u_mean, sm = extract_untrained(a.config_dir, src, seed, device, run_causality=(si == 0))
        seed_metas.append(sm)
        if a.save_npz_first and si == 0:
            np.savez_compressed(
                a.out_dir / f"llama31_8b_untrained_seed{seed}_hidden.npz",
                clause_ids=clause_ids,
                probe_layers=np.array(PROBE_LAYERS, dtype=np.int32),
                h_end=u_end,
                h_mean=u_mean,
            )
        for pi, lay in enumerate(PROBE_LAYERS):
            for variant, arr in [("h_mean", u_mean[:, pi, :]), ("h_end", u_end[:, pi, :])]:
                df = eval_lopo_embeddings(arr, y, stories_arr, c_val=1.0)
                m = df.groupby("test_story")[["ap", "roc_auc", "f1_05"]].mean().mean()
                summary_rows.append({
                    "model_type": "untrained",
                    "seed": seed,
                    "layer": lay,
                    "variant": variant,
                    "macro_f1_05": float(m["f1_05"]),
                    "macro_ap": float(m["ap"]),
                    "macro_auc": float(m["roc_auc"]),
                })
                for lab, g in df.groupby("label"):
                    label_rows.append({
                        "model_type": "untrained",
                        "seed": seed,
                        "layer": lay,
                        "variant": variant,
                        "label": lab,
                        "f1_05": float(g["f1_05"].mean()),
                        "ap": float(g["ap"].mean()),
                        "roc_auc": float(g["roc_auc"].mean()),
                    })
        u_l12 = [r for r in summary_rows if r["model_type"] == "untrained" and r["seed"] == seed and r["layer"] == 12 and r["variant"] == "h_mean"][0]
        print(f"[seed={seed}] Untrained L12 h_mean: F1={u_l12['macro_f1_05']:.4f}, "
              f"AP={u_l12['macro_ap']:.4f}, AUC={u_l12['macro_auc']:.4f} (elapsed={time.time()-t_all:.1f}s)", flush=True)
        # Incremental save after each seed
        pd.DataFrame(summary_rows).to_csv(a.out_dir / "probe_pretrained_vs_untrained_by_seed.csv", index=False)

    # Assert different seeds actually gave different weights
    if len(seed_metas) >= 2:
        assert seed_metas[0]["L0_q00"] != seed_metas[1]["L0_q00"], "Seeds produced identical weights!"

    df_sum = pd.DataFrame(summary_rows)
    df_lab = pd.DataFrame(label_rows)
    df_sum.to_csv(a.out_dir / "probe_pretrained_vs_untrained_by_seed.csv", index=False)
    df_lab.to_csv(a.out_dir / "probe_pretrained_vs_untrained_by_label.csv", index=False)

    # Aggregate mean ± std across seeds for untrained, and join pretrained side-by-side
    pre_df = df_sum[df_sum.model_type == "pretrained"].drop(columns=["model_type", "seed"]).rename(
        columns={"macro_f1_05": "pre_f1", "macro_ap": "pre_ap", "macro_auc": "pre_auc"}
    )
    unt_agg = (
        df_sum[df_sum.model_type == "untrained"]
        .groupby(["layer", "variant"], as_index=False)
        .agg(
            unt_f1_mean=("macro_f1_05", "mean"),
            unt_f1_std=("macro_f1_05", "std"),
            unt_ap_mean=("macro_ap", "mean"),
            unt_ap_std=("macro_ap", "std"),
            unt_auc_mean=("macro_auc", "mean"),
            unt_auc_std=("macro_auc", "std"),
        )
    )
    comp = pre_df.merge(unt_agg, on=["layer", "variant"])
    comp["delta_f1"] = comp["pre_f1"] - comp["unt_f1_mean"]
    comp["delta_ap"] = comp["pre_ap"] - comp["unt_ap_mean"]
    comp["delta_auc"] = comp["pre_auc"] - comp["unt_auc_mean"]
    comp.round(4).to_csv(a.out_dir / "probe_pretrained_vs_untrained_summary.csv", index=False)

    meta = {
        "architecture": "Meta-Llama-3.1-8B (random init via AutoModelForCausalLM.from_config)",
        "config_dir": str(a.config_dir),
        "pretrained_npz": str(a.pretrained_npz),
        "seeds": seeds,
        "seed_checks": seed_metas,
        "probe_layers": PROBE_LAYERS,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (a.out_dir / "untrained_probe_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("\n=== PRETRAINED vs UNTRAINED (h_mean) ===", flush=True)
    hm = comp[comp.variant == "h_mean"][["layer", "pre_f1", "unt_f1_mean", "delta_f1", "pre_ap", "unt_ap_mean", "delta_ap", "pre_auc", "unt_auc_mean", "delta_auc"]]
    print(hm.round(4).to_string(index=False), flush=True)

    print("\n=== PRETRAINED vs UNTRAINED (h_end) ===", flush=True)
    he = comp[comp.variant == "h_end"][["layer", "pre_f1", "unt_f1_mean", "delta_f1", "pre_ap", "unt_ap_mean", "delta_ap", "pre_auc", "unt_auc_mean", "delta_auc"]]
    print(he.round(4).to_string(index=False), flush=True)
    print(f"[DONE] elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
