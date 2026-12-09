"""
PACE GPU Controlled-Context Zero-Shot Evaluation (wyi-7651-llama31-zs):
Fixed Meta Llama-3.1-8B-Instruct (NousResearch/Meta-Llama-3.1-8B-Instruct, GT/PACE compliant)
evaluating exact calibrated P(Yes) log-odds across w=0, w=3, and full causal passage on all
757 Zacks et al. (2009) clauses x 6 dimensions (13,626 prompts, zero truncation).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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


def build_prompt(tokenizer, context_clauses: list[str], target_clause: str, label: str) -> str:
    if context_clauses:
        ctx_str = " ".join(context_clauses)
        user_msg = (
            f"Narrative context so far:\n\"{ctx_str}\"\n\n"
            f"Target clause (the very next clause):\n\"{target_clause}\"\n\n"
            f"Situation dimension: {label}\n"
            f"Question: {LABEL_DEFS[label]}\n"
            f"Answer with a single word: Yes or No."
        )
    else:
        user_msg = (
            f"Target narrative clause (no prior context provided):\n\"{target_clause}\"\n\n"
            f"Situation dimension: {label}\n"
            f"Question: {LABEL_DEFS[label]}\n"
            f"Answer with a single word: Yes or No."
        )
    msgs = [
        {
            "role": "system",
            "content": "You are a precise cognitive-science annotator coding narrative clauses according to Zacks et al. (2009) Event Indexing criteria. Reply with only Yes or No.",
        },
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    src = pd.read_csv(args.source, sep="\t")
    src = pd.concat([src[src["Story"] == s] for s in STORIES], ignore_index=True)
    assert len(src) == 757

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    ).eval()
    print(f"Loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"Yes token id={yes_id} ({tokenizer.decode([yes_id])}), No token id={no_id} ({tokenizer.decode([no_id])})", flush=True)

    jobs = []
    for ctx_mode in ["w0", "w3", "full"]:
        for story in STORIES:
            sub = src[src["Story"] == story].reset_index(drop=True)
            clauses = [re.sub(r"\s+", " ", x).strip() for x in sub["Text"].astype(str).tolist()]
            for i, target_c in enumerate(clauses):
                ctx = [] if ctx_mode == "w0" else (clauses[max(0, i - 3) : i] if ctx_mode == "w3" else clauses[:i])
                for lab in LABELS:
                    jobs.append(
                        {
                            "ctx_mode": ctx_mode,
                            "story": story,
                            "clause": sub["Clause"].iloc[i],
                            "label": lab,
                            "actual": int(sub[lab].iloc[i]),
                            "prompt": build_prompt(tokenizer, ctx, target_c, lab),
                        }
                    )

    max_prompt_toks = max(len(tokenizer.encode(j["prompt"], add_special_tokens=False)) for j in jobs[::10])
    print(f"Scoring {len(jobs)} prompts (sampled max_toks={max_prompt_toks}, max_length=4096)...", flush=True)

    order = sorted(range(len(jobs)), key=lambda k: len(jobs[k]["prompt"]))
    scores = np.zeros(len(jobs), dtype=np.float32)
    log_odds = np.zeros(len(jobs), dtype=np.float32)

    for b_start in range(0, len(order), args.batch_size):
        idxs = order[b_start : b_start + args.batch_size]
        batch_prompts = [jobs[k]["prompt"] for k in idxs]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
            add_special_tokens=False,
        ).to(device)
        out = model(**enc, use_cache=False)
        last_logits = out.logits[:, -1, :].float()
        diff = last_logits[:, yes_id] - last_logits[:, no_id]
        p_yes = torch.sigmoid(diff).cpu().numpy()
        d_np = diff.cpu().numpy()
        for bi, k in enumerate(idxs):
            scores[k] = p_yes[bi]
            log_odds[k] = d_np[bi]
        if (b_start // args.batch_size) % 40 == 0:
            print(f"  Scored {min(b_start + args.batch_size, len(order))}/{len(order)} ({time.time()-t0:.1f}s)", flush=True)

    rows = [
        {
            "ctx_mode": j["ctx_mode"],
            "story": j["story"],
            "clause": j["clause"],
            "label": j["label"],
            "actual": j["actual"],
            "p_yes": float(scores[k]),
            "log_odds": float(log_odds[k]),
        }
        for k, j in enumerate(jobs)
    ]
    pd.DataFrame(rows).to_csv(args.out_dir / "llama31_8b_instruct_zeroshot.csv", index=False)
    meta = {"model": args.model, "n_prompts": len(jobs), "elapsed_s": round(time.time() - t0, 1)}
    (args.out_dir / "llama_zeroshot_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Llama-3.1-8B-Instruct zero-shot complete:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
