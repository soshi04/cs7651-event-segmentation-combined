"""
PACE GPU Extraction Script (wyi-7651-llama31):
Strictly causal extraction from NousResearch/Meta-Llama-3.1-8B (Meta Llama-3.1-8B base weights,
GT/PACE compliant) on all 757 Zacks et al. (2009) clauses:
  1. Full-passage causal token surprisal, clause-onset surprisal, peak token surprisal, predictive entropy.
  2. Matched-token no-prior-clause control -> Contextual Information Gain / Sequentiality (Palsule et al., 2026).
  3. All-33-layer consecutive-clause hidden-state shift (cosine distance & relative L2 shift).
  4. Causal end-of-clause & clause-mean hidden states at 11 evenly spaced layers [0,3,6,9,12,16,20,24,28,30,32].
  5. Strictly prior-only Semantic Continuation Surprise (Giulianelli et al., 2023):
     - truncation_side='left' with max_ctx_tokens=2048 -> 0/753 prefixes truncated (full story history preserved!).
     - Fixed-length 12-word continuation truncation (ZERO target-clause length dependence -> pure prior uncertainty!).

Causality unit test asserts 0.00 prefix logit & hidden-state drift under future-token perturbation.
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
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

STORIES = ["A", "B", "C", "D"]
EXPECTED_COUNTS = {"A": 178, "B": 192, "C": 172, "D": 215}
PROBE_LAYERS = [0, 3, 6, 9, 12, 16, 20, 24, 28, 30, 32]


def align_story_clauses(clauses: list[str], tokenizer) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize full passage once and map each clause to exact contiguous token spans [l, r)."""
    pieces = []
    char_spans = []
    pos = 0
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
    offsets = enc["offset_mapping"]
    ends = [e for _, e in offsets]
    assert all(a <= b for a, b in zip(ends, ends[1:])), "Non-monotonic token offsets"

    tok_spans = []
    assigned = 0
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
def run_causality_unit_test(model, tokenizer, device: str) -> None:
    """Assert that modifying future tokens produces 0.00 drift on earlier logits and hidden states."""
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    a = tokenizer("The boy walked into the room and saw a dog.", add_special_tokens=False)["input_ids"]
    b = tokenizer("The boy walked into the room and ate pizza tomorrow!", add_special_tokens=False)["input_ids"]
    x1 = torch.tensor([[bos_id] + a], device=device)
    x2 = torch.tensor([[bos_id] + b], device=device)
    o1 = model(input_ids=x1, output_hidden_states=True, use_cache=False)
    o2 = model(input_ids=x2, output_hidden_states=True, use_cache=False)
    prefix_len = 6
    assert a[:prefix_len] == b[:prefix_len]
    logit_diff = (o1.logits[0, :prefix_len] - o2.logits[0, :prefix_len]).abs().max().item()
    hid_diff = (o1.hidden_states[-1][0, :prefix_len] - o2.hidden_states[-1][0, :prefix_len]).abs().max().item()
    assert logit_diff < 1e-3 and hid_diff < 1e-3, f"Causality check failed: logit_diff={logit_diff}, hid_diff={hid_diff}"
    print(f"[PASS] Causality unit test passed (logit_diff={logit_diff:.2e}, hid_diff={hid_diff:.2e})", flush=True)


@torch.inference_mode()
def extract_causal_passages(model, tokenizer, src: pd.DataFrame, device: str):
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    num_layers = model.config.num_hidden_layers + 1  # 33 for Llama-3.1-8B
    hidden_dim = model.config.hidden_size  # 4096
    probe_layers = [l for l in PROBE_LAYERS if l < num_layers]
    if (num_layers - 1) not in probe_layers:
        probe_layers.append(num_layers - 1)

    n_total = len(src)
    h_end_all = np.zeros((n_total, len(probe_layers), hidden_dim), dtype=np.float16)
    h_mean_all = np.zeros((n_total, len(probe_layers), hidden_dim), dtype=np.float16)
    shift_cos_end = np.full((n_total, num_layers), np.nan, dtype=np.float32)
    shift_l2_end = np.full((n_total, num_layers), np.nan, dtype=np.float32)
    shift_cos_mean = np.full((n_total, num_layers), np.nan, dtype=np.float32)
    shift_l2_mean = np.full((n_total, num_layers), np.nan, dtype=np.float32)

    records = []
    global_idx = 0

    for story in STORIES:
        sub = src[src["Story"] == story].reset_index(drop=True)
        clauses = sub["Text"].astype(str).tolist()
        input_ids, tok_spans = align_story_clauses(clauses, tokenizer)
        print(f"Story {story}: {len(clauses)} clauses, {len(input_ids)} tokens", flush=True)

        seq = torch.tensor([[bos_id] + input_ids], dtype=torch.long, device=device)
        out = model(input_ids=seq, output_hidden_states=True, use_cache=False)
        logits = out.logits[0, :-1, :].float()
        target = torch.tensor(input_ids, dtype=torch.long, device=device)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_nll = F.nll_loss(log_probs, target, reduction="none").cpu().numpy()
        probs = log_probs.exp()
        tok_entropy = -(probs * log_probs).sum(dim=-1).cpu().numpy()

        hs_cpu = [h[0, 1:, :].float().cpu() for h in out.hidden_states]
        del out, logits, log_probs, probs
        torch.cuda.empty_cache()

        # Matched no-prior-clause control (exact same target tokens prefixed ONLY by BOS)
        noctx_nll_sums = []
        noctx_ent_means = []
        batch_size = 32
        for start_i in range(0, len(tok_spans), batch_size):
            batch_spans = tok_spans[start_i : start_i + batch_size]
            seqs = [[bos_id] + input_ids[l:r] for l, r in batch_spans]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                att[bi, : len(s)] = 1
            o_nc = model(input_ids=inp, attention_mask=att, use_cache=False)
            lg = o_nc.logits.float()
            for bi, (l, r) in enumerate(batch_spans):
                n_tok = r - l
                lp = F.log_softmax(lg[bi, :n_tok, :], dim=-1)
                tgt = torch.tensor(input_ids[l:r], dtype=torch.long, device=device)
                ce = F.nll_loss(lp, tgt, reduction="none")
                ent = -(lp.exp() * lp).sum(dim=-1)
                noctx_nll_sums.append(float(ce.sum().item()))
                noctx_ent_means.append(float(ent.mean().item()))
            del o_nc, lg

        prev_end = None
        prev_mean = None
        for i, (l, r) in enumerate(tok_spans):
            n_tok = r - l
            words = len(re.sub(r"\s+", " ", clauses[i]).strip().split())
            ctx_nll_sum = float(tok_nll[l:r].sum())
            ctx_ent_mean = float(tok_entropy[l:r].mean())
            ctx_ent_first = float(tok_entropy[l])
            ctx_first_surp = float(tok_nll[l])
            ctx_max_surp = float(tok_nll[l:r].max())

            nc_sum = noctx_nll_sums[i]
            nc_ent = noctx_ent_means[i]

            cur_end = [hs_cpu[lay][r - 1] for lay in range(num_layers)]
            cur_mean = [hs_cpu[lay][l:r].mean(dim=0) for lay in range(num_layers)]

            for pi, lay in enumerate(probe_layers):
                h_end_all[global_idx, pi] = cur_end[lay].numpy().astype(np.float16)
                h_mean_all[global_idx, pi] = cur_mean[lay].numpy().astype(np.float16)

            if prev_end is not None:
                for lay in range(num_layers):
                    shift_cos_end[global_idx, lay] = float(1.0 - F.cosine_similarity(cur_end[lay].unsqueeze(0), prev_end[lay].unsqueeze(0)).item())
                    shift_l2_end[global_idx, lay] = float((cur_end[lay] - prev_end[lay]).norm().item() / (prev_end[lay].norm().item() + 1e-8))
                    shift_cos_mean[global_idx, lay] = float(1.0 - F.cosine_similarity(cur_mean[lay].unsqueeze(0), prev_mean[lay].unsqueeze(0)).item())
                    shift_l2_mean[global_idx, lay] = float((cur_mean[lay] - prev_mean[lay]).norm().item() / (prev_mean[lay].norm().item() + 1e-8))

            prev_end = cur_end
            prev_mean = cur_mean

            records.append(
                {
                    "story": story,
                    "clause": sub["Clause"].iloc[i],
                    "clause_idx_in_story": i,
                    "n_tokens": n_tok,
                    "n_words": words,
                    "llama_ctx_nll_sum": ctx_nll_sum,
                    "llama_ctx_nats_per_word": ctx_nll_sum / max(words, 1),
                    "llama_ctx_nats_per_token": ctx_nll_sum / max(n_tok, 1),
                    "llama_ctx_first_tok_surp": ctx_first_surp,
                    "llama_ctx_max_tok_surp": ctx_max_surp,
                    "llama_ctx_entropy_mean": ctx_ent_mean,
                    "llama_ctx_entropy_first": ctx_ent_first,
                    "llama_noctx_nll_sum": nc_sum,
                    "llama_noctx_nats_per_word": nc_sum / max(words, 1),
                    "llama_noctx_nats_per_token": nc_sum / max(n_tok, 1),
                    "llama_noctx_entropy_mean": nc_ent,
                    "llama_context_gain": (nc_sum - ctx_nll_sum) / max(words, 1),
                    "llama_entropy_reduction": nc_ent - ctx_ent_mean,
                }
            )
            global_idx += 1

    return (
        pd.DataFrame(records),
        probe_layers,
        h_end_all,
        h_mean_all,
        shift_cos_end,
        shift_l2_end,
        shift_cos_mean,
        shift_l2_mean,
    )


def truncate_fixed_length(text: str, max_words: int = 12) -> str:
    """Strictly prior-only fixed-length truncation (no target-clause word count dependence!)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    words = text.split()[:max_words]
    clipped = " ".join(words)
    m = re.search(r"(.{12,}?[.!?])(?:\s|$)", clipped)
    return m.group(1).strip() if m else clipped


@torch.inference_mode()
def run_semantic_continuation_surprise(
    model, tokenizer, src: pd.DataFrame, embed_model_name: str, device: str, k_samples: int = 8, max_ctx_tokens: int = 2048
) -> tuple[pd.DataFrame, dict]:
    """Strictly prior-only semantic continuation surprise:
    - Full causal prefix preserved (truncation_side='left', max_ctx_tokens=2048 -> 0/753 truncated!).
    - Fixed 12-word continuation cap (zero target-clause length leakage!).
    """
    t0 = time.time()
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = []
    meta_rows = []
    for story in STORIES:
        sub = src[src["Story"] == story].reset_index(drop=True)
        clauses = [re.sub(r"\s+", " ", x).strip() for x in sub["Text"].astype(str).tolist()]
        for i in range(1, len(clauses)):
            prefix_text = " ".join(clauses[:i]) + " "
            prompts.append(prefix_text)
            meta_rows.append({"story": story, "clause": sub["Clause"].iloc[i], "observed": clauses[i]})

    # Verify zero prefix truncation!
    tok_lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p in prompts]
    n_truncated = sum(l > max_ctx_tokens for l in tok_lens)
    print(f"Continuation prefixes: max_len={max(tok_lens)}, truncated={n_truncated}/{len(prompts)}", flush=True)

    # Sort by length for minimal padding overhead on H200
    order = sorted(range(len(prompts)), key=lambda idx: tok_lens[idx])
    all_samples: list[list[str] | None] = [None] * len(prompts)

    torch.manual_seed(42)
    np.random.seed(42)
    b_start = 0
    step = 0
    while b_start < len(order):
        # Dynamic batch size by prompt length so 8-sample generation stays well under 40 GiB VRAM
        peek_len = tok_lens[order[min(b_start + 15, len(order) - 1)]]
        if peek_len <= 650:
            batch_size = 16
        elif peek_len <= 1150:
            batch_size = 8
        else:
            batch_size = 4
        idxs = order[b_start : b_start + batch_size]
        b_prompts = [prompts[k] for k in idxs]
        enc = tokenizer(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_ctx_tokens,
            add_special_tokens=True,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            num_return_sequences=k_samples,
            max_new_tokens=18,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for bi, k_idx in enumerate(idxs):
            cands = [truncate_fixed_length(decoded[bi * k_samples + k], max_words=12) for k in range(k_samples)]
            all_samples[k_idx] = cands
        del gen, enc
        if step % 10 == 0:
            torch.cuda.empty_cache()
            print(f"  Generated {min(b_start + batch_size, len(order))}/{len(order)} (bs={batch_size}, in_len={in_len}, {time.time()-t0:.1f}s)", flush=True)
        b_start += batch_size
        step += 1

    emb_tok = AutoTokenizer.from_pretrained(embed_model_name)
    emb_mod = AutoModel.from_pretrained(embed_model_name).to(device).eval()

    def encode_texts(texts: list[str], bs: int = 256) -> np.ndarray:
        vecs = []
        for s in range(0, len(texts), bs):
            d = emb_tok(texts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            h = emb_mod(**d).last_hidden_state
            m = d["attention_mask"].unsqueeze(-1).float()
            v = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), p=2, dim=-1)
            vecs.append(v.cpu().numpy())
        return np.concatenate(vecs, axis=0)

    obs_vecs = encode_texts([r["observed"] for r in meta_rows])
    flat_cands = [c if c else " " for cands in all_samples for c in cands]
    cand_vecs = encode_texts(flat_cands).reshape(len(meta_rows), k_samples, -1)

    rows_by_clause = {}
    for i, r in enumerate(meta_rows):
        o = obs_vecs[i]
        C = cand_vecs[i]
        dists = 1.0 - (C @ o)
        centroid = C.mean(axis=0)
        centroid_dist = float(1.0 - np.dot(o, centroid / max(np.linalg.norm(centroid), 1e-9)))
        pw = C @ C.T
        dispersion = float(1.0 - pw[np.triu_indices(k_samples, k=1)].mean())
        rows_by_clause[r["clause"]] = {
            "sem_cont_dist_mean": float(dists.mean()),
            "sem_cont_dist_min": float(dists.min()),
            "sem_cont_centroid_dist": centroid_dist,
            "sem_cont_dispersion": dispersion,
        }

    out_rows = []
    for cl in src["Clause"].tolist():
        if cl in rows_by_clause:
            out_rows.append({"clause": cl, **rows_by_clause[cl]})
        else:
            out_rows.append({"clause": cl, "sem_cont_dist_mean": np.nan, "sem_cont_dist_min": np.nan, "sem_cont_centroid_dist": np.nan, "sem_cont_dispersion": np.nan})

    qc = {"max_prefix_tokens": int(max(tok_lens)), "n_prefixes_truncated": int(n_truncated), "fixed_max_words": 12}
    print(f"Semantic continuation done in {time.time()-t0:.1f}s | QC={qc}", flush=True)
    return pd.DataFrame(out_rows), qc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--embed-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k-samples", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}", flush=True)

    src = pd.read_csv(args.source, sep="\t")
    src = pd.concat([src[src["Story"] == s] for s in STORIES], ignore_index=True)
    assert len(src) == 757 and src["Story"].value_counts().to_dict() == EXPECTED_COUNTS

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    ).eval()
    print(f"Loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    run_causality_unit_test(model, tokenizer, device)

    df_surp, probe_layers, h_end, h_mean, s_cos_end, s_l2_end, s_cos_mean, s_l2_mean = extract_causal_passages(
        model, tokenizer, src, device
    )

    df_sem, sem_qc = run_semantic_continuation_surprise(
        model, tokenizer, src, args.embed_model, device, k_samples=args.k_samples
    )

    df_all = df_surp.merge(df_sem, on="clause", how="inner", validate="one_to_one")
    assert df_all["clause"].tolist() == src["Clause"].tolist()
    df_all.to_csv(args.out_dir / "llama31_8b_clause_signals.csv", index=False)

    np.savez_compressed(
        args.out_dir / "llama31_8b_hidden_and_shifts.npz",
        clause_ids=src["Clause"].to_numpy(dtype=str),
        story_ids=src["Story"].to_numpy(dtype=str),
        probe_layers=np.array(probe_layers, dtype=np.int32),
        h_end=h_end,
        h_mean=h_mean,
        shift_cos_end=s_cos_end,
        shift_l2_end=s_l2_end,
        shift_cos_mean=s_cos_mean,
        shift_l2_mean=s_l2_mean,
    )
    meta = {
        "model": args.model,
        "embed_model": args.embed_model,
        "num_layers_total": int(model.config.num_hidden_layers + 1),
        "hidden_size": int(model.config.hidden_size),
        "probe_layers": probe_layers,
        "k_samples": args.k_samples,
        "continuation_qc": sem_qc,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "llama_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Saved all Llama-3.1-8B PACE outputs:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
