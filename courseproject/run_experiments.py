"""Entry point to run Test 1 (Simple LLM Pass) and Test 2 (Multi-Agent + Grammar + Memory)."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from src.data import load_stories
from src.evaluate import compare_tests, format_comparison_report, score_predictions
from src.llm_client import LLMClient
from src.test1_simple import run_test1_on_story
from src.test2_multiagent import run_test2_on_story


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zacks (2009) Event Segmentation Experiments.")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name (default: gpt-4o-mini).")
    parser.add_argument(
        "--stories",
        nargs="+",
        default=["A"],
        help="Story IDs to evaluate (choices: A, B, C, D; default: A).",
    )
    parser.add_argument(
        "--max-clauses",
        type=int,
        default=None,
        help="Optional cap on clauses per story for quick smoke tests.",
    )
    parser.add_argument("--out-dir", default="results", help="Directory to save predictions and summary.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stories = load_stories()
    selected = {
        sid: (stories[sid][: args.max_clauses] if args.max_clauses else stories[sid])
        for sid in args.stories
    }

    # --- Test 1: Simple LLM Pass ---
    llm1 = LLMClient(model=args.model, cache_dir=out_dir / "cache")
    t1_records: list[dict] = []
    for sid, clauses in selected.items():
        t1_records.extend(run_test1_on_story(clauses, llm=llm1))

    # --- Test 2: Full Multi-Agent + Grammar + Memory (stories run in parallel, independent memory) ---
    llm2 = LLMClient(model=args.model, cache_dir=out_dir / "cache")
    t2_by_story: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=len(selected)) as story_pool:
        futures = {
            sid: story_pool.submit(run_test2_on_story, clauses, llm2)
            for sid, clauses in selected.items()
        }
        for sid in args.stories:
            t2_by_story[sid] = futures[sid].result()
    t2_records: list[dict] = []
    for sid in args.stories:
        t2_records.extend(t2_by_story[sid])

    # --- Scoring & Comparison ---
    s1 = score_predictions(t1_records)
    s2 = score_predictions(t2_records)
    s2_wave12 = score_predictions(t2_records, pred_key="wave12_pred")
    comp = compare_tests(t1_records, t2_records)

    usage1 = {**asdict(llm1.stats), "estimated_cost_usd": llm1.stats.estimated_cost_usd(args.model)}
    usage2 = {**asdict(llm2.stats), "estimated_cost_usd": llm2.stats.estimated_cost_usd(args.model)}

    report = format_comparison_report(s1, s2, comp, usage1, usage2)
    print("\n" + report)
    print(
        f"\n[Ablation check] Test 2 before Coordinator (Wave 1+2 only) Macro-F1: "
        f"{s2_wave12['overall']['macro_f1']:.3f} vs. with Coordinator: {s2['overall']['macro_f1']:.3f}"
    )

    tag = f"{args.model}_{''.join(args.stories)}" + (f"_n{args.max_clauses}" if args.max_clauses else "")
    (out_dir / f"test1_{tag}.json").write_text(json.dumps(t1_records, indent=2), encoding="utf-8")
    (out_dir / f"test2_{tag}.json").write_text(json.dumps(t2_records, indent=2), encoding="utf-8")
    summary = {
        "model": args.model,
        "stories": args.stories,
        "max_clauses": args.max_clauses,
        "test1_scores": s1,
        "test2_scores": s2,
        "test2_wave12_scores": s2_wave12,
        "comparison": comp,
        "usage": {"test1": usage1, "test2": usage2},
    }
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_dir}/summary_{tag}.json")


if __name__ == "__main__":
    main()
