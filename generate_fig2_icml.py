#!/usr/bin/env python3
"""Generate ICML Figure 2: cross-model comparison and dimension profile.

Reads the repository's saved experimental outputs and writes a crisp
single-column (3.25 in = 8.255 cm) vector PDF plus a 300-DPI PNG.
Uses only the Python standard library; rendering requires pdflatex and Ghostscript.
"""

from __future__ import annotations

import csv
import io
import math
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LLAMA_DIR = ROOT / "cs7651-event-segmentation-llama31/results/llama31_analysis"
UNIFIED = LLAMA_DIR / "llama31_unified_per_story_label.csv"
LLAMA_LAYER = LLAMA_DIR / "llama31_layer_probing.csv"
LLAMA_LABEL = LLAMA_DIR / "llama31_layer_per_label.csv"
AGENT_LABEL = ROOT / "courseproject/results/paper_agent_per_story_label.csv"
PYTHIA_ZIP = ROOT / "pythia_410m_probe_results.zip"

OUT_TEX = ROOT / "fig2_icml.tex"
OUT_PDF = ROOT / "fig2_icml.pdf"
OUT_PNG = ROOT / "fig2_icml.png"

LABELS = ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"]
LABEL_SHORT = ["Time", "Space", "Object", "Char.", "Cause", "Goal"]

# Perceptually uniform and colorblind-safe (viridis).
VIRIDIS = [
    (68, 1, 84), (72, 24, 106), (71, 45, 123), (66, 64, 134),
    (59, 82, 139), (51, 99, 141), (44, 114, 142), (38, 130, 142),
    (33, 145, 140), (31, 161, 135), (46, 176, 126), (74, 193, 109),
    (115, 208, 86), (165, 219, 54), (216, 226, 25), (253, 231, 37),
]


def mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("Cannot average an empty list")
    return sum(xs) / len(xs)


def tex_escape(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}")
             .replace("&", r"\&").replace("%", r"\%")
             .replace("_", r"\_").replace("#", r"\#"))


def viridis_rgb(value: float, vmin: float = 0.28, vmax: float = 0.85) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    p = t * (len(VIRIDIS) - 1)
    lo, hi = int(math.floor(p)), min(len(VIRIDIS) - 1, int(math.floor(p)) + 1)
    a = p - lo
    return tuple(round(VIRIDIS[lo][i] * (1 - a) + VIRIDIS[hi][i] * a) for i in range(3))


def aggregate_rows(rows: list[dict], story_key: str, score_key: str) -> tuple[list[float], dict[str, float]]:
    """Return story-macro and label-macro F1, both with equal-weight averaging."""
    by_story: dict[str, list[float]] = defaultdict(list)
    by_label: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = float(row[score_key])
        by_story[row[story_key]].append(value)
        by_label[row["label"]].append(value)
    story_values = [mean(by_story[s]) for s in sorted(by_story)]
    label_values = {label: mean(by_label[label]) for label in LABELS}
    return story_values, label_values


def load_data() -> tuple[list[dict], list[tuple[str, dict[str, float]]]]:
    with UNIFIED.open(newline="") as f:
        unified_rows = list(csv.DictReader(f))
    unified_by_arm: dict[str, list[dict]] = defaultdict(list)
    for row in unified_rows:
        unified_by_arm[row["arm"]].append(row)

    with AGENT_LABEL.open(newline="") as f:
        agent_rows = list(csv.DictReader(f))
    agents_by_system: dict[str, list[dict]] = defaultdict(list)
    for row in agent_rows:
        agents_by_system[row["system"]].append(row)

    with zipfile.ZipFile(PYTHIA_ZIP) as zf:
        folds = list(csv.DictReader(io.TextIOWrapper(zf.open("pythia_410m_probe_folds.csv"))))
    pythia_event = [
        row for row in folds
        if row["target_type"] == "event_labels"
        and int(row["training_step"]) == 143000
        and int(row["layer"]) == 12
    ]

    with LLAMA_LAYER.open(newline="") as f:
        llama_summary = next(
            row for row in csv.DictReader(f)
            if int(row["layer"]) == 12 and row["variant"] == "h_mean"
        )
    with LLAMA_LABEL.open(newline="") as f:
        llama_label_rows = [
            row for row in csv.DictReader(f)
            if int(row["layer"]) == 12 and row["variant"] == "h_mean"
        ]
    llama_labels = {row["label"]: float(row["f1_05"]) for row in llama_label_rows}

    def from_unified(arm: str) -> tuple[list[float], dict[str, float]]:
        return aggregate_rows(unified_by_arm[arm], "test_story", "f1_05")

    def from_agent(system: str) -> tuple[list[float], dict[str, float]]:
        return aggregate_rows(agents_by_system[system], "story", "f1")

    pythia_stories, pythia_labels = aggregate_rows(pythia_event, "test_story", "f1_05")

    specs = [
        ("Structure only", "baseline", from_unified("structure_only")),
        ("Llama ZS (full)", "zeroshot", from_unified("zeroshot_llama31_full")),
        ("GPT Simple", "zeroshot", from_agent("GPT-4o-mini Simple")),
        ("Llama ZS ($w{=}3$)", "zeroshot", from_unified("zeroshot_llama31_w3")),
        ("MiniLM + structure", "baseline", from_unified("minilm_text_baseline")),
        ("DistilRoBERTa", "baseline", from_unified("distilroberta_matched")),
        ("GPT state-tracking", "agent", from_agent("GPT-4o-mini Multi-Agent")),
        ("Hybrid probe + ZS", "hybrid", from_unified("hybrid_llama_probe_plus_zeroshot")),
        ("Pythia-410M probe", "probe", (pythia_stories, pythia_labels)),
        ("Llama-3.1-8B probe", "probe", ([], llama_labels)),
    ]

    methods = []
    for name, kind, (stories, labels) in specs:
        score = (float(llama_summary["mean_story_macro_F1_05"])
                 if name == "Llama-3.1-8B probe" else mean(stories))
        methods.append({"name": name, "kind": kind, "score": score, "stories": stories, "labels": labels})

    heatmap_names = [
        "GPT Simple", "GPT state-tracking", "MiniLM + structure",
        "Pythia-410M probe", "Llama-3.1-8B probe",
    ]
    lookup = {row["name"]: row for row in methods}
    heatmap = [(name, lookup[name]["labels"]) for name in heatmap_names]
    return methods, heatmap


def build_tex(methods: list[dict], heatmap: list[tuple[str, dict[str, float]]]) -> str:
    # Exact ICML single-column width: 3.25 in = 8.255 cm.
    # Compact, balanced vertical height (~9.65 cm) with zero footnote clutter.
    width, height = 8.255, 9.65

    # Panel (a) horizontal plot range: uses full single-column width cleanly
    x0, x1 = 3.00, 8.05
    fmin, fmax = 0.33, 0.78

    def sx(v: float) -> float:
        return x0 + (v - fmin) / (fmax - fmin) * (x1 - x0)

    # Consistent Okabe-Ito colorblind-safe palette (matching Fig 1)
    styles = {
        "baseline": ("baseGray", "rectangle"),
        "zeroshot": ("zeroOrange", "circle"),
        "agent": ("agentTeal", "regular polygon,regular polygon sides=3"),
        "probe": ("probeBlue", "diamond"),
        "hybrid": ("hybridPurple", "star,star points=5"),
    }

    # Panel (a) vertical geometry
    y_start = 8.48
    y_step = 0.415
    y_last = y_start - (len(methods) - 1) * y_step  # ~4.745
    axis_y = y_last - 0.30                           # ~4.445
    top_grid_y = y_start + 0.22

    # Reference score: best zero-shot agent (GPT state-tracking)
    agent_score = next(m["score"] for m in methods if m["kind"] == "agent")

    ticks = []
    for value in [0.40, 0.50, 0.60, 0.70]:
        x = sx(value)
        ticks.append(rf"\draw[gridGray,line width=.4pt] ({x:.3f},{axis_y:.3f}) -- ({x:.3f},{top_grid_y:.3f});")
        ticks.append(rf"\draw[ink,line width=.5pt] ({x:.3f},{axis_y:.3f}) -- ({x:.3f},{axis_y-0.07:.3f});")
        ticks.append(rf"\node[anchor=north,font=\fontsize{{6.4}}{{7}}\selectfont,text=ink] at ({x:.3f},{axis_y-0.09:.3f}) {{{value:.1f}}};")

    # Subtle vertical dashed guide at best agentic system
    ticks.append(
        rf"\draw[agentTeal!65!white,dashed,line width=.55pt] ({sx(agent_score):.3f},{axis_y:.3f}) -- ({sx(agent_score):.3f},{top_grid_y:.3f});"
    )

    row_tints = []
    for i in range(len(methods)):
        if i % 2 == 1:
            y = y_start - i * y_step
            row_tints.append(
                rf"\fill[rowTint] ({x0:.3f},{y-y_step/2:.3f}) rectangle ({x1:.3f},{y+y_step/2:.3f});"
            )

    plot = []
    jitters = [-0.075, -0.025, 0.025, 0.075]
    for i, row in enumerate(methods):
        y = y_start - i * y_step
        color, mark = styles[row["kind"]]
        weight = r"\bfseries" if row["kind"] in ("probe", "agent") else ""
        plot.append(
            rf"\node[anchor=east,font=\fontsize{{6.6}}{{7.2}}\selectfont{weight},text=ink] at ({x0-0.14:.3f},{y:.3f}) {{{tex_escape(row['name'])}}};"
        )
        plot.append(rf"\draw[lineGray,line width=.45pt] ({x0:.3f},{y:.3f}) -- ({sx(row['score']):.3f},{y:.3f});")
        for j, value in enumerate(row["stories"]):
            plot.append(
                rf"\fill[{color}!40] ({sx(value):.3f},{y+jitters[j]:.3f}) circle (0.028cm);"
            )
        msize = "4.6pt" if row["kind"] != "hybrid" else "5.2pt"
        plot.append(
            rf"\node[draw=white,line width=.35pt,fill={color},minimum size={msize},inner sep=0pt,{mark}] at ({sx(row['score']):.3f},{y:.3f}) {{}};"
        )
        plot.append(
            rf"\node[anchor=west,font=\fontsize{{6.4}}{{7}}\selectfont\bfseries,text={color}] at ({sx(row['score'])+0.11:.3f},{y:.3f}) {{{row['score']:.3f}}};"
        )

    # Clean, evenly spaced single-row legend (dark ink, zero overlap)
    legend_items = [
        ("baseline", "Baseline"),
        ("zeroshot", "Zero-shot"),
        ("agent", "Agentic"),
        ("probe", "Probe"),
        ("hybrid", "Hybrid"),
    ]
    legend = []
    legend_x = [0.22, 1.88, 3.68, 5.28, 6.68]
    legend_y = 8.98
    for (kind, label), lx in zip(legend_items, legend_x):
        color, mark = styles[kind]
        msize = "3.8pt" if kind != "hybrid" else "4.4pt"
        legend.append(rf"\node[fill={color},minimum size={msize},inner sep=0pt,{mark}] at ({lx:.3f},{legend_y:.3f}) {{}};")
        legend.append(rf"\node[anchor=west,font=\fontsize{{6.2}}{{6.8}}\selectfont,text=ink] at ({lx+0.12:.3f},{legend_y:.3f}) {{{label}}};")

    # -------------------------------------------------------------------------
    # Panel (b) compact model-by-dimension heatmap
    # -------------------------------------------------------------------------
    heat = []
    hx0 = 2.66
    cw = 0.885
    ch = 0.48
    gap_cg = 0.08  # Subtle visual break between surface-tractable (4) and Cause/Goal (2)
    hy_top = 2.62

    def col_x(c: int) -> float:
        return hx0 + c * cw + (gap_cg if c >= 4 else 0.0)

    for c, short in enumerate(LABEL_SHORT):
        heat.append(
            rf"\node[anchor=south,font=\fontsize{{6.3}}{{6.8}}\selectfont\bfseries,text=ink] at ({col_x(c)+cw/2:.3f},{hy_top+0.07:.3f}) {{{short}}};"
        )

    for r, (name, values) in enumerate(heatmap):
        cy = hy_top - (r + 0.5) * ch
        is_probe = "probe" in name.lower()
        weight = r"\bfseries" if is_probe else ""
        heat.append(
            rf"\node[anchor=east,font=\fontsize{{6.5}}{{7}}\selectfont{weight},text=ink] at ({hx0-0.12:.3f},{cy:.3f}) {{{tex_escape(name)}}};"
        )
        for c, label in enumerate(LABELS):
            v = values[label]
            rgb = viridis_rgb(v)
            cname = f"hm{r}_{c}"
            x_left, y_bottom = col_x(c), hy_top - (r + 1) * ch
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            text_color = "ink" if lum > 142 else "white"
            heat.append(rf"\definecolor{{{cname}}}{{RGB}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}")
            heat.append(
                rf"\filldraw[fill={cname},draw=white,line width=.65pt] ({x_left:.3f},{y_bottom:.3f}) rectangle ({x_left+cw:.3f},{y_bottom+ch:.3f});"
            )
            heat.append(
                rf"\node[font=\fontsize{{6.3}}{{6.6}}\selectfont\bfseries,text={text_color}] at ({x_left+cw/2:.3f},{cy:.3f}) {{{v:.2f}}};"
            )

    # Crisp outer borders around the 4-col and 2-col heatmap blocks
    y_bot = hy_top - len(heatmap) * ch
    heat.append(rf"\draw[ink,line width=.5pt] ({col_x(0):.3f},{y_bot:.3f}) rectangle ({col_x(3)+cw:.3f},{hy_top:.3f});")
    heat.append(rf"\draw[ink,line width=.5pt] ({col_x(4):.3f},{y_bot:.3f}) rectangle ({col_x(5)+cw:.3f},{hy_top:.3f});")

    return rf"""\documentclass{{article}}
\usepackage[paperwidth={width}cm,paperheight={height}cm,margin=0cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[scaled=0.92]{{helvet}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\usepackage{{tikz}}
\usetikzlibrary{{shapes.geometric,plotmarks}}
\pagestyle{{empty}}
\definecolor{{ink}}{{RGB}}{{30, 41, 59}}
\definecolor{{lineGray}}{{RGB}}{{203, 213, 225}}
\definecolor{{gridGray}}{{RGB}}{{235, 240, 245}}
\definecolor{{rowTint}}{{RGB}}{{248, 250, 252}}
\definecolor{{baseGray}}{{RGB}}{{100, 116, 139}}
\definecolor{{zeroOrange}}{{RGB}}{{213, 94, 0}}
\definecolor{{agentTeal}}{{RGB}}{{0, 158, 115}}
\definecolor{{probeBlue}}{{RGB}}{{0, 114, 178}}
\definecolor{{hybridPurple}}{{RGB}}{{136, 34, 85}}
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\path[use as bounding box] (0,0) rectangle ({width},{height});

% Panel (a)
\node[anchor=west,font=\fontsize{{8.2}}{{9.2}}\selectfont\bfseries,text=ink] at (0.14,9.38) {{(a) Probes outperform agentic prediction}};
{chr(10).join(legend)}
{chr(10).join(row_tints)}
{chr(10).join(ticks)}
{chr(10).join(plot)}
\draw[ink,line width=.6pt] ({x0:.3f},{axis_y:.3f}) -- ({x1:.3f},{axis_y:.3f});
\draw[ink,line width=.6pt] ({x0:.3f},{axis_y:.3f}) -- ({x0:.3f},{top_grid_y:.3f});
\node[anchor=north,font=\fontsize{{6.8}}{{7.4}}\selectfont\bfseries,text=ink] at ({(x0+x1)/2:.3f},{axis_y-0.36:.3f}) {{Mean story-macro F1}};

% Subtle horizontal divider between panels
\draw[lineGray,line width=.45pt] (0.14,3.62) -- ({width-0.14:.3f},3.62);

% Panel (b)
\node[anchor=west,font=\fontsize{{8.2}}{{9.2}}\selectfont\bfseries,text=ink] at (0.14,3.30) {{(b) Where each approach succeeds and fails}};
{chr(10).join(heat)}
\end{{tikzpicture}}
\end{{document}}
"""


def render() -> None:
    methods, heatmap = load_data()
    OUT_TEX.write_text(build_tex(methods, heatmap), encoding="utf-8")

    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    subprocess.run(
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", OUT_TEX.name],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    gs = shutil.which("gs") or "/usr/local/bin/gs"
    if Path(gs).exists():
        subprocess.run([
            gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
            "-sDEVICE=png16m", "-r300", f"-sOutputFile={OUT_PNG}", str(OUT_PDF),
        ], check=True)
    else:
        print("Warning: Ghostscript not found; skipping PNG export")

    for suffix in (".aux", ".log"):
        generated = ROOT / f"fig2_icml{suffix}"
        if generated.exists():
            generated.unlink()

    print("Figure 2 data:")
    for row in methods:
        print(f"  {row['name']:<24} {row['score']:.3f}")
    print(f"Wrote {OUT_PDF}")
    if OUT_PNG.exists():
        print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    render()
