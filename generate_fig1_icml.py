#!/usr/bin/env python3
"""
Generate camera-ready ICML Figure 1 (vector PDF + 300-DPI PNG) directly from
experimental outputs in this repository:
  - courseproject/results/paper_agent_summary.csv
  - cs7651-event-segmentation-llama31/results/llama31_analysis/llama31_layer_probing.csv
  - pythia_410m_probe_results.zip (pythia_410m_probe_summary.csv)

Zero third-party Python dependencies (uses stdlib + TeX Live pdflatex + Ghostscript).
"""

import csv
import io
import math
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT_CSV = ROOT / "courseproject/results/paper_agent_summary.csv"
LLAMA_CSV = ROOT / "cs7651-event-segmentation-llama31/results/llama31_analysis/llama31_layer_probing.csv"
PYTHIA_ZIP = ROOT / "pythia_410m_probe_results.zip"

OUT_TEX = ROOT / "fig1_icml.tex"
OUT_PDF = ROOT / "fig1_icml.pdf"
OUT_PNG = ROOT / "fig1_icml.png"

# Viridis 16-stop lookup table (perceptually uniform, colorblind-safe)
VIRIDIS_STOPS = [
    (68, 1, 84),
    (72, 24, 106),
    (71, 45, 123),
    (66, 64, 134),
    (59, 82, 139),
    (51, 99, 141),
    (44, 114, 142),
    (38, 130, 142),
    (33, 145, 140),
    (31, 161, 135),
    (46, 176, 126),
    (74, 193, 109),
    (115, 208, 86),
    (165, 219, 54),
    (216, 226, 25),
    (253, 231, 37),
]


def viridis_rgb(val: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    pos = t * (len(VIRIDIS_STOPS) - 1)
    lo = int(math.floor(pos))
    hi = min(len(VIRIDIS_STOPS) - 1, lo + 1)
    frac = pos - lo
    c0, c1 = VIRIDIS_STOPS[lo], VIRIDIS_STOPS[hi]
    return (
        int(round(c0[0] + frac * (c1[0] - c0[0]))),
        int(round(c0[1] + frac * (c1[1] - c0[1]))),
        int(round(c0[2] + frac * (c1[2] - c0[2]))),
    )


def load_data():
    agents = {}
    with open(AGENT_CSV, newline="") as f:
        for r in csv.DictReader(f):
            agents[r["system"]] = float(r["mean_story_macro_f1"])

    llama_l12 = None
    with open(LLAMA_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == 12 and r["variant"] == "h_mean":
                llama_l12 = {
                    "ap": float(r["mean_story_macro_AP"]),
                    "f1": float(r["mean_story_macro_F1_05"]),
                }
                break
    assert llama_l12 is not None, "Could not find Llama-3.1-8B layer 12 h_mean"

    with zipfile.ZipFile(PYTHIA_ZIP) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("pythia_410m_probe_summary.csv"))))
    ev = [r for r in rows if r["target_type"] == "event_labels"]
    steps = sorted(set(int(r["training_step"]) for r in ev))
    layers = sorted(set(int(r["layer"]) for r in ev))
    ap_grid = {(int(r["training_step"]), int(r["layer"])): float(r["mean_story_macro_AP"]) for r in ev}
    f1_grid = {(int(r["training_step"]), int(r["layer"])): float(r["mean_story_macro_F1_05"]) for r in ev}

    final_step = max(steps)
    pythia_final_l12 = {
        "step": final_step,
        "ap": ap_grid[(final_step, 12)],
        "f1": f1_grid[(final_step, 12)],
    }

    return {
        "simple_f1": agents["GPT-4o-mini Simple"],
        "multi_f1": agents["GPT-4o-mini Multi-Agent"],
        "pythia_f1": pythia_final_l12["f1"],
        "pythia_ap": pythia_final_l12["ap"],
        "llama_f1": llama_l12["f1"],
        "llama_ap": llama_l12["ap"],
        "steps": steps,
        "layers": layers,
        "ap_grid": ap_grid,
    }


def fmt_score(x: float) -> str:
    return f"{x:.3f}".lstrip("0")


def build_tex(d: dict) -> str:
    # -------------------------------------------------------------------------
    # Panel B dot-plot x mapping: F1 in [0.50, 0.74] -> x in [11.60, 14.90]
    # -------------------------------------------------------------------------
    f1_min, f1_max = 0.50, 0.74
    dot_x0, dot_x1 = 11.90, 15.20

    def fx(val: float) -> float:
        return dot_x0 + (val - f1_min) / (f1_max - f1_min) * (dot_x1 - dot_x0)

    x_simple = fx(d["simple_f1"])
    x_multi = fx(d["multi_f1"])
    x_pythia = fx(d["pythia_f1"])
    x_llama = fx(d["llama_f1"])
    gap_pythia = d["pythia_f1"] - d["multi_f1"]
    gap_llama = d["llama_f1"] - d["multi_f1"]

    # -------------------------------------------------------------------------
    # Panel C heatmap geometry (x starts at 16.45, clean room for y-axis label)
    # -------------------------------------------------------------------------
    steps = d["steps"]
    layers = d["layers"]
    n_cols = len(steps)
    n_rows = len(layers)
    hm_x0, hm_y0 = 16.85, 1.15
    cell_w = 0.25
    cell_h = 0.44
    hm_w = n_cols * cell_w  # 3.25 cm -> right edge at 19.80
    hm_h = n_rows * cell_h  # 3.08 cm -> top edge at 4.23
    vmin, vmax = 0.43, 0.77

    hm_cells = []
    for ci, s in enumerate(steps):
        for ri, l in enumerate(layers):
            ap = d["ap_grid"][(s, l)]
            r, g, b = viridis_rgb(ap, vmin, vmax)
            cx0 = hm_x0 + ci * cell_w
            cy0 = hm_y0 + ri * cell_h
            cx1 = cx0 + cell_w
            cy1 = cy0 + cell_h
            hm_cells.append(
                f"\\definecolor{{c{ci}_{ri}}}{{RGB}}{{{r},{g},{b}}}\n"
                f"\\fill[c{ci}_{ri}] ({cx0:.3f},{cy0:.3f}) rectangle ({cx1:.3f},{cy1:.3f});"
            )

    ci_final = steps.index(max(steps))
    ri_l12 = layers.index(12)
    l12_cx = hm_x0 + (ci_final + 0.5) * cell_w
    l12_cy = hm_y0 + (ri_l12 + 0.5) * cell_h

    ci_1k = steps.index(1000)
    ci_4k = steps.index(4000)
    b_x0 = hm_x0 + ci_1k * cell_w + 0.02
    b_x1 = hm_x0 + (ci_4k + 1) * cell_w - 0.02
    b_y = hm_y0 + hm_h + 0.14

    tick_map = {0: "0", 1000: "1k", 4000: "4k", 16000: "16k", 64000: "64k", 143000: "143k"}
    x_ticks_tex = []
    for ci, s in enumerate(steps):
        if s in tick_map:
            tx = hm_x0 + (ci + 0.5) * cell_w
            x_ticks_tex.append(
                f"\\draw[slate, line width=0.45pt] ({tx:.3f},{hm_y0:.3f}) -- ({tx:.3f},{hm_y0-0.09:.3f});\n"
                f"\\node[anchor=north, font=\\fontsize{{6.4}}{{7}}\\selectfont, text=slate] at ({tx:.3f},{hm_y0-0.12:.3f}) {{{tick_map[s]}}};"
            )

    y_ticks_tex = []
    for ri, l in enumerate(layers):
        ty = hm_y0 + (ri + 0.5) * cell_h
        y_ticks_tex.append(
            f"\\draw[slate, line width=0.45pt] ({hm_x0:.3f},{ty:.3f}) -- ({hm_x0-0.08:.3f},{ty:.3f});\n"
            f"\\node[anchor=east, font=\\fontsize{{6.4}}{{7}}\\selectfont, text=slate] at ({hm_x0-0.11:.3f},{ty:.3f}) {{L{l}}};"
        )

    # Colorbar
    cb_x0 = hm_x0 + hm_w + 0.22
    cb_w = 0.21
    n_cb = 64
    cb_tex = []
    for k in range(n_cb):
        v = vmin + (k + 0.5) / n_cb * (vmax - vmin)
        r, g, b = viridis_rgb(v, vmin, vmax)
        y0 = hm_y0 + k / n_cb * hm_h
        y1 = hm_y0 + (k + 1) / n_cb * hm_h + 0.005
        cb_tex.append(
            f"\\definecolor{{cb{k}}}{{RGB}}{{{r},{g},{b}}}\n"
            f"\\fill[cb{k}] ({cb_x0:.3f},{y0:.3f}) rectangle ({cb_x0+cb_w:.3f},{y1:.3f});"
        )
    cb_tex.append(
        f"\\draw[slate, line width=0.45pt] ({cb_x0:.3f},{hm_y0:.3f}) rectangle ({cb_x0+cb_w:.3f},{hm_y0+hm_h:.3f});"
    )
    # Ticks: 0.45, 0.55, 0.65, 0.75 — clean spacing
    for tv in [0.45, 0.55, 0.65, 0.75]:
        ty = hm_y0 + (tv - vmin) / (vmax - vmin) * hm_h
        cb_tex.append(
            f"\\draw[slate, line width=0.4pt] ({cb_x0+cb_w:.3f},{ty:.3f}) -- ({cb_x0+cb_w+0.06:.3f},{ty:.3f});\n"
            f"\\node[anchor=west, font=\\fontsize{{6.2}}{{7}}\\selectfont, text=muted] at ({cb_x0+cb_w+0.09:.3f},{ty:.3f}) {{{tv:.2f}}};"
        )

    # Llama reference marker on colorbar (call out above top-right so zero collision with 0.75)
    y_llama_cb = hm_y0 + (d["llama_ap"] - vmin) / (vmax - vmin) * hm_h
    cb_tex.append(
        f"\\draw[probeBlue, line width=1.15pt] ({cb_x0-0.05:.3f},{y_llama_cb:.3f}) -- ({cb_x0+cb_w+0.08:.3f},{y_llama_cb:.3f});\n"
        f"\\draw[probeBlue, line width=0.65pt] ({cb_x0+cb_w+0.08:.3f},{y_llama_cb:.3f}) -- ({cb_x0+cb_w+0.26:.3f},{y_llama_cb+0.34:.3f});\n"
        f"\\node[anchor=south, align=center, font=\\fontsize{{6.2}}{{7.0}}\\selectfont\\bfseries, text=probeBlue] "
        f"at ({cb_x0+cb_w+0.42:.3f},{y_llama_cb+0.33:.3f}) {{Llama-3.1\\\\{fmt_score(d['llama_ap'])} AP}};"
    )

    # -------------------------------------------------------------------------
    # Panel A situation-state squares
    # -------------------------------------------------------------------------
    dims = ["Time", "Space", "Object", "Character", "Cause", "Goal"]
    short_dims = ["T", "S", "O", "Ch", "Ca", "G"]
    target_bits = [0, 1, 0, 1, 1, 0]
    sq_x0 = 1.65
    sq_dx = 0.41
    sq_s = 0.31

    panel_a_squares = []
    for i, name in enumerate(dims):
        cx = sq_x0 + i * sq_dx + sq_s / 2
        panel_a_squares.append(
            f"\\node[anchor=south west, rotate=42, inner sep=1pt, font=\\fontsize{{6.6}}{{7}}\\selectfont, text=slate] "
            f"at ({cx-0.04:.3f}, 4.46) {{{name}}};"
        )

    y_r1 = 4.02
    for i in range(6):
        x = sq_x0 + i * sq_dx
        panel_a_squares.append(
            f"\\draw[fill=cellGray, draw=lineGray, line width=0.5pt, rounded corners=1.2pt] "
            f"({x:.3f},{y_r1:.3f}) rectangle ({x+sq_s:.3f},{y_r1+sq_s:.3f});"
        )

    y_r2 = 2.98
    for i, bit in enumerate(target_bits):
        x = sq_x0 + i * sq_dx
        if bit == 1:
            panel_a_squares.append(
                f"\\draw[fill=zeroOrange, draw=zeroOrange, line width=0.6pt, rounded corners=1.2pt] "
                f"({x:.3f},{y_r2:.3f}) rectangle ({x+sq_s:.3f},{y_r2+sq_s:.3f});"
            )
        else:
            panel_a_squares.append(
                f"\\draw[fill=cellGray, draw=lineGray, line width=0.5pt, rounded corners=1.2pt] "
                f"({x:.3f},{y_r2:.3f}) rectangle ({x+sq_s:.3f},{y_r2+sq_s:.3f});"
            )

    y_r3 = 2.34
    for i, bit in enumerate(target_bits):
        x = sq_x0 + i * sq_dx
        if bit == 1:
            panel_a_squares.append(
                f"\\draw[fill=zeroLight, draw=zeroOrange!65!white, line width=0.5pt, rounded corners=1.2pt] "
                f"({x:.3f},{y_r3:.3f}) rectangle ({x+sq_s:.3f},{y_r3+sq_s:.3f});"
            )
        else:
            panel_a_squares.append(
                f"\\draw[fill=cellGray, draw=lineGray, line width=0.5pt, rounded corners=1.2pt] "
                f"({x:.3f},{y_r3:.3f}) rectangle ({x+sq_s:.3f},{y_r3+sq_s:.3f});"
            )

    y_tgt = 1.10
    for i, (bit, sd) in enumerate(zip(target_bits, short_dims)):
        x = sq_x0 + i * sq_dx
        cx = x + sq_s / 2
        if bit == 1:
            fill_c, draw_c, txt_c = "zeroLight", "zeroOrange", "zeroOrange"
        else:
            fill_c, draw_c, txt_c = "white", "lineGray", "muted"
        panel_a_squares.append(
            f"\\draw[fill={fill_c}, draw={draw_c}, line width=0.6pt, rounded corners=1.2pt] "
            f"({x:.3f},{y_tgt:.3f}) rectangle ({x+sq_s:.3f},{y_tgt+sq_s:.3f});\n"
            f"\\node[font=\\fontsize{{7}}{{7}}\\selectfont\\bfseries, text={txt_c}] at ({cx:.3f},{y_tgt+sq_s/2:.3f}) {{{bit}}};\n"
            f"\\node[anchor=north, font=\\fontsize{{5.8}}{{6.5}}\\selectfont, text=muted] at ({cx:.3f},{y_tgt-0.05:.3f}) {{{sd}}};"
        )

    # Dot-plot gridlines & ticks
    dot_ticks_tex = []
    for tv in [0.50, 0.55, 0.60, 0.65, 0.70]:
        tx = fx(tv)
        dot_ticks_tex.append(
            f"\\draw[gridGray, line width=0.45pt] ({tx:.3f}, 1.05) -- ({tx:.3f}, 4.55);\n"
            f"\\draw[slate, line width=0.5pt] ({tx:.3f}, 1.05) -- ({tx:.3f}, 0.96);\n"
            f"\\node[anchor=north, font=\\fontsize{{6.4}}{{7}}\\selectfont, text=slate] at ({tx:.3f}, 0.92) {{{tv:.2f}}};"
        )

    tex = f"""\\documentclass[border=7pt]{{standalone}}
\\usepackage[T1]{{fontenc}}
\\usepackage[scaled=0.92]{{helvet}}
\\renewcommand{{\\familydefault}}{{\\sfdefault}}
\\usepackage{{tikz}}
\\usetikzlibrary{{arrows.meta, positioning, shapes.geometric}}

\\definecolor{{slate}}{{RGB}}{{30, 41, 59}}
\\definecolor{{muted}}{{RGB}}{{100, 116, 139}}
\\definecolor{{lineGray}}{{RGB}}{{203, 213, 225}}
\\definecolor{{gridGray}}{{RGB}}{{238, 242, 246}}
\\definecolor{{cellGray}}{{RGB}}{{241, 245, 249}}
\\definecolor{{zeroOrange}}{{RGB}}{{213, 94, 0}}
\\definecolor{{zeroLight}}{{RGB}}{{253, 242, 235}}
\\definecolor{{probeBlue}}{{RGB}}{{0, 114, 178}}
\\definecolor{{probeLight}}{{RGB}}{{235, 245, 251}}

\\begin{{document}}
\\begin{{tikzpicture}}[x=1cm, y=1cm, >=Stealth]

% Subtle panel dividers
\\draw[lineGray, line width=0.55pt] (4.82, 0.35) -- (4.82, 5.95);
\\draw[lineGray, line width=0.55pt] (15.72, 0.35) -- (15.72, 5.95);

% =========================================================================
% PANEL (a): Multidimensional event structure
% =========================================================================
\\node[anchor=west, font=\\fontsize{{8.1}}{{9.5}}\\selectfont\\bfseries, text=slate] at (0.00, 5.82) {{(a) Multidimensional event structure}};
\\node[anchor=west, font=\\fontsize{{6.8}}{{8}}\\selectfont, text=muted] at (0.00, 5.42) {{Clause-level shifts (Zacks et al., 2009)}};

% Clause pills
\\node[draw=lineGray, fill=cellGray, rounded corners=2pt, minimum width=1.38cm, minimum height=0.40cm,
      font=\\fontsize{{6.8}}{{7.5}}\\selectfont, text=slate, anchor=west] at (0.00, {y_r1+sq_s/2:.3f}) {{Clause $t{{-}}1$}};
\\node[draw=zeroOrange!80!white, fill=zeroLight, rounded corners=2pt, minimum width=1.38cm, minimum height=0.40cm,
      font=\\fontsize{{6.8}}{{7.5}}\\selectfont\\bfseries, text=slate, anchor=west] at (0.00, {y_r2+sq_s/2:.3f}) {{Clause $t$}};
\\node[draw=lineGray, fill=cellGray, rounded corners=2pt, minimum width=1.38cm, minimum height=0.40cm,
      font=\\fontsize{{6.8}}{{7.5}}\\selectfont, text=slate, anchor=west] at (0.00, {y_r3+sq_s/2:.3f}) {{Clause $t{{+}}1$}};

% Event boundary dashed line
\\draw[zeroOrange, dashed, line width=0.75pt] (0.00, 3.65) -- (4.10, 3.65);
\\node[fill=white, inner sep=2pt, font=\\fontsize{{6.4}}{{7}}\\selectfont\\itshape\\bfseries, text=zeroOrange] at (2.05, 3.65) {{Event boundary}};

{chr(10).join(panel_a_squares)}

% Arrow to binary target
\\draw[->, slate, line width=0.75pt] (2.83, 2.20) -- (2.83, 1.54);
\\node[anchor=center, font=\\fontsize{{6.8}}{{8}}\\selectfont\\bfseries, text=slate] at (2.83, 0.50) {{Common 6-label target}};

% Tiny legend for changed square
\\draw[fill=zeroOrange, draw=zeroOrange, rounded corners=1pt] (0.02, 1.16) rectangle (0.22, 1.36);
\\node[anchor=west, font=\\fontsize{{6.1}}{{7}}\\selectfont, text=muted] at (0.27, 1.26) {{Shifted}};
\\draw[fill=cellGray, draw=lineGray, rounded corners=1pt] (0.02, 0.85) rectangle (0.22, 1.05);
\\node[anchor=west, font=\\fontsize{{6.1}}{{7}}\\selectfont, text=muted] at (0.27, 0.95) {{Unchanged}};

% =========================================================================
% PANEL (b): Explicit reporting versus representational readout
% =========================================================================
\\node[anchor=west, font=\\fontsize{{8.1}}{{9.5}}\\selectfont\\bfseries, text=slate] at (5.10, 5.82) {{(b) Explicit reporting versus representational readout}};
\\node[anchor=west, font=\\fontsize{{7.2}}{{8.5}}\\selectfont\\bfseries, text=probeBlue] at (5.10, 5.42) {{Supervised readouts outperform explicit zero-shot judgments}};

% Left schematic: two routes from Narrative
\\node[draw=slate!40!white, fill=cellGray, rounded corners=2pt, minimum width=1.10cm, minimum height=0.52cm,
      font=\\fontsize{{6.8}}{{7.5}}\\selectfont\\bfseries, text=slate] (narr) at (5.65, 2.95) {{Narrative}};

% Upper route: Zero-shot explicit reporting
\\node[anchor=west, font=\\fontsize{{7.0}}{{8}}\\selectfont\\bfseries, text=zeroOrange] at (6.48, 4.58) {{Zero-shot explicit reporting}};
\\node[draw=zeroOrange, fill=zeroLight, line width=0.75pt, rounded corners=2.5pt, align=center,
      minimum width=2.40cm, minimum height=0.78cm, font=\\fontsize{{6.5}}{{7.8}}\\selectfont, text=slate] (llm) at (7.72, 3.88) {{Prompted LLM\\\\[-0.5pt]\\fontsize{{5.9}}{{6.8}}\\selectfont\\color{{muted}}(Simple / Specialist agents)}};
\\node[anchor=west, font=\\fontsize{{6.4}}{{7.4}}\\selectfont, text=slate] (out1) at (9.22, 3.88) {{6 labels}};
\\draw[->, zeroOrange, line width=0.8pt] (narr.north) |- (llm.west);
\\draw[->, zeroOrange, line width=0.8pt] (llm.east) -- (out1.west);

% Lower route: Supervised linear readout
\\node[anchor=west, font=\\fontsize{{7.0}}{{8}}\\selectfont\\bfseries, text=probeBlue] at (6.48, 2.50) {{Supervised linear readout}};
\\node[draw=probeBlue, fill=probeLight, line width=0.75pt, rounded corners=2.5pt, align=center,
      minimum width=1.08cm, minimum height=0.76cm, font=\\fontsize{{6.3}}{{7.3}}\\selectfont, text=slate] (flm) at (7.05, 1.80) {{Frozen LM\\\\[-0.5pt]\\fontsize{{5.7}}{{6.7}}\\selectfont\\color{{muted}}states}};
\\node[draw=probeBlue, fill=probeLight, line width=0.75pt, rounded corners=2.5pt, align=center,
      minimum width=1.00cm, minimum height=0.76cm, font=\\fontsize{{6.3}}{{7.3}}\\selectfont, text=slate] (prb) at (8.42, 1.80) {{Linear\\\\[-0.5pt]probe}};
\\node[anchor=west, font=\\fontsize{{6.4}}{{7.4}}\\selectfont, text=slate] (out2) at (9.22, 1.80) {{6 labels}};
\\draw[->, probeBlue, line width=0.8pt] (narr.south) |- (flm.west);
\\draw[->, probeBlue, line width=0.8pt] (flm.east) -- (prb.west);
\\draw[->, probeBlue, line width=0.8pt] (prb.east) -- (out2.west);

% Right half of Panel (b): Shared horizontal F1 dot plot (x in [11.90, 15.20])
% Legend
\\fill[zeroOrange] (11.95, 4.86) circle (2.5pt);
\\node[anchor=west, font=\\fontsize{{6.5}}{{7}}\\selectfont, text=slate] at (12.08, 4.86) {{Zero-shot}};
\\node[diamond, fill=probeBlue, inner sep=2.0pt] at (13.55, 4.86) {{}};
\\node[anchor=west, font=\\fontsize{{6.5}}{{7}}\\selectfont, text=slate] at (13.68, 4.86) {{Supervised probe}};

% Gridlines and x-axis
{chr(10).join(dot_ticks_tex)}
\\draw[slate, line width=0.65pt] ({dot_x0:.3f}, 1.05) -- ({dot_x1:.3f}, 1.05);
\\draw[slate, line width=0.65pt] ({dot_x0:.3f}, 1.05) -- ({dot_x0:.3f}, 4.55);
\\node[anchor=center, font=\\fontsize{{7.0}}{{8}}\\selectfont\\bfseries, text=slate] at ({(dot_x0+dot_x1)/2:.3f}, 0.45) {{Mean-story Macro F1}};

% Vertical reference line at best zero-shot agent
\\draw[muted, dashed, line width=0.65pt] ({x_multi:.3f}, 1.05) -- ({x_multi:.3f}, 4.52);

% Horizontal subtle row guides
\\draw[gridGray, line width=0.35pt] ({dot_x0:.3f}, 4.18) -- ({dot_x1:.3f}, 4.18);
\\draw[gridGray, line width=0.35pt] ({dot_x0:.3f}, 3.35) -- ({dot_x1:.3f}, 3.35);
\\draw[gridGray, line width=0.35pt] ({dot_x0:.3f}, 2.35) -- ({dot_x1:.3f}, 2.35);
\\draw[gridGray, line width=0.35pt] ({dot_x0:.3f}, 1.48) -- ({dot_x1:.3f}, 1.48);

% Row labels (cleanly separated from left schematic!)
\\node[anchor=east, align=right, font=\\fontsize{{6.5}}{{7.5}}\\selectfont, text=slate] at ({dot_x0-0.12:.3f}, 4.18) {{GPT-4o-mini\\\\Simple}};
\\node[anchor=east, align=right, font=\\fontsize{{6.5}}{{7.5}}\\selectfont, text=slate] at ({dot_x0-0.12:.3f}, 3.35) {{GPT-4o-mini\\\\Multi-Agent}};
\\node[anchor=east, align=right, font=\\fontsize{{6.5}}{{7.5}}\\selectfont, text=slate] at ({dot_x0-0.12:.3f}, 2.35) {{Pythia-410M\\\\Probe (L12)}};
\\node[anchor=east, align=right, font=\\fontsize{{6.5}}{{7.5}}\\selectfont, text=slate] at ({dot_x0-0.12:.3f}, 1.48) {{Llama-3.1-8B\\\\Probe (L12)}};

% Data markers (circles = zero-shot, diamonds = supervised probes)
\\fill[zeroOrange] ({x_simple:.3f}, 4.18) circle (2.9pt);
\\node[anchor=west, font=\\fontsize{{6.6}}{{7}}\\selectfont\\bfseries, text=zeroOrange] at ({x_simple+0.12:.3f}, 4.18) {{{fmt_score(d['simple_f1'])}}};

\\fill[zeroOrange] ({x_multi:.3f}, 3.35) circle (2.9pt);
\\node[anchor=west, font=\\fontsize{{6.6}}{{7}}\\selectfont\\bfseries, text=zeroOrange] at ({x_multi+0.12:.3f}, 3.35) {{{fmt_score(d['multi_f1'])}}};

\\node[diamond, fill=probeBlue, inner sep=2.3pt] at ({x_pythia:.3f}, 2.35) {{}};
\\node[anchor=west, font=\\fontsize{{6.6}}{{7}}\\selectfont\\bfseries, text=probeBlue] at ({x_pythia+0.14:.3f}, 2.35) {{{fmt_score(d['pythia_f1'])}}};

\\node[diamond, fill=probeBlue, inner sep=2.3pt] at ({x_llama:.3f}, 1.48) {{}};
\\node[anchor=west, font=\\fontsize{{6.6}}{{7}}\\selectfont\\bfseries, text=probeBlue] at ({x_llama+0.14:.3f}, 1.48) {{{fmt_score(d['llama_f1'])}}};

% Gap brackets from Best Agent (.634) to Probes (with white halo so dashed line never crosses text)
\\draw[probeBlue, line width=0.75pt] ({x_multi:.3f}, 2.72) -- ({x_pythia:.3f}, 2.72);
\\draw[probeBlue, line width=0.75pt] ({x_multi:.3f}, 2.66) -- ({x_multi:.3f}, 2.78);
\\draw[probeBlue, line width=0.75pt] ({x_pythia:.3f}, 2.66) -- ({x_pythia:.3f}, 2.78);
\\node[anchor=south, fill=white, inner sep=1pt, font=\\fontsize{{6.3}}{{7}}\\selectfont\\bfseries, text=probeBlue] at ({(x_multi+x_pythia)/2:.3f}, 2.77) {{+{fmt_score(gap_pythia)} F1}};

\\draw[probeBlue, line width=0.75pt] ({x_multi:.3f}, 1.85) -- ({x_llama:.3f}, 1.85);
\\draw[probeBlue, line width=0.75pt] ({x_multi:.3f}, 1.79) -- ({x_multi:.3f}, 1.91);
\\draw[probeBlue, line width=0.75pt] ({x_llama:.3f}, 1.79) -- ({x_llama:.3f}, 1.91);
\\node[anchor=south, fill=white, inner sep=1pt, font=\\fontsize{{6.3}}{{7}}\\selectfont\\bfseries, text=probeBlue] at ({(x_multi+x_llama)/2:.3f}, 1.90) {{+{fmt_score(gap_llama)} F1}};

% =========================================================================
% PANEL (c): Representations emerge during pretraining (Real Pythia-410M AP)
% =========================================================================
\\node[anchor=west, font=\\fontsize{{8.1}}{{9.5}}\\selectfont\\bfseries, text=slate] at (16.02, 5.82) {{(c) Emergence during pretraining}};
\\node[anchor=west, font=\\fontsize{{6.8}}{{8}}\\selectfont, text=muted] at (16.02, 5.42) {{Pythia-410M probe Macro AP (held-out stories)}};

% Real 13 x 7 heatmap cells
{chr(10).join(hm_cells)}
\\draw[slate, line width=0.55pt] ({hm_x0:.3f},{hm_y0:.3f}) rectangle ({hm_x0+hm_w:.3f},{hm_y0+hm_h:.3f});

% Axes ticks and labels
{chr(10).join(x_ticks_tex)}
{chr(10).join(y_ticks_tex)}
\\node[anchor=center, font=\\fontsize{{7.0}}{{8}}\\selectfont\\bfseries, text=slate] at ({hm_x0+hm_w/2:.3f}, 0.45) {{Pythia checkpoint}};
\\node[anchor=center, rotate=90, font=\\fontsize{{7.0}}{{8}}\\selectfont\\bfseries, text=slate] at (16.08, {hm_y0+hm_h/2:.3f}) {{Layer depth}};

% Rapid emergence bracket (1k - 4k)
\\draw[slate, line width=0.65pt] ({b_x0:.3f},{b_y-0.06:.3f}) -- ({b_x0:.3f},{b_y:.3f}) -- ({b_x1:.3f},{b_y:.3f}) -- ({b_x1:.3f},{b_y-0.06:.3f});
\\node[anchor=south, align=center, font=\\fontsize{{6.3}}{{7}}\\selectfont\\bfseries, text=slate] at ({(b_x0+b_x1)/2:.3f},{b_y+0.04:.3f}) {{Rapid emergence (1k--4k)}};

% Highlight Final L12 cell (.744 AP)
\\draw[slate, line width=0.95pt] ({l12_cx:.3f},{l12_cy:.3f}) circle (0.15);
\\node[fill=white, fill opacity=0.90, text opacity=1, inner sep=1.8pt, rounded corners=1.2pt,
      anchor=east, font=\\fontsize{{6.1}}{{6.8}}\\selectfont\\bfseries, text=slate] at ({l12_cx-0.25:.3f},{l12_cy+0.38:.3f}) {{Final L12: {fmt_score(d['pythia_ap'])} AP}};
\\draw[->, slate, line width=0.65pt] ({l12_cx-0.24:.3f},{l12_cy+0.30:.3f}) -- ({l12_cx-0.11:.3f},{l12_cy+0.11:.3f});

% Colorbar + Llama reference
{chr(10).join(cb_tex)}
\\node[anchor=south, font=\\fontsize{{6.3}}{{7}}\\selectfont\\bfseries, text=slate] at ({cb_x0+cb_w/2:.3f},{hm_y0+hm_h+0.08:.3f}) {{AP}};

\\end{{tikzpicture}}
\\end{{document}}
"""
    return tex


def main():
    d = load_data()
    print("Loaded real metrics:")
    print(f"  GPT-4o-mini Simple F1:      {d['simple_f1']:.4f}")
    print(f"  GPT-4o-mini Multi-Agent F1: {d['multi_f1']:.4f}")
    print(f"  Pythia-410M Probe L12 F1:   {d['pythia_f1']:.4f}  (AP: {d['pythia_ap']:.4f})")
    print(f"  Llama-3.1-8B Probe L12 F1:  {d['llama_f1']:.4f}  (AP: {d['llama_ap']:.4f})")
    print(f"  Pythia heatmap: {len(d['steps'])} checkpoints x {len(d['layers'])} layers")

    tex = build_tex(d)
    OUT_TEX.write_text(tex)
    print(f"Wrote {OUT_TEX}")

    subprocess.run(
        ["/Library/TeX/texbin/pdflatex", "-interaction=nonstopmode", "-output-directory", str(ROOT), str(OUT_TEX)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(f"Compiled {OUT_PDF}")

    subprocess.run(
        [
            "/usr/local/bin/gs",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            "-r300",
            f"-sOutputFile={OUT_PNG}",
            str(OUT_PDF),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(f"Rendered {OUT_PNG}")

    for ext in [".aux", ".log"]:
        p = ROOT / f"fig1_icml{ext}"
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()
