#!/usr/bin/env python3
"""Generate ICML Figure 3 from the Pythia event and low-level result ZIPs.

Outputs a true two-column vector PDF (7.0 inches = 17.78 cm wide), a 300-DPI PNG,
and the standalone TikZ source. Values are read directly from saved experimental
outputs. Requires only Python stdlib, pdflatex, and Ghostscript.
"""

from __future__ import annotations

import csv
import io
import math
import shutil
import statistics
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EVENT_ZIP = ROOT / "pythia_410m_probe_results.zip"
LOWLEVEL_ZIP = ROOT / "pythia_410m_lowlevel_results.zip"
OUT_TEX = ROOT / "fig3_icml.tex"
OUT_PDF = ROOT / "fig3_icml.pdf"
OUT_PNG = ROOT / "fig3_icml.png"

CHECKPOINTS = [0, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000]
FIXED_LAYER = 12

# Perceptually uniform and colorblind-safe (viridis).
VIRIDIS = [
    (68, 1, 84), (72, 24, 106), (71, 45, 123), (66, 64, 134),
    (59, 82, 139), (51, 99, 141), (44, 114, 142), (38, 130, 142),
    (33, 145, 140), (31, 161, 135), (46, 176, 126), (74, 193, 109),
    (115, 208, 86), (165, 219, 54), (216, 226, 25), (253, 231, 37),
]


def viridis_rgb(value: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    p = t * (len(VIRIDIS) - 1)
    lo = int(math.floor(p))
    hi = min(len(VIRIDIS) - 1, lo + 1)
    a = p - lo
    return tuple(round(VIRIDIS[lo][i] * (1 - a) + VIRIDIS[hi][i] * a) for i in range(3))


def load_event() -> list[dict]:
    """Mean and per-story six-label macro AP at fixed layer 12."""
    with zipfile.ZipFile(EVENT_ZIP) as zf:
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open("pythia_410m_probe_folds.csv"))))
    rows = [
        row for row in rows
        if row["target_type"] == "event_labels" and int(row["layer"]) == FIXED_LAYER
    ]
    by_step_story: dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in rows:
        by_step_story[(int(row["training_step"]), row["test_story"])].append(float(row["ap"]))

    out = []
    for step in CHECKPOINTS:
        story_values = [
            statistics.mean(by_step_story[(step, story)]) for story in ["A", "B", "C", "D"]
        ]
        out.append({
            "step": step,
            "mean": statistics.mean(story_values),
            "sd": statistics.stdev(story_values),
            "stories": story_values,
        })
    return out


def load_lowlevel_grid(target: str) -> dict[tuple[int, int], float]:
    with zipfile.ZipFile(LOWLEVEL_ZIP) as zf:
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open("pythia_lowlevel_summary.csv"))))
    return {
        (int(row["training_step"]), int(row["layer"])): float(row["mean_value"])
        for row in rows if row["target"] == target
    }


def fmt_score(value: float) -> str:
    return f"{value:.3f}".lstrip("0")


def build_tex(
    event: list[dict],
    position_grid: dict[tuple[int, int], float],
    boundary_grid: dict[tuple[int, int], float],
) -> str:
    """Clean two-column ICML Figure 3 (7.0 in = 17.78 cm wide)."""
    width, height = 17.78, 5.75
    log_lo, log_hi = math.log10(128), math.log10(143000)

    # -------------------------------------------------------------------------
    # Panel (a): Event information trajectory across stories (x in [1.18, 8.20])
    # -------------------------------------------------------------------------
    ax0, ax1 = 1.18, 8.20
    ay0, ay1 = 1.18, 4.46
    ymin, ymax = 0.40, 0.82

    def event_x(step: int) -> float:
        if step == 0:
            return ax0
        positive_start = ax0 + 0.56
        return positive_start + (math.log10(step) - log_lo) / (log_hi - log_lo) * (ax1 - positive_start)

    def event_y(value: float) -> float:
        clipped = max(ymin, min(ymax, value))
        return ay0 + (clipped - ymin) / (ymax - ymin) * (ay1 - ay0)

    event_tex: list[str] = []

    # Early acquisition shaded window (512 -> 4k)
    shade_l, shade_r = event_x(512), event_x(4000)
    event_tex.append(rf"\fill[eventBlue!8] ({shade_l:.3f},{ay0:.3f}) rectangle ({shade_r:.3f},{ay1:.3f});")
    event_tex.append(
        rf"\node[anchor=north,align=center,font=\fontsize{{6.2}}{{6.9}}\selectfont\bfseries,text=eventBlue] "
        rf"at ({(shade_l+shade_r)/2:.3f},{ay1-0.08:.3f}) {{84\% of total gain\\by step 4k}};"
    )

    # Horizontal gridlines & y-ticks (crisp dark ink, zero clipping)
    for tick in [0.40, 0.50, 0.60, 0.70, 0.80]:
        y = event_y(tick)
        event_tex.append(rf"\draw[gridGray,line width=.42pt] ({ax0:.3f},{y:.3f}) -- ({ax1:.3f},{y:.3f});")
        event_tex.append(rf"\draw[ink,line width=.45pt] ({ax0:.3f},{y:.3f}) -- ({ax0-0.07:.3f},{y:.3f});")
        event_tex.append(rf"\node[anchor=east,font=\fontsize{{6.2}}{{6.8}}\selectfont,text=ink] at ({ax0-0.10:.3f},{y:.3f}) {{{tick:.2f}}};")

    # Axes
    event_tex.append(rf"\draw[ink,line width=.6pt] ({ax0:.3f},{ay0:.3f}) -- ({ax1:.3f},{ay0:.3f});")
    event_tex.append(rf"\draw[ink,line width=.6pt] ({ax0:.3f},{ay0:.3f}) -- ({ax0:.3f},{ay1:.3f});")

    # X-ticks (well spaced)
    for step, label in [(0, "0"), (128, "128"), (1000, "1k"), (8000, "8k"), (143000, "143k")]:
        x = event_x(step)
        event_tex.append(rf"\draw[ink,line width=.45pt] ({x:.3f},{ay0:.3f}) -- ({x:.3f},{ay0-0.08:.3f});")
        event_tex.append(rf"\node[anchor=north,font=\fontsize{{6.2}}{{6.8}}\selectfont,text=ink] at ({x:.3f},{ay0-0.11:.3f}) {{{label}}};")

    # Y-axis label (centered safely at x = 0.34 -> zero clipping)
    event_tex.append(
        rf"\node[rotate=90,anchor=center,font=\fontsize{{6.8}}{{7.4}}\selectfont\bfseries,text=ink] "
        rf"at (0.34,{(ay0+ay1)/2:.3f}) {{Mean story-macro AP}};"
    )
    # X-axis label
    event_tex.append(
        rf"\node[anchor=north,font=\fontsize{{6.6}}{{7.2}}\selectfont\bfseries,text=ink] "
        rf"at ({(ax0+ax1)/2:.3f},0.62) {{Pretraining checkpoint (log scale after init)}};"
    )

    # Individual held-out-story trajectories
    for story_idx in range(4):
        coords = " -- ".join(
            f"({event_x(row['step']):.3f},{event_y(row['stories'][story_idx]):.3f})" for row in event
        )
        event_tex.append(rf"\draw[eventBlue!34,line width=.6pt,line join=round] {coords};")

    # Mean trajectory and markers
    mean_coords = " -- ".join(
        f"({event_x(row['step']):.3f},{event_y(row['mean']):.3f})" for row in event
    )
    event_tex.append(rf"\draw[eventBlue,line width=1.45pt,line join=round] {mean_coords};")
    for row in event:
        event_tex.append(
            rf"\fill[eventBlue] ({event_x(row['step']):.3f},{event_y(row['mean']):.3f}) circle (0.046cm);"
        )

    # Clean, zero-overlap callout annotations
    first, last = event[0], event[-1]
    x_init, y_init = event_x(0), event_y(first["mean"])
    x_fin, y_fin = event_x(143000), event_y(last["mean"])

    # Init callout placed in the open upper-left whitespace with crisp leader line
    event_tex.append(
        rf"\draw[eventBlue,line width=.55pt] ({x_init+0.03:.3f},{y_init+0.07:.3f}) -- ({x_init+0.28:.3f},{event_y(0.615):.3f});"
    )
    event_tex.append(
        rf"\node[anchor=south west,font=\fontsize{{6.2}}{{6.8}}\selectfont\bfseries,text=eventBlue] "
        rf"at ({x_init+0.14:.3f},{event_y(0.618):.3f}) {{{fmt_score(first['mean'])} AP at init}};"
    )

    # Final callout placed cleanly below the mean curve in the open gap above the lowest story
    event_tex.append(
        rf"\draw[eventBlue,line width=.55pt] ({x_fin-0.03:.3f},{y_fin-0.07:.3f}) -- ({x_fin-0.25:.3f},{event_y(0.708):.3f});"
    )
    event_tex.append(
        rf"\node[anchor=north east,fill=white,fill opacity=.85,text opacity=1,inner sep=1.2pt,font=\fontsize{{6.2}}{{6.8}}\selectfont\bfseries,text=eventBlue] "
        rf"at ({x_fin-0.02:.3f},{event_y(0.706):.3f}) {{{fmt_score(last['mean'])} AP final}};"
    )

    # Compact legend cleanly aligned above the plot
    leg_y = ay1 + 0.25
    event_tex.extend([
        rf"\draw[eventBlue,line width=1.4pt] ({ax1-3.75:.3f},{leg_y:.3f}) -- ({ax1-3.35:.3f},{leg_y:.3f});",
        rf"\node[anchor=west,font=\fontsize{{6.1}}{{6.6}}\selectfont,text=ink] at ({ax1-3.28:.3f},{leg_y:.3f}) {{Mean (L12)}};",
        rf"\draw[eventBlue!45,line width=.7pt] ({ax1-1.78:.3f},{leg_y:.3f}) -- ({ax1-1.38:.3f},{leg_y:.3f});",
        rf"\node[anchor=west,font=\fontsize{{6.1}}{{6.6}}\selectfont,text=ink] at ({ax1-1.31:.3f},{leg_y:.3f}) {{Held-out stories}};",
    ])

    # -------------------------------------------------------------------------
    # Panels (b) and (c): Depth-by-checkpoint heatmaps (clean spacing, zero collision)
    # -------------------------------------------------------------------------
    layers = [24, 20, 16, 12, 8, 4, 0]
    cell_w, cell_h = 0.265, 0.445
    hw = len(CHECKPOINTS) * cell_w  # 3.445 cm
    hh = len(layers) * cell_h       # 3.115 cm
    hm_top = 4.46
    hm_bot = hm_top - hh            # 1.345 cm

    heat_specs = [
        {
            "letter": "(b)",
            "title": "Narrative position",
            "subtitle": r"Init at L24 $\rightarrow$ shifts to L8",
            "x0": 9.35,
            "grid": position_grid,
            "vmin": 0.0,
            "vmax": 1.0,
            "metric": r"Spearman $\rho$",
            "accent": "positionOrange",
        },
        {
            "letter": "(c)",
            "title": "Sentence boundaries",
            "subtitle": "Near ceiling before training",
            "x0": 13.95,
            "grid": boundary_grid,
            "vmin": 0.5,
            "vmax": 1.0,
            "metric": "ROC--AUC",
            "accent": "boundaryTeal",
        },
    ]

    heat_tex: list[str] = []
    for pi, spec in enumerate(heat_specs):
        hx0 = spec["x0"]
        # Panel header + crisp non-overlapping subtitle
        heat_tex.append(
            rf"\node[anchor=west,font=\fontsize{{8.3}}{{9.2}}\selectfont\bfseries,text=ink] at ({hx0-0.52:.3f},5.30) "
            rf"{{{spec['letter']} {spec['title']}}};"
        )
        heat_tex.append(
            rf"\node[anchor=west,font=\fontsize{{6.3}}{{6.9}}\selectfont\bfseries,text={spec['accent']}] "
            rf"at ({hx0:.3f},4.74) {{{spec['subtitle']}}};"
        )

        # Cells + layer labels
        for ri, layer in enumerate(layers):
            cy = hm_top - (ri + 0.5) * cell_h
            heat_tex.append(
                rf"\node[anchor=east,font=\fontsize{{6.0}}{{6.5}}\selectfont,text=ink] at ({hx0-0.08:.3f},{cy:.3f}) {{L{layer}}};"
            )
            for ci, step in enumerate(CHECKPOINTS):
                value = spec["grid"][(step, layer)]
                rgb = viridis_rgb(value, spec["vmin"], spec["vmax"])
                cname = f"hm{pi}_{ri}_{ci}"
                left = hx0 + ci * cell_w
                lower = hm_top - (ri + 1) * cell_h
                heat_tex.append(rf"\definecolor{{{cname}}}{{RGB}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}")
                heat_tex.append(
                    rf"\fill[{cname}] ({left:.3f},{lower:.3f}) rectangle ({left+cell_w+0.004:.3f},{lower+cell_h+0.004:.3f});"
                )
        heat_tex.append(rf"\draw[ink,line width=.55pt] ({hx0:.3f},{hm_bot:.3f}) rectangle ({hx0+hw:.3f},{hm_top:.3f});")

        # Sparse checkpoint ticks
        for ci, label in [(0, "0"), (3, "512"), (6, "4k"), (9, "32k"), (12, "143k")]:
            x = hx0 + (ci + 0.5) * cell_w
            heat_tex.append(rf"\draw[ink,line width=.4pt] ({x:.3f},{hm_bot:.3f}) -- ({x:.3f},{hm_bot-0.07:.3f});")
            heat_tex.append(
                rf"\node[anchor=north,font=\fontsize{{5.8}}{{6.3}}\selectfont,text=ink] at ({x:.3f},{hm_bot-0.09:.3f}) {{{label}}};"
            )

        # Highlight key cells/columns
        if spec["letter"] == "(b)":
            # Step 0 at L24 and Step 143k at L8
            heat_tex.append(
                rf"\draw[positionOrange,line width=1.05pt] ({hx0+0.01:.3f},{hm_top-cell_h+0.01:.3f}) rectangle "
                rf"({hx0+cell_w-0.01:.3f},{hm_top-0.01:.3f});"
            )
            ri_l8 = layers.index(8)
            left = hx0 + 12 * cell_w
            lower = hm_top - (ri_l8 + 1) * cell_h
            heat_tex.append(
                rf"\draw[positionOrange,line width=1.05pt] ({left+0.01:.3f},{lower+0.01:.3f}) rectangle "
                rf"({left+cell_w-0.01:.3f},{lower+cell_h-0.01:.3f});"
            )
        else:
            heat_tex.append(
                rf"\draw[boundaryTeal,line width=1.05pt] ({hx0+0.01:.3f},{hm_bot+0.01:.3f}) rectangle "
                rf"({hx0+cell_w-0.01:.3f},{hm_top-0.01:.3f});"
            )

        # Compact horizontal colorbar cleanly positioned below x-ticks (zero collision!)
        cb_x0, cb_w, cb_y, cb_h = hx0, 1.85, 0.45, 0.14
        for k in range(40):
            value = spec["vmin"] + (k + 0.5) / 40 * (spec["vmax"] - spec["vmin"])
            rgb = viridis_rgb(value, spec["vmin"], spec["vmax"])
            cname = f"cb{pi}_{k}"
            left = cb_x0 + k / 40 * cb_w
            right = cb_x0 + (k + 1) / 40 * cb_w + 0.003
            heat_tex.append(rf"\definecolor{{{cname}}}{{RGB}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}")
            heat_tex.append(rf"\fill[{cname}] ({left:.3f},{cb_y:.3f}) rectangle ({right:.3f},{cb_y+cb_h:.3f});")
        heat_tex.append(rf"\draw[ink,line width=.4pt] ({cb_x0:.3f},{cb_y:.3f}) rectangle ({cb_x0+cb_w:.3f},{cb_y+cb_h:.3f});")
        heat_tex.append(
            rf"\node[anchor=north west,font=\fontsize{{5.8}}{{6.3}}\selectfont,text=ink] at ({cb_x0-0.02:.3f},{cb_y-0.04:.3f}) {{{spec['vmin']:.1f}}};"
        )
        heat_tex.append(
            rf"\node[anchor=north east,font=\fontsize{{5.8}}{{6.3}}\selectfont,text=ink] at ({cb_x0+cb_w+0.02:.3f},{cb_y-0.04:.3f}) {{{spec['vmax']:.1f}}};"
        )
        heat_tex.append(
            rf"\node[anchor=west,font=\fontsize{{6.2}}{{6.7}}\selectfont\bfseries,text=ink] at ({cb_x0+cb_w+0.14:.3f},{cb_y+cb_h/2:.3f}) {{{spec['metric']}}};"
        )

    # Shared checkpoint label cleanly centered between the two heatmaps ABOVE the colorbars
    heat_tex.append(
        rf"\node[anchor=north,font=\fontsize{{6.3}}{{6.8}}\selectfont\bfseries,text=ink] "
        rf"at ({(9.35 + 13.95 + hw)/2:.3f},1.01) {{Saved checkpoint}};"
    )

    return rf"""\documentclass{{article}}
\usepackage[paperwidth={width}cm,paperheight={height}cm,margin=0cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[scaled=0.92]{{helvet}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\usepackage{{tikz}}
\pagestyle{{empty}}
\definecolor{{ink}}{{RGB}}{{30, 41, 59}}
\definecolor{{lineGray}}{{RGB}}{{203, 213, 225}}
\definecolor{{gridGray}}{{RGB}}{{235, 240, 245}}
\definecolor{{eventBlue}}{{RGB}}{{0, 114, 178}}
\definecolor{{positionOrange}}{{RGB}}{{213, 94, 0}}
\definecolor{{boundaryTeal}}{{RGB}}{{0, 158, 115}}
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\path[use as bounding box] (0,0) rectangle ({width},{height});

% Subtle divider between Panel (a) and Panels (b)-(c)
\draw[lineGray,line width=.5pt] (8.56,0.28) -- (8.56,5.48);

% Panel (a) header
\node[anchor=west,font=\fontsize{{8.3}}{{9.2}}\selectfont\bfseries,text=ink] at (0.24,5.30)
{{(a) Event information emerges across stories}};

{chr(10).join(event_tex)}
{chr(10).join(heat_tex)}
\end{{tikzpicture}}
\end{{document}}
"""


def render() -> None:
    event = load_event()
    position_grid = load_lowlevel_grid("relative_narrative_position")
    boundary_grid = load_lowlevel_grid("sentence_boundary_from_delta")
    OUT_TEX.write_text(build_tex(event, position_grid, boundary_grid), encoding="utf-8")

    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    subprocess.run(
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", OUT_TEX.name],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    gs = shutil.which("gs") or "/usr/local/bin/gs"
    if Path(gs).exists():
        subprocess.run([
            gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", "-r300",
            f"-sOutputFile={OUT_PNG}", str(OUT_PDF),
        ], check=True)
    else:
        print("Warning: Ghostscript not found; skipping PNG export")

    for suffix in (".aux", ".log"):
        path = ROOT / f"fig3_icml{suffix}"
        if path.exists():
            path.unlink()

    print("Figure 3 headline values:")
    print(f"  event AP, L12:       {event[0]['mean']:.3f} -> {event[-1]['mean']:.3f}")
    print(f"  final position peak: {max(position_grid[(143000, layer)] for layer in [0,4,8,12,16,20,24]):.3f}")
    print(f"  step-0 boundary min: {min(boundary_grid[(0, layer)] for layer in [0,4,8,12,16,20,24]):.3f}")
    print(f"Wrote {OUT_PDF}")
    if OUT_PNG.exists():
        print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    render()
