"""Generates 200-DPI English IEEE publication figures and exact table telemetry."""

import json
import math
import os
import sys
from collections import Counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from codec import (
    CompressionResult,
    QuantizedImage,
    compress_all_entropy_coders,
    compress_image,
    compute_bd_rate,
    encode_from_quantized,
    extract_quantized_image,
)
from constants import ALL_BLOCK_SIZES
from entropy import (
    AC_RANK_TO_SYM,
    AC_SYM_TO_RANK,
    CODER_META,
    CODER_ORDER,
    build_canonical_huffman,
    exp_golomb_code_length,
    fibonacci_code_length,
    golomb_rice_code_length,
    tokenize_blocks,
)
from main import compute_ablation_totals
from predictors import MODE_SHORT, warmup_predictor_cache
from test_images import (
    generate_complex_composite,
    generate_highfreq_pattern,
    generate_natural_fbm_texture,
    generate_sharp_ui_scene,
    generate_smooth_landscape,
    generate_synthetic_test_image,
)

EN_META = {
    "huffman": {
        "name": "Canonical Huffman (Ref.)",
        "short": "Huffman",
        "family": "Static Prefix",
        "color": CODER_META["huffman"]["color"],
        "marker": "o",
        "linestyle": "-",
    },
    "fibonacci": {
        "name": "Fibonacci (Zeckendorf)",
        "short": "Fibonacci",
        "family": "Universal Prefix",
        "color": CODER_META["fibonacci"]["color"],
        "marker": "s",
        "linestyle": "--",
    },
    "exp_golomb": {
        "name": "Exp-Golomb (Adaptive k)",
        "short": "Exp-Golomb",
        "family": "Universal Prefix",
        "color": CODER_META["exp_golomb"]["color"],
        "marker": "^",
        "linestyle": "-.",
    },
    "golomb_rice": {
        "name": "Golomb-Rice (Adaptive k)",
        "short": "Golomb-Rice",
        "family": "Parametric Prefix",
        "color": CODER_META["golomb_rice"]["color"],
        "marker": "v",
        "linestyle": ":",
    },
    "arithmetic": {
        "name": "Adaptive Arithmetic (w/ ESC)",
        "short": "Arithmetic",
        "family": "Fractional (Adaptive)",
        "color": CODER_META["arithmetic"]["color"],
        "marker": "D",
        "linestyle": "-",
    },
    "rans": {
        "name": "rANS (Dynamic 8/10/12-bit)",
        "short": "rANS",
        "family": "Fractional (Static)",
        "color": CODER_META["rans"]["color"],
        "marker": "P",
        "linestyle": "--",
    },
}

SIZE_COLORS = {4: "#d62728", 8: "#ff7f0e", 16: "#2ca02c", 32: "#1f77b4"}
MODE_CMAP = ListedColormap([
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
])


def _draw_quadtree_overlay(ax, img_rec, block_list, h, w):
    ax.imshow(img_rec)
    segs_by_size = {s: [] for s in ALL_BLOCK_SIZES}
    for lr, lc, lsz, _ in block_list:
        if lr >= h or lc >= w:
            continue
        x0, y0 = lc - 0.5, lr - 0.5
        x1, y1 = x0 + min(lsz, w - lc), y0 + min(lsz, h - lr)
        segs = segs_by_size[lsz]
        segs.extend([((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))])
    for s in ALL_BLOCK_SIZES:
        if segs_by_size[s]:
            ax.add_collection(LineCollection(segs_by_size[s], colors=SIZE_COLORS[s], linewidths=0.82 if s >= 16 else 0.50, alpha=0.90))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")


def build_fig1_visual(original, huff_res, best_res) -> Figure:
    fig = Figure(figsize=(11.8, 3.85), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.13])
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")
    h, w = original.shape[:2]

    axes[0].imshow(original)
    axes[0].set_title(f"(a) Original ({w}×{h})", fontsize=8.8, pad=4)
    axes[0].axis("off")

    sav = (best_res.total_bytes / huff_res.total_bytes - 1.0) * 100.0
    axes[1].imshow(best_res.reconstructed)
    axes[1].set_title(
        f"(b) Reconstructed (Q={huff_res.quality}, {huff_res.psnr_db:.2f} dB)\n"
        f"Best: {EN_META[best_res.entropy_coder]['short']} {best_res.total_bytes:,} B ({sav:+.1f}% vs. Huff.)",
        fontsize=8.2, pad=4,
    )
    axes[1].axis("off")

    _draw_quadtree_overlay(axes[2], huff_res.reconstructed, huff_res.y_block_list, h, w)
    pi = huff_res.y_size_area_pct
    axes[2].set_title(
        f"(c) Quadtree Partition ({len(huff_res.y_block_list)} Y blocks)\n"
        f"4:{pi[4]:.0f}%  8:{pi[8]:.0f}%  16:{pi[16]:.0f}%  32:{pi[32]:.0f}%",
        fontsize=8.2, pad=4,
    )

    im_m = axes[3].imshow(huff_res.y_mode_map, cmap=MODE_CMAP, vmin=-0.5, vmax=7.5, interpolation="nearest")
    axes[3].set_title("(d) Luma Intra Mode Map (8 Modes)", fontsize=8.4, pad=4)
    axes[3].axis("off")
    cbar_m = fig.colorbar(im_m, ax=axes[3], ticks=range(8), fraction=0.055, pad=0.03, shrink=0.86)
    cbar_m.ax.set_yticklabels([f"{MODE_SHORT[i]} {huff_res.y_mode_area_pct[i]:.0f}%" for i in range(8)], fontsize=7.0)

    handles = [Patch(facecolor="none", edgecolor=SIZE_COLORS[s], linewidth=1.6, label=f"Block {s}×{s}") for s in ALL_BLOCK_SIZES]
    ax_leg.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=8.4)
    return fig


def build_fig2_main_comparison(coder_results, qimg, baseline_8x8) -> Figure:
    huff = coder_results["huffman"]
    shannon_bpp = qimg.shannon_bpp
    orig_h, orig_w = huff.original_shape[:2]
    raw_bytes = orig_h * orig_w * 3
    shannon_cr = raw_bytes / max(1.0, qimg.shannon_total_bytes)

    rows = [
        ("Baseline 8×8\n(No Intra, Huff.)", baseline_8x8.bpp, baseline_8x8.total_bytes, baseline_8x8.compression_ratio, "#8c96a6", False, "Non-QT Reference")
    ]
    for key in CODER_ORDER:
        r = coder_results[key]
        m = EN_META[key]
        rows.append((m["name"], r.bpp, r.total_bytes, r.compression_ratio, m["color"], key == "huffman", m["family"]))

    y = np.arange(len(rows), dtype=np.float64)
    fig = Figure(figsize=(12.2, 5.2), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.10, 1.0], width_ratios=[1.16, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)

    bpps = [row[1] for row in rows]
    crs = [row[3] for row in rows]
    cols = [row[4] for row in rows]

    bars1 = ax1.barh(y, bpps, height=0.62, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.93)
    bars2 = ax2.barh(y, crs, height=0.62, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.93)
    ax1.axhline(0.5, color="#555555", linewidth=0.9, alpha=0.55)
    ax2.axhline(0.5, color="#555555", linewidth=0.9, alpha=0.55)

    l1 = ax1.axvline(shannon_bpp, color="#111111", linestyle="--", linewidth=1.2, alpha=0.82)
    l2 = ax1.axvline(huff.bpp, color=EN_META["huffman"]["color"], linestyle=":", linewidth=1.3, alpha=0.85)
    ax2.axvline(shannon_cr, color="#111111", linestyle="--", linewidth=1.2, alpha=0.82)
    ax2.axvline(huff.compression_ratio, color=EN_META["huffman"]["color"], linestyle=":", linewidth=1.3, alpha=0.85)

    max_bpp = max(bpps)
    max_cr = max(max(crs), shannon_cr)
    ax1.set_xlim(0.0, max_bpp * 1.56)
    ax2.set_xlim(0.0, max_cr * 1.44)

    for idx, (bar, row) in enumerate(zip(bars1, rows)):
        _, bpp, tbytes, _, _, is_ref, _ = row
        diff_pct = (tbytes / huff.total_bytes - 1.0) * 100.0
        if idx == 0:
            txt, fw, col_txt = f"{bpp:.3f} bpp | {tbytes:,} B ({diff_pct:+.1f}% vs. QT-Huff)", "normal", "#444444"
        elif is_ref:
            txt, fw, col_txt = f"{bpp:.3f} bpp | {tbytes:,} B (ref)", "bold", "#1f3a5c"
        else:
            txt = f"{bpp:.3f} bpp | {tbytes:,} B ({diff_pct:+.1f}%)"
            fw = "bold" if diff_pct < 0 else "normal"
            col_txt = "#115e43" if diff_pct < 0 else "#8a2222"
        ax1.text(bar.get_width() + max_bpp * 0.018, bar.get_y() + bar.get_height() / 2.0, txt, va="center", ha="left", fontsize=8.0, fontweight=fw, color=col_txt)

    for bar, row in zip(bars2, rows):
        _, _, _, cr, _, is_ref, family = row
        ax2.text(bar.get_width() + max_cr * 0.018, bar.get_y() + bar.get_height() / 2.0, f"{cr:.1f}×  [{family}]", va="center", ha="left", fontsize=7.9, fontweight="bold" if is_ref else "normal", color="#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels([row[0] for row in rows], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Bitrate (bits/pixel — lower is better)", fontsize=8.8)
    ax1.set_title("(a) Bitrate & File Size vs. Canonical Huffman (Q=50)", fontsize=9.5, pad=5)
    ax1.grid(axis="x", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Compression Ratio (uncompressed RGB / payload — higher is better)", fontsize=8.8)
    ax2.set_title("(b) Compression Ratio (CR) & Coder Family", fontsize=9.5, pad=5)
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    ax_leg.legend(
        [l1, l2],
        [
            f"Theoretical 0th-order Shannon Bound H₀ ({shannon_bpp:.3f} bpp | {shannon_cr:.1f}×)",
            f"Canonical Huffman Reference ({huff.bpp:.3f} bpp | {huff.compression_ratio:.1f}×)",
        ],
        loc="center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.2,
    )
    return fig


def build_fig3_rd(qualities, rd_by_coder, shannon_bpps, baseline_8x8_rd) -> Figure:
    fig = Figure(figsize=(12.4, 5.2), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.15, 1.0], width_ratios=[1.05, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    huff_list = rd_by_coder["huffman"]
    huff_bpps = [r.bpp for r in huff_list]
    huff_psnrs = [r.psnr_db for r in huff_list]

    handles, labels = [], []
    b_bpps = [r.bpp for r in baseline_8x8_rd]
    b_psnrs = [r.psnr_db for r in baseline_8x8_rd]
    bd_base = compute_bd_rate(huff_bpps, huff_psnrs, b_bpps, b_psnrs)
    (ln,) = ax1.plot(b_bpps, b_psnrs, "--o", color="#8c96a6", linewidth=1.5, markersize=4.0, alpha=0.80)
    handles.append(ln)
    labels.append(f"Baseline 8×8 No Intra ({bd_base:+.1f}% BD)")

    for key in CODER_ORDER:
        res_list = rd_by_coder[key]
        m = EN_META[key]
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db for r in res_list]
        bd = 0.0 if key == "huffman" else compute_bd_rate(huff_bpps, huff_psnrs, bpps, psnrs)
        lbl = f"{m['short']} (Ref.)" if key == "huffman" else f"{m['short']} ({bd:+.2f}% BD)"
        lw = 2.4 if key in ("huffman", "arithmetic", "fibonacci") else 1.85
        (ln,) = ax1.plot(bpps, psnrs, linestyle=m["linestyle"], marker=m["marker"], color=m["color"], linewidth=lw, markersize=5.0)
        handles.append(ln)
        labels.append(lbl)
        pct_vs_huff = [(b / hb - 1.0) * 100.0 for b, hb in zip(bpps, huff_bpps)]
        ax2.plot(qualities, pct_vs_huff, linestyle=m["linestyle"], marker=m["marker"], color=m["color"], linewidth=lw, markersize=5.2)

    bd_h0 = compute_bd_rate(huff_bpps, huff_psnrs, shannon_bpps, huff_psnrs)
    (ln_h0,) = ax1.plot(shannon_bpps, huff_psnrs, ":", color="#111111", linewidth=1.55, alpha=0.88)
    handles.append(ln_h0)
    labels.append(f"Theoretical H₀ ({bd_h0:+.1f}% BD)")
    ax2.plot(qualities, [(sb / hb - 1.0) * 100.0 for sb, hb in zip(shannon_bpps, huff_bpps)], ":", color="#111111", linewidth=1.6, alpha=0.88)

    for r in huff_list:
        if r.quality in (qualities[0], 50, qualities[-1]):
            ax1.annotate(f"Q{r.quality}", (r.bpp, r.psnr_db), textcoords="offset points", xytext=(6, -12), fontsize=7.6, fontweight="bold", color=EN_META["huffman"]["color"])

    ax1.set_xlabel("Bitrate (bits/pixel — lower is better)", fontsize=8.8)
    ax1.set_ylabel("PSNR (dB — higher is better)", fontsize=8.8)
    ax1.set_title("(a) Rate-Distortion Curves (PSNR vs. BPP)", fontsize=9.5, pad=5)
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axhline(0.0, color="#222222", linewidth=1.0, alpha=0.65)
    y_lo, y_hi = ax2.get_ylim()
    pad = max(2.0, (y_hi - y_lo) * 0.13)
    ax2.set_ylim(y_lo - pad, y_hi + pad)
    ax2.axhspan(y_lo - pad, 0.0, color="#1b9e77", alpha=0.06, zorder=0)
    ax2.axhspan(0.0, y_hi + pad, color="#b2182b", alpha=0.05, zorder=0)
    ax2.text(qualities[-1], y_lo - pad * 0.65, "▼ Better compression than Huffman", ha="right", va="bottom", fontsize=7.6, color="#115e43", fontweight="bold")
    ax2.text(qualities[-1], y_hi + pad * 0.65, "▲ Larger bitstream than Huffman", ha="right", va="top", fontsize=7.6, color="#8a2222", fontweight="bold")
    ax2.set_xticks(qualities)
    ax2.set_xlabel("JPEG Quality Factor (Q)", fontsize=8.8)
    ax2.set_ylabel("File Size Change vs. Huffman (%)", fontsize=8.8)
    ax2.set_title("(b) Relative Bitstream Size Across Quality Q = 10..92", fontsize=9.5, pad=5)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax_leg.legend(handles, labels, loc="center", ncol=4, frameon=True, framealpha=0.95, fontsize=8.0, columnspacing=1.1)
    return fig


def build_fig4_breakdown(results_by_q) -> Figure:
    qs = sorted(results_by_q.keys())
    fig = Figure(figsize=(12.6, 4.9), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(2, len(qs), height_ratios=[0.13, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")

    comp_specs = [
        ("Container Header + Split Flags", "#6e7b8b"),
        ("Codebook / Table Overhead", "#d95f02"),
        ("MPM Intra Modes", "#7570b3"),
        ("DC Coefficients", "#1b9e77"),
        ("AC Coefficients (incl. Extra Bits)", "#3b6291"),
    ]
    x_labels = [EN_META[k]["short"] for k in CODER_ORDER]
    x = np.arange(len(CODER_ORDER))

    for col_idx, q in enumerate(qs):
        ax = fig.add_subplot(gs[1, col_idx])
        res_map = results_by_q[q]
        totals = [res_map[k].total_bytes for k in CODER_ORDER]
        huff_tot = res_map["huffman"].total_bytes
        c0s, c1s, c2s, c3s, c4s = [], [], [], [], []
        for k in CODER_ORDER:
            bd = res_map[k].breakdown
            c0 = float(bd.container_header_bytes + bd.split_flag_bytes)
            c1 = float(bd.all_table_bytes)
            c2 = float(bd.mode_payload_bytes)
            c3 = bd.dc_bytes
            c4 = max(0.0, float(bd.total_bytes) - (c0 + c1 + c2 + c3))
            c0s.append(c0); c1s.append(c1); c2s.append(c2); c3s.append(c3); c4s.append(c4)
        bottom = np.zeros(len(CODER_ORDER))
        for vals, (_, col_c) in zip([np.array(c0s), np.array(c1s), np.array(c2s), np.array(c3s), np.array(c4s)], comp_specs):
            ax.bar(x, vals, bottom=bottom, width=0.60, color=col_c, edgecolor="white", linewidth=0.5)
            bottom += vals
        ymax = max(totals) * 1.25
        ax.set_ylim(0.0, ymax)
        for i, (tot, t_ov) in enumerate(zip(totals, c1s)):
            pct = (tot / huff_tot - 1.0) * 100.0
            tag = "ref" if i == 0 else f"{pct:+.1f}%"
            tbl_txt = f"tbl:{int(round(t_ov))}B" if t_ov > 0 else "0B tbl"
            ax.text(x[i], tot + ymax * 0.015, f"{tot:,} B\n({tag})\n{tbl_txt}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == 0 else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.0, rotation=18, ha="right")
        if col_idx == 0:
            ax.set_ylabel("Compressed Size (bytes)", fontsize=8.8)
        panel_lbl = chr(ord("a") + col_idx)
        ax.set_title(f"({panel_lbl}) Q={q}  (PSNR = {res_map['huffman'].psnr_db:.2f} dB)", fontsize=9.4, pad=5)
        ax.grid(axis="y", linestyle="--", alpha=0.30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [Patch(facecolor=c, edgecolor="white", label=lbl) for lbl, c in comp_specs]
    ax_leg.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=8.2)
    return fig


def build_fig5_multiscene(scenes, scene_q50_results, scene_q50_shannon, scene_bd_rates, scene_h0_bd_rates) -> Figure:
    n_sc = len(scenes)
    fig = Figure(figsize=(12.8, 7.0), dpi=110, constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.34, 1.0])

    top_gs = outer[0].subgridspec(1, n_sc, wspace=0.08)
    for i, ((sname, img), res_m) in enumerate(zip(scenes, scene_q50_results)):
        ax_im = fig.add_subplot(top_gs[0, i])
        ax_im.imshow(img)
        h = res_m["huffman"]
        ax_im.set_title(f"{sname}\nHuff: {h.bpp:.2f} bpp | {h.psnr_db:.1f} dB", fontsize=7.3, pad=3)
        ax_im.axis("off")

    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.14)
    ax_hm = fig.add_subplot(bot_gs[0, 0])
    ax_bd = fig.add_subplot(bot_gs[0, 1])

    repl_keys = [k for k in CODER_ORDER if k != "huffman"]
    col_labels = [EN_META[k]["short"] for k in repl_keys] + ["Theor. H₀"]
    row_labels = [s[0] for s in scenes]
    mat = np.zeros((n_sc, len(col_labels)), dtype=np.float64)
    for r_i in range(n_sc):
        h_bytes = scene_q50_results[r_i]["huffman"].total_bytes
        for c_i, k in enumerate(repl_keys):
            mat[r_i, c_i] = (scene_q50_results[r_i][k].total_bytes / h_bytes - 1.0) * 100.0
        mat[r_i, -1] = (scene_q50_shannon[r_i] / h_bytes - 1.0) * 100.0

    vmax = max(12.0, float(np.max(np.abs(mat))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax_hm.imshow(mat, cmap="RdYlGn_r", norm=norm, aspect="auto")
    for r_i in range(n_sc):
        for c_i in range(len(col_labels)):
            val = mat[r_i, c_i]
            txt_col = "white" if abs(val) > vmax * 0.62 else "#111111"
            ax_hm.text(c_i, r_i, f"{val:+.1f}%", ha="center", va="center", fontsize=8.1, fontweight="bold", color=txt_col)
    ax_hm.axvline(len(repl_keys) - 0.5, color="#222222", linewidth=1.6)
    ax_hm.set_xticks(np.arange(len(col_labels)))
    ax_hm.set_xticklabels(col_labels, fontsize=8.3, rotation=15, ha="right")
    ax_hm.set_yticks(np.arange(n_sc))
    ax_hm.set_yticklabels(row_labels, fontsize=8.3)
    ax_hm.set_title("(a) File Size vs. Canonical Huffman at Q=50 (Green = Smaller)", fontsize=9.2, pad=5)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.025)
    cbar.set_label("Size Change vs. Huffman (%)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    means = [float(np.mean([d[k] for d in scene_bd_rates])) for k in repl_keys]
    mins = [float(np.min([d[k] for d in scene_bd_rates])) for k in repl_keys]
    maxs = [float(np.max([d[k] for d in scene_bd_rates])) for k in repl_keys]
    mean_h0 = float(np.mean(scene_h0_bd_rates))
    y_pos = np.arange(len(repl_keys), dtype=np.float64)
    ax_bd.barh(y_pos, means, height=0.56, color=[EN_META[k]["color"] for k in repl_keys], edgecolor="#222222", linewidth=0.6, alpha=0.90)
    ax_bd.errorbar(means, y_pos, xerr=[[m - mn for m, mn in zip(means, mins)], [mx - m for m, mx in zip(means, maxs)]], fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4.0, zorder=5)
    ax_bd.axvline(0.0, color="#222222", linewidth=1.1)
    ax_bd.axvline(mean_h0, color="#111111", linestyle="--", linewidth=1.2, label=f"Mean H₀ ({mean_h0:+.1f}%)")

    raw_lo = min(min(mins), mean_h0, -5.0)
    raw_hi = max(max(maxs), 5.0)
    span_x = max(12.0, raw_hi - raw_lo)
    lo_x = raw_lo - span_x * 0.14
    hi_x = raw_hi + span_x * 0.64
    ax_bd.set_xlim(lo_x, hi_x)
    for idx, (m_val, mn_val, mx_val) in enumerate(zip(means, mins, maxs)):
        anchor_x = max(0.0, mx_val) + (hi_x - lo_x) * 0.022
        ax_bd.text(anchor_x, y_pos[idx], f"{m_val:+.2f}%  [{mn_val:+.1f}..{mx_val:+.1f}]", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#115e43" if m_val < 0 else "#8a2222")
    ax_bd.set_yticks(y_pos)
    ax_bd.set_yticklabels([EN_META[k]["name"] for k in repl_keys], fontsize=8.2)
    ax_bd.invert_yaxis()
    ax_bd.set_xlabel("Mean BD-Rate vs. Huffman (%, lower is better)", fontsize=8.5)
    ax_bd.set_title("(b) Cross-Scene Mean BD-Rate (Whiskers = Min–Max)", fontsize=9.2, pad=5)
    ax_bd.grid(axis="x", linestyle="--", alpha=0.30)
    ax_bd.spines["top"].set_visible(False)
    ax_bd.spines["right"].set_visible(False)
    ax_bd.legend(loc="lower left", fontsize=7.8, framealpha=0.92)
    return fig


def build_fig6_efficiency_speed(coder_results, qimg) -> Figure:
    fig = Figure(figsize=(13.0, 4.9), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15])
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    huff = coder_results["huffman"]
    orig_h, orig_w = huff.original_shape[:2]
    n_px = float(orig_h * orig_w)
    h0_bpp = qimg.shannon_bpp

    x = np.arange(len(CODER_ORDER))
    base_bpp, red_bpp, tbl_bpp = [], [], []
    for k in CODER_ORDER:
        r = coder_results[k]
        t_bpp = (r.breakdown.all_table_bytes * 8.0) / n_px
        tot_no_tbl = r.bpp - t_bpp
        base_bpp.append(min(h0_bpp, tot_no_tbl))
        red_bpp.append(max(0.0, tot_no_tbl - h0_bpp))
        tbl_bpp.append(t_bpp)

    ax1.bar(x, base_bpp, width=0.58, color="#4e79a7", edgecolor="white", label="Theoretical H₀ + Header/Flags")
    ax1.bar(x, red_bpp, bottom=base_bpp, width=0.58, color="#e15759", edgecolor="white", label="Coding Redundancy over H₀")
    ax1.bar(x, tbl_bpp, bottom=np.array(base_bpp) + np.array(red_bpp), width=0.58, color="#f28e2b", edgecolor="white", label="Codebook / Table Overhead")
    ax1.axhline(h0_bpp, color="#111111", linestyle="--", linewidth=1.1)
    max_y1 = max(coder_results[k].bpp for k in CODER_ORDER) * 1.25
    ax1.set_ylim(0.0, max_y1)
    for i, k in enumerate(CODER_ORDER):
        r = coder_results[k]
        gap = (r.bpp / h0_bpp - 1.0) * 100.0
        ax1.text(x[i], r.bpp + max_y1 * 0.015, f"{r.bpp:.3f}\n(+{gap:.1f}%)", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if k == "arithmetic" else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels([EN_META[k]["short"] for k in CODER_ORDER], fontsize=7.9, rotation=20, ha="right")
    ax1.set_ylabel("Bitrate (bits/pixel)", fontsize=8.5)
    ax1.set_title("(a) Gap to 0th-Order Shannon Bound (H₀)", fontsize=9.1, pad=5)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    enc_times = [coder_results[k].breakdown.encode_ms for k in CODER_ORDER]
    dec_times = [coder_results[k].breakdown.decode_ms for k in CODER_ORDER]
    deltas = [(coder_results[k].total_bytes / huff.total_bytes - 1.0) * 100.0 for k in CODER_ORDER]
    for k, te, td, dy in zip(CODER_ORDER, enc_times, dec_times, deltas):
        m = EN_META[k]
        ax2.plot([te, td], [dy, dy], color=m["color"], linewidth=1.2, alpha=0.55, zorder=2)
        ax2.scatter([te], [dy], s=68, color=m["color"], marker=m["marker"], edgecolor="#111111", linewidth=0.7, zorder=4)
        ax2.scatter([td], [dy], s=52, facecolor="white", edgecolor=m["color"], marker=m["marker"], linewidth=1.5, zorder=4)
        ax2.annotate(f"{m['short']} ({te:.1f}/{td:.1f} ms)", (max(te, td), dy), textcoords="offset points", xytext=(6, 4 if dy >= 0 else -10), fontsize=7.2, fontweight="bold" if k in ("fibonacci", "arithmetic") else "normal")
    ax2.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax2.set_xlim(0.0, max(enc_times + dec_times) * 1.85)
    y2_lo, y2_hi = min(deltas), max(deltas)
    y2_pad = max(2.5, (y2_hi - y2_lo) * 0.22)
    ax2.set_ylim(y2_lo - y2_pad, y2_hi + y2_pad)
    ax2.set_xlabel("Entropy Stage Time (ms, Python) — Filled=Enc, Open=Dec", fontsize=8.0)
    ax2.set_ylabel("File Size vs. Huffman (%)", fontsize=8.5)
    ax2.set_title("(b) Compression vs. Runtime (Lower-Left = Best)", fontsize=9.1, pad=5)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ac_syms_all = []
    for ch in (qimg.y_ch, qimg.cb_ch, qimg.cr_ch):
        for arr in ch.blocks_by_size.values():
            if len(arr) > 0:
                _, _, _, a_s, _, _ = tokenize_blocks(arr, use_dc_dpcm=not ch.use_prediction)
                ac_syms_all.extend(a_s)
    ac_counts = Counter(ac_syms_all)
    n_tot = max(1, len(ac_syms_all))
    huff_book = build_canonical_huffman(ac_counts)
    ranks = np.arange(20)
    rank_counts = [0] * 256
    for s, c in ac_counts.items():
        rank_counts[AC_SYM_TO_RANK[s]] += c
    emp_probs = np.array([rank_counts[r] / n_tot for r in ranks], dtype=np.float64)
    huff_lens = [huff_book[AC_RANK_TO_SYM[r]][1] if AC_RANK_TO_SYM[r] in huff_book else np.nan for r in ranks]
    ideal_lens = [-math.log2(p) if p > 0 else np.nan for p in emp_probs]
    fib_lens = [fibonacci_code_length(int(r) + 1) for r in ranks]
    eg0_lens = [exp_golomb_code_length(int(r), 0) for r in ranks]
    eg1_lens = [exp_golomb_code_length(int(r), 1) for r in ranks]
    rice1_lens = [golomb_rice_code_length(int(r), 1, esc_bits=8) for r in ranks]

    ax3_bg = ax3.twinx()
    ax3_bg.bar(ranks, emp_probs * 100.0, width=0.72, color="#cbd5e1", alpha=0.55, zorder=1)
    ax3_bg.set_ylabel("Empirical AC Frequency (%)", fontsize=8.0, color="#64748b")
    ax3_bg.tick_params(axis="y", labelcolor="#64748b", labelsize=7.4)
    ax3_bg.set_ylim(0.0, max(10.0, float(emp_probs.max()) * 135.0))
    ax3_bg.spines["top"].set_visible(False)

    ax3.set_zorder(ax3_bg.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.plot(ranks, ideal_lens, "k:", linewidth=1.6, label="Ideal −log₂ p(r)")
    ax3.plot(ranks, huff_lens, "-o", color=EN_META["huffman"]["color"], linewidth=1.8, markersize=3.8, label="Huffman")
    ax3.plot(ranks, fib_lens, "--s", color=EN_META["fibonacci"]["color"], linewidth=2.0, markersize=4.0, label="Fibonacci (Zeck.)")
    ax3.plot(ranks, eg0_lens, "-.^", color=EN_META["exp_golomb"]["color"], linewidth=1.6, markersize=3.8, label="Exp-Golomb (k=0)")
    ax3.plot(ranks, eg1_lens, ":", color="#997000", linewidth=1.3, label="Exp-Golomb (k=1)")
    ax3.plot(ranks, rice1_lens, ":v", color=EN_META["golomb_rice"]["color"], linewidth=1.6, markersize=3.8, label="Golomb-Rice (k=1)")
    ax3.set_xlabel("AC Prior Rank r  (0=EOB, 1=(0,1), 2=(1,1), 3=(0,2), ...)", fontsize=7.9)
    ax3.set_ylabel("Codeword Length L(r) [bits]", fontsize=8.5)
    ax3.set_title("(c) Codeword Length vs. Empirical AC Prior", fontsize=9.1, pad=5)
    ax3.set_ylim(0.0, 15.0)
    ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.spines["top"].set_visible(False)
    ax3.legend(loc="upper left", fontsize=6.8, framealpha=0.92, ncol=2)
    return fig


def build_fig7_ablation_blocks(ablation_totals, huffman_total_bytes, blocksize_results) -> Figure:
    fig = Figure(figsize=(12.6, 4.9), dpi=110, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0])
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    mappings = [
        ("raw_byte", "1. Naive Raw\n(run<<4)|cat"),
        ("run_level", "2. Direct\n(run, level)"),
        ("cat_extra", "3. DC-Cat +\nAC-Prior"),
        ("fixed_prior", "4. DC-ZigZag +\nAC-Prior (Used)"),
        ("freq_ranked", "5. Adaptive\nFreq. Rank"),
    ]
    u_coders = ("fibonacci", "exp_golomb", "golomb_rice")
    x = np.arange(len(mappings), dtype=np.float64)
    width = 0.25
    max_val = float(huffman_total_bytes)
    for idx, c in enumerate(u_coders):
        vals = [ablation_totals[c][m_key] for m_key, _ in mappings]
        max_val = max(max_val, max(vals))
        bars = ax1.bar(x + (idx - 1) * width, vals, width=width * 0.92, color=EN_META[c]["color"], edgecolor="#222222", linewidth=0.55, label=EN_META[c]["short"])
        for bar, v in zip(bars, vals):
            pct = (v / huffman_total_bytes - 1.0) * 100.0
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, v + max_val * 0.015, f"{pct:+.0f}%",
                ha="center", va="bottom", fontsize=6.8, color="#115e43" if pct < 0 else "#333333",
                fontweight="bold" if pct < 0 else "normal",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85), zorder=6,
            )
    ax1.axhline(huffman_total_bytes, color=EN_META["huffman"]["color"], linestyle="--", linewidth=1.6, label=f"Canonical Huffman ({huffman_total_bytes:,} B)")
    ax1.set_ylim(0.0, max_val * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in mappings], fontsize=8.0)
    ax1.set_ylabel("Total File Size (bytes — lower is better)", fontsize=8.6)
    ax1.set_title("(a) Symbol Mapping Ablation for Universal Codes (Q=50)", fontsize=9.4, pad=5)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    cfg_labels = list(blocksize_results.keys())
    x2 = np.arange(len(cfg_labels), dtype=np.float64)
    for k in CODER_ORDER:
        m = EN_META[k]
        bpps = [blocksize_results[cfg][k].bpp for cfg in cfg_labels]
        lw = 2.3 if k in ("huffman", "fibonacci", "arithmetic") else 1.75
        ax2.plot(x2, bpps, linestyle=m["linestyle"], marker=m["marker"], color=m["color"], linewidth=lw, markersize=5.5, label=m["short"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfg_labels, fontsize=8.3)
    ax2.set_xlabel("Block Partition Structure (All with Intra Prediction)", fontsize=8.6)
    ax2.set_ylabel("Bitrate (bits/pixel — lower is better)", fontsize=8.6)
    ax2.set_title("(b) Block-Size & Quadtree Scaling per Entropy Coder (Q=50)", fontsize=9.4, pad=5)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.92, ncol=2)
    return fig


def main():
    warmup_predictor_cache()
    paper_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(paper_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    img = generate_synthetic_test_image(256)
    b8 = compress_image(img, 50, 8, 8, use_prediction=False, entropy_coder="huffman")
    qimg_main, main_res = compress_all_entropy_coders(
        img, quality=50, min_block_size=4, max_block_size=32,
        use_prediction=True, verify_roundtrip=True, measure_decode_time=True,
        timing_repeats=10, need_maps=True,
    )

    qualities = [10, 20, 30, 40, 50, 65, 75, 85, 92]
    rd_by_coder = {k: [] for k in CODER_ORDER}
    shannon_bpps = []
    b8_rd = []
    results_by_q = {}
    for q in qualities:
        if q == 50:
            qc, rc, bc = qimg_main, main_res, b8
        else:
            qc, rc = compress_all_entropy_coders(img, quality=q, min_block_size=4, max_block_size=32, use_prediction=True, verify_roundtrip=(q in (20, 85)), measure_decode_time=False, need_maps=False)
            bc = compress_image(img, q, 8, 8, use_prediction=False, verify_roundtrip=False, need_maps=False)
        for k in CODER_ORDER:
            rd_by_coder[k].append(rc[k])
        shannon_bpps.append(qc.shannon_bpp)
        b8_rd.append(bc)
        if q in (20, 50, 85):
            results_by_q[q] = rc

    ablation_totals = compute_ablation_totals(qimg_main, main_res)
    blocksize_results = {}
    for bs in ALL_BLOCK_SIZES:
        _, r_bs = compress_all_entropy_coders(img, quality=50, min_block_size=bs, max_block_size=bs, use_prediction=True, verify_roundtrip=False, measure_decode_time=False, need_maps=False)
        blocksize_results[f"Fixed {bs}×{bs}"] = r_bs
    blocksize_results["Quadtree\n4–32"] = main_res

    en_scenes = [
        ("Synthetic (Std.)", generate_synthetic_test_image(256)),
        ("Smooth Landscape", generate_smooth_landscape(256)),
        ("Sharp Edges / UI", generate_sharp_ui_scene(256)),
        ("Natural Texture (fBm)", generate_natural_fbm_texture(256)),
        ("High-Freq. Pattern", generate_highfreq_pattern(256)),
        ("Complex Composite", generate_complex_composite(256)),
    ]
    ms_qs = [15, 30, 50, 75, 90]
    sc_q50_res, sc_q50_h0, sc_bd, sc_h0_bd = [], [], [], []
    for _, simg in en_scenes:
        s_rd = {k: [] for k in CODER_ORDER}
        s_h0 = []
        r50, h50 = None, 0.0
        for mq in ms_qs:
            qs_obj = extract_quantized_image(simg, mq, 4, 32, use_prediction=True, need_maps=False)
            rs_map = {k: encode_from_quantized(qs_obj, k, verify_roundtrip=(mq == 50), measure_decode_time=False) for k in CODER_ORDER}
            for k in CODER_ORDER:
                s_rd[k].append(rs_map[k])
            s_h0.append(qs_obj.shannon_bpp)
            if mq == 50:
                r50, h50 = rs_map, qs_obj.shannon_total_bytes
        hb = [r.bpp for r in s_rd["huffman"]]
        hp = [r.psnr_db for r in s_rd["huffman"]]
        sc_bd.append({k: (0.0 if k == "huffman" else compute_bd_rate(hb, hp, [r.bpp for r in s_rd[k]], hp)) for k in CODER_ORDER})
        sc_h0_bd.append(compute_bd_rate(hb, hp, s_h0, hp))
        sc_q50_res.append(r50)
        sc_q50_h0.append(h50)

    best_k = min(CODER_ORDER, key=lambda k: main_res[k].total_bytes)
    figs = {
        "fig1_visual_overview.png": build_fig1_visual(img, main_res["huffman"], main_res[best_k]),
        "fig2_main_comparison.png": build_fig2_main_comparison(main_res, qimg_main, b8),
        "fig3_rd_curves.png": build_fig3_rd(qualities, rd_by_coder, shannon_bpps, b8_rd),
        "fig4_bitstream_breakdown.png": build_fig4_breakdown(results_by_q),
        "fig5_multiscene.png": build_fig5_multiscene(en_scenes, sc_q50_res, sc_q50_h0, sc_bd, sc_h0_bd),
        "fig6_efficiency_speed.png": build_fig6_efficiency_speed(main_res, qimg_main),
        "fig7_ablation_blocks.png": build_fig7_ablation_blocks(ablation_totals, main_res["huffman"].total_bytes, blocksize_results),
    }
    for fname, fig in figs.items():
        fig.savefig(os.path.join(fig_dir, fname), dpi=200)

    # Eksporter eksakt Q=20/50/85 komponentfordeling for tabell III i IEEE-artikkelen
    breakdown_tbl = {}
    for q in (20, 50, 85):
        breakdown_tbl[str(q)] = {}
        for k in CODER_ORDER:
            bd = results_by_q[q][k].breakdown
            c0 = bd.container_header_bytes + bd.split_flag_bytes
            c1 = bd.all_table_bytes
            c2 = bd.mode_payload_bytes
            c3 = round(bd.dc_bytes, 1)
            c4 = round(max(0.0, bd.total_bytes - (c0 + c1 + c2 + bd.dc_bytes)), 1)
            breakdown_tbl[str(q)][k] = {
                "hdr_flags": c0,
                "tables": c1,
                "mpm": c2,
                "dc": c3,
                "ac": c4,
                "total": bd.total_bytes,
                "table_pct": round(100.0 * c1 / bd.total_bytes, 1),
            }

    h_bpps = [r.bpp for r in rd_by_coder["huffman"]]
    h_psnrs = [r.psnr_db for r in rd_by_coder["huffman"]]
    telemetry = {
        "q50_main": {
            k: {
                "bytes": main_res[k].total_bytes,
                "bpp": round(main_res[k].bpp, 3),
                "cr": round(main_res[k].compression_ratio, 1),
                "delta_pct": round((main_res[k].total_bytes / main_res["huffman"].total_bytes - 1.0) * 100.0, 2),
                "bd_rate_pct": round(0.0 if k == "huffman" else compute_bd_rate(h_bpps, h_psnrs, [r.bpp for r in rd_by_coder[k]], h_psnrs), 2),
                "table_bytes": main_res[k].breakdown.all_table_bytes,
                "enc_ms": round(main_res[k].breakdown.encode_ms, 2),
                "dec_ms": round(main_res[k].breakdown.decode_ms, 2),
                "n_dc": main_res[k].breakdown.n_dc_tokens,
                "n_ac": main_res[k].breakdown.n_ac_tokens,
                "n_mpm": main_res[k].breakdown.n_mode_tokens,
            }
            for k in CODER_ORDER
        },
        "breakdown_by_q": breakdown_tbl,
        "ablation": ablation_totals,
        "blocksize_bpp": {
            cfg.replace("\n", " "): {k: round(r.bpp, 3) for k, r in rmap.items()}
            for cfg, rmap in blocksize_results.items()
        },
    }
    with open(os.path.join(paper_dir, "paper_telemetry.json"), "w", encoding="utf-8") as fh:
        json.dump(telemetry, fh, indent=2)
    print("Generated 7 English 200-DPI IEEE figures + paper_telemetry.json in", paper_dir)


if __name__ == "__main__":
    main()
