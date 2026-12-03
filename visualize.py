import math
import os
from collections import Counter
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from codec import CompressionResult, QuantizedImage, compute_bd_rate
from constants import ALL_BLOCK_SIZES
from entropy import (
    AC_SYM_TO_RANK,
    CODER_META,
    CODER_ORDER,
    build_canonical_huffman,
    exp_golomb_code_length,
    fibonacci_code_length,
    golomb_rice_code_length,
    tokenize_blocks,
)
from predictors import MODE_SHORT

SIZE_COLORS = {
    4: "#d62728",
    8: "#ff7f0e",
    16: "#2ca02c",
    32: "#1f77b4",
}
MODE_CMAP = ListedColormap([
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
])


def _fmt_psnr(p: float) -> str:
    return f"{p:.2f} dB" if np.isfinite(p) else "∞ dB"


# =============================================================================
# Figur 1: Hovedsammenligning ved én Q — BPP og kompresjonsforhold (CR)
# =============================================================================

def build_entropy_compression_fig(
    coder_results: dict[str, CompressionResult],
    qimg: QuantizedImage,
    baseline_8x8: CompressionResult | None = None,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    """
    Figur 1: Direkte sammenligning av Kanonisk Huffman og de 5 erstatningene
    på Kvadtre 4-32 + Intra: Bitrate (bpp), filstørrelse (% mot Huffman) og
    kompresjonsforhold (CR), med Shannon H0-grense og Baseline 8x8 referanse.
    """
    huff = coder_results["huffman"]
    shannon_bpp = qimg.shannon_bpp
    orig_h, orig_w = huff.original_shape[:2]
    raw_bytes = orig_h * orig_w * 3
    shannon_cr = raw_bytes / max(1.0, qimg.shannon_total_bytes)

    rows: list[tuple[str, float, int, float, str, bool, str]] = []
    # (label, bpp, total_bytes, cr, color, is_ref, family)
    if baseline_8x8 is not None:
        rows.append((
            "Baseline 8×8\n(uten Intra, Huff.)",
            baseline_8x8.bpp,
            baseline_8x8.total_bytes,
            baseline_8x8.compression_ratio,
            "#8c96a6",
            False,
            "Referanse uten QT+Intra",
        ))

    for key in CODER_ORDER:
        r = coder_results[key]
        m = CODER_META[key]
        rows.append((
            m["name"],
            r.bpp,
            r.total_bytes,
            r.compression_ratio,
            m["color"],
            key == "huffman",
            m["family"],
        ))

    n_rows = len(rows)
    y = np.arange(n_rows, dtype=np.float64)

    fig = Figure(figsize=(12.8, 6.0), dpi=100, constrained_layout=True)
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

    if baseline_8x8 is not None:
        ax1.axhline(0.5, color="#555555", linestyle="-", linewidth=0.9, alpha=0.55)
        ax2.axhline(0.5, color="#555555", linestyle="-", linewidth=0.9, alpha=0.55)

    # Referanselinjer: Shannon H0 og Kanonisk Huffman
    ax1.axvline(shannon_bpp, color="#111111", linestyle="--", linewidth=1.2, alpha=0.80,
                label=f"Teoretisk H₀-grense ({shannon_bpp:.3f} bpp)")
    ax1.axvline(huff.bpp, color=CODER_META["huffman"]["color"], linestyle=":", linewidth=1.3, alpha=0.80,
                label=f"Kanonisk Huffman ({huff.bpp:.3f} bpp)")

    ax2.axvline(shannon_cr, color="#111111", linestyle="--", linewidth=1.2, alpha=0.80,
                label=f"Teoretisk H₀ ({shannon_cr:.1f}×)")
    ax2.axvline(huff.compression_ratio, color=CODER_META["huffman"]["color"], linestyle=":", linewidth=1.3, alpha=0.80,
                label=f"Kanonisk Huffman ({huff.compression_ratio:.1f}×)")

    max_bpp = max(bpps)
    max_cr = max(max(crs), shannon_cr)
    ax1.set_xlim(0.0, max_bpp * 1.56)
    ax2.set_xlim(0.0, max_cr * 1.38)

    for idx, (bar, row) in enumerate(zip(bars1, rows)):
        lbl, bpp, tbytes, cr, _, is_ref, _ = row
        if baseline_8x8 is not None and idx == 0:
            diff_pct = (tbytes / huff.total_bytes - 1.0) * 100.0
            txt = f"{bpp:.3f} bpp | {tbytes:,} B ({diff_pct:+.1f}% vs QT-Huff)"
            fw = "normal"
            col_txt = "#444444"
        elif is_ref:
            txt = f"{bpp:.3f} bpp | {tbytes:,} B (ref)"
            fw = "bold"
            col_txt = "#1f3a5c"
        else:
            diff_pct = (tbytes / huff.total_bytes - 1.0) * 100.0
            txt = f"{bpp:.3f} bpp | {tbytes:,} B ({diff_pct:+.1f}%)"
            fw = "bold" if diff_pct < 0 else "normal"
            col_txt = "#115e43" if diff_pct < 0 else "#8a2222"
        ax1.text(
            bar.get_width() + max_bpp * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight=fw,
            color=col_txt,
        )

    for idx, (bar, row) in enumerate(zip(bars2, rows)):
        _, _, _, cr, _, is_ref, family = row
        txt = f"{cr:.1f}×  [{family}]"
        ax2.text(
            bar.get_width() + max_cr * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if is_ref else "normal",
            color="#222222",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([row[0] for row in rows], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Bitrate (bits per piksel — lavere er bedre)", fontsize=8.8)
    ax1.set_title("Bitrate & filstørrelse vs. Kanonisk Huffman", fontsize=9.8, pad=6)
    ax1.grid(axis="x", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Kompresjonsforhold (ukomprimert RGB / komprimert — høyere er bedre)", fontsize=8.8)
    ax2.set_title("Kompresjonsforhold (CR) og kodefamilie", fontsize=9.8, pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    h1, _ = ax1.get_legend_handles_labels()
    leg_labels = [
        f"Teoretisk 0.-ordens Shannon-grense H₀ ({shannon_bpp:.3f} bpp | {shannon_cr:.1f}×)",
        f"Kanonisk Huffman-referanse ({huff.bpp:.3f} bpp | {huff.compression_ratio:.1f}×)",
    ]
    ax_leg.legend(h1, leg_labels, loc="center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.2)

    fig.suptitle(
        f"Kvadtre {huff.min_block_size}–{huff.max_block_size} + Intra-prediksjon: "
        f"Huffman vs. 5 erstatninger ({image_label}, {orig_w}×{orig_h}, Q={huff.quality})\n"
        f"Identisk PSNR = {_fmt_psnr(huff.psnr_db)} for alle 6 entropikoderne (100 % tapsfri erstatning)",
        fontsize=10.5,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 2: Rate-Distortion-kurver (PSNR vs BPP) og % endring vs Q
# =============================================================================

def build_entropy_rd_fig(
    qualities: list[int],
    rd_by_coder: dict[str, list[CompressionResult]],
    shannon_bpps: list[float],
    baseline_8x8_rd: list[CompressionResult] | None = None,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    """
    Figur 2:
      - Venstre: PSNR (dB) vs. BPP for alle 6 entropikodere + H0 + Baseline 8x8, m/ BD-Rate i tegnforklaring.
      - Høyre: Prosentvis endring i filstørrelse mot Kanonisk Huffman som funksjon av kvalitet Q.
    """
    fig = Figure(figsize=(13.0, 5.8), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1.0], width_ratios=[1.05, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    huff_list = rd_by_coder["huffman"]
    huff_bpps = [r.bpp for r in huff_list]
    huff_psnrs = [r.psnr_db for r in huff_list]

    all_finite = [
        r.psnr_db
        for lst in list(rd_by_coder.values()) + ([baseline_8x8_rd] if baseline_8x8_rd else [])
        for r in lst
        if np.isfinite(r.psnr_db)
    ]
    psnr_cap = (max(all_finite) + 3.0) if all_finite else 60.0
    huff_psnrs_plot = [p if np.isfinite(p) else psnr_cap for p in huff_psnrs]

    handles = []
    labels = []

    if baseline_8x8_rd is not None:
        b_bpps = [r.bpp for r in baseline_8x8_rd]
        b_psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in baseline_8x8_rd]
        bd_base = compute_bd_rate(huff_bpps, huff_psnrs, b_bpps, [r.psnr_db for r in baseline_8x8_rd])
        (ln,) = ax1.plot(
            b_bpps, b_psnrs, "--o", color="#8c96a6", linewidth=1.5, markersize=4.0, alpha=0.80,
            label=f"Baseline 8×8 u/Intra ({bd_base:+.1f}% BD)",
        )
        handles.append(ln)
        labels.append(f"Baseline 8×8 u/Intra ({bd_base:+.1f}% BD)")

    for key in CODER_ORDER:
        res_list = rd_by_coder[key]
        m = CODER_META[key]
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in res_list]
        bd = 0.0 if key == "huffman" else compute_bd_rate(huff_bpps, huff_psnrs, bpps, [r.psnr_db for r in res_list])
        lbl = f"{m['short']} (ref)" if key == "huffman" else f"{m['short']} ({bd:+.2f}% BD)"
        lw = 2.4 if key in ("huffman", "arithmetic", "fibonacci") else 1.85
        (ln,) = ax1.plot(
            bpps, psnrs,
            linestyle=m["linestyle"], marker=m["marker"],
            color=m["color"], linewidth=lw, markersize=5.0,
            label=lbl,
        )
        handles.append(ln)
        labels.append(lbl)

        # Panel 2: % endring vs Huffman over Q
        pct_vs_huff = [(b / hb - 1.0) * 100.0 for b, hb in zip(bpps, huff_bpps)]
        ax2.plot(
            qualities, pct_vs_huff,
            linestyle=m["linestyle"], marker=m["marker"],
            color=m["color"], linewidth=lw, markersize=5.2,
        )

    # Teoretisk H0-grense
    bd_h0 = compute_bd_rate(huff_bpps, huff_psnrs, shannon_bpps, huff_psnrs)
    (ln_h0,) = ax1.plot(
        shannon_bpps, huff_psnrs_plot, ":", color="#111111", linewidth=1.5, alpha=0.85,
        label=f"Teoretisk H₀ ({bd_h0:+.1f}% BD)",
    )
    handles.append(ln_h0)
    labels.append(f"Teoretisk H₀ ({bd_h0:+.1f}% BD)")

    h0_pct = [(sb / hb - 1.0) * 100.0 for sb, hb in zip(shannon_bpps, huff_bpps)]
    ax2.plot(qualities, h0_pct, ":", color="#111111", linewidth=1.6, alpha=0.85)

    # Merk utvalgte Q-punkter på Huffman-kurven i Panel 1
    mark_qs = {qualities[0], qualities[len(qualities) // 2], qualities[-1]}
    for r, p_val in zip(huff_list, huff_psnrs_plot):
        if r.quality in mark_qs:
            ax1.annotate(
                f"Q{r.quality}",
                (r.bpp, p_val),
                textcoords="offset points",
                xytext=(6, -12),
                fontsize=7.6,
                fontweight="bold",
                color=CODER_META["huffman"]["color"],
            )

    ax1.set_xlabel("Bitrate (bits per piksel — lavere er bedre)", fontsize=8.8)
    ax1.set_ylabel("PSNR (dB — høyere er bedre)", fontsize=8.8)
    ax1.set_title("Rate-Distortion-kurver (PSNR vs. BPP)", fontsize=9.8, pad=6)
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2 pynt: 0%-linje og grønn/rød sone
    ax2.axhline(0.0, color="#222222", linewidth=1.0, alpha=0.65)
    y_lo, y_hi = ax2.get_ylim()
    pad = max(2.0, (y_hi - y_lo) * 0.12)
    ax2.set_ylim(y_lo - pad, y_hi + pad)
    ax2.axhspan(y_lo - pad, 0.0, color="#1b9e77", alpha=0.06, zorder=0)
    ax2.axhspan(0.0, y_hi + pad, color="#b2182b", alpha=0.05, zorder=0)
    ax2.text(
        qualities[-1], y_lo - pad * 0.65, "▼ Bedre enn Huffman",
        ha="right", va="bottom", fontsize=7.6, color="#115e43", fontweight="bold",
    )
    ax2.text(
        qualities[-1], y_hi + pad * 0.65, "▲ Større fil enn Huffman",
        ha="right", va="top", fontsize=7.6, color="#8a2222", fontweight="bold",
    )

    ax2.set_xticks(qualities)
    ax2.set_xlabel("JPEG-kvalitet (Q)", fontsize=8.8)
    ax2.set_ylabel("Endring i filstørrelse vs. Huffman (%)", fontsize=8.8)
    ax2.set_title("Relativ kompresjonsgevinst over hele kvalitetsområdet", fontsize=9.8, pad=6)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax_leg.legend(
        handles, labels,
        loc="center", ncol=4, frameon=True, framealpha=0.95,
        fontsize=8.1, columnspacing=1.2,
    )
    fig.suptitle(
        f"Rate-Distortion og BD-Rate: Alle 5 Huffman-erstatninger ({image_label}, Kvadtre 4–32 + Intra)",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 3: Bitstrøm-nedbryting ved Q=20, Q=50 og Q=85
# =============================================================================

def build_bitstream_breakdown_fig(
    results_by_q: dict[int, dict[str, CompressionResult]],
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    """
    Figur 3: Stablet stolpediagram som viser eksakt hvor bytene går
    (Container+flagg, Kodebok/tabell, MPM-moduser, DC-strøm, AC-strøm)
    ved lav (Q=20), middels (Q=50) og høy (Q=85) kvalitet.
    """
    qs = sorted(results_by_q.keys())
    fig = Figure(figsize=(13.2, 5.6), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, len(qs), height_ratios=[0.13, 1.0])
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")

    comp_specs = [
        ("Header + kvadtre-flagg", "#6e7b8b"),
        ("Kodebok / tabell-overhead", "#d95f02"),
        ("MPM intra-moduser", "#7570b3"),
        ("DC-koeffisienter", "#1b9e77"),
        ("AC-koeffisienter (inkl. ekstra-bit)", "#3b6291"),
    ]

    x_labels = [CODER_META[k]["short"] for k in CODER_ORDER]
    x = np.arange(len(CODER_ORDER))

    for col_idx, q in enumerate(qs):
        ax = fig.add_subplot(gs[1, col_idx])
        res_map = results_by_q[q]
        totals = [res_map[k].total_bytes for k in CODER_ORDER]
        huff_tot = res_map["huffman"].total_bytes

        hdr_fl = []
        tbl = []
        mpm = []
        dc_b = []
        ac_b = []
        for k in CODER_ORDER:
            bd = res_map[k].breakdown
            c0 = float(bd.container_header_bytes + bd.split_flag_bytes)
            c1 = float(bd.all_table_bytes)
            c2 = float(bd.mode_payload_bytes)
            c3 = bd.dc_bytes
            # AC tar resten slik at stabelhøyden matcher eksakt total_bytes
            c4 = max(0.0, float(bd.total_bytes) - (c0 + c1 + c2 + c3))
            hdr_fl.append(c0)
            tbl.append(c1)
            mpm.append(c2)
            dc_b.append(c3)
            ac_b.append(c4)

        series = [
            np.array(hdr_fl),
            np.array(tbl),
            np.array(mpm),
            np.array(dc_b),
            np.array(ac_b),
        ]
        bottom = np.zeros(len(CODER_ORDER))
        for vals, (_, col_c) in zip(series, comp_specs):
            ax.bar(x, vals, bottom=bottom, width=0.60, color=col_c, edgecolor="white", linewidth=0.5)
            bottom += vals

        ymax = max(totals) * 1.24
        ax.set_ylim(0.0, ymax)
        for i, (tot, t_ov) in enumerate(zip(totals, tbl)):
            pct = (tot / huff_tot - 1.0) * 100.0
            tag = "ref" if i == 0 else f"{pct:+.1f}%"
            tbl_txt = f"tab:{int(round(t_ov))}B" if t_ov > 0 else "0B tab"
            ax.text(
                x[i],
                tot + ymax * 0.015,
                f"{tot:,} B\n({tag})\n{tbl_txt}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i == 0 else "normal",
                color="#222222",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.0, rotation=18, ha="right")
        if col_idx == 0:
            ax.set_ylabel("Komprimert størrelse (bytes)", fontsize=8.8)
        psnr_q = res_map["huffman"].psnr_db
        ax.set_title(f"Q={q}  (PSNR = {_fmt_psnr(psnr_q)})", fontsize=9.6, pad=6)
        ax.grid(axis="y", linestyle="--", alpha=0.30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [Patch(facecolor=c, edgecolor="white", label=lbl) for lbl, c in comp_specs]
    ax_leg.legend(handles=handles, loc="center", ncol=5, frameon=False, fontsize=8.4)
    fig.suptitle(
        f"Bitstrøm-nedbryting per komponent ({image_label}, Kvadtre 4–32 + Intra)",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 4: Multi-scene sammenligning (6 scener + heatmap + gjennomsnittlig BD-Rate)
# =============================================================================

def build_multiscene_fig(
    scenes: list[tuple[str, np.ndarray]],
    scene_q50_results: list[dict[str, CompressionResult]],
    scene_q50_shannon: list[float],
    scene_bd_rates: list[dict[str, float]],
    scene_h0_bd_rates: list[float],
) -> Figure:
    """
    Figur 4:
      - Topprad: Miniatyrbilder av de 6 testscenene m/ Huffman Q=50 BPP og PSNR.
      - Bunn-venstre: Fargekart (% endring mot Kanonisk Huffman ved Q=50 per scene og koder).
      - Bunn-høyre: Gjennomsnittlig BD-Rate (%) på tvers av alle 6 scener med min–maks spenn.
    """
    n_sc = len(scenes)
    fig = Figure(figsize=(13.2, 7.6), dpi=100, constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.34, 1.0])

    top_gs = outer[0].subgridspec(1, n_sc, wspace=0.08)
    for i, ((sname, img), res_m) in enumerate(zip(scenes, scene_q50_results)):
        ax_im = fig.add_subplot(top_gs[0, i])
        ax_im.imshow(img)
        h = res_m["huffman"]
        ax_im.set_title(
            f"{sname.replace(chr(10), ' ')}\nHuff: {h.bpp:.2f} bpp | {h.psnr_db:.1f} dB",
            fontsize=7.3,
            pad=3,
        )
        ax_im.axis("off")

    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.14)
    ax_hm = fig.add_subplot(bot_gs[0, 0])
    ax_bd = fig.add_subplot(bot_gs[0, 1])

    repl_keys = [k for k in CODER_ORDER if k != "huffman"]
    col_labels = [CODER_META[k]["short"] for k in repl_keys] + ["Teor. H₀"]
    row_labels = [s[0].replace("\n", " ") for s in scenes]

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
            ax_hm.text(
                c_i, r_i, f"{val:+.1f}%",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col,
            )

    ax_hm.axvline(len(repl_keys) - 0.5, color="#222222", linewidth=1.6)
    ax_hm.set_xticks(np.arange(len(col_labels)))
    ax_hm.set_xticklabels(col_labels, fontsize=8.4, rotation=15, ha="right")
    ax_hm.set_yticks(np.arange(n_sc))
    ax_hm.set_yticklabels(row_labels, fontsize=8.4)
    ax_hm.set_title("Filstørrelse vs. Kanonisk Huffman ved Q=50 (grønn = mindre fil)", fontsize=9.4, pad=6)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.025)
    cbar.set_label("Endring vs. Huffman (%)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    # Høyre panel: gjennomsnittlig BD-Rate (med min–maks) på tvers av alle 6 scener
    bd_keys = list(repl_keys)
    means = [float(np.mean([d[k] for d in scene_bd_rates])) for k in bd_keys]
    mins = [float(np.min([d[k] for d in scene_bd_rates])) for k in bd_keys]
    maxs = [float(np.max([d[k] for d in scene_bd_rates])) for k in bd_keys]
    mean_h0 = float(np.mean(scene_h0_bd_rates))

    y_pos = np.arange(len(bd_keys), dtype=np.float64)
    bar_cols = [CODER_META[k]["color"] for k in bd_keys]
    ax_bd.barh(y_pos, means, height=0.56, color=bar_cols, edgecolor="#222222", linewidth=0.6, alpha=0.90)
    # Min–maks spenn som horisontale feilstenger
    xerr_lo = [m - mn for m, mn in zip(means, mins)]
    xerr_hi = [mx - m for m, mx in zip(means, maxs)]
    ax_bd.errorbar(
        means, y_pos, xerr=[xerr_lo, xerr_hi],
        fmt="none", ecolor="#222222", elinewidth=1.4, capsize=4.0, zorder=5,
    )
    ax_bd.axvline(0.0, color="#222222", linewidth=1.1)
    ax_bd.axvline(mean_h0, color="#111111", linestyle="--", linewidth=1.2, label=f"Snitt H₀ ({mean_h0:+.1f}%)")

    raw_lo = min(min(mins), mean_h0, -5.0)
    raw_hi = max(max(maxs), 5.0)
    span_x = max(12.0, raw_hi - raw_lo)
    lo_x = raw_lo - span_x * 0.14
    hi_x = raw_hi + span_x * 0.62
    ax_bd.set_xlim(lo_x, hi_x)

    for idx, (m_val, mn_val, mx_val) in enumerate(zip(means, mins, maxs)):
        anchor_x = max(0.0, mx_val) + (hi_x - lo_x) * 0.022
        ax_bd.text(
            anchor_x, y_pos[idx],
            f"{m_val:+.2f}%  [{mn_val:+.1f}..{mx_val:+.1f}]",
            va="center", ha="left", fontsize=7.5, fontweight="bold",
            color="#115e43" if m_val < 0 else "#8a2222",
        )

    ax_bd.set_yticks(y_pos)
    ax_bd.set_yticklabels([CODER_META[k]["name"] for k in bd_keys], fontsize=8.3)
    ax_bd.invert_yaxis()
    ax_bd.set_xlabel("Gjennomsnittlig BD-Rate vs. Huffman (%, lavere = bedre)", fontsize=8.6)
    ax_bd.set_title("Snitt BD-Rate på tvers av alle 6 scener (strek = min–maks)", fontsize=9.4, pad=6)
    ax_bd.grid(axis="x", linestyle="--", alpha=0.30)
    ax_bd.spines["top"].set_visible(False)
    ax_bd.spines["right"].set_visible(False)
    ax_bd.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Multi-scene evaluering: Generalisering over 6 ulike bildetyper (Kvadtre 4–32 + Intra)",
        fontsize=10.8,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 5: Shannon-redundans, kodehastighet (Pareto) og kodeordlengde L(r)
# =============================================================================

def build_efficiency_and_speed_fig(
    coder_results: dict[str, CompressionResult],
    qimg: QuantizedImage,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    """
    Figur 5:
      - Panel A: Nedbryting over teoretisk 0.-ordens Shannon-entropi (H0 + koderedundans + tabell-overhead).
      - Panel B: Kodehastighet (ren entropi encode/decode ms) vs. kompresjonsendring mot Huffman (Pareto).
      - Panel C: Teoretisk/empirisk kodeordlengde L(r) for rang r=0..24 mot faktisk AC-symbolfordeling.
    """
    fig = Figure(figsize=(13.6, 5.4), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    huff = coder_results["huffman"]
    orig_h, orig_w = huff.original_shape[:2]
    n_px = float(orig_h * orig_w)
    h0_bpp = qimg.shannon_bpp

    # --- Panel A: Shannon-entropi vs redundans + tabell-overhead ---
    x = np.arange(len(CODER_ORDER))
    tbl_bpp = []
    red_bpp = []
    base_bpp = []
    for k in CODER_ORDER:
        r = coder_results[k]
        t_bpp = (r.breakdown.all_table_bytes * 8.0) / n_px
        tot_no_tbl = r.bpp - t_bpp
        # Når adaptiv eller DC-ZigZag slår statisk cat+extra H0, vis eksakt verdi uten negativ stabel
        b_val = min(h0_bpp, tot_no_tbl)
        r_val = max(0.0, tot_no_tbl - h0_bpp)
        base_bpp.append(b_val)
        red_bpp.append(r_val)
        tbl_bpp.append(t_bpp)

    ax1.bar(x, base_bpp, width=0.58, color="#4e79a7", edgecolor="white", label="Teoretisk H₀ + header/flagg")
    ax1.bar(x, red_bpp, bottom=base_bpp, width=0.58, color="#e15759", edgecolor="white", label="Koderedundans over H₀")
    ax1.bar(
        x, tbl_bpp, bottom=np.array(base_bpp) + np.array(red_bpp),
        width=0.58, color="#f28e2b", edgecolor="white", label="Kodebok-/tabell-overhead",
    )
    ax1.axhline(h0_bpp, color="#111111", linestyle="--", linewidth=1.1)

    max_y1 = max(coder_results[k].bpp for k in CODER_ORDER) * 1.24
    ax1.set_ylim(0.0, max_y1)
    for i, k in enumerate(CODER_ORDER):
        r = coder_results[k]
        gap = (r.bpp / h0_bpp - 1.0) * 100.0
        ax1.text(
            x[i], r.bpp + max_y1 * 0.015,
            f"{r.bpp:.3f}\n(+{gap:.1f}%)",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold" if k == "arithmetic" else "normal",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([CODER_META[k]["short"] for k in CODER_ORDER], fontsize=7.9, rotation=20, ha="right")
    ax1.set_ylabel("Bitrate (bpp)", fontsize=8.6)
    ax1.set_title("Avstand til 0.-ordens Shannon-entropi (H₀)", fontsize=9.3, pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.1, framealpha=0.92)

    # --- Panel B: Hastighet (ms) vs kompresjonsgevinst (%) ---
    enc_times = [coder_results[k].breakdown.encode_ms for k in CODER_ORDER]
    dec_times = [coder_results[k].breakdown.decode_ms for k in CODER_ORDER]
    deltas = [(coder_results[k].total_bytes / huff.total_bytes - 1.0) * 100.0 for k in CODER_ORDER]

    for k, te, td, dy in zip(CODER_ORDER, enc_times, dec_times, deltas):
        m = CODER_META[k]
        ax2.plot([te, td], [dy, dy], color=m["color"], linewidth=1.2, alpha=0.55, zorder=2)
        ax2.scatter(
            [te], [dy], s=68, color=m["color"], marker=m["marker"],
            edgecolor="#111111", linewidth=0.7, zorder=4,
        )
        ax2.scatter(
            [td], [dy], s=52, facecolor="white", edgecolor=m["color"],
            marker=m["marker"], linewidth=1.5, zorder=4,
        )
        x_lbl = max(te, td)
        ax2.annotate(
            f"{m['short']} ({te:.1f}/{td:.1f} ms)",
            (x_lbl, dy),
            textcoords="offset points",
            xytext=(6, 4 if dy >= 0 else -10),
            fontsize=7.3,
            color="#222222",
            fontweight="bold" if k in ("fibonacci", "arithmetic") else "normal",
        )

    ax2.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    all_t = enc_times + dec_times
    ax2.set_xlim(0.0, max(all_t) * 1.82)
    y2_lo, y2_hi = min(deltas), max(deltas)
    y2_pad = max(2.5, (y2_hi - y2_lo) * 0.22)
    ax2.set_ylim(y2_lo - y2_pad, y2_hi + y2_pad)
    ax2.set_xlabel("Ren entropikodetid (ms, Python) — fylt=Encode, åpen=Decode", fontsize=8.2)
    ax2.set_ylabel("Filstørrelse vs. Huffman (%)", fontsize=8.6)
    ax2.set_title("Kompresjon vs. hastighet (nedre venstre = best)", fontsize=9.3, pad=6)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --- Panel C: Kodeordlengde L(r) for symbolrang r=0..20 mot empirisk AC-fordeling ---
    ac_syms_all: list[int] = []
    for ch in (qimg.y_ch, qimg.cb_ch, qimg.cr_ch):
        for arr in ch.blocks_by_size.values():
            if len(arr) > 0:
                _, _, _, a_s, _, _ = tokenize_blocks(arr, use_dc_dpcm=not ch.use_prediction)
                ac_syms_all.extend(a_s)

    ac_counts = Counter(ac_syms_all)
    n_tot = max(1, len(ac_syms_all))
    huff_book = build_canonical_huffman(ac_counts)
    top_n = 20
    ranks = np.arange(top_n)
    # Empirisk frekvens sortert etter fast prior-rang 0..top_n-1
    rank_counts = [0] * 256
    for s, c in ac_counts.items():
        rank_counts[AC_SYM_TO_RANK[s]] += c
    emp_probs = np.array([rank_counts[r] / n_tot for r in ranks], dtype=np.float64)

    # Faktisk Huffman-lengde for symbol på prior-rang r
    from entropy import AC_RANK_TO_SYM
    huff_lens = [huff_book[AC_RANK_TO_SYM[r]][1] if AC_RANK_TO_SYM[r] in huff_book else np.nan for r in ranks]
    ideal_lens = [-math.log2(p) if p > 0 else np.nan for p in emp_probs]
    fib_lens = [fibonacci_code_length(int(r) + 1) for r in ranks]
    eg0_lens = [exp_golomb_code_length(int(r), 0) for r in ranks]
    eg1_lens = [exp_golomb_code_length(int(r), 1) for r in ranks]
    rice1_lens = [golomb_rice_code_length(int(r), 1, esc_bits=8) for r in ranks]

    ax3_bg = ax3.twinx()
    ax3_bg.bar(ranks, emp_probs * 100.0, width=0.72, color="#cbd5e1", alpha=0.55, zorder=1)
    ax3_bg.set_ylabel("Empirisk AC-frekvens (%)", fontsize=8.0, color="#64748b")
    ax3_bg.tick_params(axis="y", labelcolor="#64748b", labelsize=7.4)
    ax3_bg.set_ylim(0.0, max(10.0, float(emp_probs.max()) * 135.0))
    ax3_bg.spines["top"].set_visible(False)

    ax3.set_zorder(ax3_bg.get_zorder() + 1)
    ax3.patch.set_visible(False)
    ax3.plot(ranks, ideal_lens, "k:", linewidth=1.6, label="Ideell −log₂ p(r)")
    ax3.plot(ranks, huff_lens, "-o", color=CODER_META["huffman"]["color"], linewidth=1.8, markersize=3.8, label="Huffman")
    ax3.plot(ranks, fib_lens, "--s", color=CODER_META["fibonacci"]["color"], linewidth=2.0, markersize=4.0, label="Fibonacci (Zeck.)")
    ax3.plot(ranks, eg0_lens, "-.^", color=CODER_META["exp_golomb"]["color"], linewidth=1.6, markersize=3.8, label="Exp-Golomb (k=0)")
    ax3.plot(ranks, eg1_lens, ":", color="#997000", linewidth=1.3, label="Exp-Golomb (k=1)")
    ax3.plot(ranks, rice1_lens, ":v", color=CODER_META["golomb_rice"]["color"], linewidth=1.6, markersize=3.8, label="Golomb-Rice (k=1)")

    ax3.set_xlabel("AC prior-rang r  (0=EOB, 1=(0,1), 2=(1,1), 3=(0,2), ...)", fontsize=8.0)
    ax3.set_ylabel("Kodeordlengde L(r) [bit]", fontsize=8.5)
    ax3.set_title("Kodeordlengde vs. empirisk AC-fordeling", fontsize=9.3, pad=6)
    ax3.set_ylim(0.0, 15.0)
    ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.spines["top"].set_visible(False)
    ax3.legend(loc="upper left", fontsize=6.9, framealpha=0.92, ncol=2)

    fig.suptitle(
        f"Entropieffektivitet, hastighet og kodeordstruktur ({image_label}, Q={huff.quality})",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 6: Ablasjon for universelle koder (spesielt Fibonacci) + blokkstørrelse
# =============================================================================

def build_ablation_and_blocks_fig(
    ablation_totals: dict[str, dict[str, int]],
    huffman_total_bytes: int,
    blocksize_results: dict[str, dict[str, CompressionResult]],
    quality: int,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    """
    Figur 6:
      - Venstre: Ablasjon av 5 symbolkartlegginger for Fibonacci, Exp-Golomb og Golomb-Rice
        sammenlignet med Kanonisk Huffman (viser hvorfor kartlegging er avgjørende!).
      - Høyre: Bitrate (bpp) som funksjon av blokkstørrelse (4x4, 8x8, 16x16, 32x32, Kvadtre 4-32)
        med Intra-prediksjon for alle 6 entropikodere.
    """
    fig = Figure(figsize=(13.2, 5.6), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # --- Panel A: Symbolkartlegging-ablasjon ---
    mappings = [
        ("raw_byte", "1. Naiv rå\n(run<<4)|cat"),
        ("run_level", "2. Direkte\n(run, level)"),
        ("cat_extra", "3. DC-kat +\nAC-prior"),
        ("fixed_prior", "4. DC-ZigZag +\nAC-prior (valgt)"),
        ("freq_ranked", "5. Adaptiv\nfrekvensrang"),
    ]
    u_coders = ("fibonacci", "exp_golomb", "golomb_rice")
    x = np.arange(len(mappings), dtype=np.float64)
    width = 0.25

    max_val = float(huffman_total_bytes)
    for idx, c in enumerate(u_coders):
        vals = [ablation_totals[c][m_key] for m_key, _ in mappings]
        max_val = max(max_val, max(vals))
        offset = (idx - 1) * width
        bars = ax1.bar(
            x + offset, vals, width=width * 0.92,
            color=CODER_META[c]["color"], edgecolor="#222222", linewidth=0.55,
            label=CODER_META[c]["short"],
        )
        for bar, v in zip(bars, vals):
            pct = (v / huffman_total_bytes - 1.0) * 100.0
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max_val * 0.015,
                f"{pct:+.0f}%",
                ha="center", va="bottom", fontsize=6.8, rotation=0,
                color="#115e43" if pct < 0 else "#333333",
                fontweight="bold" if pct < 0 else "normal",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6,
            )

    ax1.axhline(
        huffman_total_bytes, color=CODER_META["huffman"]["color"],
        linestyle="--", linewidth=1.6, label=f"Kanonisk Huffman ({huffman_total_bytes:,} B)",
    )
    ax1.set_ylim(0.0, max_val * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in mappings], fontsize=8.0)
    ax1.set_ylabel("Total filstørrelse (bytes — lavere er bedre)", fontsize=8.6)
    ax1.set_title("Symbolkartlegging for Fibonacci, Exp-Golomb & Golomb-Rice", fontsize=9.5, pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # --- Panel B: Bitrate vs blokkstørrelse (4x4..32x32 og Kvadtre 4-32) ---
    cfg_labels = list(blocksize_results.keys())
    x2 = np.arange(len(cfg_labels), dtype=np.float64)

    for k in CODER_ORDER:
        m = CODER_META[k]
        bpps = [blocksize_results[cfg][k].bpp for cfg in cfg_labels]
        lw = 2.3 if k in ("huffman", "fibonacci", "arithmetic") else 1.75
        ax2.plot(
            x2, bpps,
            linestyle=m["linestyle"], marker=m["marker"],
            color=m["color"], linewidth=lw, markersize=5.5,
            label=m["short"],
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfg_labels, fontsize=8.3)
    ax2.set_xlabel("Blokkstruktur (alle med Intra-prediksjon)", fontsize=8.6)
    ax2.set_ylabel("Bitrate (bpp — lavere er bedre)", fontsize=8.6)
    ax2.set_title("Effekt av blokkstørrelse og kvadtre per entropikoder", fontsize=9.5, pad=6)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.92, ncol=2)

    fig.suptitle(
        f"Dypdykk: Symbolrepresentasjon og kvadtre-skala ({image_label}, Q={quality})",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Visuell oversikt av Kvadtre + Intra (for GUI-fanen og visuell kontekst)
# =============================================================================

def _draw_quadtree_overlay(ax, img_rec: np.ndarray, block_list: list[tuple[int, int, int, int]], h: int, w: int):
    ax.imshow(img_rec)
    segs_by_size: dict[int, list] = {s: [] for s in ALL_BLOCK_SIZES}
    for lr, lc, lsz, _ in block_list:
        if lr >= h or lc >= w:
            continue
        x0 = lc - 0.5
        y0 = lr - 0.5
        x1 = x0 + min(lsz, w - lc)
        y1 = y0 + min(lsz, h - lr)
        segs = segs_by_size[lsz]
        segs.append(((x0, y0), (x1, y0)))
        segs.append(((x1, y0), (x1, y1)))
        segs.append(((x1, y1), (x0, y1)))
        segs.append(((x0, y1), (x0, y0)))
    for s in ALL_BLOCK_SIZES:
        segs = segs_by_size[s]
        if segs:
            ax.add_collection(
                LineCollection(segs, colors=SIZE_COLORS[s], linewidths=0.80 if s >= 16 else 0.48, alpha=0.90)
            )
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")


def build_visual_overview_fig(
    original: np.ndarray,
    huff_res: CompressionResult,
    best_res: CompressionResult,
) -> Figure:
    """Viser original, rekonstruksjon, kvadtre-rutenett og intra-moduskart (identisk for alle 6 kodere)."""
    fig = Figure(figsize=(12.2, 4.4), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.14])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 3])
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")

    h, w = original.shape[:2]
    ax0.imshow(original)
    ax0.set_title(f"Original ({w}×{h})", fontsize=8.6, pad=4)
    ax0.axis("off")

    sav = (best_res.total_bytes / huff_res.total_bytes - 1.0) * 100.0
    ax1.imshow(best_res.reconstructed)
    ax1.set_title(
        f"Rekonstruert (Q={huff_res.quality}, {_fmt_psnr(huff_res.psnr_db)})\n"
        f"Best: {CODER_META[best_res.entropy_coder]['short']} {best_res.total_bytes:,} B ({sav:+.1f}% vs Huff)",
        fontsize=8.2,
        pad=4,
    )
    ax1.axis("off")

    _draw_quadtree_overlay(ax2, huff_res.reconstructed, huff_res.y_block_list, h, w)
    pi = huff_res.y_size_area_pct
    ax2.set_title(
        f"Kvadtre-rutenett ({len(huff_res.y_block_list)} Y-bl.)\n"
        f"4:{pi[4]:.0f}%  8:{pi[8]:.0f}%  16:{pi[16]:.0f}%  32:{pi[32]:.0f}%",
        fontsize=8.1,
        pad=4,
    )

    im_m = ax3.imshow(huff_res.y_mode_map, cmap=MODE_CMAP, vmin=-0.5, vmax=7.5, interpolation="nearest")
    ax3.set_title("Intra-moduskart (Y, 8 moduser)", fontsize=8.2, pad=4)
    ax3.axis("off")
    cbar_m = fig.colorbar(im_m, ax=ax3, ticks=range(8), fraction=0.055, pad=0.03, shrink=0.86)
    cbar_m.ax.set_yticklabels([f"{MODE_SHORT[i]} {huff_res.y_mode_area_pct[i]:.0f}%" for i in range(8)], fontsize=6.9)

    handles = [
        Patch(facecolor="none", edgecolor=SIZE_COLORS[s], linewidth=1.6, label=f"Blokk {s}×{s}")
        for s in ALL_BLOCK_SIZES
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=8.3)
    return fig


def save_all_figures(figs: dict[str, Figure], out_dir: str) -> list[str]:
    """Lagrer alle figurer som høyoppløselige PNG-filer i valgt mappe."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for filename, fig in figs.items():
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=160)
        saved.append(path)
    return saved
