import os

# Hindre OpenBLAS/MKL tråd-synkronisering på små matriser (gir 3–5x høyere fart)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import time
import numpy as np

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
from entropy import CODER_META, CODER_ORDER, measure_universal_mapping_bytes
from predictors import warmup_predictor_cache
from test_images import generate_multiscene_suite, load_image
from visualize import (
    build_ablation_and_blocks_fig,
    build_bitstream_breakdown_fig,
    build_entropy_compression_fig,
    build_entropy_rd_fig,
    build_efficiency_and_speed_fig,
    build_multiscene_fig,
    build_visual_overview_fig,
    save_all_figures,
)


def compute_ablation_totals(
    qimg: QuantizedImage,
    coder_results: dict[str, CompressionResult],
) -> dict[str, dict[str, int]]:
    """
    Beregner eksakt total filstørrelse (bytes) for 5 symbolkartlegginger på
    Fibonacci, Exp-Golomb og Golomb-Rice (identisk container/flagg/MPM).
    """
    mappings = ("raw_byte", "run_level", "cat_extra", "fixed_prior", "freq_ranked")
    channels = (qimg.y_ch, qimg.cb_ch, qimg.cr_ch)
    out: dict[str, dict[str, int]] = {}
    for coder in ("fibonacci", "exp_golomb", "golomb_rice"):
        bd = coder_results[coder].breakdown
        fixed_prefix = (
            bd.container_header_bytes
            + bd.split_flag_bytes
            + bd.mode_header_bytes
            + bd.mode_payload_bytes
        )
        out[coder] = {}
        for m in mappings:
            blk_bytes = 0
            for ch in channels:
                use_dpcm = not ch.use_prediction
                for arr in ch.blocks_by_size.values():
                    if len(arr) > 0:
                        b, _ = measure_universal_mapping_bytes(arr, coder, m, use_dc_dpcm=use_dpcm)
                        blk_bytes += b
            out[coder][m] = fixed_prefix + blk_bytes
    return out


def print_entropy_summary_table(
    coder_results: dict[str, CompressionResult],
    qimg: QuantizedImage,
    bd_rates: dict[str, float],
    baseline_8x8: CompressionResult | None = None,
) -> None:
    huff = coder_results["huffman"]
    header = (
        f"{'Entropikoder':<32} | {'Bytes':>7} | {'BPP':>6} | {'CR':>6} | "
        f"{'vs Huff':>8} | {'BD-Rate':>8} | {'Tabell':>6} | "
        f"{'Enc ms':>6} | {'Dec ms':>6} | {'PSNR':>6} | {'OK'}"
    )
    print("\n" + header)
    print("-" * len(header))

    if baseline_8x8 is not None:
        diff_b = (baseline_8x8.total_bytes / huff.total_bytes - 1.0) * 100.0
        psnr_b = f"{baseline_8x8.psnr_db:6.2f}" if np.isfinite(baseline_8x8.psnr_db) else "   inf"
        print(
            f"{'Baseline 8x8 u/Intra (Huff.)':<32} | {baseline_8x8.total_bytes:>7,} | "
            f"{baseline_8x8.bpp:>6.3f} | {baseline_8x8.compression_ratio:>5.1f}x | "
            f"{diff_b:>+7.2f}% | {'-':>8} | {baseline_8x8.breakdown.all_table_bytes:>5}B | "
            f"{baseline_8x8.breakdown.encode_ms:>6.2f} | {baseline_8x8.breakdown.decode_ms:>6.2f} | "
            f"{psnr_b} | {'OK' if baseline_8x8.roundtrip_verified else 'FEIL'}"
        )
        print("-" * len(header))

    for key in CODER_ORDER:
        r = coder_results[key]
        bd = r.breakdown
        diff_pct = (r.total_bytes / huff.total_bytes - 1.0) * 100.0
        diff_str = "ref" if key == "huffman" else f"{diff_pct:+.2f}%"
        bd_str = "ref" if key == "huffman" else f"{bd_rates.get(key, 0.0):+.2f}%"
        psnr_str = f"{r.psnr_db:6.2f}" if np.isfinite(r.psnr_db) else "   inf"
        ok_str = "OK" if r.roundtrip_verified else "FEIL"
        print(
            f"{CODER_META[key]['name']:<32} | {r.total_bytes:>7,} | {r.bpp:>6.3f} | "
            f"{r.compression_ratio:>5.1f}x | {diff_str:>8} | {bd_str:>8} | "
            f"{bd.all_table_bytes:>5}B | {bd.encode_ms:>6.2f} | {bd.decode_ms:>6.2f} | "
            f"{psnr_str} | {ok_str}"
        )

    raw_bytes = huff.original_shape[0] * huff.original_shape[1] * 3
    h0_b = qimg.shannon_total_bytes
    h0_bpp = qimg.shannon_bpp
    h0_cr = raw_bytes / max(1.0, h0_b)
    h0_diff = (h0_b / huff.total_bytes - 1.0) * 100.0
    print("-" * len(header))
    print(
        f"{'Teoretisk H0-grense (0 B tab.)':<32} | {h0_b:>7,.0f} | {h0_bpp:>6.3f} | "
        f"{h0_cr:>5.1f}x | {h0_diff:>+7.2f}% | {bd_rates.get('shannon_h0', 0.0):>+7.2f}% | "
        f"{'0B':>6} | {'-':>6} | {'-':>6} | {huff.psnr_db:>6.2f} | -"
    )


def run_benchmark(
    image_path: str | None,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    max_size: int = 384,
    out_dir: str | None = None,
    timing_repeats: int = 10,
    scene_size: int = 256,
    skip_multiscene: bool = False,
) -> dict:
    warmup_predictor_cache()
    save_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "Syntetisk testbilde"
    print(
        f"Kjører entropikode-evaluering på {label} ({img.shape[1]}x{img.shape[0]}) | "
        f"Kvadtre {min_block_size}x{min_block_size}..{max_block_size}x{max_block_size} + Intra | Q={quality}"
    )

    t0 = time.perf_counter()

    # 1. Hovedbilde ved valgt Q (inkl. presis tidsmåling og full roundtrip-verifisering)
    baseline_8 = compress_image(img, quality, 8, 8, use_prediction=False, entropy_coder="huffman")
    qimg_main, main_results = compress_all_entropy_coders(
        img,
        quality=quality,
        min_block_size=min_block_size,
        max_block_size=max_block_size,
        use_prediction=True,
        verify_roundtrip=True,
        measure_decode_time=True,
        timing_repeats=timing_repeats,
        need_maps=True,
    )
    for k, r in main_results.items():
        if not r.roundtrip_verified:
            raise RuntimeError(f"Roundtrip-verifisering feilet for {k}!")

    # 2. Rate-Distortion-kurver over 9 kvalitetsnivåer
    qualities = sorted({10, 20, 30, 40, 50, 65, 75, 85, 92, int(quality)})
    rd_by_coder: dict[str, list[CompressionResult]] = {k: [] for k in CODER_ORDER}
    shannon_bpps: list[float] = []
    baseline_8_rd: list[CompressionResult] = []
    results_by_q: dict[int, dict[str, CompressionResult]] = {}

    for q in qualities:
        if q == quality:
            q_cur, res_cur = qimg_main, main_results
            b8_cur = baseline_8
        else:
            q_cur, res_cur = compress_all_entropy_coders(
                img,
                quality=q,
                min_block_size=min_block_size,
                max_block_size=max_block_size,
                use_prediction=True,
                verify_roundtrip=(q in (20, 85)),
                measure_decode_time=False,
                need_maps=False,
            )
            b8_cur = compress_image(img, q, 8, 8, use_prediction=False, verify_roundtrip=False, need_maps=False)
        for k in CODER_ORDER:
            rd_by_coder[k].append(res_cur[k])
        shannon_bpps.append(q_cur.shannon_bpp)
        baseline_8_rd.append(b8_cur)
        if q in (20, quality, 85):
            results_by_q[q] = res_cur

    h_bpps = [r.bpp for r in rd_by_coder["huffman"]]
    h_psnrs = [r.psnr_db for r in rd_by_coder["huffman"]]
    bd_rates = {
        k: (0.0 if k == "huffman" else compute_bd_rate(h_bpps, h_psnrs, [r.bpp for r in rd_by_coder[k]], h_psnrs))
        for k in CODER_ORDER
    }
    bd_rates["shannon_h0"] = compute_bd_rate(h_bpps, h_psnrs, shannon_bpps, h_psnrs)

    print_entropy_summary_table(main_results, qimg_main, bd_rates, baseline_8x8=baseline_8)

    # 3. Ablasjon av symbolkartlegginger + blokkstørrelse-sammenligning
    ablation_totals = compute_ablation_totals(qimg_main, main_results)
    print("\n--- Ablasjon av symbolkartlegging (total bytes ved Q=" + str(quality) + f", Huffman={main_results['huffman'].total_bytes:,} B) ---")
    for c in ("fibonacci", "exp_golomb", "golomb_rice"):
        row_s = "  " + f"{CODER_META[c]['short']:<12}: "
        row_s += " | ".join(
            f"{m}={ablation_totals[c][m]:,}B ({(ablation_totals[c][m]/main_results['huffman'].total_bytes-1)*100:+.1f}%)"
            for m in ("raw_byte", "run_level", "cat_extra", "fixed_prior", "freq_ranked")
        )
        print(row_s)

    blocksize_results: dict[str, dict[str, CompressionResult]] = {}
    for bs in ALL_BLOCK_SIZES:
        _, r_bs = compress_all_entropy_coders(
            img,
            quality=quality,
            min_block_size=bs,
            max_block_size=bs,
            use_prediction=True,
            verify_roundtrip=True,
            measure_decode_time=False,
            need_maps=False,
        )
        blocksize_results[f"Fast {bs}×{bs}"] = r_bs
    blocksize_results[f"Kvadtre\n{min_block_size}–{max_block_size}"] = main_results

    # 4. Bygg figurer
    best_coder = min(CODER_ORDER, key=lambda k: main_results[k].total_bytes)
    figs = {
        "fig0_quadtree_intra_overview.png": build_visual_overview_fig(
            img, main_results["huffman"], main_results[best_coder]
        ),
        "fig1_entropy_compression_comparison.png": build_entropy_compression_fig(
            main_results, qimg_main, baseline_8x8=baseline_8, image_label=label
        ),
        "fig2_entropy_rd_curves.png": build_entropy_rd_fig(
            qualities, rd_by_coder, shannon_bpps, baseline_8x8_rd=baseline_8_rd, image_label=label
        ),
        "fig3_bitstream_breakdown.png": build_bitstream_breakdown_fig(
            results_by_q, image_label=label
        ),
        "fig5_efficiency_and_speed.png": build_efficiency_and_speed_fig(
            main_results, qimg_main, image_label=label
        ),
        "fig6_fibonacci_ablation_and_blocks.png": build_ablation_and_blocks_fig(
            ablation_totals, main_results["huffman"].total_bytes, blocksize_results, quality, image_label=label
        ),
    }

    # 5. Multi-scene evaluering (6 scener x 5 kvalitetsnivåer for BD-Rate)
    multiscene_summary = []
    if not skip_multiscene:
        print(f"\nKjører multi-scene evaluering (6 scener, {scene_size}x{scene_size}, Q=[15, 30, 50, 75, 90]) ...")
        scenes = generate_multiscene_suite(scene_size)
        ms_qs = [15, 30, 50, 75, 90]
        scene_q50_results = []
        scene_q50_shannon = []
        scene_bd_rates = []
        scene_h0_bd_rates = []

        for sname, simg in scenes:
            s_rd: dict[str, list[CompressionResult]] = {k: [] for k in CODER_ORDER}
            s_h0_bpps: list[float] = []
            q50_res = None
            q50_h0_b = 0.0
            for mq in ms_qs:
                q_s = extract_quantized_image(
                    simg, quality=mq, min_block_size=min_block_size, max_block_size=max_block_size,
                    use_prediction=True, need_maps=False,
                )
                r_s = {
                    k: encode_from_quantized(
                        q_s, entropy_coder=k, verify_roundtrip=(mq == 50), measure_decode_time=False
                    )
                    for k in CODER_ORDER
                }
                for k in CODER_ORDER:
                    assert r_s[k].roundtrip_verified
                    s_rd[k].append(r_s[k])
                s_h0_bpps.append(q_s.shannon_bpp)
                if mq == 50:
                    q50_res = r_s
                    q50_h0_b = q_s.shannon_total_bytes

            sh_bpps = [r.bpp for r in s_rd["huffman"]]
            sh_psnrs = [r.psnr_db for r in s_rd["huffman"]]
            s_bd = {
                k: (0.0 if k == "huffman" else compute_bd_rate(sh_bpps, sh_psnrs, [r.bpp for r in s_rd[k]], sh_psnrs))
                for k in CODER_ORDER
            }
            s_h0_bd = compute_bd_rate(sh_bpps, sh_psnrs, s_h0_bpps, sh_psnrs)

            scene_q50_results.append(q50_res)
            scene_q50_shannon.append(q50_h0_b)
            scene_bd_rates.append(s_bd)
            scene_h0_bd_rates.append(s_h0_bd)

            clean_name = sname.replace("\n", " ")
            h_b = q50_res["huffman"].total_bytes
            multiscene_summary.append({
                "scene": clean_name,
                "psnr_q50_db": round(q50_res["huffman"].psnr_db, 3),
                "shannon_q50_bytes": round(q50_h0_b, 2),
                "shannon_bd_rate_pct": round(s_h0_bd, 3),
                "coders_q50_bytes": {k: q50_res[k].total_bytes for k in CODER_ORDER},
                "coders_q50_delta_pct": {k: round((q50_res[k].total_bytes / h_b - 1.0) * 100.0, 3) for k in CODER_ORDER},
                "coders_bd_rate_pct": {k: round(s_bd[k], 3) for k in CODER_ORDER},
            })

        figs["fig4_multiscene_comparison.png"] = build_multiscene_fig(
            scenes, scene_q50_results, scene_q50_shannon, scene_bd_rates, scene_h0_bd_rates
        )

        print("\n--- Multi-scene snitt BD-Rate (%) vs. Kanonisk Huffman ---")
        for k in CODER_ORDER:
            if k == "huffman":
                continue
            vals = [d[k] for d in scene_bd_rates]
            print(f"  {CODER_META[k]['name']:<32}: snitt {np.mean(vals):+6.2f}%  (min {np.min(vals):+6.2f}%, maks {np.max(vals):+6.2f}%)")
        print(f"  {'Teoretisk H0-grense':<32}: snitt {np.mean(scene_h0_bd_rates):+6.2f}%")

    saved = save_all_figures(figs, save_dir)

    # 6. Lagre maskinlesbar CSV + JSON oppsummering
    csv_path = os.path.join(save_dir, "benchmark_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "coder", "name", "family", "quality", "total_bytes", "bpp",
            "compression_ratio", "delta_vs_huffman_pct", "bd_rate_pct",
            "table_bytes", "header_and_flags_bytes", "mpm_payload_bytes",
            "dc_bytes", "ac_bytes", "encode_ms", "decode_ms", "psnr_db",
            "shannon_total_bytes", "roundtrip_ok",
        ])
        huff_b = main_results["huffman"].total_bytes
        for k in CODER_ORDER:
            r = main_results[k]
            bd = r.breakdown
            w.writerow([
                k, CODER_META[k]["name"], CODER_META[k]["family"], r.quality,
                r.total_bytes, f"{r.bpp:.6f}", f"{r.compression_ratio:.4f}",
                f"{(r.total_bytes / huff_b - 1.0) * 100.0:.4f}",
                f"{bd_rates[k]:.4f}", bd.all_table_bytes,
                bd.container_header_bytes + bd.split_flag_bytes,
                bd.mode_payload_bytes, f"{bd.dc_bytes:.2f}",
                f"{max(0.0, bd.total_bytes - (bd.container_header_bytes + bd.split_flag_bytes + bd.all_table_bytes + bd.mode_payload_bytes + bd.dc_bytes)):.2f}",
                f"{bd.encode_ms:.4f}", f"{bd.decode_ms:.4f}", f"{r.psnr_db:.4f}",
                f"{qimg_main.shannon_total_bytes:.2f}", r.roundtrip_verified,
            ])

    payload_json = {
        "image": label,
        "shape": list(img.shape),
        "quality": quality,
        "quadtree": [min_block_size, max_block_size],
        "psnr_db": round(main_results["huffman"].psnr_db, 4),
        "baseline_8x8_bytes": baseline_8.total_bytes,
        "baseline_8x8_bpp": round(baseline_8.bpp, 5),
        "baseline_8x8_psnr_db": round(baseline_8.psnr_db, 4),
        "shannon_h0_bytes": round(qimg_main.shannon_total_bytes, 2),
        "shannon_h0_bpp": round(qimg_main.shannon_bpp, 5),
        "bd_rates_pct": {k: round(v, 4) for k, v in bd_rates.items()},
        "rd_qualities": qualities,
        "rd_bytes": {k: [r.total_bytes for r in rd_by_coder[k]] for k in CODER_ORDER},
        "rd_bpp": {k: [round(r.bpp, 5) for r in rd_by_coder[k]] for k in CODER_ORDER},
        "rd_psnr_db": [round(p, 4) for p in h_psnrs],
        "ablation_totals_bytes": ablation_totals,
        "blocksize_bpp": {
            cfg.replace("\n", " "): {k: round(r.bpp, 5) for k, r in rmap.items()}
            for cfg, rmap in blocksize_results.items()
        },
        "multiscene": multiscene_summary,
    }
    json_path = os.path.join(save_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload_json, fh, indent=2, ensure_ascii=False)

    elapsed = time.perf_counter() - t0
    print(f"\nFerdig på {elapsed:.2f} s! Lagret {len(saved)} PNG-diagrammer + CSV/JSON i {save_dir}:")
    for p in sorted(saved):
        print(f"  - {os.path.basename(p)}")
    print(f"  - {os.path.basename(csv_path)}")
    print(f"  - {os.path.basename(json_path)}")
    return payload_json


def main():
    parser = argparse.ArgumentParser(
        description="Kvadtre + Intra JPEG: sammenligning av Kanonisk Huffman mot 5 entropikode-erstatninger."
    )
    parser.add_argument("file", nargs="?", default=None, help="Valgfri bildefil.")
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde.")
    parser.add_argument("--quality", type=int, default=50, help="JPEG-kvalitet 1..100 (standard: 50).")
    parser.add_argument("--min-block", type=int, choices=ALL_BLOCK_SIZES, default=4, help="Minste blokkstørrelse.")
    parser.add_argument("--max-block", type=int, choices=ALL_BLOCK_SIZES, default=32, help="Største blokkstørrelse.")
    parser.add_argument("--max-size", type=int, default=384, help="Maks bildebredde/-høyde i px.")
    parser.add_argument("--out-dir", type=str, default=None, help="Mappe for lagring av PNG/CSV/JSON.")
    parser.add_argument("--timing-repeats", type=int, default=10, help="Antall repetisjoner for hastighetsmåling.")
    parser.add_argument("--skip-multiscene", action="store_true", help="Hopp over 6-scene-evalueringen.")
    parser.add_argument("--no-gui", action="store_true", help="Kjør CLI-benchmark uten GUI.")
    args = parser.parse_args()

    img_arg = args.image or args.file
    mn, mx = min(args.min_block, args.max_block), max(args.min_block, args.max_block)
    if args.no_gui:
        run_benchmark(
            image_path=img_arg,
            quality=args.quality,
            min_block_size=mn,
            max_block_size=mx,
            max_size=args.max_size,
            out_dir=args.out_dir,
            timing_repeats=args.timing_repeats,
            skip_multiscene=args.skip_multiscene,
        )
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality, min_block_size=mn, max_block_size=mx)


if __name__ == "__main__":
    main()
