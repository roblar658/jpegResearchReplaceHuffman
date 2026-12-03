import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from codec import (
    EncodeCancelled,
    compress_all_entropy_coders,
    compress_image,
    compute_bd_rate,
    encode_from_quantized,
    extract_quantized_image,
)
from constants import ALL_BLOCK_SIZES
from entropy import CODER_META, CODER_ORDER
from main import compute_ablation_totals
from predictors import warmup_predictor_cache
from test_images import clean_file_path, generate_multiscene_suite, list_sibling_images, load_image
from visualize import (
    build_ablation_and_blocks_fig,
    build_bitstream_breakdown_fig,
    build_efficiency_and_speed_fig,
    build_entropy_compression_fig,
    build_entropy_rd_fig,
    build_multiscene_fig,
    build_visual_overview_fig,
    save_all_figures,
)

_BS_DISPLAY_TO_INT = {f"{n}×{n}": n for n in ALL_BLOCK_SIZES}


class EntropyComparisonGUI(tk.Tk):
    """Interaktivt GUI for å sammenligne Kanonisk Huffman mot 5 erstatninger på Kvadtre + Intra."""

    def __init__(
        self,
        initial_image: str | None = None,
        initial_quality: int = 50,
        initial_min_bs: int = 4,
        initial_max_bs: int = 32,
    ):
        super().__init__()
        self.title("Kvadtre + Intra JPEG — Huffman vs. 5 entropikode-erstatninger")
        self.geometry("1280x790")
        self.minsize(1000, 660)

        self.image_path: str | None = clean_file_path(initial_image) if initial_image else None
        self.folder_images: list[str] = list_sibling_images(self.image_path) if self.image_path else []
        self.current_figs: dict = {}
        self.canvas_widgets: dict[str, tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]] = {}
        self._cancel_event = threading.Event()
        self._run_id = 0

        self.quality_var = tk.IntVar(value=int(initial_quality))
        self.max_size_var = tk.IntVar(value=384)
        self.min_bs_str = tk.StringVar(value=f"{initial_min_bs}×{initial_min_bs}")
        self.max_bs_str = tk.StringVar(value=f"{initial_max_bs}×{initial_max_bs}")
        self.path_entry_var = tk.StringVar(value=self.image_path or "")
        self.status_var = tk.StringVar(value="Forbereder transform- og prediksjonstabeller...")

        self._build_layout()
        self._update_nav_buttons()
        self.after(40, self._startup)

    def _startup(self):
        warmup_predictor_cache()
        self.start_analysis()

    def _build_layout(self):
        top = ttk.Frame(self, padding=(10, 8, 10, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Last opp bilde...", command=self._choose_image).pack(side=tk.LEFT, padx=(0, 4))
        self.btn_prev = ttk.Button(top, text="◀ Forrige", width=9, command=self._prev_image, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 3))
        self.btn_next = ttk.Button(top, text="Neste ▶", width=9, command=self._next_image, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top, text="Syntetisk", command=self._use_synthetic).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(top, text="Fil:").pack(side=tk.LEFT, padx=(0, 4))
        entry = ttk.Entry(top, textvariable=self.path_entry_var)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        entry.bind("<Return>", lambda _e: self._load_from_entry())
        ttk.Button(top, text="Åpne", width=6, command=self._load_from_entry).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(top, text="Maks px:").pack(side=tk.LEFT, padx=(0, 4))
        cb_sz = ttk.Combobox(top, values=[256, 384, 512], width=5, textvariable=self.max_size_var, state="readonly")
        cb_sz.pack(side=tk.LEFT)
        cb_sz.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ctrl = ttk.Frame(self, padding=(10, 2, 10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Kvalitet (Q):").pack(side=tk.LEFT)
        self.q_lbl = ttk.Label(ctrl, text=str(self.quality_var.get()), width=3, font=("Segoe UI", 9, "bold"))
        self.q_lbl.pack(side=tk.LEFT, padx=(4, 4))
        scl = ttk.Scale(ctrl, from_=10, to=95, orient=tk.HORIZONTAL, length=180, command=self._on_q_slide)
        scl.set(self.quality_var.get())
        scl.pack(side=tk.LEFT, padx=(0, 12))

        bs_vals = [f"{n}×{n}" for n in ALL_BLOCK_SIZES]
        ttk.Label(ctrl, text="Kvadtre:").pack(side=tk.LEFT)
        ttk.Combobox(ctrl, values=bs_vals, width=6, textvariable=self.min_bs_str, state="readonly").pack(side=tk.LEFT, padx=3)
        ttk.Label(ctrl, text="–").pack(side=tk.LEFT)
        ttk.Combobox(ctrl, values=bs_vals, width=6, textvariable=self.max_bs_str, state="readonly").pack(side=tk.LEFT, padx=(3, 12))

        ttk.Button(ctrl, text="Kjør analyse", command=self.start_analysis).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(ctrl, text="Kjør 6-scene test", command=self.run_multiscene_async).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(ctrl, text="Lagre PNG-er...", command=self._save_pngs).pack(side=tk.LEFT)

        self.nb = ttk.Notebook(self)
        self.nb.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(2, 4))

        self.tab_frames: dict[str, ttk.Frame] = {}
        tabs = [
            ("fig1", "1. Komprimering (Q)"),
            ("fig2", "2. RD-kurver & BD-Rate"),
            ("fig3", "3. Bitstrøm-fordeling"),
            ("fig5", "4. Shannon & hastighet"),
            ("fig6", "5. Fibonacci-ablasjon & blokker"),
            ("fig4", "6. Multi-scene (6 bilder)"),
            ("fig0", "7. Kvadtre & Intra (visuell)"),
            ("table", "Tabell"),
        ]
        for key, title in tabs:
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=title)
            self.tab_frames[key] = fr

        cols = ("coder", "family", "bytes", "bpp", "cr", "delta", "table", "enc", "dec", "psnr", "ok")
        self.tree = ttk.Treeview(self.tab_frames["table"], columns=cols, show="headings", height=12)
        headings = {
            "coder": "Entropikoder",
            "family": "Familie",
            "bytes": "Bytes",
            "bpp": "BPP",
            "cr": "CR",
            "delta": "vs. Huffman",
            "table": "Tabell (B)",
            "enc": "Enc (ms)",
            "dec": "Dec (ms)",
            "psnr": "PSNR (dB)",
            "ok": "Verifisert",
        }
        for c, h in headings.items():
            self.tree.heading(c, text=h)
            self.tree.column(c, width=180 if c == "coder" else (140 if c == "family" else 88), anchor=tk.W if c in ("coder", "family") else tk.E)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _on_q_slide(self, val):
        q = int(round(float(val)))
        self.quality_var.set(q)
        self.q_lbl.config(text=str(q))

    def _update_nav_buttons(self):
        has_nav = len(self.folder_images) > 1
        self.btn_prev.config(state=tk.NORMAL if has_nav else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if has_nav else tk.DISABLED)

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Velg bilde",
            filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp"), ("Alle filer", "*.*")],
        )
        if path:
            self.image_path = clean_file_path(path)
            self.path_entry_var.set(self.image_path)
            self.folder_images = list_sibling_images(self.image_path)
            self._update_nav_buttons()
            self.start_analysis()

    def _load_from_entry(self):
        raw = self.path_entry_var.get().strip()
        if not raw:
            self._use_synthetic()
            return
        self.image_path = clean_file_path(raw)
        self.folder_images = list_sibling_images(self.image_path)
        self._update_nav_buttons()
        self.start_analysis()

    def _use_synthetic(self):
        self.image_path = None
        self.path_entry_var.set("")
        self.folder_images = []
        self._update_nav_buttons()
        self.start_analysis()

    def _prev_image(self):
        if not self.folder_images or self.image_path not in self.folder_images:
            return
        idx = (self.folder_images.index(self.image_path) - 1) % len(self.folder_images)
        self.image_path = self.folder_images[idx]
        self.path_entry_var.set(self.image_path)
        self.start_analysis()

    def _next_image(self):
        if not self.folder_images or self.image_path not in self.folder_images:
            return
        idx = (self.folder_images.index(self.image_path) + 1) % len(self.folder_images)
        self.image_path = self.folder_images[idx]
        self.path_entry_var.set(self.image_path)
        self.start_analysis()

    def _render_fig(self, tab_key: str, filename: str, fig):
        self.current_figs[filename] = fig
        fr = self.tab_frames[tab_key]
        for child in fr.winfo_children():
            child.destroy()
        canvas = FigureCanvasTkAgg(fig, master=fr)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, fr, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_widgets[tab_key] = (canvas, toolbar)

    def _populate_table(self, main_results, qimg, baseline_8):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        huff = main_results["huffman"]
        self.tree.insert("", tk.END, values=(
            "Baseline 8×8 u/Intra (Huff.)", "Referanse", f"{baseline_8.total_bytes:,}",
            f"{baseline_8.bpp:.3f}", f"{baseline_8.compression_ratio:.1f}×",
            f"{(baseline_8.total_bytes / huff.total_bytes - 1) * 100:+.2f}%",
            baseline_8.breakdown.all_table_bytes, f"{baseline_8.breakdown.encode_ms:.2f}",
            f"{baseline_8.breakdown.decode_ms:.2f}", f"{baseline_8.psnr_db:.2f}",
            "OK" if baseline_8.roundtrip_verified else "FEIL",
        ))
        for k in CODER_ORDER:
            r = main_results[k]
            bd = r.breakdown
            d = "ref" if k == "huffman" else f"{(r.total_bytes / huff.total_bytes - 1) * 100:+.2f}%"
            self.tree.insert("", tk.END, values=(
                CODER_META[k]["name"], CODER_META[k]["family"], f"{r.total_bytes:,}",
                f"{r.bpp:.3f}", f"{r.compression_ratio:.1f}×", d, bd.all_table_bytes,
                f"{bd.encode_ms:.2f}", f"{bd.decode_ms:.2f}", f"{r.psnr_db:.2f}",
                "OK" if r.roundtrip_verified else "FEIL",
            ))
        raw_b = huff.original_shape[0] * huff.original_shape[1] * 3
        self.tree.insert("", tk.END, values=(
            "Teoretisk H₀-grense", "Nedre grense", f"{qimg.shannon_total_bytes:,.0f}",
            f"{qimg.shannon_bpp:.3f}", f"{raw_b / max(1.0, qimg.shannon_total_bytes):.1f}×",
            f"{(qimg.shannon_total_bytes / huff.total_bytes - 1) * 100:+.2f}%",
            0, "-", "-", f"{huff.psnr_db:.2f}", "-",
        ))

    def start_analysis(self):
        self._cancel_event.set()
        self._cancel_event = threading.Event()
        cancel = self._cancel_event
        self._run_id += 1
        rid = self._run_id

        q = self.quality_var.get()
        mx_px = self.max_size_var.get()
        b0 = _BS_DISPLAY_TO_INT[self.min_bs_str.get()]
        b1 = _BS_DISPLAY_TO_INT[self.max_bs_str.get()]
        mn, mx = min(b0, b1), max(b0, b1)
        path = self.image_path
        label = os.path.basename(path) if path else "Syntetisk testbilde"
        self.status_var.set(f"Analyserer {label} ved Q={q} (kvadtre {mn}–{mx})...")

        def _worker():
            try:
                t0 = time.perf_counter()
                img = load_image(path, max_size=mx_px)
                b8 = compress_image(img, q, 8, 8, use_prediction=False, cancel_event=cancel)
                qimg, main_res = compress_all_entropy_coders(
                    img, quality=q, min_block_size=mn, max_block_size=mx,
                    use_prediction=True, verify_roundtrip=True, measure_decode_time=True,
                    timing_repeats=5, need_maps=True, cancel_event=cancel,
                )
                best_k = min(CODER_ORDER, key=lambda k: main_res[k].total_bytes)
                f1 = build_entropy_compression_fig(main_res, qimg, baseline_8x8=b8, image_label=label)
                f5 = build_efficiency_and_speed_fig(main_res, qimg, image_label=label)
                f0 = build_visual_overview_fig(img, main_res["huffman"], main_res[best_k])

                def _step1():
                    if rid != self._run_id:
                        return
                    self._render_fig("fig1", "fig1_entropy_compression_comparison.png", f1)
                    self._render_fig("fig5", "fig5_efficiency_and_speed.png", f5)
                    self._render_fig("fig0", "fig0_quadtree_intra_overview.png", f0)
                    self._populate_table(main_res, qimg, b8)
                    self.status_var.set(f"Hovedanalyse klar — beregner RD-kurver, nedbryting og ablasjon...")

                self.after(0, _step1)

                qs = sorted({15, 20, 35, 50, 70, 85, 92, q})
                rd_map = {k: [] for k in CODER_ORDER}
                h0_bpps = []
                b8_rd = []
                by_q = {}
                for qq in qs:
                    if qq == q:
                        qc, rc, bc = qimg, main_res, b8
                    else:
                        qc, rc = compress_all_entropy_coders(
                            img, quality=qq, min_block_size=mn, max_block_size=mx,
                            use_prediction=True, verify_roundtrip=False, measure_decode_time=False,
                            need_maps=False, cancel_event=cancel,
                        )
                        bc = compress_image(img, qq, 8, 8, use_prediction=False, verify_roundtrip=False, need_maps=False, cancel_event=cancel)
                    for k in CODER_ORDER:
                        rd_map[k].append(rc[k])
                    h0_bpps.append(qc.shannon_bpp)
                    b8_rd.append(bc)
                    if qq in (20, q, 85):
                        by_q[qq] = rc

                ablation = compute_ablation_totals(qimg, main_res)
                bs_res = {}
                for bs in ALL_BLOCK_SIZES:
                    _, rb = compress_all_entropy_coders(
                        img, quality=q, min_block_size=bs, max_block_size=bs,
                        use_prediction=True, verify_roundtrip=False, measure_decode_time=False,
                        need_maps=False, cancel_event=cancel,
                    )
                    bs_res[f"Fast {bs}×{bs}"] = rb
                bs_res[f"Kvadtre\n{mn}–{mx}"] = main_res

                f2 = build_entropy_rd_fig(qs, rd_map, h0_bpps, baseline_8x8_rd=b8_rd, image_label=label)
                f3 = build_bitstream_breakdown_fig(by_q, image_label=label)
                f6 = build_ablation_and_blocks_fig(ablation, main_res["huffman"].total_bytes, bs_res, q, image_label=label)
                dt = time.perf_counter() - t0

                def _step2():
                    if rid != self._run_id:
                        return
                    self._render_fig("fig2", "fig2_entropy_rd_curves.png", f2)
                    self._render_fig("fig3", "fig3_bitstream_breakdown.png", f3)
                    self._render_fig("fig6", "fig6_fibonacci_ablation_and_blocks.png", f6)
                    self.status_var.set(
                        f"Ferdig på {dt:.2f} s | {label} ({img.shape[1]}×{img.shape[0]}, Q={q}) | "
                        f"Best: {CODER_META[best_k]['short']} ({main_res[best_k].total_bytes:,} B)"
                    )

                self.after(0, _step2)
            except EncodeCancelled:
                pass
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Feil under analyse", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def run_multiscene_async(self):
        b0 = _BS_DISPLAY_TO_INT[self.min_bs_str.get()]
        b1 = _BS_DISPLAY_TO_INT[self.max_bs_str.get()]
        mn, mx = min(b0, b1), max(b0, b1)
        self.status_var.set("Kjører 6-scene multi-scene benchmark (Q=15..90)...")

        def _worker():
            t0 = time.perf_counter()
            scenes = generate_multiscene_suite(256)
            ms_qs = [15, 30, 50, 75, 90]
            q50_list, h0_list, bd_list, h0_bd_list = [], [], [], []
            for _, simg in scenes:
                s_rd = {k: [] for k in CODER_ORDER}
                s_h0 = []
                r50, h50 = None, 0.0
                for mq in ms_qs:
                    q_s = extract_quantized_image(simg, mq, mn, mx, use_prediction=True, need_maps=False)
                    r_s = {k: encode_from_quantized(q_s, k, verify_roundtrip=(mq == 50), measure_decode_time=False) for k in CODER_ORDER}
                    for k in CODER_ORDER:
                        s_rd[k].append(r_s[k])
                    s_h0.append(q_s.shannon_bpp)
                    if mq == 50:
                        r50, h50 = r_s, q_s.shannon_total_bytes
                hb = [r.bpp for r in s_rd["huffman"]]
                hp = [r.psnr_db for r in s_rd["huffman"]]
                bd_list.append({k: (0.0 if k == "huffman" else compute_bd_rate(hb, hp, [r.bpp for r in s_rd[k]], hp)) for k in CODER_ORDER})
                h0_bd_list.append(compute_bd_rate(hb, hp, s_h0, hp))
                q50_list.append(r50)
                h0_list.append(h50)
            f4 = build_multiscene_fig(scenes, q50_list, h0_list, bd_list, h0_bd_list)
            dt = time.perf_counter() - t0
            self.after(0, lambda: (
                self._render_fig("fig4", "fig4_multiscene_comparison.png", f4),
                self.nb.select(self.tab_frames["fig4"]),
                self.status_var.set(f"Multi-scene (6 bilder) ferdig på {dt:.2f} s."),
            ))

        threading.Thread(target=_worker, daemon=True).start()

    def _save_pngs(self):
        if not self.current_figs:
            return
        folder = filedialog.askdirectory(title="Velg mappe for PNG-diagrammer")
        if not folder:
            return
        saved = save_all_figures(self.current_figs, folder)
        messagebox.showinfo("Lagret", f"Lagret {len(saved)} diagrammer i:\n{folder}")


def launch_gui(image_path: str | None = None, quality: int = 50, min_block_size: int = 4, max_block_size: int = 32):
    app = EntropyComparisonGUI(
        initial_image=image_path,
        initial_quality=quality,
        initial_min_bs=min_block_size,
        initial_max_bs=max_block_size,
    )
    app.mainloop()
