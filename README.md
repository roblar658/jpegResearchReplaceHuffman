# jpegResearchReplaceHuffman

## Results
Tried replacements (like fibonacci, exp-colomb and arimetic) and showed arimetic coding seems to be the best replacement

<img width="950" height="542" alt="image" src="https://github.com/user-attachments/assets/625d3632-7125-4099-b656-d076a128f364" />
<img width="948" height="535" alt="image" src="https://github.com/user-attachments/assets/97b2b412-a947-4263-8338-96373e9e4a26" />
<img width="947" height="545" alt="image" src="https://github.com/user-attachments/assets/a84c80b4-2f9d-4d65-bfac-5c33f972ff4a" />
<img width="947" height="542" alt="image" src="https://github.com/user-attachments/assets/7b1c3ee8-36fa-4339-b69a-b7b921a95676" />
<img width="949" height="538" alt="image" src="https://github.com/user-attachments/assets/e645d526-3f27-413f-9780-f14b228b2887" />
<img width="950" height="535" alt="image" src="https://github.com/user-attachments/assets/cec3d611-d8da-43c0-89d7-b106bc632f53" />
<img width="950" height="538" alt="image" src="https://github.com/user-attachments/assets/7a332114-2419-4c93-b69a-b7b921a95676" />
<img width="948" height="527" alt="image" src="https://github.com/user-attachments/assets/1b43bb50-99c1-41aa-b031-6e23cd7620b5" />

---

## Oversikt — Kvadtre + Intra JPEG med 5 erstatninger for Kanonisk Huffman

Videreføring av `jpegResearch3-main` med fokus på **adaptivt kvadtre (4×4–32×32) + skalatilpasset intra-prediksjon** (8 moduser, MPM, referanseglatting for n ≥ 16, 4×4 DST-VII).  
Den opprinnelige kanoniske Huffman-kodingen (for DC, AC og MPM-moduser) sammenlignes mot **5 tapsfrie, 100 % roundtrip-verifiserte entropikodere**:

1. **Fibonacci-koding (`fibonacci`)** — orden-2 Zeckendorf-kode avsluttet med `11` (universell, selvsynkroniserende, 0 B tabell).
2. **Exp-Golomb (`exp_golomb`)** — eksponentiell Golomb-kode med adaptiv optimal orden `k` per strøm (H.264/HEVC-stil, 1 B parameterheader).
3. **Golomb-Rice (`golomb_rice`)** — begrenset Golomb-Rice-kode (JPEG-LS/FLAC-stil) for geometriske/Laplace-residualer, adaptiv optimal `k` per strøm (1 B header).
4. **Adaptiv aritmetisk koding (`arithmetic`)** — 32-bit heltalls Witten-Neal-Cleary-koder med Fenwick-tre og `ESC` for nye symboler (fraksjonelle bit, 0 B statisk tabell).
5. **rANS (`rans`)** — 24-bit byte-renormalisert Asymmetric Numeral Systems (JPEG XL / AV1 / Zstd-stil) med dynamisk KL-optimal 8/10/12-bit frekvenstabell.

## Kjøring

```powershell
# Installer avhengigheter ved behov
pip install -r requirements.txt

# Kjør full CLI-benchmark (genererer 7 PNG-diagrammer + CSV + JSON)
python main.py --no-gui --quality 50

# Kjør på eget bilde
python main.py --no-gui --image sti\til\bilde.jpg --quality 50

# Start interaktivt GUI (last opp egne bilder, dra kvalitetsslider, utforsk faner)
python main.py

# Kjør full roundtrip-verifisering (kanttilfeller, Q=1..98, oddestørrelser, 6 scener)
python tests_verify.py
```

## Genererte diagrammer og data

- `fig0_quadtree_intra_overview.png` — Original, rekonstruksjon, kvadtre-rutenett og intra-moduskart
- `fig1_entropy_compression_comparison.png` — Bitrate (bpp) og kompresjonsforhold (CR) vs. Kanonisk Huffman, Baseline 8×8 og Shannon $H_0$
- `fig2_entropy_rd_curves.png` — Rate-Distortion-kurver (PSNR vs. bpp), BD-Rate (%) og relativ filstørrelse over $Q=10..92$
- `fig3_bitstream_breakdown.png` — Stablet byte-fordeling (header/flagg, kodebok/tabell, MPM, DC, AC) ved Q=20, Q=50 og Q=85
- `fig4_multiscene_comparison.png` — Multi-scene evaluering over 6 ulike bildetyper (fargekart ved Q=50 + snitt BD-Rate med min–maks)
- `fig5_efficiency_and_speed.png` — Avstand til Shannon-entropi ($H_0$), hastighet vs. kompresjon (Pareto) og kodeordlengde $L(r)$
- `fig6_fibonacci_ablation_and_blocks.png` — Ablasjon av 5 symbolkartlegginger for Fibonacci/Exp-Golomb/Golomb-Rice + blokkstørrelseeffekt
- `benchmark_summary.csv` & `benchmark_results.json` — Eksakte tall fra siste kjøring
- `IEEE Research Paper - Replacing Canonical Huffman in Quadtree-Intra JPEG.pdf` — 10-siders 2-kolonners IEEE-forskningsartikkel (kildekode i `paper/`)
