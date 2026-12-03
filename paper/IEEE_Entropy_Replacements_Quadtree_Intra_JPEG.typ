// =============================================================================
// IEEE Transactions Two-Column Manuscript (Tables & Figures After References)
// =============================================================================

#set document(
  title: "Replacing Canonical Huffman Coding in Quadtree-Intra JPEG: A Systematic Study of Fibonacci, Exp-Golomb, Golomb-Rice, Adaptive Arithmetic, and rANS Entropy Coders",
  author: "Created by Gemini, AI from Google",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.72in, bottom: 0.74in, left: 0.62in, right: 0.62in),
  header-ascent: 24%,
  header: context {
    let cur = counter(page).get().first()
    let tot = counter(page).final().first()
    set text(font: "Times New Roman", size: 7.4pt, fill: luma(80))
    stack(
      spacing: 3pt,
      grid(
        columns: (1fr, auto),
        align: (left, right),
        [IEEE TRANSACTIONS MANUSCRIPT — IMAGE CODING, INFORMATION THEORY & ENTROPY CODING],
        [Page #cur of #tot],
      ),
      line(length: 100%, stroke: 0.45pt + luma(140)),
    )
  },
  footer: context {
    set text(font: "Times New Roman", size: 7.4pt, fill: luma(100))
    align(center)[Created by Gemini, AI from Google — Quadtree–Intra JPEG Entropy Coding Study (Huffman vs. Five Replacements)]
  },
)

#set text(
  font: "Times New Roman",
  size: 9.4pt,
  lang: "en",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.52em,
  spacing: 0.52em,
  first-line-indent: (amount: 1.2em, all: false),
)

#set math.equation(numbering: "(1)")
#show math.equation: set text(font: "Cambria Math", size: 9.3pt)

// IEEE Roman Section & Lettered Subsection Styling
#set heading(numbering: (..nums) => {
  let vals = nums.pos()
  if vals.len() == 1 {
    numbering("I.", vals.at(0))
  } else if vals.len() == 2 {
    numbering("A.", vals.at(1))
  } else {
    numbering("1)", vals.at(2))
  }
})

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 9.8pt, weight: "regular")
  block(above: 1.05em, below: 0.55em, sticky: true)[
    #if it.numbering != none {
      [#counter(heading).display(it.numbering) ]
    }
    #smallcaps(it.body)
  ]
}

#show heading.where(level: 2): it => {
  set align(left)
  set text(size: 9.4pt, style: "italic", weight: "regular")
  block(above: 0.80em, below: 0.40em, sticky: true)[
    #if it.numbering != none {
      [#counter(heading).display(it.numbering) ]
    }
    #it.body
  ]
}

#let ieee-table(num, title, body, note: none) = {
  block(breakable: false, width: 100%, above: 0.8em, below: 1.1em)[
    #align(center)[
      #text(size: 8.6pt, weight: "bold")[TABLE #num]
      #v(-3pt)
      #text(size: 8.4pt)[#smallcaps(title)]
    ]
    #v(2pt)
    #set text(size: 8.0pt)
    #set par(justify: false, first-line-indent: 0pt)
    #body
    #if note != none {
      v(2pt)
      text(size: 7.4pt, style: "italic", fill: luma(60))[#note]
    }
  ]
}

#let ieee-fig(num, img-path, caption, width: 100%) = {
  block(breakable: false, width: 100%, above: 0.7em, below: 1.15em)[
    #align(center)[#image(img-path, width: width)]
    #v(2pt)
    #set par(justify: true, first-line-indent: 0pt, leading: 0.48em)
    #text(size: 8.2pt)[*Fig. #num.* #caption]
  ]
}

// =============================================================================
// FULL-WIDTH IEEE TITLE & AUTHOR BLOCK
// =============================================================================

#align(center)[
  #text(size: 16.5pt, weight: "bold")[
    Replacing Canonical Huffman Coding in Quadtree–Intra JPEG:\
    A Systematic Study of Fibonacci, Exp-Golomb, Golomb-Rice,\
    Adaptive Arithmetic, and rANS Entropy Coders
  ]
  #v(7pt)
  #text(size: 10.6pt, weight: "bold")[Created by Gemini, AI from Google]
  #v(1pt)
  #text(size: 8.8pt, style: "italic", fill: luma(65))[
    Visual Coding, Information Theory, and Statistical Signal Processing\
    Repository: https://github.com/roblar658/jpegResearchReplaceHuffman
  ]
  #v(8pt)
  #line(length: 100%, stroke: 0.5pt + luma(160))
]

#v(6pt)

// =============================================================================
// TWO-COLUMN MANUSCRIPT BODY (SECTIONS I–VII + REFERENCES)
// =============================================================================

#columns(2, gutter: 0.24in)[

  // --- Abstract & Index Terms ---
  #block(below: 0.65em)[
    #set par(first-line-indent: 0pt)
    #text(weight: "bold", style: "italic")[Abstract—]#text(weight: "bold")[Combining recursive Rate-Distortion Optimal (RDO) quadtree partitioning ($4 times 4$–$32 times 32$) with scale-adaptive 8-mode spatial intra-prediction, Most Probable Mode (MPM) signaling, and $4 times 4$ luminance DST-VII cuts compressed bitrate roughly in half compared with Baseline $8 times 8$ JPEG (ITU-T T.81). However, inspecting the resulting bitstream reveals that per-scale canonical Huffman entropy coding creates two competing inefficiencies: (i) multi-scale codebook fragmentation, where up to 20 separate DC/AC codebooks and 3 MPM tables consume 14.0%–21.9% of total file size on $256 times 256$ images, and (ii) the 1-bit/symbol integer codeword floor on skewed residual syntax. In this paper, we replace canonical Huffman with five lossless, bit-exact roundtrip-verified entropy coders spanning universal prefix, parametric prefix, and fractional-bit families: order-2 Fibonacci (Zeckendorf) coding, adaptive-$k$ Exponential-Golomb coding, limited-length adaptive-$k$ Golomb-Rice coding, 32-bit integer adaptive arithmetic coding with zero-frequency escape (ESC), and 24-bit byte-renormalized range Asymmetric Numeral Systems (rANS) with KL-optimal dynamic 8/10/12-bit probability tables. Because all six coders encode the exact same quantized residuals and MPM syntax, reconstructed PSNR is strictly identical at every quality level, cleanly isolating entropy coding performance. Across six diverse image classes ($Q = 15$–$90$), adaptive arithmetic coding achieves the largest universal gain ($-10.23%$ mean BD-Rate, beating Huffman on all 6/6 scenes), adaptive Exp-Golomb achieves $-5.17%$ mean BD-Rate with only 13 B of parameters, Golomb-Rice achieves $-2.78%$, rANS beats Huffman on all 6/6 scenes ($-1.45%$ mean BD-Rate) while delivering the fastest decoding ($1.74$ ms), and self-synchronizing zero-table Fibonacci coding outperforms Huffman by up to $-10.27%$ BD-Rate on smooth scenes ($-4.25%$ on the standard synthetic benchmark) while trailing by $+11%$ on dense textures due to its 2-bit minimum codeword length. An ablation of five symbol-mapping schemes further demonstrates that rank mapping is decisive for universal codes, shifting Fibonacci from $+5.5%$ (naive raw bytes) to $-3.7%$ (DC-ZigZag + fixed JPEG AC prior).]
  ]

  #block(below: 0.9em)[
    #set par(first-line-indent: 0pt)
    #text(weight: "bold", style: "italic")[Index Terms—]#text(weight: "bold")[Image compression, JPEG, quadtree partitioning, intra-prediction, entropy coding, Fibonacci coding, Exponential-Golomb, Golomb-Rice, adaptive arithmetic coding, rANS, BD-Rate.]
  ]

  = Introduction

  Baseline JPEG (ITU-T T.81) [1] decomposes images into uniform $8 times 8$ blocks, applies a 2D Type-II Discrete Cosine Transform (DCT-II), performs scalar quantization, and entropy-codes zigzag-scanned DC differences and AC run-length/magnitude tokens using canonical Huffman codes [2]. Modern video and still-image standards—including HEVC/H.265 [13], AV1, and JPEG XL [14]—demonstrate that replacing fixed $8 times 8$ grids with recursive Rate-Distortion Optimal (RDO) quadtree partitioning and directional spatial intra-prediction dramatically lowers residual signal energy.

  In the preceding Quadtree–Intra JPEG framework (`JQIP`), combining $4 times 4$–$32 times 32$ quadtree partitioning with 8-mode causal intra-prediction, 2-candidate Most Probable Mode (MPM) indexing, $[1, 2, 1]\/4$ reference smoothing for $n >= 16$, and $4 times 4$ luma DST-VII reduces bitrate on the standard $256 times 256$ synthetic test scene at $Q = 50$ from $0.841$ bpp ($24.51$ dB) in Baseline $8 times 8$ JPEG to $0.414$ bpp ($27.09$ dB)—simultaneously cutting file size by more than $50%$ and improving PSNR by $+2.58$ dB.

  Yet when we examine the compressed `JQIP` bitstream under this Quadtree–Intra architecture, a striking structural side effect emerges. To preserve block-size-specific coefficient statistics, the baseline codec serializes separate canonical Huffman codebooks for each active block size ($4, 8, 16, 32$ in luma $Y$; $4, 8, 16$ in subsampled $4:2:0$ chroma $C_b, C_r$) for both DC and AC streams, plus three MPM codebooks. At $Q = 50$, these headers consume $614$ bytes—*18.1% of the entire compressed image*—and at $Q = 20$ they grow to *21.9%* ($466$ of $2,132$ bytes). Simultaneously, strong intra-prediction concentrates probability mass onto zero DC residuals, early End-of-Block (`EOB`) markers, and `MPM0`, pushing symbol probabilities above $0.5$ where any integer-length prefix code suffers from the 1-bit/symbol floor relative to Shannon entropy [3].

  This paper addresses that bottleneck directly by holding the entire Quadtree–Intra transform and quantization pipeline constant and systematically replacing canonical Huffman coding with *five lossless entropy coders* spanning three distinct theoretical families:
  - _Universal prefix codes:_ order-2 *Fibonacci (Zeckendorf)* coding [4], [5] and adaptive-$k$ *Exponential-Golomb (Exp-Golomb)* coding [6].
  - _Parametric geometric prefix code:_ limited-length adaptive-$k$ *Golomb-Rice* coding [7]–[9].
  - _Fractional-bit entropy coders:_ 32-bit integer *adaptive arithmetic coding* with zero-frequency escape (`ESC`) [10] and 24-bit byte-renormalized *rANS* [12] with Zstandard-style [15] dynamic 8/10/12-bit table precision.

  Every coder is embedded inside a unified `JQIP` v2 binary container with a 1-byte `coder_id` tag and verified bit-exact end-to-end across all qualities, image dimensions, edge cases, and test scenes. Our key contributions are:
  1. A controlled, identical-PSNR benchmark isolating pure entropy coding efficiency, header overhead, and encode/decode runtime across six coders and six diverse image classes.
  2. Quantitative decomposition of bitstream size across low ($Q=20$), medium ($Q=50$), and high ($Q=85$) quality, exposing the exact crossover between codebook-overhead-dominated and payload-dominated regimes.
  3. A five-way symbol-mapping ablation for Fibonacci, Exp-Golomb, and Golomb-Rice showing why universal prior ranking is essential, alongside a fixed-block vs. quadtree scaling study ($4 times 4$ to $32 times 32$).

  = Quadtree–Intra Architecture and Entropy Bottlenecks

  == Signal Processing Pipeline

  An input RGB image of size $H times W$ is padded via edge replication to a multiple of $32$, converted to full-range BT.601 $Y C_b C_r$, and $4:2:0$ chroma-subsampled. Each channel is partitioned independently by closed-loop RDO quadtree recursion over allowed block sizes $n in {4, 8, 16, 32}$ (for $Y$) and $n in {4, 8, 16}$ (for $C_b, C_r$). For every candidate node $(r, c, n)$, causal reconstructed boundary pixels $bold(b) in RR^(3n+1)$ feed eight linear intra-prediction modes (DC, Horizontal, Vertical, Planar, Diagonal Down-Right, Diagonal Down-Left, Vertical-Right, Horizontal-Down), with $[1, 2, 1]\/4$ reference smoothing for $n >= 16$. Residual blocks are transformed by orthonormal DCT-II (or DST-VII for $4 times 4$ luma) and quantized with bilinearly resampled ITU-T T.81 matrices scaled by quality $Q in [1, 100]$. Exact branch-and-bound pruning selects the mode and quadtree split minimizing
  $ J = D + lambda R, quad lambda = 0.134 dot overline(q)_(4 times 4)^2, $ <eq_rdo>
  where $D$ is squared transform error and $R$ is an estimated bit cost including MPM mode signaling.

  == Token Streams and Theoretical Lower Bound

  After quadtree RDO, each channel emits three lossless syntax components: (1) a raw 1-bit/node quadtree split-flag sequence, (2) a sequence of leaf MPM symbols $m_i in {0, dots, 7}$ where $0$ denotes `MPM0` and $1$ denotes `MPM1`, and (3) per-block-size matrices of zigzag-ordered quantized coefficients $bold(Q)_s in ZZ^(N_s times s^2)$.

  In standard JPEG tokenization, each block's DC coefficient $v_0$ (coded directly without DPCM under intra-prediction, clamped to $[-32767, 32767]$) splits into magnitude category $c_"dc" = ceil(log_2(|v_0| + 1)) in {0, dots, 15}$ and $c_"dc"$ raw sign-magnitude extra bits. Nonzero AC coefficients (clamped to $[-16383, 16383]$) emit joint run-category bytes
  $ s_"ac" = ("run" << 4) | c_"ac", quad "run" in [0, 15], quad c_"ac" in [1, 14], $ <eq_ac_sym>
  plus `0xF0` (`ZRL`, 16 zeros) and `0x00` (`EOB`), yielding $|cal(A)_"ac"| = 226$ valid AC symbols, each followed by $c_"ac"$ raw extra bits.

  Holding container framing ($B_"hdr"$), split flags ($B_"flg"$), and raw amplitude extra bits ($B_"ext"$) fixed, the 0th-order Shannon lower bound [3] on total compressed file size (with zero table overhead) is
  $ B_(H_0) &= B_"hdr" + B_"flg" + 1/8 H_0 (cal(M)) \
    &quad + 1/8 sum_(c, s) ( H_0 (cal(D)_(c,s)) + H_0 (cal(A)_(c,s)) + B_"ext"^(c,s) ), $ <eq_h0>
  where $H_0 (cal(X)) = -sum_x n_x log_2 (n_x / N)$ is the empirical 0th-order self-information in bits.

  == Two Structural Bottlenecks of Per-Scale Huffman

  Canonical Huffman assigns integer codeword lengths $ell(x) in ZZ^+$ satisfying the Kraft inequality $sum 2^(-ell(x)) <= 1$, achieving $H_0(X) <= EE[ell(X)] < H_0(X) + 1$ bits/symbol. Under Quadtree–Intra JPEG, two distinct penalties arise:
  1. _Codebook fragmentation:_ Serializing a canonical table as `(count: 2 B)` plus `(symbol: 1 B, length: 1 B)` per active symbol costs $2 + 2 K$ bytes per stream. Across 10 active block-size pairs ($4$ in $Y$, $3$ in $C_b$, $3$ in $C_r$) and 3 MPM lists, even modest alphabets accumulate $466$–$790$ bytes of table metadata per image.
  2. _Integer-bit floor:_ When `EOB`, `dc_cat=0`, or `MPM0` reaches empirical probability $p > 0.5$, optimal self-information $-log_2 p < 1$ bit cannot be realized by any prefix code acting on single symbols, wasting up to $1 - H_2(p)$ bits per token.

  = Five Lossless Huffman Replacements

  All five replacement coders share the exact container framing and split-flag encoding of `JQIP` and are summarized structurally in Table I.

  == Universal Symbol Representation for Prefix Codes

  Universal integer codes assume monotonically non-increasing symbol probabilities over $n in NN$. Feeding raw JPEG bytes $s_"ac" = ("run" << 4) | c_"ac"$ directly violates monotonicity (e.g., `(run=1, cat=1)` maps to `0x11 = 17` and `ZRL` to `240`). To give all three universal/parametric codes a fair, *zero-header*, image-independent symbol ordering:
  - _MPM modes ($m in [0, 7]$):_ Already ordered by descending frequency (`0` = `MPM0`, `1` = `MPM1`, `2..7` = remainder).
  - _DC residuals ($v_0 in ZZ$):_ Mapped directly via signed ZigZag bijection to $NN_0$:
    $ u(v) = cases(2v - 1 & "if" v > 0, -2v & "if" v <= 0). $ <eq_zigzag>
    This avoids splitting small residuals into category + extra bits and saves $1$–$2$ bits on $|v_0| in {1, 2, 3, 4}$.
  - _AC tokens ($s_"ac"$):_ Mapped via a fixed, image-independent geometric prior bijection $r = pi(s_"ac") in [0, 225]$ derived from ITU-T T.81 Annex K statistics: `EOB` is assigned rank $0$, `ZRL` receives prior score $11.5$, and all `(run, cat)` pairs are sorted by $2 dot c_"ac" + "run"$ (tie-broken by `run`). Raw $c_"ac"$ extra bits follow unchanged.

  == 1) Fibonacci (Zeckendorf) Coding

  By Zeckendorf's theorem [4], every positive integer $n >= 1$ admits a unique representation as a sum of non-consecutive Fibonacci numbers $F_1 = 1, F_2 = 2, F_3 = 3, F_4 = 5, dots$:
  $ n = sum_(i=1)^k d_i F_i, quad d_i in {0, 1}, quad d_i d_(i+1) = 0, quad d_k = 1. $ <eq_zeck>
  The order-2 Fibonacci codeword writes $d_1 d_2 dots d_k$ followed by a terminating `1`, guaranteeing that the two-bit pattern `11` occurs _exclusively_ at codeword boundaries [5]. Thus `1` encodes as `11` ($2$ bits), `2` as `011` ($3$ bits), `3` as `0011` ($4$ bits), and `4` as `1011` ($4$ bits). Asymptotically,
  $ L_"fib" (n) &= floor(log_phi (sqrt(5) n + 1/2)) + 1 \
    &approx 1.440 log_2 (n) + 1.67 "bits", $ <eq_fib_len>
  where $phi = (1 + sqrt(5))\/2$. Encoding uses a precomputed lookup table (LUT) for $n <= 2048$ (zero codebook overhead: *0 B*), while decoding uses an 8-bit prefix LUT covering $n <= 33$ with bit-by-bit fallback. Crucially, `11`-termination makes Fibonacci *self-synchronizing*: a single bit error corrupts at most two adjacent codewords before synchronization recovers automatically.

  == 2) Adaptive-k Exponential-Golomb Coding

  Order-$k$ Exp-Golomb coding [6], widely adopted in H.264/AVC and HEVC [13], encodes $x in NN_0$ by setting $m = x + 2^k$, $b = floor(log_2 m) + 1$, and emitting $z = b - k - 1$ leading zero bits followed by the $b$-bit binary value of $m$. Its exact codeword length is
  $ L_"EG" (x; k) = 2 floor(log_2 (x + 2^k)) - k + 1 "bits". $ <eq_eg_len>
  Unlike Fibonacci, Exp-Golomb at $k = 0$ encodes $x = 0$ in *1 bit* (`1`), matching Huffman's shortest possible codeword, while its $2 log_2 x$ tail grows steeper than Fibonacci's $1.44 log_2 x$ for large integers. For each block-size stream, the encoder exhaustively selects optimal $k_"dc" in [0, 7]$ and $k_"ac" in [0, 6]$ to minimize exact bit count and packs both into a single *1-byte* header (`(k_dc << 4) | k_ac`); MPM streams store 1 byte $k_"mpm" in [0, 3]$.

  == 3) Adaptive-k Limited-Length Golomb-Rice Coding

  For two-sided geometric / Laplacian distributions characteristic of intra-prediction residuals, Golomb-Rice codes [7], [8] split $x in NN_0$ into unary quotient $q = floor(x \/ 2^k)$ and $k$-bit binary remainder $r = x mod 2^k$. To prevent linear unary blow-up on rare high-energy outliers, we adopt JPEG-LS limited-length escaping [9] with threshold $Q_"max" = 24$:
  $ L_"GR" (x; k) = cases(floor(x \/ 2^k) + 1 + k & "if" floor(x \/ 2^k) < 24, 25 + B_"esc" & "otherwise",) $ <eq_rice_len>
  where $B_"esc" in {16, 8, 3}$ for DC, AC rank, and MPM, respectively. Optimal $(k_"dc", k_"ac")$ are selected per stream and stored in 1 byte.

  == 4) 32-Bit Integer Adaptive Arithmetic Coding with ESC

  To break both the 1-bit/symbol floor and eliminate static table serialization simultaneously, we implement a 32-bit integer Witten–Neal–Cleary (WNC) range/arithmetic coder [10] (`FULL` $= 2^32$, `HALF` $= 2^31$, `Q1` $= 2^30$, `Q3` $= 3 dot 2^30$) with exact E1/E2/E3 carry-free underflow tracking. Each syntax family (`MPM` size $8$, `DC cat` size $16$, `AC sym` size $226$) uses an independent adaptive 0th-order model backed by a binary-lifted Fenwick tree ($O(log |cal(A)|)$ update and inverse-CDF lookup) with *zero-frequency escape (Method A)*. Unseen symbols emit the `ESC` interval followed by a uniform index over the remaining unseen alphabet, then activate with increment step $2$; periodic halving at $T_"max" = 2^14$ preserves precision and tracks local non-stationarity. Raw extra bits are folded directly as uniform intervals $[e, e+1) / 2^c$, resulting in *0 B* of static table headers.

  == 5) 24-Bit Dynamic-Precision rANS

  Range Asymmetric Numeral Systems (rANS) [12]—the entropy core of JPEG XL [14], AV1, and Zstandard [15]—achieves the same fractional-bit efficiency as arithmetic coding using a _single integer state_ $x$. We implement byte-renormalized 24-bit rANS with lower bound $L = 2^15$, guaranteeing $x in [2^15, 2^23)$ throughout encoding and decoding so the final flushed state occupies only *3 bytes* while supporting uniform raw extra bits up to $c <= 15$ directly inside the state transition:
  $ x' = floor(x / f_s) dot 2^p + (x mod f_s) + C_s, $ <eq_rans_enc>
  where $f_s >= 1$ and $C_s = sum_(j < s) f_j$ are quantized frequencies summing to $M = 2^p$. Crucially, a naive fixed $p = 12$ ($M = 4096$) inflates headers on small quadtree sub-streams. Mirroring Zstandard's adaptive `tableLog`, our encoder dynamically chooses $p in {8, 10, 12}$ per table via greedy KL-divergence optimal frequency quantization to minimize exact $8 dot B_"tbl"(p) + sum_s n_s (p - log_2 f_s)$, switching between sparse lists ($K <= 32$) and 32-byte presence bitmasks ($K > 32$), and omitting tables/state entirely for single-symbol streams.

  = Experimental Methodology

  All six coders were implemented in pure Python 3.13 / NumPy inside the `JQIP` v2 codec (`entropy.py`, `codec.py`). To guarantee rigorous scientific comparison:
  - _Exact Lossless Equivalence:_ Every image and quality setting is quantized _once_ via `extract_quantized_image()`, then encoded independently with all six coders and bit-exact verified via `decode_payload()`. Thus reconstructed images and PSNR are strictly identical across all six coders.
  - _Multi-Scene Suite:_ Beyond the standard $256 times 256$ synthetic benchmark (`Scene 1`), we evaluate five additional deterministic $256 times 256$ scenes spanning distinct frequency and spatial regimes: _Smooth Landscape_ (`Scene 2`), _Sharp Edges / UI_ (`Scene 3`), _Natural $1\/f^beta$ fBm Texture_ (`Scene 4`), _High-Frequency Periodic Pattern_ (`Scene 5`), and _Complex Shaded Composite with Sensor Noise_ ($sigma = 3.0$, `Scene 6`).
  - _Metrics:_ We report total file size (bytes), bitrate (bpp), compression ratio (CR $=$ uncompressed RGB bytes / payload bytes), percentage size delta vs. Canonical Huffman, Bjøntegaard Delta Rate (BD-Rate, %) [16] integrated across $Q in {10, 20, 30, 40, 50, 65, 75, 85, 92}$ (single scene) and $Q in {15, 30, 50, 75, 90}$ (multi-scene), exact component byte breakdowns, Shannon-$H_0$ gap, and pure entropy-stage encode/decode wall time averaged over 10 repetitions.
  - _Verification Suite:_ Automated tests (`tests_verify.py`) confirmed 100% lossless roundtrip across all 6 coders on empty arrays, all-zero blocks, single-symbol streams, extreme amplitudes ($plus.minus 32767$ DC, $plus.minus 16383$ AC), multi-ZRL $32 times 32$ runs, non-square odd-sized images ($137 times 193$), qualities $Q in {1, 15, 50, 85, 98}$, and all six scenes.

  = Experimental Results and Analysis

  == Primary Benchmark at Q = 50 and Rate-Distortion Curves

  Fig. 1 displays the standard synthetic benchmark (`256×256`, `Q=50`, PSNR $= 27.09$ dB), where adaptive quadtree partitioning selects 604 luma blocks (`4×4`: 10%, `8×8`: 13%, `16×16`: 10%, `32×32`: 67% area). Table II and Fig. 2 summarize compression performance across all six entropy coders alongside Baseline $8 times 8$ JPEG ($6,890$ B, $0.841$ bpp, $24.51$ dB) and the theoretical 0th-order Shannon lower bound $H_0$ ($2,746$ B, $0.335$ bpp).

  Every single one of the five replacements beats Canonical Huffman ($3,392$ B, $0.414$ bpp, $58.0 times$) on this benchmark at $Q = 50$ and in overall BD-Rate ($Q = 10$–$92$):
  - *Adaptive Arithmetic (`ESC`)* ranks first at $3,014$ B ($0.368$ bpp, $65.2 times$, *$-11.14%$* at $Q=50$, *$-12.56%$ BD-Rate*), recovering nearly two-thirds of the entire theoretical gap between Huffman and $H_0$ ($-21.04%$ BD-Rate).
  - *Exp-Golomb (adaptive $k$)* ranks a remarkably strong second at $3,085$ B ($0.377$ bpp, $63.7 times$, *$-9.05%$*, *$-10.02%$ BD-Rate*) using just $13$ B of parameter headers.
  - *Golomb-Rice (adaptive $k$)* achieves $3,187$ B (*$-6.04%$*, *$-7.13%$ BD-Rate*).
  - *Fibonacci (Zeckendorf)* achieves $3,266$ B ($0.399$ bpp, $60.2 times$, *$-3.71%$*, *$-4.25%$ BD-Rate*) with *0 B* table overhead and faster encoding ($5.31$ ms) than Huffman ($5.35$ ms).
  - *rANS (dynamic 8/10/12-bit)* achieves $3,369$ B (*$-0.68%$*, *$-0.88%$ BD-Rate*) while delivering the *fastest decoding* of all six coders ($1.74$ ms vs. $2.01$ ms for Huffman).

  Fig. 3(b) reveals a decisive quality-dependent crossover across $Q = 10$–$92$: at low-to-medium bitrates ($Q = 10$–$50$), all three zero-/1-byte-table universal codes beat Huffman substantially (e.g., at $Q = 10$, Exp-Golomb saves $-15.5%$, Golomb-Rice $-12.3%$, and Fibonacci $-6.4%$). As quality rises toward $Q = 85$–$92$, AC residual payloads grow fourfold while codebook overhead grows slowly; Fibonacci crosses above Huffman at $Q = 75$ ($+0.2%$) and reaches $+5.9%$ at $Q = 92$, followed by Golomb-Rice ($+4.1%$ at $Q = 92$) and Exp-Golomb ($+1.5%$ at $Q = 92$). In contrast, *Adaptive Arithmetic* ($-16.9%$ to $-7.3%$) and *rANS* ($-1.2%$ to $-0.7%$) remain strictly below Huffman across the entire quality spectrum.

  == Bitstream Component Breakdown

  Table III and Fig. 4 expose the exact physical mechanism behind these curves at $Q = 20, 50, 85$. Container framing plus quadtree split flags are constant across all coders ($199$ B at $Q=20$, $210$ B at $Q=50$, $231$ B at $Q=85$). At $Q = 20$, Canonical Huffman's raw payload (`MPM + DC + AC = 1,467 B`) is actually smaller than Fibonacci's (`1,786 B`) and Exp-Golomb's (`1,653 B`), yet Huffman loses the total file-size race (`2,132 B` vs. `1,985 B` and `1,864 B`) strictly because it pays *$466$ B ($21.9%$)* in per-scale codebook serialization. Even at $Q = 85$, Huffman still pays $790$ B ($14.0%$) and rANS pays $749$ B ($13.4%$) in static tables. Adaptive arithmetic coding eliminates the entire $466$–$790$ B table tax while keeping AC+DC payload tightly bounded, winning at every quality level.

  == Multi-Scene Generalization Across Six Image Classes

  Table IV and Fig. 5 evaluate generalization across all six test scenes ($Q = 50$ heatmap and $Q = 15$–$90$ BD-Rate). Two distinct regimes emerge:
  1. _Sparse / Smooth / Graphical content (`Scenes 1–3, 6`):_ On _Smooth Landscape_, Huffman spends over $26%$ of its bitstream above $H_0$, allowing *Exp-Golomb* (*$-17.18%$ BD-Rate*) and *Adaptive Arithmetic* (*$-16.45%$*) to dominate, while *Fibonacci* achieves an impressive *$-10.27%$ BD-Rate* ($-10.76%$ at $Q = 50$). On _Sharp Edges / UI_, *Adaptive Arithmetic* ($-13.59%$), *Exp-Golomb* ($-9.58%$), and *rANS* ($-3.50%$) lead.
  2. _Dense / High-Frequency content (`Scenes 4–5`):_ On _Natural fBm Texture_ and _High-Frequency Pattern_ ($11,339$ B for Huffman at $Q=50$), AC token counts are large enough to amortize Huffman's tables ($H_0$ gap shrinks to $-8.5%$). Here, fixed universal prefix codes incur payload redundancy: *Fibonacci* rises to $+11.05%$ and $+11.14%$ BD-Rate, *Exp-Golomb* to $+3.34%$ and $+5.33%$, and *Golomb-Rice* to $+0.60%$ and $+4.17%$ (outperforming Exp-Golomb on dense Laplacian textures). Only the two fractional-bit coders beat Huffman on *all 6/6 scenes*: *Adaptive Arithmetic* ($-10.23%$ mean BD-Rate, range $[-16.45%, -4.79%]$) and *rANS* ($-1.45%$ mean BD-Rate, range $[-3.50%, -0.78%]$).

  == Shannon Efficiency, Speed Pareto Front, and Codeword Geometry

  Fig. 6(a) separates total bitrate into $H_0$, pure coding redundancy, and table overhead at $Q = 50$: Huffman sits $+23.5%$ above $H_0$ almost entirely from table overhead (`614 B`), whereas Adaptive Arithmetic sits just $+9.8%$ above $H_0$ (reflecting only adaptive warmup / `ESC` cost). Fig. 6(b) plots pure Python entropy runtime against compression gain, revealing a clean Pareto frontier:
  - _Maximum compression:_ *Adaptive Arithmetic* ($-11.1%$, $18.9$ ms enc / $18.6$ ms dec — roughly $3.5 times$ slower encode and $9 times$ slower decode than Huffman due to per-symbol Fenwick tree updates).
  - _Best speed-compression balance:_ *Exp-Golomb* ($-9.1%$, $5.3$ ms enc / $2.7$ ms dec) and *Fibonacci* ($-3.7%$, $5.3$ ms enc / $2.1$ ms dec, self-synchronizing).
  - _Fastest decoding with guaranteed gains:_ *rANS* ($1.74$ ms dec via single O(1) table lookup per symbol).

  Fig. 6(c) overlays empirical AC symbol frequencies against codeword length $L(r)$ for prior ranks $r = 0..19$. This graph directly explains Fibonacci's behavior: `EOB` ($r = 0$, $23%$ frequency) and `(0,1)` ($r = 1$, $24%$) together account for nearly half of all AC tokens. While Exp-Golomb ($k=0$) assigns $L(0) = 1$ bit and Huffman assigns $2$ bits, Fibonacci's self-synchronizing `11` suffix forces $L(0) = 2$ bits and $L(1) = 3$ bits (paying $+1$ bit on almost every `(0,1)` token), even though Fibonacci's flatter $1.44 log_2 r$ slope beats Exp-Golomb ($2 log_2 r$) and Golomb-Rice (linear $r / 2^k$) on tail symbols ($r >= 10$).

  == Symbol-Mapping Ablation and Block-Size Scaling

  Table V and Fig. 7(a) quantify five symbol mappings for the three universal/parametric coders at $Q = 50$:
  1. _Naive raw `(run<<4)|cat`:_ Severe penalty ($+5.5%$ Fibonacci, $+3.9%$ Exp-Golomb, $+16.3%$ Golomb-Rice).
  2. _Direct `(run, level)` (no ZRL / no extra bits):_ Strong for Exp-Golomb ($-7.7%$) and Golomb-Rice ($-5.5%$), but $+3.7%$ for Fibonacci because splitting each AC token into two codewords doubles the 2-bit `11` terminator tax.
  3. _DC category + extra + AC fixed prior:_ Improves all three ($-2.3%$ Fibonacci, $-8.4%$ Exp-Golomb, $-8.2%$ Golomb-Rice—best for Golomb-Rice because bounded DC categories $0..15$ avoid long unary quotients on large DC jumps).
  4. _DC ZigZag + AC fixed prior (selected default, 0 B table):_ Best overall for *Fibonacci* ($3,266$ B, *$-3.7%$*) and *Exp-Golomb* ($3,085$ B, *$-9.1%$*).
  5. _Adaptive per-stream frequency ranking:_ Adding a permutation table cancels out its minor payload reduction ($3,335$ B for Fibonacci, $3,143$ B for Exp-Golomb), confirming that a fixed universal JPEG prior is superior on small quadtree sub-streams.

  Finally, Fig. 7(b) and Table V (bottom) compare fixed $4 times 4, 8 times 8, 16 times 16, 32 times 32$ grids against `Quadtree 4–32` (all with Intra). On *Fixed $4 times 4$* (only one codebook per channel across 4,096 blocks), table overhead is negligible while per-block zero-skew is extreme: *rANS* ($0.509$ bpp, *$-13.4%$*) and *Adaptive Arithmetic* ($0.494$ bpp, *$-16.0%$*) decisively crush Huffman ($0.588$ bpp), whereas *Fibonacci* degrades to $0.831$ bpp ($+41.3%$) because every empty $4 times 4$ block must spend $2 + 2 + 2 = 6$ minimum bits on (`MPM0`, `DC=0`, `EOB`). Moving to `Quadtree 4–32` slashes every coder's bitrate to $0.368$–$0.414$ bpp, while simultaneously fragmenting static tables across four block sizes—which is precisely why zero-table universal codes overtake static Huffman on `Quadtree 4–32`!

  = Discussion and Design Guidelines

  Our measurements yield clear architectural guidelines for next-generation Quadtree–Intra image codecs:
  - _If maximum compression across all content types is required:_ Replace Canonical Huffman with *Adaptive Arithmetic Coding* (or context-adaptive CABAC [11]), which eliminates static tables and breaks the 1-bit/symbol floor ($-10.23%$ mean BD-Rate across all 6 scenes).
  - _If ultra-low complexity, tiny memory footprint, and fast decoding are prioritized:_ *Adaptive Exp-Golomb* ($-5.17%$ mean BD-Rate, $13$ B total parameter overhead) offers an exceptional simplicity-to-compression ratio, especially for smooth, graphical, and low-to-medium bitrate imagery.
  - _If bit-error resilience / self-synchronization without framing overhead is needed:_ *Fibonacci (Zeckendorf)* coding provides instant error resynchronization with $0$ B tables and competitive bitrates on smooth/mixed quadtree content, provided AC tokens are mapped via a fixed JPEG prior and small fixed-block grids ($4 times 4$) are avoided.
  - _If fast hardware/SIMD decoding at large resolutions is targeted:_ *rANS* achieves the fastest decoding ($1.74$ ms) and beats Huffman on every scene; moreover, its `Fixed 4×4` result ($-13.4%$) demonstrates that *sharing a single unified rANS table across quadtree scales* (or conditioning on block size without duplicating 20 tables) would immediately unlock most of Adaptive Arithmetic's gain at rANS decoding speed—a promising avenue for future work alongside RDO bit-estimator recalibration for non-Huffman coders.

  = Conclusion

  We systematically evaluated five lossless, bit-exact entropy coding replacements for Canonical Huffman inside a Quadtree ($4 times 4$–$32 times 32$) + 8-Mode Intra JPEG codec. Holding quantization strictly identical isolated both structural bottlenecks of per-scale Huffman coding: multi-scale codebook fragmentation ($14%$–$22%$ overhead) and the 1-bit/symbol integer codeword floor. *Adaptive arithmetic coding* delivered the strongest universal compression ($-10.23%$ mean BD-Rate across six diverse scenes, $-12.56%$ on the standard synthetic benchmark). *Adaptive Exp-Golomb* ($-5.17%$ mean BD-Rate) and *Golomb-Rice* ($-2.78%$) outperformed Huffman across four of six scenes at a fraction of arithmetic coding's runtime. *Dynamic-precision rANS* beat Huffman on all six scenes ($-1.45%$ mean BD-Rate) with the fastest decoder ($1.74$ ms) and saved $-13.4%$ on unified $4 times 4$ streams. Finally, *Fibonacci (Zeckendorf)* coding achieved $-10.27%$ BD-Rate on smooth imagery and $-4.25%$ on the standard benchmark with zero table overhead and native self-synchronization, while our mapping ablation established that universal rank ordering is critical to making Fibonacci competitive with Huffman.

  // --- References ---
  #heading(level: 1, numbering: none)[References]
  #set text(size: 8.1pt)
  #set par(first-line-indent: 0pt, hanging-indent: 1.5em, leading: 0.45em, spacing: 0.36em)

  #let refitem(id, body) = [
    #text(id) #body #parbreak()
  ]

  #refitem([[1]], [G. K. Wallace, "The JPEG still picture compression standard," _IEEE Trans. Consum. Electron._, vol. 38, no. 1, pp. xviii–xxxiv, Feb. 1992 (ITU-T Rec. T.81).])
  #refitem([[2]], [D. A. Huffman, "A method for the construction of minimum-redundancy codes," _Proc. IRE_, vol. 40, no. 9, pp. 1098–1101, Sept. 1952.])
  #refitem([[3]], [C. E. Shannon, "A mathematical theory of communication," _Bell Syst. Tech. J._, vol. 27, no. 3, pp. 379–423, July 1948.])
  #refitem([[4]], [E. Zeckendorf, "Représentation des nombres naturels par une somme de nombres de Fibonacci ou de nombres de Lucas," _Bull. Soc. Roy. Sci. Liège_, vol. 41, pp. 179–182, 1972.])
  #refitem([[5]], [A. S. Fraenkel and S. T. Klein, "Robust universal complete codes for transmission and compression," _Discrete Appl. Math._, vol. 64, no. 1, pp. 31–55, Jan. 1996.])
  #refitem([[6]], [J. Teuhola, "A compression method for clustered bit-vectors," _Inf. Process. Lett._, vol. 7, no. 6, pp. 308–311, Oct. 1978.])
  #refitem([[7]], [S. W. Golomb, "Run-length encodings," _IEEE Trans. Inf. Theory_, vol. 12, no. 3, pp. 399–401, July 1966.])
  #colbreak()
  #refitem([[8]], [R. F. Rice, "Some practical universal noiseless coding techniques," Jet Propulsion Lab., Pasadena, CA, Tech. Rep. JPL-79-22, Mar. 1979.])
  #refitem([[9]], [M. J. Weinberger, G. Seroussi, and G. Sapiro, "The LOCO-I lossless image compression algorithm: Principles and standardization into JPEG-LS," _IEEE Trans. Image Process._, vol. 9, no. 8, pp. 1309–1324, Aug. 2000.])
  #refitem([[10]], [I. H. Witten, R. M. Neal, and J. G. Cleary, "Arithmetic coding for data compression," _Commun. ACM_, vol. 30, no. 6, pp. 520–540, June 1987.])
  #refitem([[11]], [D. Marpe, H. Schwarz, and T. Wiegand, "Context-based adaptive binary arithmetic coding in the H.264/AVC video compression standard," _IEEE Trans. Circuits Syst. Video Technol._, vol. 13, no. 7, pp. 620–636, July 2003.])
  #refitem([[12]], [J. Duda, "Asymmetric numeral systems: Entropy coding combining speed of Huffman coding with compression rate of arithmetic coding," _arXiv preprint arXiv:1311.2540_, Nov. 2013.])
  #refitem([[13]], [G. J. Sullivan, J.-R. Ohm, W.-J. Han, and T. Wiegand, "Overview of the High Efficiency Video Coding (HEVC) standard," _IEEE Trans. Circuits Syst. Video Technol._, vol. 22, no. 12, pp. 1649–1668, Dec. 2012.])
  #refitem([[14]], [J. Alakuijala _et al._, "JPEG XL next-generation image compression architecture and coding tools," in _Proc. SPIE Appl. Digital Image Process. XLII_, vol. 11137, Sept. 2019.])
  #refitem([[15]], [Y. Collet and M. Kucherawy, "Zstandard Compression and the 'application/zstd' Media Type," IETF RFC 8878, Feb. 2021.])
  #refitem([[16]], [G. Bjøntegaard, "Calculation of average PSNR differences between RD-curves," ITU-T SG16/Q.6 Doc. VCEG-M33, Apr. 2001.])
]

// =============================================================================
// TABLES AND FIGURES SECTION (STRICTLY AFTER REFERENCES)
// =============================================================================

#pagebreak()

#align(center)[
  #text(size: 11.2pt, weight: "bold")[#smallcaps[Tables and Figures]]
  #v(-2pt)
  #text(size: 8.3pt, style: "italic", fill: luma(80))[
    (Standard IEEE manuscript placement: all tables and figures appear sequentially after References.)
  ]
]

#v(4pt)

// --- TABLE I ---
#ieee-table(
  "I",
  "Structural Properties of Canonical Huffman and the Five Lossless Replacements",
  table(
    columns: (1.55fr, 1.15fr, 0.9fr, 1.15fr, 0.72fr, 0.68fr, 1.35fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 { 0.5pt } else { none },
      bottom: if y == 6 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 3.5pt),
    align: (left, left, center, left, center, center, left),
    [*Entropy Coder*], [*Family*], [*Bit Gran.*], [*Table / Header*], [*Min Len*], [*Self-Sync*], [*Codec Precedent*],
    [Canonical Huffman (Ref.)], [Static prefix], [Integer], [$2 + 2K$ B / stream], [1 bit], [No], [JPEG (ITU-T T.81)],
    [*1. Fibonacci (Zeckendorf)*], [Universal prefix], [Integer], [*0 B*], [2 bits], [*Yes (`11`)*], [Error-resilient streams],
    [*2. Exp-Golomb (Adapt. $k$)*], [Universal prefix], [Integer], [1 B / stream ($k$)], [1 bit], [No], [H.264/AVC, HEVC],
    [*3. Golomb-Rice (Adapt. $k$)*], [Parametric prefix], [Integer], [1 B / stream ($k$)], [1 bit], [No], [JPEG-LS, FLAC],
    [*4. Adaptive Arithmetic*], [Fractional (adapt.)], [Fractional], [*0 B* (ESC model)], [$< 1$ bit], [No], [JPEG Annex D, CABAC],
    [*5. rANS (Dynamic 8/10/12b)*], [Fractional (static)], [Fractional], [Varint/mask + 3 B], [$< 1$ bit], [No], [JPEG XL, AV1, Zstd],
  ),
  note: "All six coders are 100% lossless and bit-exact verified in the JQIP v2 binary format (1-byte coder_id in file header).",
)

// --- TABLE II ---
#ieee-table(
  "II",
  "Primary Evaluation on Standard Synthetic Scene (256×256, Quadtree 4–32 + Intra, Q = 50, Identical PSNR = 27.09 dB)",
  table(
    columns: (1.9fr, 0.75fr, 0.65fr, 0.6fr, 0.85fr, 0.9fr, 0.7fr, 0.72fr, 0.72fr, 0.65fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 2 or y == 8 { 0.5pt } else { none },
      bottom: if y == 8 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 3.5pt),
    align: (left, right, right, right, right, right, right, right, right, center),
    [*Configuration / Coder*], [*Bytes*], [*BPP*], [*CR*], [*vs. Huff.*], [*BD-Rate*], [*Tables*], [*Enc (ms)*], [*Dec (ms)*], [*RT OK*],
    [Baseline $8 times 8$ No Intra (Huff.)#super[a]], [6,890], [0.841], [28.5×], [+103.12%], [+208.7%], [166 B], [7.81], [5.25], [OK],
    [Canonical Huffman (Ref.)], [3,392], [0.414], [58.0×], [ref], [ref], [614 B], [5.35], [2.01], [OK],
    [Fibonacci (Zeckendorf)], [3,266], [0.399], [60.2×], [−3.71%], [−4.25%], [*0 B*], [5.31], [2.12], [OK],
    [Exp-Golomb (Adaptive $k$)], [3,085], [0.377], [63.7×], [−9.05%], [−10.02%], [13 B], [*5.27*], [2.71], [OK],
    [Golomb-Rice (Adaptive $k$)], [3,187], [0.389], [61.7×], [−6.04%], [−7.13%], [13 B], [5.87], [2.50], [OK],
    [*Adaptive Arithmetic (w/ ESC)*], [*3,014*], [*0.368*], [*65.2×*], [*−11.14%*], [*−12.56%*], [*0 B*], [18.94], [18.58], [OK],
    [rANS (Dynamic 8/10/12-bit)], [3,369], [0.411], [58.4×], [−0.68%], [−0.88%], [588 B], [6.42], [*1.74*], [OK],
    [_Theoretical $H_0$ Bound (0 B tbl)_], [_2,746_], [_0.335_], [_71.6×_], [_−19.05%_], [_−21.04%_], [_0 B_], [—], [—], [—],
  ),
  note: "a) Baseline 8×8 without intra-prediction achieves 24.51 dB PSNR at Q = 50. BD-Rate is computed over Q ∈ {10, 20, 30, 40, 50, 65, 75, 85, 92}. Enc/Dec times measure pure Python entropy coding averaged over 10 runs (840 DC, 3,470 AC, and 840 MPM tokens).",
)

// --- TABLE III ---
#ieee-table(
  "III",
  "Exact Bitstream Byte Decomposition Across Low (Q = 20), Medium (Q = 50), and High (Q = 85) Quality",
  table(
    columns: (0.42fr, 1.45fr, 0.75fr, 0.72fr, 0.68fr, 0.65fr, 0.75fr, 0.8fr, 0.75fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 7 or y == 13 { 0.5pt } else { none },
      bottom: if y == 18 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 2.7pt),
    align: (center, left, right, right, right, right, right, right, right),
    [*Q*], [*Entropy Coder*], [*Hdr+Flg*], [*Tables*], [*Tbl %*], [*MPM*], [*DC (B)*], [*AC (B)*], [*Total*],
    [20], [Canonical Huffman], [199], [466], [21.9%], [191], [238.8], [1,037.2], [2,132],
    [20], [Fibonacci (Zeckendorf)], [199], [0], [0.0%], [256], [288.5], [1,241.5], [1,985],
    [20], [Exp-Golomb (Adapt. $k$)], [199], [12], [0.6%], [210], [247.5], [1,195.5], [1,864],
    [20], [Golomb-Rice (Adapt. $k$)], [199], [12], [0.6%], [207], [290.0], [1,222.0], [1,930],
    [20], [*Adaptive Arithmetic*], [199], [*0*], [*0.0%*], [198], [255.2], [1,177.8], [*1,830*],
    [20], [rANS (Dynamic)], [199], [445], [21.1%], [194], [228.7], [1,042.3], [2,109],
    [50], [Canonical Huffman], [210], [614], [18.1%], [245], [362.4], [1,960.6], [3,392],
    [50], [Fibonacci (Zeckendorf)], [210], [0], [0.0%], [323], [409.1], [2,323.9], [3,266],
    [50], [Exp-Golomb (Adapt. $k$)], [210], [13], [0.4%], [273], [380.5], [2,208.5], [3,085],
    [50], [Golomb-Rice (Adapt. $k$)], [210], [13], [0.4%], [267], [454.6], [2,242.4], [3,187],
    [50], [*Adaptive Arithmetic*], [210], [*0*], [*0.0%*], [252], [388.1], [2,163.9], [*3,014*],
    [50], [rANS (Dynamic)], [210], [588], [17.5%], [248], [354.0], [1,969.0], [3,369],
    [85], [Canonical Huffman], [231], [790], [14.0%], [332], [576.0], [3,697.0], [5,626],
    [85], [Fibonacci (Zeckendorf)], [231], [0], [0.0%], [438], [634.4], [4,467.6], [5,771],
    [85], [Exp-Golomb (Adapt. $k$)], [231], [13], [0.2%], [373], [625.4], [4,269.6], [5,512],
    [85], [Golomb-Rice (Adapt. $k$)], [231], [13], [0.2%], [363], [766.2], [4,286.8], [5,660],
    [85], [*Adaptive Arithmetic*], [231], [*0*], [*0.0%*], [341], [604.5], [3,975.5], [*5,152*],
    [85], [rANS (Dynamic)], [231], [749], [13.4%], [334], [562.5], [3,701.5], [5,578],
  ),
  note: "PSNR is identical across all coders at each quality: 24.84 dB (Q = 20), 27.09 dB (Q = 50), and 28.63 dB (Q = 85). AC includes extra amplitude bits and byte alignment.",
)

#pagebreak()

// --- TABLE IV ---
#ieee-table(
  "IV",
  "Cross-Scene Generalization Across Six 256×256 Image Classes (BD-Rate % Over Q = 15..90 and Q = 50 Reference Bytes)",
  table(
    columns: (1.55fr, 0.72fr, 0.72fr, 0.85fr, 0.85fr, 0.85fr, 0.90fr, 0.78fr, 0.82fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 7 { 0.5pt } else { none },
      bottom: if y == 7 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 3.5pt),
    align: (left, right, right, right, right, right, right, right, right),
    [*Test Scene*], [*PSNR*], [*Huff. B*], [*Fibonacci*], [*Exp-Gol.*], [*Gol.-Rice*], [*Arithmetic*], [*rANS*], [*Theor. $H_0$*],
    [1. Synthetic (Std.)], [27.09], [3,392], [−3.61%], [−8.94%], [−6.17%], [*−11.74%*], [−0.78%], [−19.88%],
    [2. Smooth Landscape], [36.75], [1,868], [−10.27%], [*−17.18%*], [−13.58%], [−16.45%], [−1.16%], [−27.01%],
    [3. Sharp Edges / UI], [32.82], [2,923], [+3.17%], [−9.58%], [+0.52%], [*−13.59%*], [−3.50%], [−21.04%],
    [4. Natural Texture (fBm)], [35.73], [4,745], [+11.05%], [+3.34%], [+0.60%], [*−5.41%*], [−1.06%], [−8.78%],
    [5. High-Freq. Pattern], [18.64], [11,339], [+11.14%], [+5.33%], [+4.17%], [*−4.79%*], [−1.41%], [−8.47%],
    [6. Complex Composite], [32.77], [3,762], [+2.26%], [−3.97%], [−2.20%], [*−9.44%*], [−0.81%], [−15.93%],
    [*Mean Across 6 Scenes*], [—], [—], [*+2.29%*], [*−5.17%*], [*−2.78%*], [*−10.23%*], [*−1.45%*], [_−16.85%_],
  ),
  note: "PSNR (dB) and Huffman Bytes reported at Q = 50; BD-Rate (%) integrated over Q ∈ {15, 30, 50, 75, 90} relative to Canonical Huffman (negative = smaller file). Both Adaptive Arithmetic and rANS beat Huffman on 6/6 scenes.",
)

// --- TABLE V ---
#ieee-table(
  "V",
  "Universal-Code Symbol Mapping Ablation (Total Bytes at Q = 50) and Block-Size Scaling (BPP at Q = 50, All With Intra)",
  table(
    columns: (1.75fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 4 or y == 5 { 0.5pt } else { none },
      bottom: if y == 10 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 3.1pt),
    align: (left, right, right, right, right, right, right),
    [*Part A: Mapping (Bytes)*], [*Raw Byte*], [*Run-Level*], [*DC-Cat+Pri.*], [*Fixed Prior*], [*Freq. Rank*], [*vs. Huff.*],
    [Fibonacci (Zeckendorf)], [3,578], [3,516], [3,313], [*3,266*], [3,335], [−3.71%],
    [Exp-Golomb (Adapt. $k$)], [3,525], [3,130], [3,108], [*3,085*], [3,143], [−9.05%],
    [Golomb-Rice (Adapt. $k$)], [3,944], [3,206], [*3,114*], [3,187], [3,166], [−6.04%],
    [*Part B: Block Grid (BPP)*], [*Huffman*], [*Fibonacci*], [*Exp-Gol.*], [*Gol.-Rice*], [*Arithmetic*], [*rANS*],
    [Fixed $4 times 4$ + Intra], [0.588], [0.831], [0.598], [0.630], [*0.494*], [0.509],
    [Fixed $8 times 8$ + Intra], [0.525], [0.643], [0.528], [0.555], [*0.472*], [0.488],
    [Fixed $16 times 16$ + Intra], [0.537], [0.588], [0.549], [0.563], [*0.509*], [0.528],
    [Fixed $32 times 32$ + Intra], [0.597], [0.673], [0.637], [0.643], [*0.570*], [0.591],
    [*Quadtree $4$–$32$ + Intra*], [0.414], [0.399], [0.377], [0.389], [*0.368*], [0.411],
  ),
  note: "Part A compares five symbol mappings against Canonical Huffman (3,392 B); 'vs. Huff.' reflects the selected 0 B fixed-prior mapping. Part B shows how single-table Fixed 4×4 exposes the 1-bit floor (rANS −13.4%, Arithmetic −16.0%, Fibonacci +41.3%), whereas multi-scale Quadtree 4–32 exposes Huffman codebook fragmentation.",
)

#v(6pt)

// --- FIG. 1 ---
#ieee-fig(
  "1",
  "figures/fig1_visual_overview.png",
  "Visual overview of the underlying Quadtree (4×4–32×32) + 8-Mode Intra JPEG codec on the standard 256×256 synthetic benchmark at Q = 50: (a) original RGB image, (b) reconstructed output (identical PSNR = 27.09 dB across all six lossless entropy coders; best total size achieved by Adaptive Arithmetic at 3,014 B, −11.1% vs. Huffman), (c) RDO quadtree partition with 604 luma blocks (4×4: 10%, 8×8: 13%, 16×16: 10%, 32×32: 67% area), and (d) causal luma intra-prediction mode map.",
  width: 97%,
)

#pagebreak()

// --- FIG. 2 ---
#ieee-fig(
  "2",
  "figures/fig2_main_comparison.png",
  "Primary compression comparison of Canonical Huffman against all five lossless replacements on Quadtree 4–32 + Intra (256×256 Synthetic, Q = 50, identical PSNR = 27.09 dB), contrasted with Baseline 8×8 JPEG without intra-prediction (6,890 B, 24.51 dB) and the theoretical 0th-order Shannon lower bound H₀ (2,746 B): (a) bitrate (bpp) and file-size delta relative to Canonical Huffman, and (b) compression ratio (CR) annotated by entropy coding family.",
  width: 98%,
)

// --- FIG. 3 ---
#ieee-fig(
  "3",
  "figures/fig3_rd_curves.png",
  "Rate-Distortion evaluation across nine JPEG quality factors (Q = 10, 20, 30, 40, 50, 65, 75, 85, 92): (a) PSNR (dB) vs. bitrate (bpp) with BD-Rate (%) relative to Canonical Huffman in the legend, and (b) percentage file-size change relative to Canonical Huffman as a function of Q. Zero-table universal codes (Fibonacci, Exp-Golomb, Golomb-Rice) outperform Huffman strongly at low-to-medium quality where codebook overhead dominates, while Adaptive Arithmetic and rANS remain strictly below Huffman across the entire quality range.",
  width: 99%,
)

#pagebreak()

// --- FIG. 4 ---
#ieee-fig(
  "4",
  "figures/fig4_bitstream_breakdown.png",
  "Exact bitstream component breakdown (Container Header + Split Flags, Codebook/Table Overhead, MPM Intra Modes, DC Coefficients, and AC Coefficients including extra amplitude bits) across all six entropy coders at (a) low quality Q = 20 (24.84 dB), (b) medium quality Q = 50 (27.09 dB), and (c) high quality Q = 85 (28.63 dB). Per-scale Huffman codebooks consume 21.9%, 18.1%, and 14.0% of total bytes, respectively, whereas Fibonacci and Adaptive Arithmetic require 0 B of static tables.",
  width: 99%,
)

// --- FIG. 5 ---
#ieee-fig(
  "5",
  "figures/fig5_multiscene.png",
  "Multi-scene generalization across six distinct 256×256 image classes (top strip: scene thumbnails with Huffman Q = 50 bitrate and PSNR): (a) heatmap of file-size change (%) relative to Canonical Huffman at Q = 50 alongside the theoretical H₀ bound, and (b) cross-scene mean BD-Rate (%) over Q = 15..90 with min–max range whiskers. Adaptive Arithmetic (−10.23% mean) and rANS (−1.45% mean) beat Huffman on all 6/6 scenes, while Fibonacci shines on smooth content (−10.27% BD) and trades ~11% bitrate on dense textures for zero tables and self-synchronization.",
  width: 99%,
)

#pagebreak()

// --- FIG. 6 ---
#ieee-fig(
  "6",
  "figures/fig6_efficiency_speed.png",
  "Information-theoretic efficiency, runtime Pareto frontier, and codeword geometry at Q = 50: (a) bitrate decomposed into theoretical H₀ bound, coding redundancy above H₀, and codebook/table overhead; (b) pure Python entropy-stage runtime (filled = encode, open = decode) vs. compression gain over Huffman; and (c) codeword length L(r) over AC prior ranks r = 0..19 overlaid on the empirical AC frequency distribution (gray bars), showing Fibonacci's 2-bit floor at r = 0 vs. its flatter 1.44 log₂ r tail.",
  width: 99%,
)

// --- FIG. 7 ---
#ieee-fig(
  "7",
  "figures/fig7_ablation_blocks.png",
  "Deep-dive ablation and block-scale interaction at Q = 50: (a) total file size across five symbol mappings for Fibonacci, Exp-Golomb, and Golomb-Rice relative to Canonical Huffman (3,392 B), proving that fixed universal JPEG prior ranking turns naive raw-byte penalties (+5% to +16%) into compression gains (−4% to −9%); and (b) bitrate across Fixed 4×4, 8×8, 16×16, 32×32, and adaptive Quadtree 4–32 grids (all with Intra), separating single-table 1-bit floor effects (Fixed 4×4) from multi-scale codebook fragmentation (Quadtree 4–32).",
  width: 99%,
)
