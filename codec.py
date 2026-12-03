import struct
import time
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from constants import (
    ALL_BLOCK_SIZES,
    CHROMINANCE_QTABLE,
    LUMINANCE_QTABLE,
    chroma_size_bounds,
    get_zigzag_indices,
    scale_qtable,
)
from color_and_dct import (
    downsample_420,
    get_dct_matrices,
    get_dst7_matrices,
    pad_to_multiple,
    rgb_to_ycbcr,
    upsample_420,
    ycbcr_to_rgb,
)
from entropy import (
    BitReader,
    CODER_ID_TO_KEY,
    CODER_META,
    CODER_ORDER,
    StreamStats,
    compute_blocks_shannon_bits,
    decode_channel_blocks,
    decode_symbol_list,
    encode_channel_blocks_with_stats,
    encode_split_flags,
    encode_symbol_list_with_stats,
    estimate_block_bits_batch,
    shannon_entropy_bits,
)
from predictors import (
    fill_causal_boundary_vec,
    get_linear_predictor_ops,
    get_mpm_candidates,
    mode_to_mpm_symbol,
    mpm_symbol_to_mode,
    predict_block_fast,
)

MAGIC = b"JQIP"
_HDR_FMT = "<4sHHHHBBBBBBB"  # inkluderer 1-byte coder_id
_HDR_SIZE = struct.calcsize(_HDR_FMT)


class EncodeCancelled(Exception):
    """Kastes når en pågående enkoding avbrytes øyeblikkelig ved bildebytte."""


@dataclass
class EntropyBreakdown:
    """Eksakt byte- og bit-fordeling i den ferdige JQIP-strømmen."""

    coder: str
    container_header_bytes: int
    split_flag_bytes: int
    mode_header_bytes: int
    mode_payload_bytes: int
    table_bytes: int
    dc_sym_bits: float
    dc_extra_bits: float
    ac_sym_bits: float
    ac_extra_bits: float
    n_dc_tokens: int
    n_ac_tokens: int
    n_mode_tokens: int
    total_bytes: int
    encode_ms: float
    decode_ms: float
    shannon_mpm_bits: float
    shannon_dc_sym_bits: float
    shannon_dc_extra_bits: float
    shannon_ac_sym_bits: float
    shannon_ac_extra_bits: float

    @property
    def dc_bytes(self) -> float:
        return (self.dc_sym_bits + self.dc_extra_bits) / 8.0

    @property
    def ac_bytes(self) -> float:
        return (self.ac_sym_bits + self.ac_extra_bits) / 8.0

    @property
    def all_table_bytes(self) -> int:
        return self.table_bytes + self.mode_header_bytes

    @property
    def shannon_entropy_symbol_bits(self) -> float:
        return self.shannon_mpm_bits + self.shannon_dc_sym_bits + self.shannon_ac_sym_bits

    @property
    def shannon_payload_bits(self) -> float:
        return (
            self.shannon_mpm_bits
            + self.shannon_dc_sym_bits
            + self.shannon_dc_extra_bits
            + self.shannon_ac_sym_bits
            + self.shannon_ac_extra_bits
        )

    @property
    def shannon_total_bytes(self) -> float:
        """Teoretisk minimum total filstørrelse ved 0.-ordens Shannon-entropi og 0 B kodebok."""
        return (
            self.container_header_bytes
            + self.split_flag_bytes
            + self.shannon_payload_bits / 8.0
        )


@dataclass
class QuantizedChannel:
    """Mellomrepresentasjon etter kvadtre-RDO, prediksjon, transform og kvantisering."""

    shape: tuple[int, int]
    min_bs: int
    max_bs: int
    allowed_sizes: tuple[int, ...]
    use_prediction: bool
    is_luma: bool
    split_flags: list[int]
    mpm_symbols: list[int]
    blocks_by_size: dict[int, np.ndarray]
    recon: np.ndarray
    residual_map: np.ndarray
    prediction_map: np.ndarray
    size_map: np.ndarray
    mode_map: np.ndarray | None
    leaf_records: list[tuple[int, int, int, int]]
    # Prekalkulert 0.-ordens Shannon-entropi
    shannon_mpm_bits: float
    shannon_dc_sym_bits: float
    shannon_dc_extra_bits: float
    shannon_ac_sym_bits: float
    shannon_ac_extra_bits: float


@dataclass
class QuantizedImage:
    """Komplett kvantisert bilde som kan entropikodes raskt med alle 6 kodere."""

    orig_rgb: np.ndarray
    orig_shape: tuple[int, int, int]
    pad_shape: tuple[int, int]
    quality: int
    y_min: int
    y_max: int
    c_min: int
    c_max: int
    use_prediction: bool
    y_ch: QuantizedChannel
    cb_ch: QuantizedChannel
    cr_ch: QuantizedChannel
    rgb_enc: np.ndarray
    mse: float
    psnr_db: float
    y_residual_energy: float
    y_residual_map: np.ndarray
    y_prediction_map: np.ndarray
    y_block_size_map: np.ndarray
    y_mode_map: np.ndarray | None
    y_size_area_pct: dict[int, float]
    y_mode_area_pct: dict[int, float]

    @property
    def shannon_total_bytes(self) -> float:
        channels = (self.y_ch, self.cb_ch, self.cr_ch)
        hdr = _HDR_SIZE + 3 * 4
        flags = 0
        bits = 0.0
        for ch in channels:
            hdr += 8 + 8 * len(ch.allowed_sizes)
            flags += (len(ch.split_flags) + 7) // 8
            bits += (
                ch.shannon_mpm_bits
                + ch.shannon_dc_sym_bits
                + ch.shannon_dc_extra_bits
                + ch.shannon_ac_sym_bits
                + ch.shannon_ac_extra_bits
            )
        return hdr + flags + bits / 8.0

    @property
    def shannon_bpp(self) -> float:
        h, w = self.orig_shape[:2]
        return (self.shannon_total_bytes * 8.0) / float(h * w)


@dataclass
class CompressionResult:
    name: str
    entropy_coder: str
    quality: int
    min_block_size: int
    max_block_size: int
    is_adaptive_blocks: bool
    use_prediction: bool
    original_shape: tuple[int, int, int]
    payload: bytes
    reconstructed: np.ndarray
    total_bytes: int
    total_bits: int
    bpp: float
    compression_ratio: float
    psnr_db: float
    mse: float
    y_residual_energy: float
    y_residual_map: np.ndarray
    y_prediction_map: np.ndarray
    y_block_size_map: np.ndarray
    y_mode_map: np.ndarray | None
    y_block_list: list[tuple[int, int, int, int]]
    y_size_area_pct: dict[int, float]
    y_mode_area_pct: dict[int, float]
    roundtrip_verified: bool
    breakdown: EntropyBreakdown


@lru_cache(maxsize=64)
def _get_fused_inv_mat(n: int, quality: int, is_luma: bool, use_dst: bool) -> np.ndarray:
    """
    Sammenslått (L, L)-matrise for n=4 og n=8 som i én matrise-vektor-operasjon gjør:
    dekvantisering (* q_zz) + un-zigzag + 2D invers transform.
    """
    base_q8 = LUMINANCE_QTABLE if is_luma else CHROMINANCE_QTABLE
    qn = scale_qtable(base_q8, quality, block_size=n)
    zz_idx, inv_zz_idx = get_zigzag_indices(n)
    q_zz = qn.ravel()[zz_idx]
    m_tr, mt_tr = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    L = n * n
    eye_2d = np.diag(q_zz)[:, inv_zz_idx].reshape(L, n, n)
    return np.ascontiguousarray(((mt_tr @ eye_2d) @ m_tr).reshape(L, L).T)


def _compute_channel_shannon(
    blocks_by_size: dict[int, np.ndarray],
    mpm_symbols: list[int],
    use_dc_dpcm: bool,
) -> tuple[float, float, float, float, float]:
    mpm_h0 = shannon_entropy_bits(mpm_symbols) if mpm_symbols else 0.0
    dc_h0 = dc_ex = ac_h0 = ac_ex = 0.0
    for arr in blocks_by_size.values():
        if len(arr) > 0:
            dh, de, ah, ae = compute_blocks_shannon_bits(arr, use_dc_dpcm=use_dc_dpcm)
            dc_h0 += dh
            dc_ex += de
            ac_h0 += ah
            ac_ex += ae
    return mpm_h0, dc_h0, dc_ex, ac_h0, ac_ex


def _quantize_channel_no_pred(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    is_luma: bool,
    need_maps: bool = True,
    cancel_event=None,
) -> QuantizedChannel:
    """Vektorisert kvadtre-kvantisering uten intra-prediksjon."""
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    q8 = scale_qtable(base_q8, quality, block_size=8)
    base_lambda = 0.134 * (float(np.mean(q8[:4, :4])) ** 2)

    shifted = channel - 128.0
    pred_map = np.full((h, w), 128.0, dtype=np.float64) if need_maps else np.empty((0, 0), dtype=np.float64)

    batch_data = {}
    for n in allowed_sizes:
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        m_tr, mt_tr = get_dct_matrices(n)
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        qn = scale_qtable(base_q8, quality, block_size=n)
        q_zz = np.ascontiguousarray(qn.ravel()[zz_idx])
        q_inv_zz = np.ascontiguousarray(1.0 / q_zz)

        bh, bw = h // n, w // n
        L = n * n
        blks = shifted.reshape(bh, n, bw, n).swapaxes(1, 2)
        coeffs = (m_tr @ blks) @ mt_tr
        t_zz = coeffs.reshape(bh * bw, L)[:, zz_idx]
        q_zz_all = np.rint(t_zz * q_inv_zz[None, :]).astype(np.int32)
        diff = t_zz - q_zz_all * q_zz[None, :]
        dist = np.einsum("ij,ij->i", diff, diff)
        bits = estimate_block_bits_batch(q_zz_all)
        costs = (dist + base_lambda * bits).reshape(bh, bw)
        batch_data[n] = (q_zz_all.reshape(bh, bw, L), costs, q_zz, inv_zz_idx, m_tr, mt_tr)

    if min_bs == max_bs:
        n = min_bs
        q_grid, _, q_zz, inv_zz_idx, m_tr, mt_tr = batch_data[n]
        bh, bw, L = q_grid.shape
        q_flat = np.ascontiguousarray(q_grid.reshape(bh * bw, L))
        deq_2d = (q_flat * q_zz[None, :])[:, inv_zz_idx].reshape(bh, bw, n, n)
        rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
        recon = np.ascontiguousarray(rec_blks.swapaxes(1, 2).reshape(h, w))
        size_map = np.full((h, w), n, dtype=np.uint8)
        leaf_records = [(by * n, bx * n, n, 0) for by in range(bh) for bx in range(bw)]
        blocks_by_size = {n: q_flat}
        mpm_h0, dc_h0, dc_ex, ac_h0, ac_ex = _compute_channel_shannon(blocks_by_size, [], use_dc_dpcm=True)
        return QuantizedChannel(
            shape=(h, w),
            min_bs=min_bs,
            max_bs=max_bs,
            allowed_sizes=allowed_sizes,
            use_prediction=False,
            is_luma=is_luma,
            split_flags=[],
            mpm_symbols=[],
            blocks_by_size=blocks_by_size,
            recon=recon,
            residual_map=shifted if need_maps else np.empty((0, 0), dtype=np.float64),
            prediction_map=pred_map,
            size_map=size_map,
            mode_map=None,
            leaf_records=leaf_records,
            shannon_mpm_bits=mpm_h0,
            shannon_dc_sym_bits=dc_h0,
            shannon_dc_extra_bits=dc_ex,
            shannon_ac_sym_bits=ac_h0,
            shannon_ac_extra_bits=ac_ex,
        )

    recon = np.zeros((h, w), dtype=np.float64)
    size_map = np.zeros((h, w), dtype=np.uint8)
    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    coords_by_size: dict[int, list[tuple[int, int]]] = {s: [] for s in allowed_sizes}
    leaf_records: list[tuple[int, int, int, int]] = []
    split_flags: list[int] = []

    def _dp(r: int, c: int, n: int):
        _, costs, *_ = batch_data[n]
        by, bx = r // n, c // n
        single_cost = float(costs[by, bx])
        if n == min_bs:
            return single_cost, [], [(r, c, n, by, bx)]

        keep_cost = single_cost + base_lambda
        half = n // 2
        c00, f00, l00 = _dp(r, c, half)
        c01, f01, l01 = _dp(r, c + half, half)
        c10, f10, l10 = _dp(r + half, c, half)
        c11, f11, l11 = _dp(r + half, c + half, half)
        split_cost = c00 + c01 + c10 + c11 + base_lambda

        if keep_cost <= split_cost:
            return keep_cost, [0], [(r, c, n, by, bx)]
        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    for r in range(0, h, max_bs):
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        for c in range(0, w, max_bs):
            _, nf, nl = _dp(r, c, max_bs)
            split_flags.extend(nf)
            for lr, lc, lsz, by, bx in nl:
                q_vec = batch_data[lsz][0][by, bx]
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(q_vec)
                coords_by_size[lsz].append((lr, lc))
                leaf_records.append((lr, lc, lsz, 0))

    blocks_by_size: dict[int, np.ndarray] = {}
    for s in allowed_sizes:
        blk_list = leaves_by_size[s]
        count = len(blk_list)
        if count > 0:
            arr = np.stack(blk_list, axis=0)
            _, _, q_zz, inv_zz_idx, m_tr, mt_tr = batch_data[s]
            deq_2d = (arr * q_zz[None, :])[:, inv_zz_idx].reshape(count, s, s)
            rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
            for idx_b, (lr, lc) in enumerate(coords_by_size[s]):
                recon[lr : lr + s, lc : lc + s] = rec_blks[idx_b]
            blocks_by_size[s] = arr
        else:
            blocks_by_size[s] = np.zeros((0, s * s), dtype=np.int32)

    mpm_h0, dc_h0, dc_ex, ac_h0, ac_ex = _compute_channel_shannon(blocks_by_size, [], use_dc_dpcm=True)
    return QuantizedChannel(
        shape=(h, w),
        min_bs=min_bs,
        max_bs=max_bs,
        allowed_sizes=allowed_sizes,
        use_prediction=False,
        is_luma=is_luma,
        split_flags=split_flags,
        mpm_symbols=[],
        blocks_by_size=blocks_by_size,
        recon=recon,
        residual_map=shifted if need_maps else np.empty((0, 0), dtype=np.float64),
        prediction_map=pred_map,
        size_map=size_map,
        mode_map=None,
        leaf_records=leaf_records,
        shannon_mpm_bits=mpm_h0,
        shannon_dc_sym_bits=dc_h0,
        shannon_dc_extra_bits=dc_ex,
        shannon_ac_sym_bits=ac_h0,
        shannon_ac_extra_bits=ac_ex,
    )


def _quantize_channel_quadtree_intra(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    is_luma: bool,
    need_maps: bool = True,
    cancel_event=None,
) -> QuantizedChannel:
    """
    Lukket-sløyfe RDO-kvadtre-kvantisering med skalatilpasset intra-prediksjon
    (8 moduser + MPM + [1,2,1]/4 referanseglatting for n>=16 + 4x4 DST-VII).
    """
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    q8 = scale_qtable(base_q8, quality, block_size=8)
    base_lambda = 0.134 * (float(np.mean(q8[:4, :4])) ** 2)
    min_leaf_cost = 5.95 * base_lambda

    pre = {}
    for n in allowed_sizes:
        use_dst = is_luma and (n == 4)
        m_tr, mt_tr = get_dst7_matrices(n) if use_dst else get_dct_matrices(n)
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        qn = scale_qtable(base_q8, quality, block_size=n)
        q_zz = np.ascontiguousarray(qn.ravel()[zz_idx])
        q_inv_zz = np.ascontiguousarray(1.0 / q_zz)
        p_flat, tp_mat, t_ones_zz = get_linear_predictor_ops(n, use_dst)
        inv_mat = _get_fused_inv_mat(n, quality, is_luma, use_dst) if n <= 8 else None

        bh, bw = h // n, w // n
        blks = channel.reshape(bh, n, bw, n).swapaxes(1, 2)
        x_t = (m_tr @ blks) @ mt_tr
        x_t_zz = np.ascontiguousarray(x_t.reshape(bh, bw, n * n)[:, :, zz_idx])
        b_buf = np.empty(3 * n + 1, dtype=np.float64)
        pre[n] = (q_zz, q_inv_zz, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat, t_ones_zz, inv_mat, x_t_zz, b_buf)

    recon = np.zeros((h, w), dtype=np.float64)
    avail = np.zeros((h, w), dtype=bool)
    mode_px = np.full((h, w), -1, dtype=np.int16)
    size_map = np.zeros((h, w), dtype=np.uint8)
    pred_map = np.full((h, w), 128.0, dtype=np.float64) if need_maps else np.empty((0, 0), dtype=np.float64)

    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    leaf_records: list[tuple[int, int, int, int]] = []
    split_flags: list[int] = []
    mpm_symbols: list[int] = []

    def _solve_node(r: int, c: int, n: int, budget: float):
        q_zz, q_inv_zz, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat, t_ones_zz, inv_mat, x_t_zz, b_buf = pre[n]
        has_top, has_left = fill_causal_boundary_vec(recon, avail, r, c, n, w, b_buf)
        x_zz = x_t_zz[r // n, c // n]
        L = n * n
        t_all = x_zz[None, :] - (tp_mat @ b_buf).reshape(8, L)

        dc_override = None
        if not (has_top and has_left):
            if has_top:
                dc_override = float(b_buf[n + 1 : 2 * n + 1].mean())
            elif has_left:
                dc_override = float(b_buf[:n].mean())
            else:
                dc_override = 128.0
            t_all[0] = x_zz - dc_override * t_ones_zz

        q_all = np.rint(t_all * q_inv_zz[None, :]).astype(np.int32)
        diff = t_all - q_all * q_zz[None, :]
        distortions = np.einsum("ij,ij->i", diff, diff)
        rates = estimate_block_bits_batch(q_all)

        m_top = int(mode_px[r - 1, c]) if (r > 0 and avail[r - 1, c]) else -1
        m_left = int(mode_px[r, c - 1]) if (c > 0 and avail[r, c - 1]) else -1
        if m_left >= 0:
            mpm0 = m_left
            mpm1 = m_top if (m_top >= 0 and m_top != mpm0) else (3 if mpm0 != 3 else 0)
        elif m_top >= 0:
            mpm0 = m_top
            mpm1 = 3 if mpm0 != 3 else 0
        else:
            mpm0, mpm1 = 3, 0

        costs = distortions + base_lambda * (rates + 3.55)
        costs[mpm0] -= base_lambda * 2.20
        costs[mpm1] -= base_lambda * 1.30

        best_mode = int(costs.argmin())
        single_cost = float(costs[best_mode])
        best_zz = q_all[best_mode]

        if best_mode == 0 and dc_override is not None:
            pred_best = dc_override
            pred_arr = np.full((n, n), dc_override, dtype=np.float64) if need_maps else None
        else:
            pred_best = (p_flat[best_mode] @ b_buf).reshape(n, n)
            pred_arr = pred_best

        if not best_zz.any():
            single_rec = np.clip(pred_best, 0.0, 255.0)
        elif inv_mat is not None:
            spatial = (inv_mat @ best_zz.astype(np.float64)).reshape(n, n)
            single_rec = np.clip(pred_best + spatial, 0.0, 255.0)
        else:
            deq_2d = (best_zz * q_zz)[inv_zz_idx].reshape(n, n)
            single_rec = np.clip(pred_best + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

        if n == min_bs:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return single_cost, [], [(r, c, n, best_mode, best_zz)]

        keep_cost = single_cost + base_lambda
        split_limit = keep_cost if keep_cost < budget else budget

        if 4.0 * min_leaf_cost + base_lambda >= split_limit:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        half = n // 2
        rem = split_limit - base_lambda
        c00, f00, l00 = _solve_node(r, c, half, rem - 3.0 * min_leaf_cost)
        if c00 + 3.0 * min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c01, f01, l01 = _solve_node(r, c + half, half, rem - c00 - 2.0 * min_leaf_cost)
        if c00 + c01 + 2.0 * min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c10, f10, l10 = _solve_node(r + half, c, half, rem - c00 - c01 - min_leaf_cost)
        if c00 + c01 + c10 + min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c11, f11, l11 = _solve_node(r + half, c + half, half, rem - c00 - c01 - c10)
        split_cost = c00 + c01 + c10 + c11 + base_lambda

        if keep_cost <= split_cost:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    inf = float("inf")
    for r in range(0, h, max_bs):
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        for c in range(0, w, max_bs):
            _, node_flags, node_leaves = _solve_node(r, c, max_bs, inf)
            split_flags.extend(node_flags)
            for lr, lc, lsz, lmode, lzz in node_leaves:
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(lzz)
                leaf_records.append((lr, lc, lsz, lmode))

    mpm_avail = np.zeros((h, w), dtype=bool)
    mpm_mode_px = np.full((h, w), -1, dtype=np.int16)
    for lr, lc, lsz, lmode in leaf_records:
        mpm0, mpm1 = get_mpm_candidates(mpm_mode_px, mpm_avail, lr, lc)
        mpm_symbols.append(mode_to_mpm_symbol(lmode, mpm0, mpm1))
        mpm_mode_px[lr : lr + lsz, lc : lc + lsz] = lmode
        mpm_avail[lr : lr + lsz, lc : lc + lsz] = True

    blocks_by_size: dict[int, np.ndarray] = {}
    for s in allowed_sizes:
        blk_list = leaves_by_size[s]
        blocks_by_size[s] = np.stack(blk_list, axis=0) if blk_list else np.zeros((0, s * s), dtype=np.int32)

    residual_map = (channel - pred_map) if need_maps else np.empty((0, 0), dtype=np.float64)
    mpm_h0, dc_h0, dc_ex, ac_h0, ac_ex = _compute_channel_shannon(blocks_by_size, mpm_symbols, use_dc_dpcm=False)

    return QuantizedChannel(
        shape=(h, w),
        min_bs=min_bs,
        max_bs=max_bs,
        allowed_sizes=allowed_sizes,
        use_prediction=True,
        is_luma=is_luma,
        split_flags=split_flags,
        mpm_symbols=mpm_symbols,
        blocks_by_size=blocks_by_size,
        recon=recon,
        residual_map=residual_map,
        prediction_map=pred_map,
        size_map=size_map,
        mode_map=mode_px.astype(np.uint8),
        leaf_records=leaf_records,
        shannon_mpm_bits=mpm_h0,
        shannon_dc_sym_bits=dc_h0,
        shannon_dc_extra_bits=dc_ex,
        shannon_ac_sym_bits=ac_h0,
        shannon_ac_extra_bits=ac_ex,
    )


def _pack_quantized_channel(
    ch: QuantizedChannel,
    coder: str,
) -> tuple[bytes, int, int, int, int, StreamStats, list[tuple[bytes, int, int]]]:
    """
    Entropikoder én ferdig kvantisert kanal.
    Returnerer (ch_bytes, hdr_bytes, flag_bytes_len, mode_hdr_len, mode_payload_len, stats, raw_streams).
    """
    flag_bytes = encode_split_flags(ch.split_flags)
    if ch.use_prediction:
        mode_bytes, mode_hdr = encode_symbol_list_with_stats(ch.mpm_symbols, coder=coder)
    else:
        mode_bytes, mode_hdr = b"", 0

    parts = [struct.pack("<II", len(flag_bytes), len(mode_bytes)), flag_bytes, mode_bytes]
    hdr_bytes = 8
    total_stats = StreamStats()
    use_dpcm = not ch.use_prediction
    raw_streams: list[tuple[bytes, int, int]] = []

    for s in ch.allowed_sizes:
        arr = ch.blocks_by_size[s]
        count = len(arr)
        if count > 0:
            c_bytes, st = encode_channel_blocks_with_stats(arr, use_dc_dpcm=use_dpcm, coder=coder)
            total_stats.add(st)
            raw_streams.append((c_bytes, count, s * s))
        else:
            c_bytes = b""
        parts.append(struct.pack("<II", count, len(c_bytes)))
        hdr_bytes += 8
        parts.append(c_bytes)

    return (
        b"".join(parts),
        hdr_bytes,
        len(flag_bytes),
        mode_hdr,
        len(mode_bytes) - mode_hdr,
        total_stats,
        raw_streams,
    )


def _decode_channel_quadtree(
    data: bytes,
    shape: tuple[int, int],
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    use_prediction: bool,
    is_luma: bool,
    coder: str,
) -> np.ndarray:
    """Bit-eksakt dekoding i kausal Z-rekkefølge for alle 6 entropikodere."""
    h, w = shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)

    flag_len, mode_len = struct.unpack_from("<II", data, 0)
    offset = 8
    flag_bytes = data[offset : offset + flag_len]
    offset += flag_len
    mode_bytes = data[offset : offset + mode_len]
    offset += mode_len

    leaf_layout: list[tuple[int, int, int]] = []
    reader = BitReader(flag_bytes, 0) if flag_len > 0 else None

    def _walk_tree(r: int, c: int, n: int):
        if n == min_bs:
            leaf_layout.append((r, c, n))
            return
        if reader.read_bit() == 0:
            leaf_layout.append((r, c, n))
        else:
            half = n // 2
            _walk_tree(r, c, half)
            _walk_tree(r, c + half, half)
            _walk_tree(r + half, c, half)
            _walk_tree(r + half, c + half, half)

    for r in range(0, h, max_bs):
        for c in range(0, w, max_bs):
            _walk_tree(r, c, max_bs)

    mpm_syms = decode_symbol_list(mode_bytes, len(leaf_layout), coder=coder) if use_prediction else []
    use_dpcm = not use_prediction

    decoded_by_size: dict[int, np.ndarray] = {}
    for s in allowed_sizes:
        count, c_len = struct.unpack_from("<II", data, offset)
        offset += 8
        c_bytes = data[offset : offset + c_len]
        offset += c_len
        decoded_by_size[s] = decode_channel_blocks(
            c_bytes, count, block_len=s * s, use_dc_dpcm=use_dpcm, coder=coder
        )

    if not use_prediction:
        recon = np.zeros((h, w), dtype=np.float64)
        coords_by_size: dict[int, list[tuple[int, int]]] = {s: [] for s in allowed_sizes}
        for lr, lc, lsz in leaf_layout:
            coords_by_size[lsz].append((lr, lc))
        for s in allowed_sizes:
            arr = decoded_by_size[s]
            count = len(arr)
            if count == 0:
                continue
            m_tr, mt_tr = get_dct_matrices(s)
            zz_idx, inv_zz_idx = get_zigzag_indices(s)
            q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
            deq_2d = (arr * q_zz[None, :])[:, inv_zz_idx].reshape(count, s, s)
            rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
            for idx_b, (lr, lc) in enumerate(coords_by_size[s]):
                recon[lr : lr + s, lc : lc + s] = rec_blks[idx_b]
        return recon

    dec_ops = {}
    for s in allowed_sizes:
        use_dst = is_luma and (s == 4)
        m_tr, mt_tr = get_dst7_matrices(s) if use_dst else get_dct_matrices(s)
        zz_idx, inv_zz_idx = get_zigzag_indices(s)
        q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
        p_flat, _, _ = get_linear_predictor_ops(s, use_dst)
        inv_mat = _get_fused_inv_mat(s, quality, is_luma, use_dst) if s <= 8 else None
        b_buf = np.empty(3 * s + 1, dtype=np.float64)
        dec_ops[s] = (q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf)

    recon = np.zeros((h, w), dtype=np.float64)
    avail = np.zeros((h, w), dtype=bool)
    mode_px = np.full((h, w), -1, dtype=np.int16)
    cursors = {s: 0 for s in allowed_sizes}

    for idx, (lr, lc, lsz) in enumerate(leaf_layout):
        q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf = dec_ops[lsz]
        zz_vec = decoded_by_size[lsz][cursors[lsz]]
        cursors[lsz] += 1

        mpm0, mpm1 = get_mpm_candidates(mode_px, avail, lr, lc)
        lmode = mpm_symbol_to_mode(mpm_syms[idx], mpm0, mpm1)
        has_top, has_left = fill_causal_boundary_vec(recon, avail, lr, lc, lsz, w, b_buf)
        pred = predict_block_fast(p_flat, b_buf, has_top, has_left, lmode, lsz)

        if not zz_vec.any():
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred, 0.0, 255.0)
        elif inv_mat is not None:
            spatial = (inv_mat @ zz_vec.astype(np.float64)).reshape(lsz, lsz)
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + spatial, 0.0, 255.0)
        else:
            deq_2d = (zz_vec * q_zz)[inv_zz_idx].reshape(lsz, lsz)
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

        mode_px[lr : lr + lsz, lc : lc + lsz] = lmode
        avail[lr : lr + lsz, lc : lc + lsz] = True

    return recon


def decode_payload(payload: bytes) -> np.ndarray:
    """Full dekoding fra binærformat (JQIP v2 med coder_id) tilbake til RGB uint8."""
    (
        magic,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        quality,
        y_min,
        y_max,
        c_min,
        c_max,
        pred_flag,
        coder_id,
    ) = struct.unpack_from(_HDR_FMT, payload, 0)
    if magic != MAGIC:
        raise ValueError("Ugyldig filheader for JQIP-strøm.")
    if coder_id not in CODER_ID_TO_KEY:
        raise ValueError(f"Ukjent entropikoder-ID i header: {coder_id}")
    coder = CODER_ID_TO_KEY[coder_id]
    offset = _HDR_SIZE
    use_pred = bool(pred_flag)

    specs = [
        ((pad_h, pad_w), LUMINANCE_QTABLE, y_min, y_max, True),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
    ]
    channels = []
    for shp, base_q, mn, mx, is_luma in specs:
        (ch_len,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        ch_bytes = payload[offset : offset + ch_len]
        offset += ch_len
        channels.append(
            _decode_channel_quadtree(ch_bytes, shp, base_q, quality, mn, mx, use_pred, is_luma, coder=coder)
        )

    rgb_pad = ycbcr_to_rgb(channels[0], upsample_420(channels[1]), upsample_420(channels[2]))
    return rgb_pad[:orig_h, :orig_w]


def compute_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def compute_bd_rate(
    ref_bpps: list[float],
    ref_psnrs: list[float],
    test_bpps: list[float],
    test_psnrs: list[float],
) -> float:
    """
    Bjøntegaard Delta Rate (BD-Rate, %): gjennomsnittlig prosentvis bitrate-endring
    ved identisk PSNR over overlappende kvalitetsintervall.
    Negativ verdi = bedre kompresjon (færre bit) enn referansen.
    """
    r_pts = sorted(
        [(p, b) for b, p in zip(ref_bpps, ref_psnrs) if np.isfinite(p) and b > 0],
        key=lambda x: x[0],
    )
    t_pts = sorted(
        [(p, b) for b, p in zip(test_bpps, test_psnrs) if np.isfinite(p) and b > 0],
        key=lambda x: x[0],
    )
    if len(r_pts) < 2 or len(t_pts) < 2:
        return 0.0

    # Dersom PSNR-verdiene er identiske (tapsfri bytte av entropikoder), integrer
    # log(b_test / b_ref) direkte over PSNR med trapesmetoden (eksakt og uten overshoot)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    if len(r_pts) == len(t_pts) and all(abs(a[0] - b[0]) < 1e-6 for a, b in zip(r_pts, t_pts)):
        ps = np.array([x[0] for x in r_pts], dtype=np.float64)
        log_ratio = np.log(
            np.array([x[1] for x in t_pts], dtype=np.float64)
            / np.array([x[1] for x in r_pts], dtype=np.float64)
        )
        span = ps[-1] - ps[0]
        if span <= 1e-9:
            return float((np.exp(np.mean(log_ratio)) - 1.0) * 100.0)
        avg_diff = float(trapz(log_ratio, ps) / span)
        return float((np.exp(avg_diff) - 1.0) * 100.0)

    def _dedup(pts):
        out_p, out_l = [], []
        for p, b in pts:
            if out_p and abs(p - out_p[-1]) < 1e-6:
                out_l[-1] = 0.5 * (out_l[-1] + np.log(b))
            else:
                out_p.append(p)
                out_l.append(np.log(b))
        return np.array(out_p, dtype=np.float64), np.array(out_l, dtype=np.float64)

    rp, rl = _dedup(r_pts)
    tp, tl = _dedup(t_pts)
    lo = max(rp[0], tp[0])
    hi = min(rp[-1], tp[-1])
    if hi <= lo + 1e-6:
        return float("nan")

    deg_r = min(3, len(rp) - 1)
    deg_t = min(3, len(tp) - 1)
    pr = np.polyfit(rp, rl, deg_r)
    pt = np.polyfit(tp, tl, deg_t)
    grid = np.linspace(lo, hi, 400)
    avg_diff = float(trapz(np.polyval(pt, grid) - np.polyval(pr, grid), grid) / (hi - lo))
    return float((np.exp(avg_diff) - 1.0) * 100.0)


def format_config_name(
    min_bs: int,
    max_bs: int,
    use_prediction: bool,
    entropy_coder: str = "huffman",
    include_coder: bool = False,
) -> str:
    if min_bs == max_bs:
        if min_bs == 8 and not use_prediction:
            base = "Baseline 8×8 (uten Intra)"
        else:
            base = f"Fast {min_bs}×{min_bs} (+ Intra)" if use_prediction else f"Fast {min_bs}×{min_bs} (uten Intra)"
    else:
        span = f"{min_bs}–{max_bs}"
        base = f"Kvadtre {span} (+ Intra)" if use_prediction else f"Kvadtre {span} (uten Intra)"
    if include_coder:
        return f"{base} · {CODER_META[entropy_coder]['short']}"
    return base


def extract_quantized_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_prediction: bool = True,
    need_maps: bool = True,
    cancel_event=None,
) -> QuantizedImage:
    """Kjører fargekonvertering, 4:2:0, kvadtre-RDO, prediksjon, transform og kvantisering én gang."""
    y_min = int(min_block_size)
    y_max = int(max_block_size)
    if y_min not in ALL_BLOCK_SIZES or y_max not in ALL_BLOCK_SIZES or y_min > y_max:
        raise ValueError(f"Ugyldig blokkstørrelsesintervall: {y_min}..{y_max}")

    c_min, c_max = chroma_size_bounds(y_min, y_max)
    pad_mult = max(y_max, 2 * c_max)

    orig_h, orig_w = rgb.shape[:2]
    padded = pad_to_multiple(rgb, pad_mult)
    pad_h, pad_w = padded.shape[:2]

    y, cb, cr = rgb_to_ycbcr(padded)
    cb_sub = downsample_420(cb)
    cr_sub = downsample_420(cr)

    if use_prediction:
        y_ch = _quantize_channel_quadtree_intra(
            y, LUMINANCE_QTABLE, quality, y_min, y_max, is_luma=True, need_maps=need_maps, cancel_event=cancel_event
        )
        cb_ch = _quantize_channel_quadtree_intra(
            cb_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, is_luma=False, need_maps=False, cancel_event=cancel_event
        )
        cr_ch = _quantize_channel_quadtree_intra(
            cr_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, is_luma=False, need_maps=False, cancel_event=cancel_event
        )
    else:
        y_ch = _quantize_channel_no_pred(
            y, LUMINANCE_QTABLE, quality, y_min, y_max, is_luma=True, need_maps=need_maps, cancel_event=cancel_event
        )
        cb_ch = _quantize_channel_no_pred(
            cb_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, is_luma=False, need_maps=False, cancel_event=cancel_event
        )
        cr_ch = _quantize_channel_no_pred(
            cr_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, is_luma=False, need_maps=False, cancel_event=cancel_event
        )

    rgb_enc = ycbcr_to_rgb(y_ch.recon, upsample_420(cb_ch.recon), upsample_420(cr_ch.recon))[:orig_h, :orig_w]
    mse, psnr = compute_metrics(rgb, rgb_enc)

    cropped_size_map = y_ch.size_map[:orig_h, :orig_w]
    cropped_mode_map = y_ch.mode_map[:orig_h, :orig_w] if y_ch.mode_map is not None else None
    if need_maps and y_ch.residual_map.size > 0:
        cropped_res = y_ch.residual_map[:orig_h, :orig_w]
        cropped_pred = y_ch.prediction_map[:orig_h, :orig_w]
        res_energy = float(np.mean(cropped_res * cropped_res))
    else:
        cropped_res = np.empty((0, 0), dtype=np.float64)
        cropped_pred = np.empty((0, 0), dtype=np.float64)
        res_energy = 0.0

    total_px = float(orig_h * orig_w)
    size_area_pct = {s: float(np.sum(cropped_size_map == s) * 100.0 / total_px) for s in ALL_BLOCK_SIZES}
    if cropped_mode_map is not None:
        mode_area_pct = {m: float(np.sum(cropped_mode_map == m) * 100.0 / total_px) for m in range(8)}
    else:
        mode_area_pct = {m: 0.0 for m in range(8)}

    return QuantizedImage(
        orig_rgb=rgb,
        orig_shape=rgb.shape,
        pad_shape=(pad_h, pad_w),
        quality=quality,
        y_min=y_min,
        y_max=y_max,
        c_min=c_min,
        c_max=c_max,
        use_prediction=use_prediction,
        y_ch=y_ch,
        cb_ch=cb_ch,
        cr_ch=cr_ch,
        rgb_enc=rgb_enc,
        mse=mse,
        psnr_db=psnr,
        y_residual_energy=res_energy,
        y_residual_map=cropped_res,
        y_prediction_map=cropped_pred,
        y_block_size_map=cropped_size_map,
        y_mode_map=cropped_mode_map,
        y_size_area_pct=size_area_pct,
        y_mode_area_pct=mode_area_pct,
    )


def encode_from_quantized(
    qimg: QuantizedImage,
    entropy_coder: str = "huffman",
    verify_roundtrip: bool = True,
    measure_decode_time: bool = True,
    timing_repeats: int = 1,
) -> CompressionResult:
    """
    Pakker et ferdig kvantisert bilde til en komplett JQIP-bytestrøm med valgt
    entropikoder, måler ren entropi-kode-/dekodetid, og verifiserer tapsfri roundtrip.
    """
    if entropy_coder not in CODER_META:
        raise ValueError(f"Ukjent entropikoder: {entropy_coder!r}. Gyldige: {CODER_ORDER}")
    channels = (qimg.y_ch, qimg.cb_ch, qimg.cr_ch)
    use_dpcm = not qimg.use_prediction

    reps = max(1, int(timing_repeats))
    t_enc0 = time.perf_counter()
    packed_last = None
    for _ in range(reps):
        packed_last = [_pack_quantized_channel(ch, entropy_coder) for ch in channels]
    encode_ms = (time.perf_counter() - t_enc0) * 1000.0 / reps

    container_hdr = _HDR_SIZE + 3 * 4
    flag_bytes_total = 0
    mode_hdr_total = 0
    mode_payload_total = 0
    agg_stats = StreamStats()
    all_raw_streams: list[tuple[bytes, int, int]] = []
    mode_streams: list[tuple[bytes, int]] = []

    orig_h, orig_w = qimg.orig_shape[:2]
    pad_h, pad_w = qimg.pad_shape
    header = struct.pack(
        _HDR_FMT,
        MAGIC,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        qimg.quality,
        qimg.y_min,
        qimg.y_max,
        qimg.c_min,
        qimg.c_max,
        int(qimg.use_prediction),
        CODER_META[entropy_coder]["id"],
    )
    parts = [header]
    for ch, (ch_b, hdr_b, fl_b, mh_b, mp_b, st, r_streams) in zip(channels, packed_last):
        parts.append(struct.pack("<I", len(ch_b)))
        parts.append(ch_b)
        container_hdr += hdr_b
        flag_bytes_total += fl_b
        mode_hdr_total += mh_b
        mode_payload_total += mp_b
        agg_stats.add(st)
        all_raw_streams.extend(r_streams)
        if ch.use_prediction and ch.mpm_symbols:
            m_len = mh_b + mp_b
            m_off = 8 + fl_b
            mode_streams.append((ch_b[m_off : m_off + m_len], len(ch.mpm_symbols)))
    payload = b"".join(parts)

    decode_ms = 0.0
    if measure_decode_time:
        t_dec0 = time.perf_counter()
        for _ in range(reps):
            for mb, mcnt in mode_streams:
                decode_symbol_list(mb, mcnt, coder=entropy_coder)
            for cb_raw, cnt, blen in all_raw_streams:
                decode_channel_blocks(cb_raw, cnt, block_len=blen, use_dc_dpcm=use_dpcm, coder=entropy_coder)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0 / reps

    if verify_roundtrip:
        rgb_dec = decode_payload(payload)
        verified = bool(np.array_equal(qimg.rgb_enc, rgb_dec))
    else:
        rgb_dec = qimg.rgb_enc
        verified = True

    total_bytes = len(payload)
    total_bits = total_bytes * 8
    raw_bytes = orig_h * orig_w * 3
    total_px = float(orig_h * orig_w)

    breakdown = EntropyBreakdown(
        coder=entropy_coder,
        container_header_bytes=container_hdr,
        split_flag_bytes=flag_bytes_total,
        mode_header_bytes=mode_hdr_total,
        mode_payload_bytes=mode_payload_total,
        table_bytes=agg_stats.table_bytes,
        dc_sym_bits=agg_stats.dc_sym_bits,
        dc_extra_bits=agg_stats.dc_extra_bits,
        ac_sym_bits=agg_stats.ac_sym_bits,
        ac_extra_bits=agg_stats.ac_extra_bits,
        n_dc_tokens=agg_stats.n_dc_tokens,
        n_ac_tokens=agg_stats.n_ac_tokens,
        n_mode_tokens=sum(len(c.mpm_symbols) for c in channels),
        total_bytes=total_bytes,
        encode_ms=encode_ms,
        decode_ms=decode_ms,
        shannon_mpm_bits=sum(c.shannon_mpm_bits for c in channels),
        shannon_dc_sym_bits=sum(c.shannon_dc_sym_bits for c in channels),
        shannon_dc_extra_bits=sum(c.shannon_dc_extra_bits for c in channels),
        shannon_ac_sym_bits=sum(c.shannon_ac_sym_bits for c in channels),
        shannon_ac_extra_bits=sum(c.shannon_ac_extra_bits for c in channels),
    )

    return CompressionResult(
        name=CODER_META[entropy_coder]["name"],
        entropy_coder=entropy_coder,
        quality=qimg.quality,
        min_block_size=qimg.y_min,
        max_block_size=qimg.y_max,
        is_adaptive_blocks=(qimg.y_min < qimg.y_max),
        use_prediction=qimg.use_prediction,
        original_shape=qimg.orig_shape,
        payload=payload,
        reconstructed=rgb_dec,
        total_bytes=total_bytes,
        total_bits=total_bits,
        bpp=total_bits / total_px,
        compression_ratio=raw_bytes / total_bytes,
        psnr_db=qimg.psnr_db,
        mse=qimg.mse,
        y_residual_energy=qimg.y_residual_energy,
        y_residual_map=qimg.y_residual_map,
        y_prediction_map=qimg.y_prediction_map,
        y_block_size_map=qimg.y_block_size_map,
        y_mode_map=qimg.y_mode_map,
        y_block_list=qimg.y_ch.leaf_records,
        y_size_area_pct=qimg.y_size_area_pct,
        y_mode_area_pct=qimg.y_mode_area_pct,
        roundtrip_verified=verified,
        breakdown=breakdown,
    )


def compress_all_entropy_coders(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_prediction: bool = True,
    coders: tuple[str, ...] = CODER_ORDER,
    verify_roundtrip: bool = True,
    measure_decode_time: bool = True,
    timing_repeats: int = 1,
    need_maps: bool = True,
    cancel_event=None,
) -> tuple[QuantizedImage, dict[str, CompressionResult]]:
    """Kvantiserer én gang og returnerer (QuantizedImage, {coder_key: CompressionResult})."""
    qimg = extract_quantized_image(
        rgb,
        quality=quality,
        min_block_size=min_block_size,
        max_block_size=max_block_size,
        use_prediction=use_prediction,
        need_maps=need_maps,
        cancel_event=cancel_event,
    )
    results = {}
    for coder in coders:
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        results[coder] = encode_from_quantized(
            qimg,
            entropy_coder=coder,
            verify_roundtrip=verify_roundtrip,
            measure_decode_time=measure_decode_time,
            timing_repeats=timing_repeats,
        )
    return qimg, results


def compress_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_prediction: bool = True,
    entropy_coder: str = "huffman",
    verify_roundtrip: bool = True,
    need_maps: bool = True,
    cancel_event=None,
) -> CompressionResult:
    """
    Komprimerer bilde med fast eller adaptivt kvadtre (4x4..32x32) med eller uten
    skalatilpasset intra-prediksjon og valgfri entropikoder.
    """
    qimg = extract_quantized_image(
        rgb,
        quality=quality,
        min_block_size=min_block_size,
        max_block_size=max_block_size,
        use_prediction=use_prediction,
        need_maps=need_maps,
        cancel_event=cancel_event,
    )
    return encode_from_quantized(
        qimg,
        entropy_coder=entropy_coder,
        verify_roundtrip=verify_roundtrip,
        measure_decode_time=verify_roundtrip,
        timing_repeats=1,
    )
