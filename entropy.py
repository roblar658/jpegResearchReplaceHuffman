import heapq
import math
import struct
from collections import Counter
from dataclasses import dataclass
import numpy as np

# =============================================================================
# Metadata og register for alle 6 entropikodere (Huffman + 5 erstatninger)
# =============================================================================

CODER_ORDER: tuple[str, ...] = (
    "huffman",
    "fibonacci",
    "exp_golomb",
    "golomb_rice",
    "arithmetic",
    "rans",
)

CODER_META: dict[str, dict] = {
    "huffman": {
        "id": 0,
        "name": "Kanonisk Huffman (ref)",
        "short": "Huffman",
        "family": "Prefiks (statisk)",
        "color": "#3b6291",
        "marker": "o",
        "linestyle": "-",
        "description": "Eksisterende per-strøm kanonisk Huffman-kodebok (JPEG-stil).",
    },
    "fibonacci": {
        "id": 1,
        "name": "Fibonacci (Zeckendorf)",
        "short": "Fibonacci",
        "family": "Universell prefiks",
        "color": "#d95f02",
        "marker": "s",
        "linestyle": "--",
        "description": "Orden-2 Zeckendorf-kode avsluttet med '11' (selvsynkroniserende, 0 B tabell).",
    },
    "exp_golomb": {
        "id": 2,
        "name": "Exp-Golomb (adaptiv k)",
        "short": "Exp-Golomb",
        "family": "Universell prefiks",
        "color": "#d49a00",
        "marker": "^",
        "linestyle": "-.",
        "description": "Eksponentiell Golomb-kode med optimal orden k per strøm (H.264/HEVC-stil).",
    },
    "golomb_rice": {
        "id": 3,
        "name": "Golomb-Rice (adaptiv k)",
        "short": "Golomb-Rice",
        "family": "Parametrisk prefiks",
        "color": "#b2182b",
        "marker": "v",
        "linestyle": ":",
        "description": "Begrenset Golomb-Rice-kode for Laplace-/geometriske residualer (JPEG-LS/FLAC).",
    },
    "arithmetic": {
        "id": 4,
        "name": "Adaptiv aritmetisk (m/ ESC)",
        "short": "Aritmetisk",
        "family": "Fraksjonell-bit (adaptiv)",
        "color": "#1b9e77",
        "marker": "D",
        "linestyle": "-",
        "description": "32-bit heltalls adaptiv aritmetisk koder med ESC (fraksjonelle bit, 0 B tabell).",
    },
    "rans": {
        "id": 5,
        "name": "rANS (Asymmetric Numeral Sys.)",
        "short": "rANS",
        "family": "Fraksjonell-bit (statisk)",
        "color": "#7570b3",
        "marker": "P",
        "linestyle": "--",
        "description": "24-bit Range ANS med dynamisk KL-optimal 8/10/12-bit tabell (JPEG XL/AV1/Zstd).",
    },
}

CODER_ID_TO_KEY: dict[int, str] = {meta["id"]: key for key, meta in CODER_META.items()}


@dataclass
class StreamStats:
    """Detaljert bit- og byte-regnskap for én kodet kanal-/blokkstørrelse-strøm."""

    total_bytes: int = 0
    table_bytes: int = 0
    dc_sym_bits: float = 0.0
    dc_extra_bits: float = 0.0
    ac_sym_bits: float = 0.0
    ac_extra_bits: float = 0.0
    n_dc_tokens: int = 0
    n_ac_tokens: int = 0

    def add(self, other: "StreamStats") -> None:
        self.total_bytes += other.total_bytes
        self.table_bytes += other.table_bytes
        self.dc_sym_bits += other.dc_sym_bits
        self.dc_extra_bits += other.dc_extra_bits
        self.ac_sym_bits += other.ac_sym_bits
        self.ac_extra_bits += other.ac_extra_bits
        self.n_dc_tokens += other.n_dc_tokens
        self.n_ac_tokens += other.n_ac_tokens


# =============================================================================
# Forhåndsberegnede oppslagstabeller for vektorisert RDO bit-estimering
# =============================================================================

_DC_COST_LUT = np.zeros(32769, dtype=np.float64)
_AC_COST_LUT = np.zeros(32769, dtype=np.float64)
_DC_COST_LUT[0] = 4.6  # 2.6 (DC) + 2.0 (EOB)
for _v in range(1, 32769):
    _bl = _v.bit_length()
    _DC_COST_LUT[_v] = 4.6 + _bl
    _AC_COST_LUT[_v] = 2.05 + 1.65 * _bl  # (2.5 - 0.45) + 1.65*cat

_POS_WEIGHTS = {
    L: np.arange(1, L, dtype=np.float64) * 0.45 for L in (16, 64, 256, 1024)
}


def estimate_block_bits_batch(q_zz_all: np.ndarray) -> np.ndarray:
    """
    Vektorisert bit-estimator for (K, L) kvantiserte zigzag-blokker.
    Utnytter den eksakte run-length-identiteten: sum(runs) = last_nz + 1 - nnz.
    """
    L = q_zz_all.shape[1]
    pos_w = _POS_WEIGHTS[L]
    abs_q = np.abs(q_zz_all)
    ac = abs_q[:, 1:]
    return (
        _DC_COST_LUT[abs_q[:, 0]]
        + _AC_COST_LUT[ac].sum(axis=1)
        + np.where(ac, pos_w, 0.0).max(axis=1)
    )


# =============================================================================
# BitWriter og BitReader
# =============================================================================

class BitWriter:
    """Pakker vilkårlige bitsekvenser til bytes (MSB-først)."""

    def __init__(self):
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self._acc = (self._acc << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._acc)
            self._acc = 0
            self._nbits = 0

    def write_bits(self, value: int, length: int) -> None:
        if length == 0:
            return
        self._acc = (self._acc << length) | (value & ((1 << length) - 1))
        self._nbits += length
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1

    def get_bytes(self) -> bytes:
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class BitReader:
    """Leser enkeltbiter og heltall fra en bytestrøm (MSB-først)."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._len = len(data)
        self._acc = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            if self._pos < self._len:
                self._acc = self._data[self._pos]
                self._pos += 1
            else:
                self._acc = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def read_bits(self, length: int) -> int:
        if length == 0:
            return 0
        while self._nbits < length:
            byte = self._data[self._pos] if self._pos < self._len else 0
            if self._pos < self._len:
                self._pos += 1
            self._acc = (self._acc << 8) | byte
            self._nbits += 8
        self._nbits -= length
        val = (self._acc >> self._nbits) & ((1 << length) - 1)
        self._acc &= (1 << self._nbits) - 1
        return val


# =============================================================================
# Universell fast JPEG AC (run, cat) prior-rangering (0 B header-overhead)
# =============================================================================

def _build_ac_prior_tables() -> tuple[list[int], list[int]]:
    """
    Bygger en bilde-uavhengig, teoretisk bijeksjon mellom JPEG AC-symboler (0..255)
    og rang 0..255 basert på geometrisk (run, cat)-prior (score = 2*cat + run),
    tilsvarende ITU-T T.81 Annex K.
    """
    scored: list[tuple[float, int, int, int]] = []
    # EOB (0x00) er alltid rang 0 i glisne intra-predikerte blokker
    scored.append((-1.0, 0, 0, 0x00))
    for run in range(16):
        for cat in range(1, 15):
            sym = (run << 4) | cat
            scored.append((2.0 * cat + float(run), run, cat, sym))
    # ZRL (0xF0, 16 påfølgende nuller) plasseres moderat høyt (som i Annex K)
    scored.append((11.5, 15, 0, 0xF0))
    used = {item[3] for item in scored}
    for sym in range(256):
        if sym not in used:
            scored.append((1000.0 + sym, 0, 0, sym))
    scored.sort()
    rank_to_sym = [item[3] for item in scored]
    sym_to_rank = [0] * 256
    for rank, sym in enumerate(rank_to_sym):
        sym_to_rank[sym] = rank
    return sym_to_rank, rank_to_sym


AC_SYM_TO_RANK, AC_RANK_TO_SYM = _build_ac_prior_tables()


def zigzag_encode_signed(v: int) -> int:
    """Bijeksjon Z -> N_0: 0->0, 1->1, -1->2, 2->3, -2->4, ..."""
    return (v << 1) - 1 if v > 0 else (-v) << 1


def zigzag_decode_signed(u: int) -> int:
    """Invers bijeksjon N_0 -> Z."""
    return (u + 1) >> 1 if (u & 1) else -(u >> 1)


def _signed_nonzero_to_uint(v: int) -> int:
    """Bijeksjon Z\\{0} -> N_0: 1->0, -1->1, 2->2, -2->3, ..."""
    return ((v - 1) << 1) if v > 0 else (((-v) - 1) << 1) | 1


def _uint_to_signed_nonzero(u: int) -> int:
    """Invers bijeksjon N_0 -> Z\\{0}."""
    mag = (u >> 1) + 1
    return -mag if (u & 1) else mag


# =============================================================================
# Felles tokenisering og teoretisk Shannon-entropi
# =============================================================================

def tokenize_blocks(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool = True,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """
    Konverterer (N, L) kvantiserte zigzag-blokker til JPEG DC/AC-tokens:
      (dc_vals, dc_cats, dc_extras, ac_syms, ac_cats, ac_extras).
    """
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return [], [], [], [], [], []
    block_len = int(zigzag_blocks.shape[1])
    last_ac_idx = block_len - 2
    rows = zigzag_blocks.tolist()

    dc_vals: list[int] = []
    dc_cats: list[int] = []
    dc_extras: list[int] = []
    ac_syms: list[int] = []
    ac_cats: list[int] = []
    ac_extras: list[int] = []

    dv_app = dc_vals.append
    dc_app = dc_cats.append
    de_app = dc_extras.append
    as_app = ac_syms.append
    ac_app = ac_cats.append
    ae_app = ac_extras.append

    prev_dc = 0
    for row in rows:
        raw_dc = row[0]
        if use_dc_dpcm:
            dc_val = raw_dc - prev_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767
            prev_dc += dc_val
        else:
            dc_val = raw_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767

        dv_app(dc_val)
        if dc_val == 0:
            dc_app(0)
            de_app(0)
        else:
            cat = (dc_val if dc_val > 0 else -dc_val).bit_length()
            extra = dc_val if dc_val > 0 else dc_val + (1 << cat) - 1
            dc_app(cat)
            de_app(extra)

        run = 0
        last_nz = -1
        for p in range(1, block_len):
            val = row[p]
            if val == 0:
                run += 1
                continue
            if val > 16383:
                val = 16383
            elif val < -16383:
                val = -16383
            while run >= 16:
                as_app(0xF0)
                ac_app(0)
                ae_app(0)
                run -= 16
            c_ac = (val if val > 0 else -val).bit_length()
            e_ac = val if val > 0 else val + (1 << c_ac) - 1
            as_app((run << 4) | c_ac)
            ac_app(c_ac)
            ae_app(e_ac)
            run = 0
            last_nz = p - 1

        if last_nz < last_ac_idx:
            as_app(0x00)
            ac_app(0)
            ae_app(0)

    return dc_vals, dc_cats, dc_extras, ac_syms, ac_cats, ac_extras


def shannon_entropy_bits(symbols: list[int]) -> float:
    """Eksakt 0.-ordens Shannon-entropi sum(-c_i * log2(c_i / N)) i antall bit."""
    n = len(symbols)
    if n <= 1:
        return 0.0
    counts = Counter(symbols)
    log2_n = math.log2(n)
    return sum(c * (log2_n - math.log2(c)) for c in counts.values())


def compute_blocks_shannon_bits(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool = True,
) -> tuple[float, float, float, float]:
    """Returnerer (dc_h0_bits, dc_extra_bits, ac_h0_bits, ac_extra_bits) for blokkmatrisen."""
    if len(zigzag_blocks) == 0:
        return 0.0, 0.0, 0.0, 0.0
    _, dc_cats, _, ac_syms, ac_cats, _ = tokenize_blocks(zigzag_blocks, use_dc_dpcm=use_dc_dpcm)
    return (
        shannon_entropy_bits(dc_cats),
        float(sum(dc_cats)),
        shannon_entropy_bits(ac_syms),
        float(sum(ac_cats)),
    )


# =============================================================================
# 0. Kanonisk Huffman (eksisterende baseline)
# =============================================================================

def build_canonical_huffman(freqs: Counter) -> dict[int, tuple[int, int]]:
    """Bygg kanonisk Huffman-kodebok: symbol -> (kode, bitlengde)."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        sym = next(iter(freqs))
        return {sym: (0, 1)}

    heap = []
    uid = 0
    for sym, freq in freqs.items():
        heapq.heappush(heap, (freq, uid, sym))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    lengths: dict[int, int] = {}

    def _walk(node, depth: int):
        if isinstance(node, int):
            lengths[node] = depth
        else:
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)

    _walk(heap[0][2], 0)

    sorted_syms = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in sorted_syms:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    return codebook


def _build_decode_tables(codebook: dict[int, tuple[int, int]]) -> tuple[list, dict]:
    """Bygger 8-bits hurtigoppslagstabell (kode <= 8 bit) + tre-fallback for lengre koder."""
    lut = [None] * 256
    root: dict = {}
    for sym, (code, length) in codebook.items():
        if length <= 8:
            pad = 8 - length
            base = code << pad
            entry = (sym, length)
            for suffix in range(1 << pad):
                lut[base | suffix] = entry
        node = root
        for shift in range(length - 1, -1, -1):
            bit = (code >> shift) & 1
            if shift == 0:
                node[bit] = sym
            else:
                node = node.setdefault(bit, {})
    return lut, root


def _serialize_codebook(codebook: dict[int, tuple[int, int]]) -> bytes:
    """Lagre kanonisk kodebok kompakt (symbol, bitlengde)."""
    out = bytearray(struct.pack("<H", len(codebook)))
    for sym, (_, length) in codebook.items():
        out.extend(struct.pack("<BB", sym, length))
    return bytes(out)


def _deserialize_codebook(data: bytes, offset: int) -> tuple[list, dict, int]:
    (count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    entries = []
    for _ in range(count):
        sym, length = struct.unpack_from("<BB", data, offset)
        offset += 2
        entries.append((sym, length))

    entries.sort(key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in entries:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    lut, tree = _build_decode_tables(codebook)
    return lut, tree, offset


def _encode_blocks_huffman(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    _, dc_cats, dc_extras, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    dc_freqs = Counter(dc_cats)
    ac_freqs = Counter(ac_syms)
    dc_book = build_canonical_huffman(dc_freqs)
    ac_book = build_canonical_huffman(ac_freqs)

    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0
    dc_sym_bits = 0
    dc_extra_bits = 0
    ac_sym_bits = 0
    ac_extra_bits = 0

    for b in range(n_blocks):
        dc_cat = dc_cats[b]
        dc_extra = dc_extras[b]
        code, clen = dc_book[dc_cat]
        acc = (acc << clen) | code
        nbits += clen
        dc_sym_bits += clen
        if dc_cat:
            acc = (acc << dc_cat) | dc_extra
            nbits += dc_cat
            dc_extra_bits += dc_cat
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            code, clen = ac_book[sym]
            acc = (acc << clen) | code
            nbits += clen
            ac_sym_bits += clen
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    header = _serialize_codebook(dc_book) + _serialize_codebook(ac_book)
    raw = header + bytes(buf)
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=len(header),
        dc_sym_bits=float(dc_sym_bits),
        dc_extra_bits=float(dc_extra_bits),
        ac_sym_bits=float(ac_sym_bits),
        ac_extra_bits=float(ac_extra_bits),
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_huffman(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    dc_lut, dc_tree, offset = _deserialize_codebook(data, 0)
    ac_lut, ac_tree, offset = _deserialize_codebook(data, offset)

    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = dc_lut[peek]
        if hit is not None:
            dc_cat, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
        else:
            node = dc_tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            dc_cat = node

        if dc_cat:
            while nbits < dc_cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= dc_cat
            bits = (acc >> nbits) & ((1 << dc_cat) - 1)
            acc &= (1 << nbits) - 1
            dc_val = bits if bits >= (1 << (dc_cat - 1)) else bits - ((1 << dc_cat) - 1)
        else:
            dc_val = 0

        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            while nbits < 8 and pos_byte < data_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
            hit = ac_lut[peek]
            if hit is not None:
                sym, clen = hit
                nbits -= clen
                acc &= (1 << nbits) - 1
            else:
                node = ac_tree
                while isinstance(node, dict):
                    if nbits == 0:
                        acc = data[pos_byte]
                        pos_byte += 1
                        nbits = 8
                    nbits -= 1
                    node = node[(acc >> nbits) & 1]
                    acc &= (1 << nbits) - 1
                sym = node

            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def _encode_symbols_huffman(symbols: list[int]) -> tuple[bytes, int]:
    freqs = Counter(symbols)
    book = build_canonical_huffman(freqs)
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        code, clen = book[s]
        acc = (acc << clen) | code
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    hdr = _serialize_codebook(book)
    return hdr + bytes(buf), len(hdr)


def _decode_symbols_huffman(data: bytes, count: int) -> list[int]:
    lut, tree, offset = _deserialize_codebook(data, 0)
    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0
    out = [0] * count

    for i in range(count):
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = lut[peek]
        if hit is not None:
            sym, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
            out[i] = sym
        else:
            node = tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            out[i] = node
    return out


# =============================================================================
# 1. Fibonacci-koding (orden-2 Zeckendorf-kode, terminert med '11')
# =============================================================================

_FIB_SEQ: list[int] = [1, 2]
while _FIB_SEQ[-1] <= 200_000:
    _FIB_SEQ.append(_FIB_SEQ[-1] + _FIB_SEQ[-2])
_FIB_TUPLE: tuple[int, ...] = tuple(_FIB_SEQ)


def fibonacci_encode_int(n: int) -> tuple[int, int]:
    """Returnerer (kode_msb_forst, bitlengde) for positivt heltall n >= 1."""
    if n < 1:
        raise ValueError(f"Fibonacci-kode krever n >= 1, fikk {n}")
    # Finn største Fibonacci-tall <= n
    k = 0
    fib = _FIB_TUPLE
    while fib[k + 1] <= n:
        k += 1
    rem = n
    # Bit i (0=F_1) skal sendes først (MSB-posisjon = k + 1 - i)
    length = k + 2
    code = 1  # Terminerende ekstra '1'-bit i LSB
    for i in range(k, -1, -1):
        fi = fib[i]
        if fi <= rem:
            rem -= fi
            code |= 1 << (length - 1 - i)
    return code, length


# Hurtig-LUT for n = 1..2048 (dekker 99.9%+ av DC/AC-verdier og alle AC-ranger 1..256)
_FIB_LUT_MAX = 2048
_FIB_CODE_LUT: list[tuple[int, int]] = [(0, 0)] + [
    fibonacci_encode_int(i) for i in range(1, _FIB_LUT_MAX + 1)
]

# 8-bits dekodings-LUT for Fibonacci-kodeord <= 8 bit (n = 1..33)
_FIB_DEC_LUT: list[tuple[int, int] | None] = [None] * 256
for _n in range(1, 35):
    _c, _l = _FIB_CODE_LUT[_n]
    if _l <= 8:
        _pad = 8 - _l
        _base = _c << _pad
        _ent = (_n, _l)
        for _sfx in range(1 << _pad):
            _FIB_DEC_LUT[_base | _sfx] = _ent


def fibonacci_code_length(n: int) -> int:
    """Bitlengde for Fibonacci-koden til positivt heltall n >= 1."""
    if n <= _FIB_LUT_MAX:
        return _FIB_CODE_LUT[n][1]
    return fibonacci_encode_int(n)[1]


def _encode_blocks_fibonacci(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    """
    Fibonacci-koding med 0 B kodebok-overhead:
      - DC: direkte ZigZag-kartlagt fortegnsverdi (u + 1)
      - AC: fast universell JPEG (run, cat) prior-rang (r + 1) + rå ekstra-bit
    """
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    dc_vals, _, _, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    lut = _FIB_CODE_LUT
    lut_max = _FIB_LUT_MAX
    sym_to_rank = AC_SYM_TO_RANK

    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0
    dc_bits = 0
    ac_sym_bits = 0
    ac_extra_bits = 0

    for b in range(n_blocks):
        v = dc_vals[b]
        n_dc = ((v << 1) if v > 0 else ((-v) << 1) + 1)  # zigzag(v) + 1
        code, clen = lut[n_dc] if n_dc <= lut_max else fibonacci_encode_int(n_dc)
        acc = (acc << clen) | code
        nbits += clen
        dc_bits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            code, clen = lut[sym_to_rank[sym] + 1]
            acc = (acc << clen) | code
            nbits += clen
            ac_sym_bits += clen
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    raw = bytes(buf)
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=0,
        dc_sym_bits=float(dc_bits),
        dc_extra_bits=0.0,
        ac_sym_bits=float(ac_sym_bits),
        ac_extra_bits=float(ac_extra_bits),
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_fibonacci(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    dec_lut = _FIB_DEC_LUT
    fib = _FIB_TUPLE
    rank_to_sym = AC_RANK_TO_SYM
    data_len = len(data)
    pos_byte = 0
    acc = 0
    nbits = 0

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        # Les DC via 8-bits LUT eller bit-for-bit fallback
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = dec_lut[peek]
        if hit is not None:
            n_dc, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
        else:
            val_f = 0
            idx_f = 0
            prev_bit = 0
            while True:
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                bit = (acc >> nbits) & 1
                acc &= (1 << nbits) - 1
                if bit:
                    if prev_bit:
                        break
                    val_f += fib[idx_f]
                    prev_bit = 1
                else:
                    prev_bit = 0
                idx_f += 1
            n_dc = val_f

        u_dc = n_dc - 1
        dc_val = (u_dc + 1) >> 1 if (u_dc & 1) else -(u_dc >> 1)
        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            while nbits < 8 and pos_byte < data_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
            hit = dec_lut[peek]
            if hit is not None:
                n_ac, clen = hit
                nbits -= clen
                acc &= (1 << nbits) - 1
            else:
                val_f = 0
                idx_f = 0
                prev_bit = 0
                while True:
                    if nbits == 0:
                        acc = data[pos_byte]
                        pos_byte += 1
                        nbits = 8
                    nbits -= 1
                    bit = (acc >> nbits) & 1
                    acc &= (1 << nbits) - 1
                    if bit:
                        if prev_bit:
                            break
                        val_f += fib[idx_f]
                        prev_bit = 1
                    else:
                        prev_bit = 0
                    idx_f += 1
                n_ac = val_f

            sym = rank_to_sym[n_ac - 1]
            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def _encode_symbols_fibonacci(symbols: list[int]) -> tuple[bytes, int]:
    lut = _FIB_CODE_LUT
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        n = s + 1
        code, clen = lut[n] if n <= _FIB_LUT_MAX else fibonacci_encode_int(n)
        acc = (acc << clen) | code
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf), 0


def _decode_symbols_fibonacci(data: bytes, count: int) -> list[int]:
    dec_lut = _FIB_DEC_LUT
    fib = _FIB_TUPLE
    data_len = len(data)
    pos_byte = 0
    acc = 0
    nbits = 0
    out = [0] * count
    for i in range(count):
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = dec_lut[peek]
        if hit is not None:
            n_val, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
        else:
            val_f = 0
            idx_f = 0
            prev_bit = 0
            while True:
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                bit = (acc >> nbits) & 1
                acc &= (1 << nbits) - 1
                if bit:
                    if prev_bit:
                        break
                    val_f += fib[idx_f]
                    prev_bit = 1
                else:
                    prev_bit = 0
                idx_f += 1
            n_val = val_f
        out[i] = n_val - 1
    return out


# =============================================================================
# 2. Eksponentiell Golomb (Exp-Golomb, adaptiv optimal orden k per strøm)
# =============================================================================

def exp_golomb_code_length(x: int, k: int) -> int:
    """Bitlengde for orden-k Exp-Golomb-kode av ikke-negativt heltall x >= 0."""
    b = (x + (1 << k)).bit_length()
    return (b << 1) - k - 1


def _best_exp_golomb_k(values: list[int], max_k: int = 7) -> int:
    if not values:
        return 0
    counts = Counter(values)
    best_k = 0
    best_bits = 1 << 60
    for k in range(max_k + 1):
        off = 1 << k
        sub = k + 1
        bits = sum(c * (((v + off).bit_length() << 1) - sub) for v, c in counts.items())
        if bits < best_bits:
            best_bits = bits
            best_k = k
    return best_k


def _encode_blocks_exp_golomb(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    dc_vals, _, _, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    sym_to_rank = AC_SYM_TO_RANK
    dc_u = [(v << 1) - 1 if v > 0 else (-v) << 1 for v in dc_vals]
    ac_r = [sym_to_rank[s] for s in ac_syms]

    k_dc = _best_exp_golomb_k(dc_u, max_k=7)
    k_ac = _best_exp_golomb_k(ac_r, max_k=6)
    off_dc = 1 << k_dc
    off_ac = 1 << k_ac
    sub_dc = k_dc + 1
    sub_ac = k_ac + 1

    buf = bytearray([(k_dc << 4) | k_ac])
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0
    dc_bits = 0
    ac_sym_bits = 0
    ac_extra_bits = 0

    for b in range(n_blocks):
        m = dc_u[b] + off_dc
        bl = m.bit_length()
        clen = (bl << 1) - sub_dc
        acc = (acc << clen) | m
        nbits += clen
        dc_bits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            r = ac_r[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            m_a = r + off_ac
            bl_a = m_a.bit_length()
            clen_a = (bl_a << 1) - sub_ac
            acc = (acc << clen_a) | m_a
            nbits += clen_a
            ac_sym_bits += clen_a
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    raw = bytes(buf)
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=1,
        dc_sym_bits=float(dc_bits),
        dc_extra_bits=0.0,
        ac_sym_bits=float(ac_sym_bits),
        ac_extra_bits=float(ac_extra_bits),
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_exp_golomb(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    hdr = data[0]
    k_dc = hdr >> 4
    k_ac = hdr & 0x0F
    off_dc = 1 << k_dc
    off_ac = 1 << k_ac
    rank_to_sym = AC_RANK_TO_SYM

    pos_byte = 1
    acc = 0
    nbits = 0
    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        z = 0
        while True:
            if nbits == 0:
                acc = data[pos_byte]
                pos_byte += 1
                nbits = 8
            nbits -= 1
            bit = (acc >> nbits) & 1
            acc &= (1 << nbits) - 1
            if bit:
                break
            z += 1
        rem_len = z + k_dc
        if rem_len:
            while nbits < rem_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= rem_len
            rem = (acc >> nbits) & ((1 << rem_len) - 1)
            acc &= (1 << nbits) - 1
            u_dc = ((1 << rem_len) | rem) - off_dc
        else:
            u_dc = 1 - off_dc

        dc_val = (u_dc + 1) >> 1 if (u_dc & 1) else -(u_dc >> 1)
        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            z = 0
            while True:
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                bit = (acc >> nbits) & 1
                acc &= (1 << nbits) - 1
                if bit:
                    break
                z += 1
            rem_len = z + k_ac
            if rem_len:
                while nbits < rem_len:
                    acc = (acc << 8) | data[pos_byte]
                    pos_byte += 1
                    nbits += 8
                nbits -= rem_len
                rem = (acc >> nbits) & ((1 << rem_len) - 1)
                acc &= (1 << nbits) - 1
                r = ((1 << rem_len) | rem) - off_ac
            else:
                r = 1 - off_ac

            sym = rank_to_sym[r]
            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def _encode_symbols_exp_golomb(symbols: list[int]) -> tuple[bytes, int]:
    k = _best_exp_golomb_k(symbols, max_k=3)
    off = 1 << k
    sub = k + 1
    buf = bytearray([k])
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        m = s + off
        clen = (m.bit_length() << 1) - sub
        acc = (acc << clen) | m
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf), 1


def _decode_symbols_exp_golomb(data: bytes, count: int) -> list[int]:
    k = data[0]
    off = 1 << k
    pos_byte = 1
    acc = 0
    nbits = 0
    out = [0] * count
    for i in range(count):
        z = 0
        while True:
            if nbits == 0:
                acc = data[pos_byte]
                pos_byte += 1
                nbits = 8
            nbits -= 1
            bit = (acc >> nbits) & 1
            acc &= (1 << nbits) - 1
            if bit:
                break
            z += 1
        rem_len = z + k
        if rem_len:
            while nbits < rem_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= rem_len
            rem = (acc >> nbits) & ((1 << rem_len) - 1)
            acc &= (1 << nbits) - 1
            out[i] = ((1 << rem_len) | rem) - off
        else:
            out[i] = 1 - off
    return out


# =============================================================================
# 3. Golomb-Rice (begrenset lengde JPEG-LS-stil, adaptiv optimal k per strøm)
# =============================================================================

_RICE_QMAX = 24


def golomb_rice_code_length(x: int, k: int, esc_bits: int = 8) -> int:
    """Bitlengde for begrenset Golomb-Rice-kode av x >= 0."""
    q = x >> k
    if q < _RICE_QMAX:
        return q + 1 + k
    return _RICE_QMAX + 1 + esc_bits


def _best_rice_k(values: list[int], max_k: int, esc_bits: int) -> int:
    if not values:
        return 0
    counts = Counter(values)
    best_k = 0
    best_bits = 1 << 60
    qmax = _RICE_QMAX
    esc_len = qmax + 1 + esc_bits
    for k in range(max_k + 1):
        base = 1 + k
        bits = 0
        for v, c in counts.items():
            q = v >> k
            bits += c * ((q + base) if q < qmax else esc_len)
        if bits < best_bits:
            best_bits = bits
            best_k = k
    return best_k


def _encode_blocks_golomb_rice(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    dc_vals, _, _, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    sym_to_rank = AC_SYM_TO_RANK
    dc_u = [(v << 1) - 1 if v > 0 else (-v) << 1 for v in dc_vals]
    ac_r = [sym_to_rank[s] for s in ac_syms]

    k_dc = _best_rice_k(dc_u, max_k=12, esc_bits=16)
    k_ac = _best_rice_k(ac_r, max_k=7, esc_bits=8)
    mask_dc = (1 << k_dc) - 1
    mask_ac = (1 << k_ac) - 1
    qmax = _RICE_QMAX

    buf = bytearray([(k_dc << 4) | k_ac])
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0
    dc_bits = 0
    ac_sym_bits = 0
    ac_extra_bits = 0

    for b in range(n_blocks):
        u = dc_u[b]
        q = u >> k_dc
        if q < qmax:
            clen = q + 1 + k_dc
            code = (1 << k_dc) | (u & mask_dc)
        else:
            clen = qmax + 1 + 16
            code = (1 << 16) | u
        acc = (acc << clen) | code
        nbits += clen
        dc_bits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            r = ac_r[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            qa = r >> k_ac
            if qa < qmax:
                clen_a = qa + 1 + k_ac
                code_a = (1 << k_ac) | (r & mask_ac)
            else:
                clen_a = qmax + 1 + 8
                code_a = (1 << 8) | r
            acc = (acc << clen_a) | code_a
            nbits += clen_a
            ac_sym_bits += clen_a
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    raw = bytes(buf)
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=1,
        dc_sym_bits=float(dc_bits),
        dc_extra_bits=0.0,
        ac_sym_bits=float(ac_sym_bits),
        ac_extra_bits=float(ac_extra_bits),
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_golomb_rice(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    hdr = data[0]
    k_dc = hdr >> 4
    k_ac = hdr & 0x0F
    qmax = _RICE_QMAX
    rank_to_sym = AC_RANK_TO_SYM

    pos_byte = 1
    acc = 0
    nbits = 0
    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        q = 0
        while True:
            if nbits == 0:
                acc = data[pos_byte]
                pos_byte += 1
                nbits = 8
            nbits -= 1
            bit = (acc >> nbits) & 1
            acc &= (1 << nbits) - 1
            if bit:
                break
            q += 1
        if q < qmax:
            if k_dc:
                while nbits < k_dc:
                    acc = (acc << 8) | data[pos_byte]
                    pos_byte += 1
                    nbits += 8
                nbits -= k_dc
                rem = (acc >> nbits) & ((1 << k_dc) - 1)
                acc &= (1 << nbits) - 1
                u_dc = (q << k_dc) | rem
            else:
                u_dc = q
        else:
            while nbits < 16:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= 16
            u_dc = (acc >> nbits) & 0xFFFF
            acc &= (1 << nbits) - 1

        dc_val = (u_dc + 1) >> 1 if (u_dc & 1) else -(u_dc >> 1)
        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            q = 0
            while True:
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                bit = (acc >> nbits) & 1
                acc &= (1 << nbits) - 1
                if bit:
                    break
                q += 1
            if q < qmax:
                if k_ac:
                    while nbits < k_ac:
                        acc = (acc << 8) | data[pos_byte]
                        pos_byte += 1
                        nbits += 8
                    nbits -= k_ac
                    rem = (acc >> nbits) & ((1 << k_ac) - 1)
                    acc &= (1 << nbits) - 1
                    r = (q << k_ac) | rem
                else:
                    r = q
            else:
                while nbits < 8:
                    acc = (acc << 8) | data[pos_byte]
                    pos_byte += 1
                    nbits += 8
                nbits -= 8
                r = (acc >> nbits) & 0xFF
                acc &= (1 << nbits) - 1

            sym = rank_to_sym[r]
            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def _encode_symbols_golomb_rice(symbols: list[int]) -> tuple[bytes, int]:
    k = _best_rice_k(symbols, max_k=3, esc_bits=3)
    mask = (1 << k) - 1
    qmax = _RICE_QMAX
    buf = bytearray([k])
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        q = s >> k
        if q < qmax:
            clen = q + 1 + k
            code = (1 << k) | (s & mask)
        else:
            clen = qmax + 1 + 3
            code = (1 << 3) | s
        acc = (acc << clen) | code
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf), 1


def _decode_symbols_golomb_rice(data: bytes, count: int) -> list[int]:
    k = data[0]
    qmax = _RICE_QMAX
    pos_byte = 1
    acc = 0
    nbits = 0
    out = [0] * count
    for i in range(count):
        q = 0
        while True:
            if nbits == 0:
                acc = data[pos_byte]
                pos_byte += 1
                nbits = 8
            nbits -= 1
            bit = (acc >> nbits) & 1
            acc &= (1 << nbits) - 1
            if bit:
                break
            q += 1
        if q < qmax:
            if k:
                while nbits < k:
                    acc = (acc << 8) | data[pos_byte]
                    pos_byte += 1
                    nbits += 8
                nbits -= k
                rem = (acc >> nbits) & ((1 << k) - 1)
                acc &= (1 << nbits) - 1
                out[i] = (q << k) | rem
            else:
                out[i] = q
        else:
            while nbits < 3:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= 3
            out[i] = (acc >> nbits) & 0x07
            acc &= (1 << nbits) - 1
    return out


# =============================================================================
# 4. Adaptiv 32-bit heltalls aritmetisk koder (Witten-Neal-Cleary m/ ESC)
# =============================================================================

_AC_FULL = 1 << 32
_AC_HALF = 1 << 31
_AC_Q1 = 1 << 30
_AC_Q3 = 3 << 30
_AC_MAX_TOTAL = 1 << 14


class _ArithmeticEncoder:
    def __init__(self):
        self.low = 0
        self.high = _AC_FULL - 1
        self.underflow = 0
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def _put_bit(self, bit: int) -> None:
        self._acc = (self._acc << 1) | bit
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._acc)
            self._acc = 0
            self._nbits = 0

    def _emit_follow(self, bit: int) -> None:
        self._put_bit(bit)
        inv = 1 - bit
        uf = self.underflow
        if uf:
            while uf >= 8:
                self._acc = (self._acc << 8) | (0xFF if inv else 0x00)
                self._buf.append((self._acc >> self._nbits) & 0xFF)
                self._acc &= (1 << self._nbits) - 1
                uf -= 8
            for _ in range(uf):
                self._put_bit(inv)
            self.underflow = 0

    def encode_interval(self, cum_lo: int, cum_hi: int, total: int) -> None:
        low = self.low
        rng = self.high - low + 1
        high = low + (rng * cum_hi) // total - 1
        low = low + (rng * cum_lo) // total
        half = _AC_HALF
        q1 = _AC_Q1
        q3 = _AC_Q3
        while True:
            if high < half:
                self._emit_follow(0)
            elif low >= half:
                self._emit_follow(1)
                low -= half
                high -= half
            elif low >= q1 and high < q3:
                self.underflow += 1
                low -= q1
                high -= q1
            else:
                break
            low <<= 1
            high = (high << 1) | 1
        self.low = low
        self.high = high

    def finish(self) -> bytes:
        self.underflow += 1
        if self.low < _AC_Q1:
            self._emit_follow(0)
        else:
            self._emit_follow(1)
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class _ArithmeticDecoder:
    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._len = len(data)
        self._acc = 0
        self._nbits = 0
        self.low = 0
        self.high = _AC_FULL - 1
        val = 0
        for _ in range(4):
            b = data[self._pos] if self._pos < self._len else 0
            if self._pos < self._len:
                self._pos += 1
            val = (val << 8) | b
        self.value = val

    def _read_bit(self) -> int:
        if self._nbits == 0:
            if self._pos < self._len:
                self._acc = self._data[self._pos]
                self._pos += 1
            else:
                self._acc = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def get_target(self, total: int) -> int:
        rng = self.high - self.low + 1
        return ((self.value - self.low + 1) * total - 1) // rng

    def advance(self, cum_lo: int, cum_hi: int, total: int) -> None:
        low = self.low
        rng = self.high - low + 1
        high = low + (rng * cum_hi) // total - 1
        low = low + (rng * cum_lo) // total
        val = self.value
        half = _AC_HALF
        q1 = _AC_Q1
        q3 = _AC_Q3
        while True:
            if high < half:
                pass
            elif low >= half:
                low -= half
                high -= half
                val -= half
            elif low >= q1 and high < q3:
                low -= q1
                high -= q1
                val -= q1
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            val = (val << 1) | self._read_bit()
        self.low = low
        self.high = high
        self.value = val


class _AdaptiveEscapeModel:
    """
    Adaptiv 0.-ordens sannsynlighetsmodell med Fenwick-tre (O(log A)) og
    zero-frequency escape (Method A): 0 bytes statisk kodebok-overhead!
    """

    def __init__(self, alphabet_size: int, step: int = 2):
        self.alpha = alphabet_size
        self.esc = alphabet_size
        self.n = alphabet_size + 1
        self.step = step
        # Minste toerpotens >= n for binær løfting
        p2 = 1
        while p2 < self.n:
            p2 <<= 1
        self._p2 = p2
        self.freq = [0] * self.n
        self.freq[self.esc] = 1
        self.bit = [0] * (p2 + 1)
        self._bit_add(self.esc, 1)
        self.total = 1
        self.unseen = alphabet_size
        self.seen = [False] * alphabet_size

    def _bit_add(self, idx: int, delta: int) -> None:
        i = idx + 1
        lim = self._p2
        bit = self.bit
        while i <= lim:
            bit[i] += delta
            i += i & -i

    def _prefix_sum(self, idx: int) -> int:
        """Sum av freq[0..idx-1]."""
        s = 0
        i = idx
        bit = self.bit
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    def _find_by_cum(self, target: int) -> tuple[int, int]:
        """Finn symbol s slik at cum[s] <= target < cum[s+1], returner (s, cum[s])."""
        pos = 0
        cum = 0
        step = self._p2 >> 1
        bit = self.bit
        while step > 0:
            nxt = pos + step
            if cum + bit[nxt] <= target:
                cum += bit[nxt]
                pos = nxt
            step >>= 1
        return pos, cum

    def _rescale(self) -> None:
        freq = self.freq
        total = 0
        for s in range(self.alpha):
            f = freq[s]
            if f > 0:
                nf = (f + 1) >> 1
                freq[s] = nf
                total += nf
        if self.unseen > 0:
            freq[self.esc] = max(1, (freq[self.esc] + 1) >> 1)
            total += freq[self.esc]
        else:
            freq[self.esc] = 0
        self.total = total
        # Bygg Fenwick-treet i O(p2)
        p2 = self._p2
        bit = [0] * (p2 + 1)
        for i in range(self.n):
            bit[i + 1] = freq[i]
        for i in range(1, p2 + 1):
            j = i + (i & -i)
            if j <= p2:
                bit[j] += bit[i]
        self.bit = bit

    def _increment(self, sym: int, delta: int) -> None:
        self.freq[sym] += delta
        self._bit_add(sym, delta)
        self.total += delta
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()

    def encode_symbol(self, enc: _ArithmeticEncoder, sym: int) -> float:
        """Koder symbol og returnerer informasjonsinnholdet (-log2 p) i bit."""
        f = self.freq[sym]
        tot = self.total
        if f > 0:
            lo = self._prefix_sum(sym)
            enc.encode_interval(lo, lo + f, tot)
            info = math.log2(tot / f)
            self._increment(sym, self.step)
            return info

        # Escape for nytt symbol
        f_esc = self.freq[self.esc]
        lo_esc = tot - f_esc  # esc er alltid siste indeks!
        enc.encode_interval(lo_esc, tot, tot)
        info = math.log2(tot / f_esc)

        # Uniform rang blant gjenstående usette symboler
        u_rank = 0
        seen = self.seen
        for i in range(sym):
            if not seen[i]:
                u_rank += 1
        unseen = self.unseen
        if unseen > 1:
            enc.encode_interval(u_rank, u_rank + 1, unseen)
            info += math.log2(unseen)

        seen[sym] = True
        self.unseen = unseen - 1
        self.freq[sym] = self.step
        self._bit_add(sym, self.step)
        self.total += self.step
        if self.unseen == 0:
            old_esc = self.freq[self.esc]
            self.freq[self.esc] = 0
            self._bit_add(self.esc, -old_esc)
            self.total -= old_esc
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()
        return info

    def decode_symbol(self, dec: _ArithmeticDecoder) -> int:
        tot = self.total
        target = dec.get_target(tot)
        sym, lo = self._find_by_cum(target)
        f = self.freq[sym]
        dec.advance(lo, lo + f, tot)
        if sym != self.esc:
            self._increment(sym, self.step)
            return sym

        unseen = self.unseen
        if unseen > 1:
            u_rank = dec.get_target(unseen)
            dec.advance(u_rank, u_rank + 1, unseen)
        else:
            u_rank = 0

        seen = self.seen
        cnt = 0
        actual = 0
        for i in range(self.alpha):
            if not seen[i]:
                if cnt == u_rank:
                    actual = i
                    break
                cnt += 1

        seen[actual] = True
        self.unseen = unseen - 1
        self.freq[actual] = self.step
        self._bit_add(actual, self.step)
        self.total += self.step
        if self.unseen == 0:
            old_esc = self.freq[self.esc]
            self.freq[self.esc] = 0
            self._bit_add(self.esc, -old_esc)
            self.total -= old_esc
        if self.total >= _AC_MAX_TOTAL:
            self._rescale()
        return actual


def _encode_blocks_arithmetic(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    _, dc_cats, dc_extras, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    enc = _ArithmeticEncoder()
    dc_model = _AdaptiveEscapeModel(16, step=2)
    ac_model = _AdaptiveEscapeModel(226, step=2)  # Kun de 226 gyldige JPEG AC-symbolene!
    sym_to_rank = AC_SYM_TO_RANK

    ac_idx = 0
    dc_sym_bits = 0.0
    dc_extra_bits = 0.0
    ac_sym_bits = 0.0
    ac_extra_bits = 0.0

    for b in range(n_blocks):
        dc_cat = dc_cats[b]
        dc_sym_bits += dc_model.encode_symbol(enc, dc_cat)
        if dc_cat:
            ex = dc_extras[b]
            enc.encode_interval(ex, ex + 1, 1 << dc_cat)
            dc_extra_bits += dc_cat

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            ac_sym_bits += ac_model.encode_symbol(enc, sym_to_rank[sym])
            if sym == 0x00:
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                enc.encode_interval(e_ac, e_ac + 1, 1 << c_ac)
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1

    raw = enc.finish()
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=0,
        dc_sym_bits=dc_sym_bits,
        dc_extra_bits=dc_extra_bits,
        ac_sym_bits=ac_sym_bits,
        ac_extra_bits=ac_extra_bits,
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_arithmetic(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    dec = _ArithmeticDecoder(data, 0)
    dc_model = _AdaptiveEscapeModel(16, step=2)
    ac_model = _AdaptiveEscapeModel(226, step=2)
    rank_to_sym = AC_RANK_TO_SYM

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        dc_cat = dc_model.decode_symbol(dec)
        if dc_cat:
            span = 1 << dc_cat
            bits = dec.get_target(span)
            dec.advance(bits, bits + 1, span)
            dc_val = bits if bits >= (span >> 1) else bits - (span - 1)
        else:
            dc_val = 0

        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            sym = rank_to_sym[ac_model.decode_symbol(dec)]
            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            span = 1 << cat
            bits = dec.get_target(span)
            dec.advance(bits, bits + 1, span)
            pos += run
            row[pos] = bits if bits >= (span >> 1) else bits - (span - 1)
            pos += 1

    return blocks


def _encode_symbols_arithmetic(symbols: list[int]) -> tuple[bytes, int]:
    enc = _ArithmeticEncoder()
    model = _AdaptiveEscapeModel(8, step=2)
    for s in symbols:
        model.encode_symbol(enc, s)
    return enc.finish(), 0


def _decode_symbols_arithmetic(data: bytes, count: int) -> list[int]:
    dec = _ArithmeticDecoder(data, 0)
    model = _AdaptiveEscapeModel(8, step=2)
    return [model.decode_symbol(dec) for _ in range(count)]


# =============================================================================
# 5. rANS (Asymmetric Numeral Systems — 24-bit byte-renormalisert Range ANS)
#    Velger dynamisk tabellpresisjon prob_bits i {8, 10, 12} (som Zstd/JPEG XL)
#    for å minimere sum av tabell-overhead og KL-divergens per strøm.
# =============================================================================

_RANS_L = 1 << 15  # 32,768 -> tilstand alltid i [2^15, 2^23), lagres på kun 3 bytes!
_RANS_PB_CHOICES = (8, 10, 12)


def _quantize_rans_freqs(counts: Counter, prob_bits: int) -> tuple[list[int], list[int]]:
    """
    KL-optimal kvantisering av empiriske frekvenser til sum == (1 << prob_bits),
    med garanti freq[i] >= 1 for alle observerte symboler.
    """
    if not counts:
        return [], []
    m_scale = 1 << prob_bits
    syms = sorted(counts.keys())
    k = len(syms)
    if k == 1:
        return syms, [m_scale]

    raw_c = [counts[s] for s in syms]
    tot = sum(raw_c)
    scale = m_scale / tot
    freqs = [max(1, int(round(c * scale))) for c in raw_c]
    diff = m_scale - sum(freqs)

    if diff > 0:
        heap = [(-raw_c[i] * math.log((freqs[i] + 1) / freqs[i]), i) for i in range(k)]
        heapq.heapify(heap)
        for _ in range(diff):
            _, i = heapq.heappop(heap)
            freqs[i] += 1
            heapq.heappush(heap, (-raw_c[i] * math.log((freqs[i] + 1) / freqs[i]), i))
    elif diff < 0:
        heap = [
            (raw_c[i] * math.log(freqs[i] / (freqs[i] - 1)), i)
            for i in range(k)
            if freqs[i] > 1
        ]
        heapq.heapify(heap)
        for _ in range(-diff):
            _, i = heapq.heappop(heap)
            freqs[i] -= 1
            if freqs[i] > 1:
                heapq.heappush(heap, (raw_c[i] * math.log(freqs[i] / (freqs[i] - 1)), i))

    return syms, freqs


def _write_varint_pos(out: bytearray, freq: int) -> None:
    """Kompakt 1- eller 2-bytes koding av freq i [1, 4096]."""
    v = freq - 1
    if v < 128:
        out.append(v)
    else:
        out.append((v & 0x7F) | 0x80)
        out.append(v >> 7)


def _read_varint_pos(data: bytes, offset: int) -> tuple[int, int]:
    b0 = data[offset]
    offset += 1
    if b0 < 128:
        return b0 + 1, offset
    b1 = data[offset]
    offset += 1
    return ((b1 << 7) | (b0 & 0x7F)) + 1, offset


def _serialize_rans_table(syms: list[int], freqs: list[int], prob_bits: int) -> bytes:
    k = len(syms)
    if k == 0:
        return b"\x00"
    if k == 1:
        return bytes((0x01, syms[0]))
    pb_code = _RANS_PB_CHOICES.index(prob_bits)
    out = bytearray()
    if k <= 32:
        out.append((pb_code << 4) | 0x02)
        out.append(k)
        out.extend(syms)
    else:
        out.append((pb_code << 4) | 0x03)
        mask = bytearray(32)
        for s in syms:
            mask[s >> 3] |= 1 << (s & 7)
        out.extend(mask)
    if prob_bits == 8:
        for f in freqs[:-1]:
            out.append(f - 1)
    else:
        for f in freqs[:-1]:
            _write_varint_pos(out, f)
    return bytes(out)


def _choose_best_rans_table(counts: Counter) -> tuple[list[int], list[int], int, bytes]:
    """Velger optimal prob_bits i {8, 10, 12} som minimerer tabell + kodet bitlengde."""
    if not counts:
        return [], [], 8, b"\x00"
    if len(counts) == 1:
        sym = next(iter(counts))
        return [sym], [256], 8, bytes((0x01, sym))

    k = len(counts)
    best = None
    best_cost = float("inf")
    for pb in _RANS_PB_CHOICES:
        if k > (1 << pb):
            continue
        syms, freqs = _quantize_rans_freqs(counts, pb)
        hdr = _serialize_rans_table(syms, freqs, pb)
        pb_f = float(pb)
        payload_bits = sum(counts[s] * (pb_f - math.log2(f)) for s, f in zip(syms, freqs))
        cost = len(hdr) * 8.0 + payload_bits
        if cost < best_cost:
            best_cost = cost
            best = (syms, freqs, pb, hdr)
    return best


def _deserialize_rans_table(
    data: bytes, offset: int
) -> tuple[int, int, int, list[int], list[int], list[int], int]:
    """
    Returnerer (single_sym_or_neg1, prob_bits, mask, freq_by_sym, start_by_sym, slot_to_sym, new_offset).
    """
    tag = data[offset]
    offset += 1
    mode = tag & 0x0F
    if mode == 0x00:
        return -1, 8, 0, [], [], [], offset
    if mode == 0x01:
        sym = data[offset]
        return sym, 8, 0, [], [], [], offset + 1
    pb_code = tag >> 4
    prob_bits = _RANS_PB_CHOICES[pb_code]
    m_scale = 1 << prob_bits
    if mode == 0x02:
        k = data[offset]
        offset += 1
        syms = list(data[offset : offset + k])
        offset += k
    elif mode == 0x03:
        mask_b = data[offset : offset + 32]
        offset += 32
        syms = []
        for bi in range(32):
            mv = mask_b[bi]
            if mv:
                base = bi << 3
                for bit in range(8):
                    if mv & (1 << bit):
                        syms.append(base | bit)
        k = len(syms)
    else:
        raise ValueError(f"Ugyldig rANS-tabellmodus: {mode}")

    freqs = [0] * k
    acc_sum = 0
    if prob_bits == 8:
        for i in range(k - 1):
            f = data[offset] + 1
            offset += 1
            freqs[i] = f
            acc_sum += f
    else:
        for i in range(k - 1):
            f, offset = _read_varint_pos(data, offset)
            freqs[i] = f
            acc_sum += f
    freqs[k - 1] = m_scale - acc_sum

    freq_by_sym = [0] * 256
    start_by_sym = [0] * 256
    slot_to_sym = [0] * m_scale
    cum = 0
    for s, f in zip(syms, freqs):
        freq_by_sym[s] = f
        start_by_sym[s] = cum
        slot_to_sym[cum : cum + f] = [s] * f
        cum += f
    return -1, prob_bits, m_scale - 1, freq_by_sym, start_by_sym, slot_to_sym, offset


def _encode_blocks_rans(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool,
) -> tuple[bytes, StreamStats]:
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b"", StreamStats()
    block_len = int(zigzag_blocks.shape[1])
    _, dc_cats, dc_extras, ac_syms, ac_cats, ac_extras = tokenize_blocks(zigzag_blocks, use_dc_dpcm)

    dc_syms_tbl, dc_freqs_tbl, dc_pb, dc_hdr = _choose_best_rans_table(Counter(dc_cats))
    ac_syms_tbl, ac_freqs_tbl, ac_pb, ac_hdr = _choose_best_rans_table(Counter(ac_syms))

    dc_single = len(dc_syms_tbl) <= 1
    ac_single = len(ac_syms_tbl) <= 1
    dc_xshift = 23 - dc_pb
    ac_xshift = 23 - ac_pb

    dc_map: dict[int, tuple[int, int]] = {}
    cum = 0
    for s, f in zip(dc_syms_tbl, dc_freqs_tbl):
        dc_map[s] = (f, cum)
        cum += f

    ac_map: dict[int, tuple[int, int]] = {}
    cum = 0
    for s, f in zip(ac_syms_tbl, ac_freqs_tbl):
        ac_map[s] = (f, cum)
        cum += f

    # Operasjoner: kind=0 (DC-tabell), kind=-1 (AC-tabell), kind>0 (rå uniform ekstra-bit)
    ops: list[tuple[int, int, int]] = []
    ops_app = ops.append
    ac_idx = 0
    dc_sym_bits = 0.0
    dc_extra_bits = 0.0
    ac_sym_bits = 0.0
    ac_extra_bits = 0.0
    dc_pb_f = float(dc_pb)
    ac_pb_f = float(ac_pb)

    for b in range(n_blocks):
        dc_cat = dc_cats[b]
        if not dc_single:
            f, st = dc_map[dc_cat]
            ops_app((0, f, st))
            dc_sym_bits += dc_pb_f - math.log2(f)
        if dc_cat:
            ops_app((dc_cat, 0, dc_extras[b]))
            dc_extra_bits += dc_cat

        coeff_pos = 1
        while coeff_pos < block_len:
            sym = ac_syms[ac_idx]
            c_ac = ac_cats[ac_idx]
            e_ac = ac_extras[ac_idx]
            ac_idx += 1
            if not ac_single:
                f, st = ac_map[sym]
                ops_app((-1, f, st))
                ac_sym_bits += ac_pb_f - math.log2(f)
            if sym == 0x00:
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                ops_app((c_ac, 0, e_ac))
                ac_extra_bits += c_ac
                coeff_pos += (sym >> 4) + 1

    hdr = dc_hdr + ac_hdr
    if not ops:
        stats = StreamStats(
            total_bytes=len(hdr),
            table_bytes=len(hdr),
            n_dc_tokens=n_blocks,
            n_ac_tokens=len(ac_syms),
        )
        return hdr, stats

    x = _RANS_L
    out = bytearray()
    out_app = out.append

    for kind, f, st in reversed(ops):
        if kind == -1:
            x_max = f << ac_xshift
            while x >= x_max:
                out_app(x & 0xFF)
                x >>= 8
            x = ((x // f) << ac_pb) + (x % f) + st
        elif kind == 0:
            x_max = f << dc_xshift
            while x >= x_max:
                out_app(x & 0xFF)
                x >>= 8
            x = ((x // f) << dc_pb) + (x % f) + st
        else:
            x_max = 1 << (23 - kind)
            while x >= x_max:
                out_app(x & 0xFF)
                x >>= 8
            x = (x << kind) | st

    out.reverse()
    state_bytes = bytes((x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF))
    raw = hdr + state_bytes + bytes(out)
    stats = StreamStats(
        total_bytes=len(raw),
        table_bytes=len(hdr),
        dc_sym_bits=dc_sym_bits,
        dc_extra_bits=dc_extra_bits,
        ac_sym_bits=ac_sym_bits,
        ac_extra_bits=ac_extra_bits,
        n_dc_tokens=n_blocks,
        n_ac_tokens=len(ac_syms),
    )
    return raw, stats


def _decode_blocks_rans(
    data: bytes,
    num_blocks: int,
    block_len: int,
    use_dc_dpcm: bool,
) -> np.ndarray:
    dc_single, dc_pb, dc_mask, dc_freq, dc_start, dc_slot, offset = _deserialize_rans_table(data, 0)
    ac_single, ac_pb, ac_mask, ac_freq, ac_start, ac_slot, offset = _deserialize_rans_table(data, offset)

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    if offset >= len(data):
        return blocks

    x = data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)
    pos_byte = offset + 3
    data_len = len(data)
    rans_l = _RANS_L
    prev_dc = 0

    for b in range(num_blocks):
        if dc_single >= 0:
            dc_cat = dc_single
        else:
            slot = x & dc_mask
            dc_cat = dc_slot[slot]
            x = dc_freq[dc_cat] * (x >> dc_pb) + slot - dc_start[dc_cat]
            while x < rans_l and pos_byte < data_len:
                x = (x << 8) | data[pos_byte]
                pos_byte += 1

        if dc_cat:
            cmask = (1 << dc_cat) - 1
            bits = x & cmask
            x >>= dc_cat
            while x < rans_l and pos_byte < data_len:
                x = (x << 8) | data[pos_byte]
                pos_byte += 1
            dc_val = bits if bits >= (1 << (dc_cat - 1)) else bits - cmask
        else:
            dc_val = 0

        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        pos = 1
        row = blocks[b]
        while pos < block_len:
            if ac_single >= 0:
                sym = ac_single
            else:
                slot = x & ac_mask
                sym = ac_slot[slot]
                x = ac_freq[sym] * (x >> ac_pb) + slot - ac_start[sym]
                while x < rans_l and pos_byte < data_len:
                    x = (x << 8) | data[pos_byte]
                    pos_byte += 1

            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            cmask = (1 << cat) - 1
            bits = x & cmask
            x >>= cat
            while x < rans_l and pos_byte < data_len:
                x = (x << 8) | data[pos_byte]
                pos_byte += 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - cmask
            pos += 1

    return blocks


def _encode_symbols_rans(symbols: list[int]) -> tuple[bytes, int]:
    syms_tbl, freqs_tbl, pb, hdr = _choose_best_rans_table(Counter(symbols))
    if len(syms_tbl) <= 1:
        return hdr, len(hdr)

    sym_map: dict[int, tuple[int, int]] = {}
    cum = 0
    for s, f in zip(syms_tbl, freqs_tbl):
        sym_map[s] = (f, cum)
        cum += f

    x = _RANS_L
    out = bytearray()
    out_app = out.append
    xshift = 23 - pb

    for s in reversed(symbols):
        f, st = sym_map[s]
        x_max = f << xshift
        while x >= x_max:
            out_app(x & 0xFF)
            x >>= 8
        x = ((x // f) << pb) + (x % f) + st

    out.reverse()
    state_bytes = bytes((x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF))
    return hdr + state_bytes + bytes(out), len(hdr)


def _decode_symbols_rans(data: bytes, count: int) -> list[int]:
    single, pb, mask, freq, start, slot_tbl, offset = _deserialize_rans_table(data, 0)
    if single >= 0:
        return [single] * count
    x = data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)
    pos_byte = offset + 3
    data_len = len(data)
    rans_l = _RANS_L
    out = [0] * count
    for i in range(count):
        slot = x & mask
        sym = slot_tbl[slot]
        x = freq[sym] * (x >> pb) + slot - start[sym]
        while x < rans_l and pos_byte < data_len:
            x = (x << 8) | data[pos_byte]
            pos_byte += 1
        out[i] = sym
    return out


# =============================================================================
# Offentlig API (bakoverkompatibel med standard coder="huffman")
# =============================================================================

_BLOCK_ENCODERS = {
    "huffman": _encode_blocks_huffman,
    "fibonacci": _encode_blocks_fibonacci,
    "exp_golomb": _encode_blocks_exp_golomb,
    "golomb_rice": _encode_blocks_golomb_rice,
    "arithmetic": _encode_blocks_arithmetic,
    "rans": _encode_blocks_rans,
}

_BLOCK_DECODERS = {
    "huffman": _decode_blocks_huffman,
    "fibonacci": _decode_blocks_fibonacci,
    "exp_golomb": _decode_blocks_exp_golomb,
    "golomb_rice": _decode_blocks_golomb_rice,
    "arithmetic": _decode_blocks_arithmetic,
    "rans": _decode_blocks_rans,
}

_SYM_ENCODERS = {
    "huffman": _encode_symbols_huffman,
    "fibonacci": _encode_symbols_fibonacci,
    "exp_golomb": _encode_symbols_exp_golomb,
    "golomb_rice": _encode_symbols_golomb_rice,
    "arithmetic": _encode_symbols_arithmetic,
    "rans": _encode_symbols_rans,
}

_SYM_DECODERS = {
    "huffman": _decode_symbols_huffman,
    "fibonacci": _decode_symbols_fibonacci,
    "exp_golomb": _decode_symbols_exp_golomb,
    "golomb_rice": _decode_symbols_golomb_rice,
    "arithmetic": _decode_symbols_arithmetic,
    "rans": _decode_symbols_rans,
}


def encode_channel_blocks_with_stats(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool = True,
    coder: str = "huffman",
) -> tuple[bytes, StreamStats]:
    """Koder (N, L) zigzag-blokker med valgt entropikoder og returnerer (bytes, StreamStats)."""
    if len(zigzag_blocks) == 0:
        return b"", StreamStats()
    if coder not in _BLOCK_ENCODERS:
        raise ValueError(f"Ukjent entropikoder: {coder!r}. Gyldige: {CODER_ORDER}")
    return _BLOCK_ENCODERS[coder](zigzag_blocks, use_dc_dpcm)


def encode_channel_blocks(
    zigzag_blocks: np.ndarray,
    use_dc_dpcm: bool = True,
    coder: str = "huffman",
) -> bytes:
    """Koder (N, L) kvantiserte zigzag-blokker til komplett bytestrøm med valgt entropikoder."""
    raw, _ = encode_channel_blocks_with_stats(zigzag_blocks, use_dc_dpcm=use_dc_dpcm, coder=coder)
    return raw


def decode_channel_blocks(
    data: bytes,
    num_blocks: int,
    block_len: int = 64,
    use_dc_dpcm: bool = True,
    coder: str = "huffman",
) -> np.ndarray:
    """Bit-eksakt dekoding av bytestrømmen tilbake til (N, L) zigzag-blokker."""
    if num_blocks == 0:
        return np.zeros((0, block_len), dtype=np.int32)
    if coder not in _BLOCK_DECODERS:
        raise ValueError(f"Ukjent entropikoder: {coder!r}. Gyldige: {CODER_ORDER}")
    return _BLOCK_DECODERS[coder](data, num_blocks, block_len, use_dc_dpcm)


def encode_split_flags(flags: list[int]) -> bytes:
    """Pakker kvadtre-splittflagg (0=behold blokk, 1=splitt i 4) kompakt som 1 bit per node."""
    if not flags:
        return b""
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for f in flags:
        acc = (acc << 1) | (1 if f else 0)
        nbits += 1
        if nbits == 8:
            buf_append(acc)
            acc = 0
            nbits = 0
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


def encode_symbol_list_with_stats(symbols: list[int], coder: str = "huffman") -> tuple[bytes, int]:
    """Koder MPM-modussymboler (0..7) og returnerer (bytes, header_bytes)."""
    if not symbols:
        return b"", 0
    if coder not in _SYM_ENCODERS:
        raise ValueError(f"Ukjent entropikoder: {coder!r}. Gyldige: {CODER_ORDER}")
    return _SYM_ENCODERS[coder](symbols)


def encode_symbol_list(symbols: list[int], coder: str = "huffman") -> bytes:
    """Koder MPM-modussymboler (0..7) for alle løvblokker i kvadtreet."""
    raw, _ = encode_symbol_list_with_stats(symbols, coder=coder)
    return raw


def decode_symbol_list(data: bytes, count: int, coder: str = "huffman") -> list[int]:
    """Dekoder MPM-modussymboler (0..7) med valgt entropikoder."""
    if count == 0 or not data:
        return []
    if coder not in _SYM_DECODERS:
        raise ValueError(f"Ukjent entropikoder: {coder!r}. Gyldige: {CODER_ORDER}")
    return _SYM_DECODERS[coder](data, count)


# =============================================================================
# Ablasjon: ulike symbolkartlegginger for universelle koder (Fib, EG, Rice)
# =============================================================================

def measure_universal_mapping_bytes(
    zigzag_blocks: np.ndarray,
    coder: str,
    mapping: str,
    use_dc_dpcm: bool = False,
) -> tuple[int, int]:
    """
    Beregner eksakt bytestørrelse (total_bytes, table_bytes) for ulike
    symbolkartlegginger på Fibonacci, Exp-Golomb og Golomb-Rice:
      - 'raw_byte'    : naiv rå JPEG (run<<4)|cat byte direkte (0 B tabell)
      - 'run_level'   : direkte (run+1, level) uten ZRL eller ekstra-bit (0 B tabell)
      - 'cat_extra'   : DC som cat+ekstra + AC fast JPEG prior-rang (0 B tabell)
      - 'fixed_prior' : DC direkte ZigZag + AC fast JPEG prior-rang (standard, 0 B tabell)
      - 'freq_ranked' : DC direkte ZigZag + AC adaptivt sortert etter frekvens (+ tabell)
    """
    if len(zigzag_blocks) == 0:
        return 0, 0
    if coder not in ("fibonacci", "exp_golomb", "golomb_rice"):
        raise ValueError("Ablasjon gjelder universelle koder: fibonacci, exp_golomb, golomb_rice")

    dc_vals, dc_cats, _, ac_syms, ac_cats, _ = tokenize_blocks(zigzag_blocks, use_dc_dpcm)
    dc_u = [zigzag_encode_signed(v) for v in dc_vals]

    def _cost_seq(vals: list[int], max_k: int, esc_bits: int) -> tuple[int, int]:
        """Returnerer (payload_bits, param_bytes)."""
        if not vals:
            return 0, 0
        if coder == "fibonacci":
            return sum(fibonacci_code_length(v + 1) for v in vals), 0
        if coder == "exp_golomb":
            k = _best_exp_golomb_k(vals, max_k=max_k)
            return sum(exp_golomb_code_length(v, k) for v in vals), 1
        k = _best_rice_k(vals, max_k=max_k, esc_bits=esc_bits)
        return sum(golomb_rice_code_length(v, k, esc_bits=esc_bits) for v in vals), 1

    table_bytes = 0
    if mapping == "raw_byte":
        dc_bits, p_dc = _cost_seq(dc_u, max_k=12 if coder == "golomb_rice" else 7, esc_bits=16)
        ac_bits, p_ac = _cost_seq(ac_syms, max_k=7 if coder == "golomb_rice" else 6, esc_bits=8)
        extra_bits = sum(ac_cats)
        table_bytes = 1 if (p_dc or p_ac) else 0
    elif mapping == "cat_extra":
        dc_bits, p_dc = _cost_seq(dc_cats, max_k=4 if coder == "golomb_rice" else 3, esc_bits=4)
        ac_r = [AC_SYM_TO_RANK[s] for s in ac_syms]
        ac_bits, p_ac = _cost_seq(ac_r, max_k=7 if coder == "golomb_rice" else 6, esc_bits=8)
        extra_bits = sum(dc_cats) + sum(ac_cats)
        table_bytes = 1 if (p_dc or p_ac) else 0
    elif mapping == "fixed_prior":
        dc_bits, p_dc = _cost_seq(dc_u, max_k=12 if coder == "golomb_rice" else 7, esc_bits=16)
        ac_r = [AC_SYM_TO_RANK[s] for s in ac_syms]
        ac_bits, p_ac = _cost_seq(ac_r, max_k=7 if coder == "golomb_rice" else 6, esc_bits=8)
        extra_bits = sum(ac_cats)
        table_bytes = 1 if (p_dc or p_ac) else 0
    elif mapping == "freq_ranked":
        dc_bits, p_dc = _cost_seq(dc_u, max_k=12 if coder == "golomb_rice" else 7, esc_bits=16)
        freq_order = [s for s, _ in Counter(ac_syms).most_common()]
        rank_map = {s: i for i, s in enumerate(freq_order)}
        ac_r = [rank_map[s] for s in ac_syms]
        ac_bits, p_ac = _cost_seq(ac_r, max_k=7 if coder == "golomb_rice" else 6, esc_bits=8)
        extra_bits = sum(ac_cats)
        # Kompakt permutasjonstabell: 1 byte antall + K bytes symbolrekkefølge
        table_bytes = (1 + len(freq_order)) + (1 if (p_dc or p_ac) else 0)
    elif mapping == "run_level":
        dc_bits, p_dc = _cost_seq(dc_u, max_k=12 if coder == "golomb_rice" else 7, esc_bits=16)
        block_len = int(zigzag_blocks.shape[1])
        last_ac_idx = block_len - 2
        runs: list[int] = []
        levels: list[int] = []
        for row in zigzag_blocks.tolist():
            run = 0
            last_nz = -1
            for p in range(1, block_len):
                val = row[p]
                if val == 0:
                    run += 1
                    continue
                if val > 16383:
                    val = 16383
                elif val < -16383:
                    val = -16383
                runs.append(run + 1)
                levels.append(_signed_nonzero_to_uint(val))
                run = 0
                last_nz = p - 1
            if last_nz < last_ac_idx:
                runs.append(0)  # EOB
        r_bits, p_r = _cost_seq(runs, max_k=9 if coder == "golomb_rice" else 6, esc_bits=10)
        l_bits, p_l = _cost_seq(levels, max_k=11 if coder == "golomb_rice" else 7, esc_bits=15)
        ac_bits = r_bits + l_bits
        extra_bits = 0
        table_bytes = 2 if (p_dc or p_r or p_l) else 0
    else:
        raise ValueError(f"Ukjent mapping: {mapping!r}")

    payload_bytes = (dc_bits + ac_bits + extra_bits + 7) // 8
    return table_bytes + payload_bytes, table_bytes
