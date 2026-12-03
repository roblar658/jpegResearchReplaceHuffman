"""Grundig verifisering av tapsfri roundtrip for alle 6 entropikodere."""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from codec import compress_all_entropy_coders, compress_image, decode_payload
from entropy import (
    AC_RANK_TO_SYM,
    AC_SYM_TO_RANK,
    CODER_ORDER,
    decode_channel_blocks,
    decode_symbol_list,
    encode_channel_blocks,
    encode_symbol_list,
    fibonacci_encode_int,
    measure_universal_mapping_bytes,
)
from test_images import generate_multiscene_suite, generate_synthetic_test_image


def test_bijections_and_fibonacci() -> None:
    assert len(set(AC_SYM_TO_RANK)) == 256
    assert len(set(AC_RANK_TO_SYM)) == 256
    for s in range(256):
        assert AC_RANK_TO_SYM[AC_SYM_TO_RANK[s]] == s

    # Sjekk kjente Zeckendorf / Fibonacci-kodeord
    expected = {
        1: (0b11, 2),
        2: (0b011, 3),
        3: (0b0011, 4),
        4: (0b1011, 4),
        5: (0b00011, 5),
        6: (0b10011, 5),
        7: (0b01011, 5),
        8: (0b000011, 6),
    }
    for n, exp in expected.items():
        got = fibonacci_encode_int(n)
        assert got == exp, f"Fib({n}) forventet {exp}, fikk {got}"

    # Ingen intern '11' før de to siste bitene for n = 1..5000
    for n in range(1, 5001):
        code, length = fibonacci_encode_int(n)
        bits = format(code, f"0{length}b")
        assert bits.endswith("11"), f"Fib({n}) slutter ikke med 11: {bits}"
        assert "11" not in bits[:-1], f"Fib({n}) har tidlig 11: {bits}"
    print("[OK] AC-prior bijeksjon og Fibonacci-kodeord (1..5000)")


def test_symbol_lists() -> None:
    rng = np.random.default_rng(123)
    cases = [
        [0],
        [7],
        [0] * 100,
        [3] * 17,
        list(range(8)),
        list(range(8)) * 25,
        rng.choice(8, size=500, p=[0.6, 0.2, 0.08, 0.04, 0.03, 0.02, 0.02, 0.01]).tolist(),
        rng.integers(0, 8, size=1024).tolist(),
    ]
    for coder in CODER_ORDER:
        for idx, syms in enumerate(cases):
            enc = encode_symbol_list(syms, coder=coder)
            dec = decode_symbol_list(enc, len(syms), coder=coder)
            assert dec == syms, f"Symbol-list feil for {coder} case {idx}"
    print(f"[OK] Symbol-lister (MPM 0..7) for alle {len(CODER_ORDER)} kodere")


def test_block_edge_cases() -> None:
    rng = np.random.default_rng(999)
    edge_arrays = [
        # Tom
        np.zeros((0, 64), dtype=np.int32),
        # Enkel all-null 4x4, 8x8, 16x16, 32x32
        np.zeros((1, 16), dtype=np.int32),
        np.zeros((5, 64), dtype=np.int32),
        np.zeros((3, 256), dtype=np.int32),
        np.zeros((2, 1024), dtype=np.int32),
        # Kun DC (samme kategori på alle blokker -> single-symbol DC-tabell m/ ekstra-bit!)
        np.array([[5] + [0] * 63, [-6] + [0] * 63, [7] + [0] * 63], dtype=np.int32),
        # Ekstreme DC- og AC-amplituder (±32767 DC, ±16383 AC)
        np.array(
            [
                [32767, 16383, -16383] + [0] * 60 + [1],
                [-32767, -16383, 16383] + [0] * 59 + [-1, 16383],
            ],
            dtype=np.int32,
        ),
        # Lange null-løp (ZRL-kjeder) i 32x32 blokker, inkl. siste posisjon != 0
        np.array(
            [
                [0] * 1023 + [-1],
                [12] + [0] * 500 + [42] + [0] * 522,
                [-12] + [0] * 16 + [1] + [0] * 32 + [-2] + [0] * 973,
            ],
            dtype=np.int32,
        ),
        # Helt tette 4x4 og 8x8 blokker uten EOB
        rng.integers(-50, 51, size=(12, 16), dtype=np.int32),
        rng.integers(-12, 13, size=(10, 64), dtype=np.int32),
        # Glisne realistiske Laplace-blokker
        (rng.laplace(0.0, 2.5, size=(40, 64)) * (rng.random((40, 64)) < 0.25)).astype(np.int32),
        # Stor 16x16-batch for å trigge adaptiv reskalering i aritmetisk koder
        (rng.laplace(0.0, 4.0, size=(200, 256)) * (rng.random((200, 256)) < 0.35)).astype(np.int32),
    ]
    # Unngå ekstrem DPCM-overflow i tilfellet [32767, -32767] når use_dc_dpcm=True
    for coder in CODER_ORDER:
        for use_dpcm in (False, True):
            for idx, arr in enumerate(edge_arrays):
                if use_dpcm and idx == 6:
                    # 32767 - (-32767) = 65534 > 32767 clamping-grense
                    test_arr = arr.copy()
                    test_arr[:, 0] = [10000, -10000]
                else:
                    test_arr = arr
                raw = encode_channel_blocks(test_arr, use_dc_dpcm=use_dpcm, coder=coder)
                dec = decode_channel_blocks(raw, len(test_arr), block_len=test_arr.shape[1], use_dc_dpcm=use_dpcm, coder=coder)
                assert np.array_equal(test_arr, dec), (
                    f"Blokk-feil for {coder}, dpcm={use_dpcm}, case={idx}, shape={test_arr.shape}"
                )
    print(f"[OK] Blokk-kanttilfeller (tom, nuller, ZRL, ±32767/±16383, reskalering) for alle {len(CODER_ORDER)} kodere")


def test_full_image_roundtrips() -> None:
    synth = generate_synthetic_test_image(256)
    for q in (1, 15, 50, 85, 98):
        _, res = compress_all_entropy_coders(synth, quality=q, min_block_size=4, max_block_size=32, use_prediction=True)
        ref_rec = res["huffman"].reconstructed
        for coder, r in res.items():
            assert r.roundtrip_verified, f"Roundtrip feilet for {coder} ved Q={q}"
            assert np.array_equal(r.reconstructed, ref_rec), f"Rekonstruert bilde avviker for {coder} ved Q={q}"
            # Også verifiser direkte via decode_payload
            dec2 = decode_payload(r.payload)
            assert np.array_equal(dec2, ref_rec)

    # Test ikke-kvadratisk bilde som krever padding (f.eks. 137x193)
    rng = np.random.default_rng(77)
    odd_img = rng.integers(0, 256, size=(137, 193, 3), dtype=np.uint8)
    for coder in CODER_ORDER:
        r = compress_image(odd_img, quality=45, min_block_size=4, max_block_size=32, use_prediction=True, entropy_coder=coder)
        assert r.roundtrip_verified, f"Odd-size roundtrip feilet for {coder}"

    # Test alle 6 scener ved Q=50 og print rask kompresjonsoversikt
    print("\n--- Hurtigoversikt: Quadtree 4-32 + Intra (Q=50, 256x256) ---")
    for name, img in generate_multiscene_suite(256):
        qimg, res = compress_all_entropy_coders(img, quality=50, min_block_size=4, max_block_size=32, use_prediction=True)
        h_b = res["huffman"].total_bytes
        line = f"{name.replace(chr(10), ' '):<22} | H0={qimg.shannon_total_bytes:6.0f} B | "
        parts = []
        for c in CODER_ORDER:
            assert res[c].roundtrip_verified
            b = res[c].total_bytes
            pct = (b / h_b - 1.0) * 100.0
            parts.append(f"{c[:4]}:{b:>5}({pct:+5.1f}%)")
        print(line + " ".join(parts))

    # Sjekk at ablasjonsmåler stemmer eksakt overens med fixed_prior Fibonacci/EG/Rice
    qimg, _ = compress_all_entropy_coders(synth, quality=50, verify_roundtrip=False, measure_decode_time=False)
    for c in ("fibonacci", "exp_golomb", "golomb_rice"):
        for s, arr in qimg.y_ch.blocks_by_size.items():
            if len(arr) > 0:
                actual_len = len(encode_channel_blocks(arr, use_dc_dpcm=False, coder=c))
                meas_len, _ = measure_universal_mapping_bytes(arr, c, "fixed_prior", use_dc_dpcm=False)
                assert actual_len == meas_len, f"Ablasjon mismatch {c} s={s}: actual={actual_len} vs meas={meas_len}"
    print("\n[OK] Full bilde-roundtrip (Q=1..98, odd-size, 6 scener) og ablasjonssjekk passert!")


if __name__ == "__main__":
    test_bijections_and_fibonacci()
    test_symbol_lists()
    test_block_edge_cases()
    test_full_image_roundtrips()
    sys.exit(0)
