import os
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif",
}

_IMAGE_CACHE: OrderedDict[tuple[str, float, int], np.ndarray] = OrderedDict()
_MAX_CACHE_ENTRIES = 24


def generate_synthetic_test_image(size: int = 256) -> np.ndarray:
    """
    Standard strukturert RGB-testbilde (256x256) fra jpegResearch3-main
    som utfordrer både kvadtre og intra-prediksjon.
    """
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)

    q = size // 2
    img[:q, :q, 0] = 40 + 170 * (x[:q, :q] / q)
    img[:q, :q, 1] = 65 + 150 * (y[:q, :q] / q)
    img[:q, :q, 2] = 210 - 110 * ((x[:q, :q] + y[:q, :q]) / (2 * q))

    s_v = 128 + 75 * np.sin(2 * np.pi * x[:q, q:] / 32.0)
    img[:q, q:, 0] = s_v * 0.9
    img[:q, q:, 1] = s_v * 0.75 + 35
    img[:q, q:, 2] = 225 - s_v * 0.45

    img[q:, :q] = [246, 248, 250]
    img[q + q // 2 - 1 : q + q // 2 + 1, :q] = [45, 55, 70]
    img[q:, q // 2 - 1 : q // 2 + 1] = [45, 55, 70]
    cx = np.arange(q)
    cy = np.rint(q + q // 2 - 38 * np.sin(2 * np.pi * cx / 48.0)).astype(np.int32)
    for dx in (-1, 0, 1):
        ys = np.clip(cy + dx, q, h - 1)
        img[ys, cx] = [28, 95, 195]

    sub_x = x[q:, q:] - q
    sub_y = y[q:, q:] - q
    fine = 128 + 85 * np.sin(2 * np.pi * (sub_x + sub_y) / 14.0)
    img[q:, q:, 0] = fine
    img[q:, q:, 1] = 220 - fine * 0.55
    img[q:, q:, 2] = fine * 0.75 + 30

    dist = np.sqrt((x - q) ** 2 + (y - q) ** 2)
    ring = (dist < 30) & (dist > 21)
    inner = dist <= 21
    img[ring] = [245, 215, 65]
    img[inner, 0] = 40 + 135 * (1.0 - dist[inner] / 21.0)
    img[inner, 1] = 55 + 85 * (1.0 - dist[inner] / 21.0)
    img[inner, 2] = 165 + 65 * (1.0 - dist[inner] / 21.0)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _fbm_field(size: int, beta: float, seed: int) -> np.ndarray:
    """Deterministisk 2D 1/f^beta fraktalt felt (naturlig bildespektrum)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    freq = np.sqrt(fx * fx + fy * fy)
    freq[0, 0] = 1.0
    amp = 1.0 / (freq ** (beta * 0.5))
    amp[0, 0] = 0.0
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(size, size))
    spec = amp * (np.cos(phase) + 1j * np.sin(phase))
    fld = np.fft.ifft2(spec).real
    lo, hi = float(fld.min()), float(fld.max())
    return (fld - lo) / max(1e-9, hi - lo)


def generate_smooth_landscape(size: int = 256) -> np.ndarray:
    """Glatt solnedgangslandskap med myke gradienter, fjellkonturer og innsjøspeiling."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / size
    xn = x / size
    img = np.zeros((size, size, 3), dtype=np.float64)

    # Himmelgradient
    sky_t = np.clip(yn / 0.58, 0.0, 1.0)
    img[..., 0] = 35 + 205 * (sky_t ** 1.3)
    img[..., 1] = 68 + 118 * (sky_t ** 1.1) - 25 * (sky_t ** 3)
    img[..., 2] = 165 - 65 * sky_t

    # Myk sol
    sd = np.sqrt((xn - 0.68) ** 2 + (yn - 0.30) ** 2)
    glow = np.exp(-(sd ** 2) / 0.018)
    img[..., 0] += 80 * glow
    img[..., 1] += 70 * glow
    img[..., 2] += 45 * glow

    # To lag myke fjell
    h1 = 0.48 - 0.09 * np.sin(xn * 5.2 + 0.4) - 0.04 * np.cos(xn * 11.0)
    m1 = yn >= h1
    img[m1, 0] = 75 + 25 * (yn[m1] - h1[m1]) * 4.0
    img[m1, 1] = 82 + 18 * (yn[m1] - h1[m1]) * 4.0
    img[m1, 2] = 115 + 15 * (yn[m1] - h1[m1]) * 4.0

    h2 = 0.58 - 0.05 * np.cos(xn * 6.8 - 0.7) - 0.025 * np.sin(xn * 14.0)
    m2 = yn >= h2
    img[m2, 0] = 38 + 18 * xn[m2]
    img[m2, 1] = 56 + 22 * (1.0 - xn[m2])
    img[m2, 2] = 72 + 12 * xn[m2]

    # Innsjø med svak bølgespeiling
    lake = yn >= 0.66
    ly = np.clip((yn[lake] - 0.66) / 0.34, 0.0, 1.0)
    ripple = 6.0 * np.sin(y[lake] * 0.9 + 2.0 * np.sin(xn[lake] * 18.0))
    img[lake, 0] = 155 * (1.0 - 0.65 * ly) + 55 * np.exp(-((xn[lake] - 0.68) ** 2) / 0.015) + ripple
    img[lake, 1] = 128 * (1.0 - 0.55 * ly) + 40 * np.exp(-((xn[lake] - 0.68) ** 2) / 0.015) + ripple * 0.7
    img[lake, 2] = 148 * (1.0 - 0.35 * ly) + ripple * 0.5

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_sharp_ui_scene(size: int = 256) -> np.ndarray:
    """Skjerminnhold / UI med skarpe kanter, flate kort, stolpediagram og diagonaler."""
    img = np.full((size, size, 3), [240, 243, 248], dtype=np.float64)
    s = size / 256.0
    p = lambda v: int(round(v * s))

    # Toppfelt
    img[: p(30), :] = [28, 42, 68]
    img[p(10) : p(20), p(14) : p(72)] = [235, 242, 252]
    img[p(10) : p(20), p(208) : p(242)] = [46, 174, 125]

    # Venstre kort med stolpediagram
    img[p(44) : p(164), p(14) : p(134)] = [255, 255, 255]
    img[p(44) : p(46), p(14) : p(134)] = [195, 204, 218]
    img[p(162) : p(164), p(14) : p(134)] = [195, 204, 218]
    bar_cols = [[59, 98, 145], [217, 95, 2], [27, 158, 119], [117, 112, 179], [212, 154, 0]]
    bar_h = [42, 78, 62, 92, 54]
    for i, (col, bh) in enumerate(zip(bar_cols, bar_h)):
        x0 = p(24 + i * 20)
        x1 = p(38 + i * 20)
        img[p(152 - bh) : p(152), x0:x1] = col

    # Høyre kort med skarpe tekstlignende striper og fargeblokk
    img[p(44) : p(164), p(146) : p(242)] = [255, 255, 255]
    img[p(54) : p(98), p(156) : p(232)] = [225, 92, 66]
    for row_i in range(5):
        ry = p(108 + row_i * 10)
        rw = p(68 if row_i % 2 == 0 else 50)
        img[ry : ry + p(4), p(156) : p(156) + rw] = [62, 72, 90]

    # Bunnfelt med rutenett og diagonal linje
    img[p(176) : p(242), p(14) : p(242)] = [252, 252, 254]
    for gx in range(p(14), p(242), p(16)):
        img[p(176) : p(242), gx : gx + 1] = [212, 218, 228]
    for gy in range(p(176), p(242), p(16)):
        img[gy : gy + 1, p(14) : p(242)] = [212, 218, 228]

    for k in range(p(14), p(240)):
        frac = (k - p(14)) / max(1, p(226))
        yy = p(234) - int(round(frac * p(50)))
        img[max(0, yy - 1) : min(size, yy + 2), k] = [27, 158, 119]

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_natural_fbm_texture(size: int = 256) -> np.ndarray:
    """Naturlig 1/f^2.8 fraktal tekstur (ligner terreng, skyer og naturlige fotografier)."""
    base = _fbm_field(size, beta=3.0, seed=42)
    detail = _fbm_field(size, beta=1.9, seed=107)
    chroma = _fbm_field(size, beta=3.4, seed=211)
    luma = 0.72 * base + 0.28 * detail
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[..., 0] = 32 + 195 * luma + 28 * (chroma - 0.5)
    img[..., 1] = 42 + 180 * luma - 12 * (chroma - 0.5)
    img[..., 2] = 36 + 165 * luma - 36 * (chroma - 0.5)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_highfreq_pattern(size: int = 256) -> np.ndarray:
    """Høyfrekvente retningsbestemte mønstre, vev og sjakkbrett (tett AC-spektrum)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    h2 = size // 2
    img = np.zeros((size, size, 3), dtype=np.float64)

    # Kvadrant 1: tett diagonal gitterbølge
    g1 = 128 + 85 * np.sin(2 * np.pi * (0.7 * x[:h2, :h2] + 0.7 * y[:h2, :h2]) / 9.5)
    img[:h2, :h2, 0] = g1
    img[:h2, :h2, 1] = 128 + 70 * np.cos(2 * np.pi * (x[:h2, :h2] - y[:h2, :h2]) / 13.0)
    img[:h2, :h2, 2] = 255 - g1 * 0.85

    # Kvadrant 2: konsentriske ringer (chirp)
    r = np.sqrt((x[:h2, h2:] - 1.5 * h2) ** 2 + (y[:h2, h2:] - 0.5 * h2) ** 2)
    chirp = 128 + 90 * np.sin(0.011 * r * r + 0.45 * r)
    img[:h2, h2:, 0] = chirp * 0.95
    img[:h2, h2:, 1] = chirp * 0.82 + 20
    img[:h2, h2:, 2] = 230 - chirp * 0.65

    # Kvadrant 3: vevd tekstur (kryssede sinuser)
    wx = np.sin(2 * np.pi * x[h2:, :h2] / 7.0)
    wy = np.sin(2 * np.pi * y[h2:, :h2] / 7.0)
    weave = 128 + 55 * wx + 55 * wy
    img[h2:, :h2, 0] = weave * 0.85 + 15
    img[h2:, :h2, 1] = weave
    img[h2:, :h2, 2] = weave * 0.72 + 30

    # Kvadrant 4: rotert sjakkmønster + fin stripe
    xr = (x[h2:, h2:] - h2) * 0.866 - (y[h2:, h2:] - h2) * 0.5
    yr = (x[h2:, h2:] - h2) * 0.5 + (y[h2:, h2:] - h2) * 0.866
    chk = (((np.floor(xr / 10.0) + np.floor(yr / 10.0)) % 2) * 165.0) + 45.0
    img[h2:, h2:, 0] = chk
    img[h2:, h2:, 1] = chk * 0.92
    img[h2:, h2:, 2] = 240 - chk * 0.7

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_complex_composite(size: int = 256) -> np.ndarray:
    """Blandet realistisk scene: myk bakgrunn, skyggelagte kuler, teksturert gulv og mild sensorstøy."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / size
    xn = x / size
    img = np.zeros((size, size, 3), dtype=np.float64)

    # Myk studiobakgrunn
    tex_bg = _fbm_field(size, beta=3.2, seed=91)
    img[..., 0] = 52 + 75 * (1.0 - yn) + 22 * tex_bg
    img[..., 1] = 68 + 85 * (1.0 - yn) + 20 * tex_bg
    img[..., 2] = 95 + 90 * (1.0 - yn) + 18 * tex_bg

    # Teksturert gulv med horisontlinje
    floor = yn >= 0.64
    tex_fl = _fbm_field(size, beta=1.8, seed=303)
    stripes = 16 * np.sin(2 * np.pi * xn * 16.0 / np.maximum(0.18, yn - 0.45))
    img[floor, 0] = 95 + 58 * tex_fl[floor] + stripes[floor]
    img[floor, 1] = 84 + 52 * tex_fl[floor] + stripes[floor] * 0.8
    img[floor, 2] = 74 + 44 * tex_fl[floor] + stripes[floor] * 0.6

    # To Phong-skyggelagte kuler
    spheres = [
        (0.35, 0.50, 0.19, np.array([215.0, 92.0, 62.0])),
        (0.68, 0.46, 0.15, np.array([58.0, 152.0, 205.0])),
    ]
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    for cx, cy, rad, col in spheres:
        dx = (xn - cx) / rad
        dy = (yn - cy) / rad
        r2 = dx * dx + dy * dy
        mask = r2 <= 1.0
        nz = np.sqrt(np.maximum(0.0, 1.0 - r2[mask]))
        nx, ny = dx[mask], dy[mask]
        diff = np.maximum(0.0, nx * light[0] + ny * light[1] + nz * light[2])
        spec = np.maximum(0.0, nz * 0.75 - nx * 0.35 - ny * 0.55) ** 24
        for ch in range(3):
            img[mask, ch] = col[ch] * (0.20 + 0.85 * diff) + 180.0 * spec

    # Svak kamerastøy (sigma = 3.0)
    img += rng.normal(0.0, 3.0, size=img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_multiscene_suite(size: int = 256) -> list[tuple[str, np.ndarray]]:
    """Returnerer 6 deterministiske, varierte testscener for multi-scene evaluering."""
    return [
        ("Syntetisk\n(standard)", generate_synthetic_test_image(size)),
        ("Glatt\nlandskap", generate_smooth_landscape(size)),
        ("Skarpe\nkanter / UI", generate_sharp_ui_scene(size)),
        ("Naturlig\ntekstur (fBm)", generate_natural_fbm_texture(size)),
        ("Høyfrekvent\nmønster", generate_highfreq_pattern(size)),
        ("Kompleks\nkompositt", generate_complex_composite(size)),
    ]


def _normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Konverterer alle bildeformater (EXIF, 16-bit, gråtone, alfa, animert GIF) trygt til RGB."""
    if getattr(img, "is_animated", False):
        img.seek(0)

    img = ImageOps.exif_transpose(img)

    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(img, dtype=np.float64)
        a_min, a_max = float(arr.min()), float(arr.max())
        if a_max > 255.0:
            arr = (arr - a_min) * (255.0 / max(1e-9, a_max - a_min))
        arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")

    return img.convert("RGB")


def clean_file_path(raw_path: str) -> str:
    """Rens limt filsti (fjerner anførselstegn og mellomrom) og utvid ~."""
    cleaned = raw_path.strip().strip('"').strip("'")
    return os.path.expanduser(cleaned)


def list_sibling_images(path: str) -> list[str]:
    """Returnerer sortert liste av alle bildefiler i samme mappe for raskt neste/forrige-bytte."""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        return []
    found = []
    try:
        for name in os.listdir(folder):
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                full = os.path.join(folder, name)
                if os.path.isfile(full):
                    found.append(full)
    except OSError:
        return []
    found.sort(key=lambda p: os.path.basename(p).lower())
    return found


def load_image(path: str | None, max_size: int = 384) -> np.ndarray:
    """Last eget bilde med LRU-cache og hurtig JPEG draft-dekoding, eller generer syntetisk testbilde."""
    if path is None or not str(path).strip():
        key = ("__synthetic__", 0.0, int(max_size))
        cached = _IMAGE_CACHE.get(key)
        if cached is not None:
            _IMAGE_CACHE.move_to_end(key)
            return cached
        arr = generate_synthetic_test_image(256)
        _IMAGE_CACHE[key] = arr
        return arr

    resolved = os.path.abspath(clean_file_path(path))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Fant ikke bildefilen: {resolved}")

    mtime = os.path.getmtime(resolved)
    key = (resolved, mtime, int(max_size))
    cached = _IMAGE_CACHE.get(key)
    if cached is not None:
        _IMAGE_CACHE.move_to_end(key)
        return cached

    resampler = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(resolved) as src:
        if max_size and src.format == "JPEG" and max(src.size) > max_size * 2:
            try:
                src.draft("RGB", (max_size * 2, max_size * 2))
            except Exception:
                pass
        img = _normalize_to_rgb(src)
        if max_size and max(img.size) > max_size:
            img.thumbnail((max_size, max_size), resampler)
        arr = np.array(img, dtype=np.uint8)

    _IMAGE_CACHE[key] = arr
    if len(_IMAGE_CACHE) > _MAX_CACHE_ENTRIES:
        _IMAGE_CACHE.popitem(last=False)
    return arr
