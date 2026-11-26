#!/usr/bin/env python3
"""Generate the Agentmark logo/icon set (pure stdlib — no PIL/cairo).

Produces, into src/agentmark/assets/:
  agentmark.svg        crisp vector master (also served as the SVG favicon)
  apple-touch-icon.png 180x180 (Apple / browser tab high-DPI)
  favicon-32.png, favicon-16.png
  favicon.ico         legacy container (holds the 32 + 16 PNGs)

The mark: a gradient rounded tile (indigo -> violet) carrying a white shield
(Agentmark = the quality/reliability guardian) with an indigo pulse waveform
running through it (the voice/chat signal it watches).
"""
import math
import os
import struct
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "src", "agentmark", "assets"))

# ---- palette -------------------------------------------------------------
C_TOP = (99, 102, 241)      # #6366F1 indigo-500
C_BOT = (168, 85, 247)      # #A855F7 purple-500
C_SHIELD = (255, 255, 255)
C_PULSE = (79, 70, 229)     # #4F46E5 indigo-600 (contrast on white)

# ---- geometry, in a 64-unit design space ---------------------------------
S = 64.0
CORNER = 14.0
SHIELD = [(18, 18), (46, 18), (46, 34), (40, 43),
          (32, 49), (24, 43), (18, 34)]
PULSE = [(22, 31), (28, 31), (30.5, 24), (33.5, 39), (36, 31), (42, 31)]
PULSE_W = 3.2


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _in_round_rect(x, y, l, t, r, b, rad):
    if not (l <= x <= r and t <= y <= b):
        return False
    ix = min(max(x, l + rad), r - rad)
    iy = min(max(y, t + rad), b - rad)
    if ix == x or iy == y:
        return True
    dx, dy = x - ix, y - iy
    return dx * dx + dy * dy <= rad * rad


def _in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
                (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _dist_polyline(x, y, pts):
    best = 1e9
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else ((x - ax) * dx + (y - ay) * dy) / L2
        t = max(0.0, min(1.0, t))
        px, py = ax + t * dx, ay + t * dy
        d = math.hypot(x - px, y - py)
        best = min(best, d)
    return best


def _sample(u, v):
    """Colour at design-space point (u,v) in 0..64. Returns (r,g,b,a) 0..255."""
    if not _in_round_rect(u, v, 0, 0, S, S, CORNER):
        return (0, 0, 0, 0)
    # base gradient (diagonal)
    t = max(0.0, min(1.0, (u + v) / (2 * S)))
    r, g, b = _lerp(C_TOP, C_BOT, t)
    # faint top gloss
    if v < S * 0.5:
        k = 0.10 * (1 - v / (S * 0.5))
        r, g, b = r + (255 - r) * k, g + (255 - g) * k, b + (255 - b) * k
    # shield
    if _in_poly(u, v, SHIELD):
        r, g, b = C_SHIELD
        if _dist_polyline(u, v, PULSE) <= PULSE_W / 2:
            r, g, b = C_PULSE
    return (int(r + 0.5), int(g + 0.5), int(b + 0.5), 255)


def render(size, ss=4):
    """Render the mark at `size` px, supersampled `ss`x with premultiplied AA."""
    hi = size * ss
    scale = S / hi
    px = bytearray(size * size * 4)
    for oy in range(size):
        for ox in range(size):
            ar = ag = ab = aa = 0.0
            for sy in range(ss):
                v = (oy * ss + sy + 0.5) * scale
                for sx in range(ss):
                    u = (ox * ss + sx + 0.5) * scale
                    r, g, b, a = _sample(u, v)
                    af = a / 255.0
                    ar += r * af
                    ag += g * af
                    ab += b * af
                    aa += af
            n = ss * ss
            oa = aa / n
            i = (oy * size + ox) * 4
            if oa > 0:
                px[i] = int(ar / aa + 0.5)
                px[i + 1] = int(ag / aa + 0.5)
                px[i + 2] = int(ab / aa + 0.5)
                px[i + 3] = int(oa * 255 + 0.5)
    return px


def png(size, pixels):
    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data +
                struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff))
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        raw += pixels[y * size * 4:(y + 1) * size * 4]
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
            chunk(b"IEND", b""))


def ico(entries):
    """Build an .ico from [(size, png_bytes), ...] (PNG-compressed entries)."""
    n = len(entries)
    out = struct.pack("<HHH", 0, 1, n)
    offset = 6 + 16 * n
    for size, data in entries:
        w = 0 if size >= 256 else size
        out += struct.pack("<BBBBHHII", w, w, 0, 0, 1, 32,
                           len(data), offset)
        offset += len(data)
    for _, data in entries:
        out += data
    return out


SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="Agentmark">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#6366F1"/>
      <stop offset="1" stop-color="#A855F7"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="64" height="64" rx="{CORNER:g}" fill="url(#g)"/>
  <path d="M18 18 H46 V34 L40 43 L32 49 L24 43 L18 34 Z" fill="#fff"/>
  <polyline points="{' '.join(f'{x:g},{y:g}' for x, y in PULSE)}"
    fill="none" stroke="#4F46E5" stroke-width="{PULSE_W:g}"
    stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "agentmark.svg"), "w") as f:
        f.write(SVG)
    p180 = render(180)
    p32 = render(32)
    p16 = render(16)
    png32, png16 = png(32, p32), png(16, p16)
    with open(os.path.join(OUT, "apple-touch-icon.png"), "wb") as f:
        f.write(png(180, p180))
    with open(os.path.join(OUT, "favicon-32.png"), "wb") as f:
        f.write(png32)
    with open(os.path.join(OUT, "favicon-16.png"), "wb") as f:
        f.write(png16)
    with open(os.path.join(OUT, "favicon.ico"), "wb") as f:
        f.write(ico([(32, png32), (16, png16)]))
    print("wrote assets to", OUT)
    for n in sorted(os.listdir(OUT)):
        print("  ", n, os.path.getsize(os.path.join(OUT, n)), "bytes")


if __name__ == "__main__":
    main()
