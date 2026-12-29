#!/usr/bin/env python3
"""Generate the synthetic validation images (pure stdlib, no PIL/ImageMagick).

Outputs into <outdir>:
  chart_sales.png  - 640x480 bar chart with title, axis labels, quarter labels and values
  shapes.png       - 512x384 flat-color shapes (red circle, blue square, green triangle, yellow star)

Usage: python3 make_images.py [--out DIR]
"""
import argparse
import os
import struct
import zlib

# --- 5x7 bitmap font -------------------------------------------------------
FONT = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "J": ["..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#.#.#", "#..##", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "Q": [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Z": ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
}


def _hex(c):
    c = c.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


class Canvas:
    def __init__(self, w, h, bg="#ffffff"):
        self.w = w
        self.h = h
        self.buf = bytearray(_hex(bg) * (w * h))

    def px(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(c)

    def rect(self, x0, y0, x1, y1, c):
        c = _hex(c) if isinstance(c, str) else c
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                i = (y * self.w + x) * 3
                self.buf[i:i + 3] = bytes(c)

    def circle(self, cx, cy, r, c):
        c = _hex(c) if isinstance(c, str) else c
        for y in range(max(0, cy - r), min(self.h, cy + r + 1)):
            for x in range(max(0, cx - r), min(self.w, cx + r + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self.px(x, y, c)

    def polygon(self, pts, c):
        """Even-odd scanline fill of a polygon given as [(x, y), ...] (floats ok)."""
        c = _hex(c) if isinstance(c, str) else c
        ys = [p[1] for p in pts]
        y0, y1 = max(0, int(min(ys))), min(self.h - 1, int(max(ys)) + 1)
        n = len(pts)
        for y in range(y0, y1 + 1):
            sy = y + 0.5
            xs = []
            for i in range(n):
                xa, ya = pts[i]
                xb, yb = pts[(i + 1) % n]
                if (ya <= sy < yb) or (yb <= sy < ya):
                    xs.append(xa + (sy - ya) * (xb - xa) / (yb - ya))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                for x in range(max(0, int(round(xs[k]))), min(self.w, int(round(xs[k + 1])) + 1)):
                    self.px(x, y, c)

    def text_size(self, s, scale):
        return (len(s) * 6 - 1) * scale, 7 * scale

    def text(self, x, y, s, scale, c="#111111"):
        c = _hex(c) if isinstance(c, str) else c
        for ci, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "#":
                        px0 = x + (ci * 6 + gx) * scale
                        py0 = y + gy * scale
                        self.rect(px0, py0, px0 + scale, py0 + scale, c)

    def write_png(self, path):
        w, h = self.w, self.h

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        raw = bytearray()
        stride = w * 3
        for y in range(h):
            raw.append(0)
            raw.extend(self.buf[y * stride:(y + 1) * stride])
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)


def star_points(cx, cy, r_outer, r_inner, n=5):
    import math
    pts = []
    for i in range(2 * n):
        ang = -math.pi / 2 + i * math.pi / n
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def make_chart(path):
    W, H = 640, 480
    cv = Canvas(W, H, "#ffffff")
    ax_x, base_y, top_y = 92, 400, 68
    plot_h = base_y - top_y  # 332 px
    # title
    tw, th = cv.text_size("SALES 2024", 5)
    cv.text((W - tw) // 2, 18, "SALES 2024", 5, "#111827")
    # grid + y labels for 0, 10, 20, 30
    for v in (10, 20, 30):
        gy = base_y - round(v / 30 * plot_h)
        cv.rect(ax_x, gy, 620, gy + 1, "#d1d5db")
        lab = str(v)
        lw, lh = cv.text_size(lab, 2)
        cv.text(ax_x - lw - 8, gy - lh // 2, lab, 2, "#4b5563")
    lw, lh = cv.text_size("0", 2)
    cv.text(ax_x - lw - 8, base_y - lh + 2, "0", 2, "#4b5563")
    # axes
    cv.rect(ax_x - 1, top_y, ax_x + 2, base_y + 2, "#111827")
    cv.rect(ax_x - 1, base_y - 1, 622, base_y + 2, "#111827")
    # bars
    data = [("Q1", 12, "#3b82f6"), ("Q2", 25, "#f59e0b"), ("Q3", 18, "#10b981"), ("Q4", 30, "#ef4444")]
    bar_w = 84
    xs = [130, 252, 374, 496]
    for (label, val, color), x0 in zip(data, xs):
        h = round(val / 30 * plot_h)
        y0 = base_y - h
        cv.rect(x0, y0, x0 + bar_w, base_y, "#111827")
        cv.rect(x0 + 3, y0 + 3, x0 + bar_w - 3, base_y, color)
        # value above bar
        vs = str(val)
        vw, vh = cv.text_size(vs, 4)
        cv.text(x0 + (bar_w - vw) // 2, y0 - vh - 8, vs, 4, "#111827")
        # quarter label below axis
        qw, qh = cv.text_size(label, 4)
        cv.text(x0 + (bar_w - qw) // 2, base_y + 14, label, 4, "#111827")
    cv.write_png(path)


def _scaled(pts, f):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return [(cx + (x - cx) * f, cy + (y - cy) * f) for x, y in pts]


def make_shapes(path):
    W, H = 512, 384
    cv = Canvas(W, H, "#f8f9fa")
    # red circle (with dark outline)
    cv.circle(88, 110, 56, "#7f1d1d")
    cv.circle(88, 110, 52, "#e53935")
    # blue square
    cv.rect(177, 48, 301, 172, "#0d3c6e")
    cv.rect(181, 52, 297, 168, "#1e88e5")
    # green triangle (pointing up, no overlap with the square)
    tri = [(324.0, 172.0), (454.0, 172.0), (389.0, 52.0)]
    cv.polygon(tri, "#1b5e20")
    cv.polygon(_scaled(tri, 0.92), "#43a047")
    # yellow star
    st = star_points(256, 292, 56, 23)
    cv.polygon(st, "#8d6e00")
    cv.polygon(_scaled(st, 0.92), "#fdd835")
    cv.write_png(path)


def write_all(outdir):
    os.makedirs(outdir, exist_ok=True)
    make_chart(os.path.join(outdir, "chart_sales.png"))
    make_shapes(os.path.join(outdir, "shapes.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    a = ap.parse_args()
    write_all(a.out)
    print("wrote synthetic images to", os.path.abspath(a.out))
