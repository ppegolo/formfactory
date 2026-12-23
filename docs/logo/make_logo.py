"""Draw the formfactory logo and favicon, light-page and dark-page versions, into docs/src/_static.

The windows of the factory are the h0l zone of L-alanine (``alanine_h0l.csv``, the calculated |F| of
the ML refinement of the tutorial data with defaults, no reflection omitted): spot size follows |F|
and the reflections that the screw axes forbid are empty. The strongest reflection and a weak
neighbour are drawn as sparks. The alanine molecule stands where the direct beam would be, turned
away from the view along b until no hydrogen hides behind another atom, and the spots it covers are
left out. The favicon is the factory with the molecule and the two sparks, and below 48 px with the
two sparks alone. The named logo puts the name under the factory, as wide as the factory with its
outline if the crossbar of the f is left out; ``wordmark.svg`` is the name set in Space Grotesk
Medium (SIL Open Font License) with -0.016 em letter spacing and converted to outlines. The
light-page and dark-page versions differ in the outline and the colour of the name.
"""
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
INK, PALE, SPOT, SPARK = "#101936", "#f5f7fc", "#c3cbee", "#ffb02e"
ELEMENT = {"C": PALE, "N": "#8fb0ff", "O": "#ff7a6e", "H": PALE}
RADIUS = {"C": 7.2, "N": 9.0, "O": 9.0, "H": 3.4}
# outline, and its width on the favicon
THEMES = {"light": (INK, 10), "dark": (PALE, 12)}
A, B, C = 5.9280, 12.2600, 5.7940
PITCH, NH, NL = 30.0, 3, 2
CX, CY = 128.0, 160.0
GAP = 4.0
BIG, SMALL = (-1, 2), (-2, 1)
# space between the outline of the factory and the name, and margin below the name
NAME_GAP, NAME_MARGIN = 12.0, 16.5
# distance in wordmark units from the end of the crossbar of the f to its stem
F_OVERHANG = 13.8
TILE = "M20,72 L92,44 V72 L164,44 V72 L236,44 V212 A24,24 0 0 1 212,236 H44 A24,24 0 0 1 20,212 Z"
# fractional coordinates in the alanine cell
SITES = {"O": (0.440741, 0.184125, 0.761244), "OXT": (0.727028, 0.083738, 0.624400),
         "N": (0.647187, 0.137506, 0.183034), "CA": (0.466337, 0.161026, 0.354577),
         "CB": (0.259818, 0.090744, 0.303236), "C": (0.554020, 0.140806, 0.599875),
         "H1": (0.592442, 0.147674, 0.037888), "H2": (0.693861, 0.067210, 0.199208),
         "H3": (0.765704, 0.183272, 0.207245), "HA": (0.422504, 0.239511, 0.340550),
         "HB1": (0.202287, 0.108226, 0.149043), "HB2": (0.142503, 0.105364, 0.418322),
         "HB3": (0.302067, 0.013519, 0.309379)}
# rotation about c, then about the horizontal of the drawing, away from the view along b
TURN, TILT = math.radians(-10.0), math.radians(-30.0)
BONDS = (("N", "CA"), ("CA", "CB"), ("CA", "C"), ("C", "OXT"), ("C", "O"))
HBONDS = (("N", "H1"), ("N", "H2"), ("N", "H3"), ("CA", "HA"), ("CB", "HB1"), ("CB", "HB2"), ("CB", "HB3"))


def zone():
    amp = {}
    for line in (HERE / "alanine_h0l.csv").read_text().splitlines()[1:]:
        h, l, f = line.split(",")
        amp[(abs(int(h)), abs(int(l)))] = float(f)
    return amp


def spark(x, y, r, k=0.22):
    rx, ry, c = 0.92 * r, 1.15 * r, r * k
    return (f'<path d="M{x:.1f},{y - ry:.1f}Q{x + c:.1f},{y - c:.1f} {x + rx:.1f},{y:.1f}'
            f'Q{x + c:.1f},{y + c:.1f} {x:.1f},{y + ry:.1f}Q{x - c:.1f},{y + c:.1f} {x - rx:.1f},{y:.1f}'
            f'Q{x - c:.1f},{y - c:.1f} {x:.1f},{y - ry:.1f}Z"/>')


def atoms(scale, x0, y0):
    """Atom positions of alanine in the drawing, centred on (x0, y0), the farthest atom first."""
    seen = {}
    for k, (x, y, z) in SITES.items():
        u = A * x * math.cos(TURN) + B * y * math.sin(TURN)
        d = B * y * math.cos(TURN) - A * x * math.sin(TURN)
        seen[k] = (u, C * z * math.cos(TILT) + d * math.sin(TILT), d * math.cos(TILT) - C * z * math.sin(TILT))
    heavy = [v for k, v in seen.items() if k[0] != "H"]
    mu = sum(u for u, _, _ in heavy) / len(heavy)
    mv = sum(v for _, v, _ in heavy) / len(heavy)
    return {k: (x0 + scale * (u - mu), y0 - scale * (v - mv))
            for k, (u, v, _) in sorted(seen.items(), key=lambda item: -item[1][2])}


def radius(name, w):
    return RADIUS[name[0]] * w


def segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    u = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - a[0] - u * dx, p[1] - a[1] - u * dy)


def spots(amp, pts):
    seen = {k: v for k, v in amp.items() if k[0] <= NH and k[1] <= NL and k != (0, 0)}
    top = max(seen.values())
    dots, sparks = [], []
    for h in range(-NH, NH + 1):
        for l in range(-NL, NL + 1):
            f = seen.get((abs(h), abs(l)), 0.0)
            if f == 0.0:
                continue
            x, y = CX + PITCH * h, CY - PITCH * l
            if (h, l) in (BIG, SMALL):
                sparks.append(spark(x, y, 18.0 if (h, l) == BIG else 9.0))
                continue
            r = 3.0 + 3.6 * (f / top) ** 0.4
            if (any(math.hypot(x - px, y - py) < r + radius(k, 1.0) + GAP for k, (px, py) in pts.items())
                    or any(segment_distance((x, y), pts[a], pts[b]) < r + 2.7 + GAP for a, b in BONDS + HBONDS)):
                continue
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>')
    return "\n    ".join(dots), "\n    ".join(sparks)


def molecule(pts, w):
    out = []
    for bonds, width in ((HBONDS, 3.0), (BONDS, 5.4)):
        out.append(f'<g stroke="{PALE}" stroke-width="{width * w:.1f}" stroke-linecap="round">')
        out += [f'  <line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}"/>'
                for a, b in bonds]
        out.append("</g>")
    out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius(k, w):.1f}" fill="{ELEMENT[k[0]]}"/>'
            for k, (x, y) in pts.items()]
    return "\n  ".join(out)


word = (HERE / "wordmark.svg").read_text()
word_width, word_height = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', word).group(1, 2))
word_path = re.search(r"<path [^>]*/>", word).group(0)
# the factory with its outline spans x = 16.5 to 239.5 and ends at y = 239.5; the stem of the f
# and the right edge of the y line up with its sides, the crossbar of the f reaches past the left side
word_scale = 223.0 / (word_width - F_OVERHANG)
word_left = 16.5 - word_scale * F_OVERHANG
word_top = 239.5 + NAME_GAP
height = word_top + word_scale * word_height + NAME_MARGIN
for theme, (line, width) in THEMES.items():
    pts = atoms(20.0, CX + 5.0, CY + 2.0)
    dots, sparks = spots(zone(), pts)
    mark = f'''<path d="{TILE}" fill="{INK}" stroke="{line}" stroke-width="7" stroke-linejoin="round"/>
  <g fill="{SPOT}">
    {dots}
  </g>
  <g fill="{SPARK}">
    {sparks}
  </g>
  {molecule(pts, 1.0)}'''
    (HERE.parent / "src" / "_static" / f"logo-{theme}.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  {mark}
</svg>
''')
    (HERE.parent / "src" / "_static" / f"logo-name-{theme}.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 {height:.1f}">
  {mark}
  <g fill="{line}" transform="translate({word_left:.1f},{word_top:.1f}) scale({word_scale:.5f})">
    {word_path}
  </g>
</svg>
''')
    (HERE.parent / "src" / "_static" / f"favicon-{theme}.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <path d="{TILE}" fill="{INK}" stroke="{line}" stroke-width="{width}" stroke-linejoin="round"/>
  <style>.small{{display:none}}@media (max-width:47px){{.large{{display:none}}.small{{display:inline}}}}</style>
  <g class="large">
  <g fill="{SPARK}">
    {spark(64, 104, 28)}
    {spark(44, 150, 12)}
  </g>
  {molecule(atoms(26.0, 146.0, 158.0), 1.45)}
  </g>
  <g class="small" fill="{SPARK}">
    {spark(144, 146, 58)}
    {spark(66, 194, 23)}
  </g>
</svg>
''')
