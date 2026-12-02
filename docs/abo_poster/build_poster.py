#!/usr/bin/env python3
"""Build the Atmospheric Baseline Observatories poster (36 x 24 in, landscape).

Reads the annual semi-hemispheric means in gml_annual_means/data_files,
writes poster.html next to this script, and refreshes the data embedded in
the web version (index.html). Render the poster to PDF/PNG with make_pdf.js.

    python3 docs/abo_poster/build_poster.py
    node docs/abo_poster/make_pdf.js
"""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "gml_annual_means" / "data_files"
LOGOS = HERE.parent / "poster" / "logos"

W, H = 3456, 2304            # 36 x 24 in at 96 px/in
PAD = 80                     # outer margin

# Colors: page tokens and the four latitude-band series colors
INK, INK2, MUTED = "#0F1B2D", "#44526A", "#6B788C"
BG, SURF, RULE, GRID = "#F4F6F9", "#FFFFFF", "#D5DCE6", "#E6EBF2"
NAVY = "#0E1F3A"
BANDS = [  # key, series color, observatory, band label
    ("HN", "#B8322A", "Barrow", "30–90°N"),
    ("LN", "#C27812", "Mauna Loa", "0–30°N"),
    ("LS", "#14917F", "Samoa", "0–30°S"),
    ("HS", "#4553B8", "South Pole", "30–90°S"),
]
COLOR = {k: c for k, c, _, _ in BANDS}
HEAD = "'Space Grotesk', Inter, sans-serif"
BODY = "Inter, system-ui, sans-serif"


def load(gas):
    """Return {year: {HN, LN, LS, HS, Global}} from the Jan-Dec annual means."""
    lines = [l for l in open(DATA / f"{gas}_jul_yearly.csv") if not l.startswith("#")]
    out = {}
    for r in csv.DictReader(lines):
        vals = {k: float(r[k]) for k in ("HN", "LN", "LS", "HS", "Global")}
        if not any(math.isnan(v) for v in vals.values()):
            out[int(r["year"])] = vals
    return out


def pct(a, b):
    p = 100 * (b / a - 1)
    s = f"{abs(p):.0f}%"
    if round(p) == 0:
        return "≈0%"
    return ("+" if p > 0 else "−") + s


def formula_svg(f, size):
    """CH3CCl3 -> tspans with subscript digits."""
    out = []
    for tok in re.findall(r"[A-Za-z]+|\d+|[^A-Za-z\d]+", f):
        if tok.isdigit():
            out.append(f'<tspan font-size="{size*0.68:.0f}" dy="{size*0.2:.0f}">{tok}</tspan>'
                       f'<tspan dy="{-size*0.2:.0f}">​</tspan>')
        else:
            out.append(tok)
    return "".join(out)


def nice_max(v):
    for step in (1, 2, 2.5, 5):
        for mag in range(-1, 4):
            m = step * 10 ** mag
            if v <= m * 5 and v / m >= 2.5:
                return m * math.ceil(v / m), m
    return v, v / 5


# ----------------------------------------------------------------- charts
def chart(spec, w, h):
    """One panel: title block, then 4 latitude-band lines per gas on a zero baseline."""
    x0, x1 = spec["xr"]
    series = [(g, load(g)) for g, _ in spec["gases"]]
    vmax = max(v[k] for _, d in series for v in d.values() for k in COLOR)
    ymax, ystep = nice_max(vmax * 1.04)
    ml, mr, mt, mb = 96, 18, 112, 46
    pw, ph = w - ml - mr, h - mt - mb
    X = lambda y: ml + (y - x0) / (x1 - x0) * pw
    Y = lambda v: mt + ph - v / ymax * ph
    s = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{spec["aria"]}" style="display:block">']
    # title + use
    s.append(f'<text x="0" y="40" font-family="{HEAD}" font-size="42" font-weight="700" fill="{INK}">{spec["title"]}</text>')
    s.append(f'<text x="0" y="78" font-family="{BODY}" font-size="23" fill="{INK2}">{spec["sub"]}</text>')
    # headline stats, right aligned
    sx = w
    for big, small in reversed(spec["stats"]):
        s.append(f'<text x="{sx}" y="44" font-family="{HEAD}" font-size="46" font-weight="700" fill="{INK}" text-anchor="end">{big}</text>')
        s.append(f'<text x="{sx}" y="76" font-family="{BODY}" font-size="20" fill="{INK2}" text-anchor="end">{small}</text>')
        sx -= 214
    # grid + y labels
    v = 0.0
    while v <= ymax + 1e-9:
        y = Y(v)
        s.append(f'<line x1="{ml}" x2="{ml+pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID if v else "#9AA6B6"}" stroke-width="{2 if v else 2.5}"/>')
        lab = f"{v:g}"
        s.append(f'<text x="{ml-14}" y="{y+7:.1f}" font-family="{BODY}" font-size="21" fill="{MUTED}" text-anchor="end">{lab}</text>')
        v += ystep
    s.append(f'<text transform="translate(20 {mt+ph/2:.0f}) rotate(-90)" font-family="{BODY}" font-size="20" font-weight="600" fill="{MUTED}" text-anchor="middle">parts per trillion</text>')
    # x ticks
    for yr in range(int(math.ceil(x0 / 10) * 10), x1 + 1, 10):
        s.append(f'<line x1="{X(yr):.1f}" x2="{X(yr):.1f}" y1="{mt+ph}" y2="{mt+ph+8}" stroke="#9AA6B6" stroke-width="2"/>')
        s.append(f'<text x="{X(yr):.1f}" y="{mt+ph+34}" font-family="{BODY}" font-size="21" fill="{MUTED}" text-anchor="middle">{yr}</text>')
    # policy marker
    if spec.get("event"):
        ey, el = spec["event"][:2]
        ex = X(ey)
        s.append(f'<line x1="{ex:.1f}" x2="{ex:.1f}" y1="{mt-6}" y2="{mt+ph}" stroke="{INK2}" stroke-width="2" stroke-dasharray="6 7"/>')
        anchor, dx = ("start", 10) if ex < ml + pw * 0.7 else ("end", -10)
        if spec["event"][2:] == ("left",):
            anchor, dx = "end", -10
        # a long label wraps onto two lines ("\n") so it stays inside the plot
        for i, part in enumerate(el.split("\n")):
            s.append(f'<text x="{ex+dx:.1f}" y="{mt+12+i*24}" font-family="{BODY}" font-size="20" font-weight="600" fill="{INK2}" text-anchor="{anchor}">{part}</text>')
    # lines: draw south first so the northern line sits on top
    for g, d in series:
        yrs = sorted(y for y in d if x0 <= y <= x1)
        for k, c, _, _ in reversed(BANDS):
            pts = " ".join(f"{X(y):.1f},{Y(d[y][k]):.1f}" for y in yrs)
            s.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>')
    # labels for multi-gas panels
    for (g, d), (_, lab) in zip(series, spec["gases"]):
        if not lab:
            continue
        ly, ldx, ldy, anchor, text = lab
        top = max(d[ly][k] for k in COLOR)
        s.append(f'<text x="{X(ly)+ldx:.1f}" y="{Y(top)+ldy:.1f}" font-family="{HEAD}" font-size="28" font-weight="700" fill="{INK}" text-anchor="{anchor}">{text}</text>')
    s.append("</svg>")
    return "\n".join(s)


def sub_html(f):
    return re.sub(r"(\d+)", r"<sub>\1</sub>", f)


def peak_stat(gas):
    d = load(gas)
    gl = {y: v["Global"] for y, v in d.items()}
    pk = max(gl, key=gl.get)
    last = max(gl)
    return pct(gl[pk], gl[last]), f"since {pk} peak", pk, last


def since_stat(gas, y0=2015):
    d = load(gas)
    last = max(d)
    return pct(d[y0]["Global"], d[last]["Global"]), f"change since {y0}"


def gap(gas, year=2025):
    v = load(gas)[year]
    return v["HN"] - v["HS"]


CW, CH = 744, 432   # chart size

LEFT = [
    dict(title="CFC-11", sub="CCl₃F · foams, chillers, spray cans", gases=[("CFC11", None)], xr=(1978, 2025),
         event=(1987, "Montreal Protocol, 1987"), stats=[peak_stat("CFC11")[:2]]),
    dict(title=formula_svg("CH3CCl3", 42) + " &amp; " + formula_svg("CCl4", 42), sub="solvents and feedstock",
         gases=[("CH3CCl3", (1993, 26, -18, "start", formula_svg("CH3CCl3", 28))), ("CCl4", (2014, 0, -18, "middle", formula_svg("CCl4", 28)))], xr=(1978, 2025),
         event=(1987, "Montreal Protocol, 1987"),
         stats=[(peak_stat("CH3CCl3")[0], "CH₃CCl₃ since 1992"), (peak_stat("CCl4")[0], "CCl₄ since 1991")]),
    dict(title="CFC-12", sub="CCl₂F₂ · refrigerators, car air conditioners", gases=[("CFC12", None)], xr=(1978, 2025),
         event=(1987, "Montreal Protocol, 1987"), stats=[peak_stat("CFC12")[:2]]),
    dict(title="Methyl bromide", sub="CH₃Br · soil and crop fumigant (also natural sources)", gases=[("CH3Br", None)],
         xr=(1978, 2025), event=(1987, "Montreal Protocol, 1987"), stats=[peak_stat("CH3Br")[:2]]),
]
RIGHT = [
    dict(title="HCFC-22", sub="CHClF₂ · air conditioners, refrigeration", gases=[("HCFC22", None)], xr=(1990, 2025),
         event=(2007, "HCFC phase-out\naccelerated, 2007", "left"), stats=[since_stat("HCFC22")]),
    dict(title="HFC-134a &amp; 152a", sub="car A/C, fridges, aerosols",
         gases=[("HFC134a", (2008, -12, -14, "end", "HFC-134a")), ("HFC152a", (2024, 0, -18, "end", "HFC-152a"))], xr=(1990, 2025),
         event=(2016, "Kigali Amendment, 2016"),
         stats=[(since_stat("HFC134a")[0], "134a since 2015"), (since_stat("HFC152a")[0], "152a since 2015")]),
    dict(title="HCFC-141b", sub="CH₃CCl₂F · insulating foams", gases=[("HCFC141b", None)], xr=(1990, 2025),
         event=(2007, "HCFC phase-out\naccelerated, 2007", "left"), stats=[since_stat("HCFC141b")]),
    dict(title="HFC-143a", sub="CH₃CF₃ · supermarket refrigeration", gases=[("HFC143a", None)], xr=(1990, 2025),
         event=(2016, "Kigali Amendment, 2016"), stats=[since_stat("HFC143a")]),
]


def aria(spec):
    names = ", ".join(g for g, _ in spec["gases"])
    st = "; ".join(f"{b} {s}" for b, s in spec["stats"])
    return (f"Line chart of {names} annual means for four latitude bands, {spec['xr'][0]} to 2025: {st}.")


for sp in LEFT + RIGHT:
    sp["aria"] = aria(sp)


# ----------------------------------------------------------------- header globe
def globe(r=118):
    cx, cy = r + 70, r + 26
    s = [f'<svg width="{2*r+250}" height="{2*r+52}" viewBox="0 0 {2*r+250} {2*r+52}" aria-hidden="true" style="display:block">']
    s.append(f'<defs><clipPath id="gl"><circle cx="{cx}" cy="{cy}" r="{r}"/></clipPath></defs>')
    edges = [90, 30, 0, -30, -90]
    for i, (k, c, name, band) in enumerate(BANDS):
        ya = cy - r * math.sin(math.radians(edges[i]))
        yb = cy - r * math.sin(math.radians(edges[i + 1]))
        s.append(f'<rect x="{cx-r}" y="{ya:.1f}" width="{2*r}" height="{yb-ya:.1f}" fill="{c}" opacity="0.30" clip-path="url(#gl)"/>')
    for lat in (30, 0, -30):
        y = cy - r * math.sin(math.radians(lat))
        hw = r * math.cos(math.radians(lat))
        s.append(f'<line x1="{cx-hw:.1f}" x2="{cx+hw:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="#A9BEDD" stroke-width="1.5" opacity="0.7"/>')
    s.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{r*0.42:.1f}" ry="{r}" fill="none" stroke="#A9BEDD" stroke-width="1.5" opacity="0.5"/>')
    s.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#A9BEDD" stroke-width="2.5"/>')
    obs = [("Barrow", 71.3), ("Mauna Loa", 19.5), ("Samoa", -14.2), ("South Pole", -88.5)]
    for (name, lat), (k, c, _, _) in zip(obs, BANDS):
        y = cy - r * math.sin(math.radians(lat))
        x = cx + r * math.cos(math.radians(lat)) * 0.42
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{c}" stroke="#FFFFFF" stroke-width="3.5"/>')
        ty = min(max(y + 8, 26), 2 * r + 46)
        s.append(f'<line x1="{x+14:.1f}" x2="{cx+r+20}" y1="{y:.1f}" y2="{ty-8:.1f}" stroke="#A9BEDD" stroke-width="1.5"/>')
        s.append(f'<text x="{cx+r+28}" y="{ty:.1f}" font-family="{BODY}" font-size="24" font-weight="600" fill="#FFFFFF">{name}</text>')
    s.append("</svg>")
    return "\n".join(s)


# ----------------------------------------------------------------- page
PHOTOS = [
    ("brw", "Barrow, Alaska", "Near Utqiaġvik · 71.3°N · 11 m · since 1973", "Ross Burgener", "50% 60%"),
    ("mlo", "Mauna Loa, Hawaii", "Big Island · 19.5°N · 3,397 m · since the 1950s", "Matthew Martinsen", "50% 50%"),
    ("smo", "American Samoa", "Cape Matatula, Tutuila · 14.2°S · 42 m · since 1974", "Gavin Chensue", "50% 45%"),
    ("spo", "South Pole", "Antarctic plateau · 90°S · 2,837 m · since 1957", "Patrick Cullis", "50% 70%"),
]


def logo_svgs():
    noaa = (LOGOS / "noaa_logo.svg").read_text()
    noaa = re.sub(r'width="500" height="500"', 'width="128" height="128" role="img" aria-label="NOAA logo"', noaa, count=1)
    cires = (LOGOS / "cires_logo.svg").read_text()
    cires = cires.replace('viewBox="0 0 300 150"', 'viewBox="0 0 300 150" width="232" height="116" role="img" aria-label="CIRES logo" style="display:block"', 1)
    return noaa, cires


QRS = [  # (svg file made by make_qr.py, label, printed address, link)
    ("abo_page", "Interactive version", "duttong.github.io/GML_means/abo_poster", "https://duttong.github.io/GML_means/abo_poster/"),
    ("hole_story", "The Hole Story", "duttong.github.io/GML_means", "https://duttong.github.io/GML_means/"),
]


def qr_blocks(size=136):
    """QR code (white quiet zone built in) with its label and address beside it."""
    out = []
    for key, label, addr, url in QRS:
        svg = (HERE / "qr" / f"{key}.svg").read_text()
        n = re.search(r'width="(\d+)"', svg).group(1)
        svg = svg.replace(f'width="{n}" height="{n}"',
                          f'viewBox="0 0 {n} {n}" width="{size}" height="{size}" shape-rendering="crispEdges" role="img" aria-label="QR code for {addr}" style="display:block"', 1)
        out.append(f'''<a href="{url}" style="display:flex;align-items:center;gap:20px;text-decoration:none;color:#FFFFFF">
<span style="display:block;border-radius:8px;overflow:hidden;flex:none">{svg}</span>
<span style="display:flex;flex-direction:column;gap:6px"><b style="font-family:{HEAD};font-size:30px;line-height:1.05;letter-spacing:-0.01em">{label}</b><span style="font-size:19px;color:#A9BEDD">{addr}</span></span></a>''')
    return "\n".join(out)


def photo_card(key, name, line, credit, pos, band):
    k, c, _, blabel = band
    return f'''<figure style="margin:0;display:flex;flex-direction:column;gap:18px;min-width:0">
<div style="position:relative;height:408px;border-radius:18px;overflow:hidden;background:#C9D3E0">
<img src="photos/{key}.jpg" alt="{name} observatory" style="width:100%;height:100%;object-fit:cover;object-position:{pos};display:block">
<div style="position:absolute;left:18px;top:18px;display:flex;align-items:center;gap:10px;background:rgba(255,255,255,0.94);border-radius:999px;padding:8px 18px 8px 12px;font-size:22px;font-weight:700;color:{INK}">
<span style="width:20px;height:20px;border-radius:10px;background:{c};display:block"></span>{blabel} band</div>
</div>
<figcaption style="display:flex;flex-direction:column;gap:6px">
<div style="font-family:{HEAD};font-weight:700;font-size:44px;line-height:1.05;letter-spacing:-0.01em">{name}</div>
<div style="font-size:23px;line-height:1.3;color:{INK2}">{line}</div>
<div style="font-size:18px;color:{MUTED}">Photo: {credit}</div>
</figcaption></figure>'''


def group(title, blurb, specs):
    cells = "\n".join(f'<div>{chart(sp, CW, CH)}</div>' for sp in specs)
    return f'''<section style="background:{SURF};border:1.5px solid {RULE};border-radius:22px;padding:30px 36px 28px;display:flex;flex-direction:column;gap:22px;min-width:0">
<div style="display:flex;flex-direction:column;gap:8px">
<h2 style="margin:0;font-family:{HEAD};font-size:50px;line-height:1.05;letter-spacing:-0.02em">{title}</h2>
<p style="margin:0;font-size:25px;line-height:1.4;color:{INK2}">{blurb}</p>
</div>
<div style="display:grid;grid-template-columns:repeat(2,{CW}px);justify-content:space-between;row-gap:26px">{cells}</div>
</section>'''


def legend_row():
    sw = "".join(
        f'<div style="display:flex;align-items:center;gap:12px;white-space:nowrap">'
        f'<span style="width:46px;height:6px;border-radius:3px;background:{c};display:block"></span>'
        f'<span style="font-size:25px;font-weight:700">{name}</span><span style="font-size:23px;color:{INK2}">{band}</span></div>'
        for k, c, name, band in BANDS)
    g22, g134, g12 = gap("HCFC22"), gap("HFC134a"), gap("CFC12")
    return f'''<div style="display:flex;align-items:center;gap:44px">
<div style="font-size:22px;font-weight:800;letter-spacing:0.14em;color:{INK2};flex:none">READING THE CHARTS</div>
<div style="display:flex;gap:34px;flex:none">{sw}</div>
<div style="font-size:23px;line-height:1.35;color:{INK};flex:1;min-width:0">Each line is the yearly average for one latitude band. <b>Lines spread apart</b> mean the gas is still being released, mostly in the north (HCFC-22: north {g22:.0f} ppt above south in 2025). <b>Lines together</b> mean emissions have nearly stopped (CFC-12: {g12:.2f} ppt apart).</div>
</div>'''


def build():
    noaa, cires = logo_svgs()
    cfc11 = load("CFC11")
    first, last = min(cfc11), max(cfc11)
    left = group("Phased out under the Montreal Protocol",
                 "Production of these ozone destroyers is banned worldwide. Every observatory now sees them falling.",
                 LEFT)
    right = group("Being phased out (HCFCs) or phased down (HFCs)",
                  "HCFCs have stopped rising. HFCs spare the ozone layer but trap heat, so they are now being phased down.",
                  RIGHT)
    photos = "\n".join(photo_card(*p, b) for p, b in zip(PHOTOS, BANDS))
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Atmospheric Baseline Observatories</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&amp;family=Space+Grotesk:wght@500;700&amp;display=swap" rel="stylesheet">
<style>
@page {{ size: 36in 24in; margin: 0 }}
body {{ margin: 0; background: {BG} }}
sub {{ font-size: 0.68em; line-height: 0 }}
</style></head><body>
<div style="width:{W}px;height:{H}px;box-sizing:border-box;position:relative;overflow:hidden;background:{BG};color:{INK};font-family:{BODY};display:flex;flex-direction:column">

<header style="flex:none;height:316px;background:{NAVY};color:#FFFFFF;box-sizing:border-box;padding:0 {PAD}px;display:flex;align-items:center;gap:56px">
<div style="flex:1;display:flex;flex-direction:column;gap:16px;min-width:0">
<div style="font-size:26px;font-weight:700;letter-spacing:0.16em;color:#A9BEDD">NOAA GLOBAL MONITORING LABORATORY</div>
<h1 style="margin:0;font-family:{HEAD};font-weight:700;font-size:118px;line-height:0.95;letter-spacing:-0.035em">Atmospheric Baseline Observatories</h1>
<p style="margin:0;font-size:34px;line-height:1.35;color:#D5DEEA">From the Arctic to the South Pole, four remote observatories sample clean air to see whether the Montreal Protocol is working.</p>
</div>
<div style="flex:none">{globe()}</div>
</header>

<main style="flex:1;box-sizing:border-box;padding:44px {PAD}px 0;display:flex;flex-direction:column;gap:36px;min-height:0">
<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:36px">{photos}</div>
{legend_row()}
<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:56px">{left}{right}</div>
</main>

<footer style="flex:none;height:168px;margin-top:36px;background:{NAVY};color:#FFFFFF;box-sizing:border-box;padding:0 {PAD}px;display:flex;align-items:center;gap:56px">
<div style="flex:1;font-size:22px;line-height:1.45;color:#A9BEDD;min-width:0"><b style="color:#FFFFFF">Data:</b> NOAA GML Halocarbons &amp; other Atmospheric Trace Species (HATS) flask and in situ measurements from the observatories and partner sites. Annual means for four latitude bands, {first}–{last}, from github.com/duttong/GML_means. Chemical abundances in parts per trillion (ppt) of dry air. gml.noaa.gov/hats</div>
<div style="flex:none;display:flex;align-items:center;gap:48px">{qr_blocks()}</div>
<div style="flex:none;display:flex;align-items:center;gap:56px">
<a href="https://www.noaa.gov" style="display:block">{noaa}</a>
<a href="https://cires.colorado.edu" style="display:block;background:#FFFFFF;border-radius:14px;padding:6px 16px">{cires}</a>
</div>
</footer>
</div>
</body></html>
'''
    (HERE / "poster.html").write_text(html)
    print("wrote", HERE / "poster.html")


WEB_GASES = ["CFC11", "CFC12", "CH3CCl3", "CCl4", "CH3Br",
             "HCFC22", "HCFC141b", "HFC134a", "HFC152a", "HFC143a"]


def update_web():
    """Rewrite the `const DATA = ...;` line in index.html: {gas: {year: [HN, LN, LS, HS, Global]}}."""
    import json
    page = HERE / "index.html"
    if not page.exists():
        return
    data = {g: {str(y): [round(v[k], 3) for k in ("HN", "LN", "LS", "HS", "Global")]
                for y, v in sorted(load(g).items())} for g in WEB_GASES}
    line = "const DATA = " + json.dumps(data, separators=(",", ":")) + ";"
    html = re.sub(r"^const DATA = .*;$", lambda _: line, page.read_text(), count=1, flags=re.M)
    page.write_text(html)
    print("updated data in", page)


if __name__ == "__main__":
    build()
    update_web()
