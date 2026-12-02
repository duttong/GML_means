#!/usr/bin/env python3
"""Make the QR codes printed in the ABO poster footer (needs: pip install segno).

    python3 docs/abo_poster/make_qr.py

Writes qr/abo_page.svg and qr/hole_story.svg; build_poster.py inlines them.
"""
from pathlib import Path

import segno

HERE = Path(__file__).resolve().parent
CODES = {
    "abo_page": "https://duttong.github.io/GML_means/abo_poster/",
    "hole_story": "https://duttong.github.io/GML_means/",
}

for name, url in CODES.items():
    qr = segno.make(url, error="m", micro=False)
    out = HERE / "qr" / f"{name}.svg"
    out.parent.mkdir(exist_ok=True)
    # border=4 is the quiet zone scanners need; navy on white matches the poster
    qr.save(out, kind="svg", scale=1, border=4, dark="#0E1F3A", light="#FFFFFF",
            xmldecl=False, svgclass=None, lineclass=None, nl=False)
    print(f"{out.name}: version {qr.version}, {qr.symbol_size(border=4)[0]} modules with quiet zone -> {url}")
