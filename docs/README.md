# The Hole Story: outreach materials

Classroom materials for high school students that explain CFCs and ozone
depletion with the NOAA/GML annual means produced by this repository.

| File | What it is |
|---|---|
| `index.html` | Interactive web page: chain-reaction animation, a gas explorer with hover values and latitude bands, the CFC-11 "case file", a report card and "read the graph" questions. A single self-contained file. |
| `update_web_data.py` | Refreshes the data embedded in `index.html` from `gml_annual_means/data_files`. |
| `poster/The_Hole_Story_poster_24x36.pdf` | Print-ready poster, 24 × 36 in (vector). The 2:3 shape also prints at 12 × 18 or 16 × 24 in. |
| `poster/The_Hole_Story_poster_24x36.png` | The same poster as a 4608 × 6912 px image. |
| `poster/poster.html` | Poster source (2304 × 3456 px at 96 px/in). |
| `poster/make_pdf.js` | Re-renders the poster PDF and PNG from `poster.html`. |
| `poster/logos/` | NOAA and CIRES logos (SVG) used in the poster's bottom row. |

## Data

Both pieces use the January–December ("jul") yearly files written by
`gml_annualmeans.py`: global means and the four semi-hemispheric means
(HN, LN, LS, HS), 1978–2025 for CFC-11. The web page also includes CFC-12,
CFC-113, CCl4, CH3CCl3, halon-1211, HCFC-22, HCFC-141b and HFC-134a.

Facts not taken from these data files are cited on the page and poster:
gas lifetimes (SPARC 2013; WMO/UNEP 2022) and ozone recovery dates
(WMO/UNEP Scientific Assessment of Ozone Depletion, 2022).

## Logos

- `noaa_logo.svg`: the NOAA emblem, from Wikimedia Commons (`File:NOAA_logo.svg`, public domain as a work of the U.S. federal government). Use follows NOAA's emblem and logo policy: https://www.noaa.gov/office-of-communication/about-noaa-emblem-and-logo
- `cires_logo.svg`: the CIRES logo as served on https://cires.colorado.edu. Guidance and other versions: https://ciresconnect.colorado.edu/visual-assets/cires-logos

The poster and web page show them as two separate marks: the NOAA emblem on its own, and the CIRES logo on a white tile so its black lettering and dark triangle stay legible on dark backgrounds.

## Updating the web page

After a full run of `gml_annualmeans.py`:

```bash
python docs/update_web_data.py
```

The page's text (for example "212 ppt in 2025" and the timeline) is written by
hand, so check it after adding a new year. The charts, tiles, table and report
card are computed from the embedded data.

The poster's charts were generated once from the 1978–2025 data and are
embedded in `poster.html`; they do not update automatically.

## Publishing with GitHub Pages

In the repository's **Settings → Pages**, choose **Deploy from a branch**, then
select the branch and the `/docs` folder. The page will be served at
`https://<owner>.github.io/GML_means/`.

## Atmospheric Baseline Observatories poster (`abo_poster/`)

A 36 × 24 in landscape poster that replaces `ABO_poster_ODS_trends_2023.pptx`.
It pairs the four NOAA GML baseline observatories (Barrow, Mauna Loa, American Samoa,
South Pole) with the four latitude-band annual means in `gml_annual_means/data_files`
(HN, LN, LS, HS), for ten gases controlled by the Montreal Protocol and its Kigali Amendment.

- `build_poster.py` reads the `*_jul_yearly.csv` files and writes `poster.html`.
- `make_pdf.js` renders `ABO_ODS_trends_poster_36x24.pdf` and a 2× PNG.
- `make_qr.py` makes the footer QR codes in `qr/` (needs `pip install segno`); rerun it only if the links change.
- `index.html` is the interactive web version; `build_poster.py` also refreshes its data.
- `photos/` holds the observatory photos from the 2023 PowerPoint (credits: Ross Burgener,
  Matthew Martinsen, Gavin Chensue, Patrick Cullis).

To refresh after new annual means are computed:

    python3 docs/abo_poster/build_poster.py
    node docs/abo_poster/make_pdf.js
