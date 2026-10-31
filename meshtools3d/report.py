"""
Deviation report: coloured views, a histogram and a statistics table in one
self-contained HTML file (images embedded), suitable for sending to a client.
"""

import base64
import datetime as _dt
import html
import io
from pathlib import Path

import numpy as np

from . import APP_URL, __version__
from .compare import tolerance_colormap


def colour_limit(dev, tol):
    """Symmetric colour range: covers 99% of points, at least 3x the tolerance."""
    return float(max(np.percentile(np.abs(dev), 99), 3 * tol, 1e-6))


def render_views(mesh, dev, tol, limit, size=(900, 700), views=("iso", "top", "front"),
                 labels=()):
    """
    PNG bytes of the colour-mapped mesh from standard directions (off-screen).
    labels: (point, text, colour) callouts drawn on every view.
    """
    import pyvista as pv

    m = mesh.copy(deep=False)
    m.point_data["deviation"] = np.asarray(dev)
    cmap = tolerance_colormap(tol, limit)
    out = {}
    for v in views:
        p = pv.Plotter(off_screen=True, window_size=size)
        p.set_background("white")
        p.add_mesh(m, scalars="deviation", cmap=cmap, clim=(-limit, limit), specular=0.2,
                   scalar_bar_args={"title": "Deviation", "fmt": "%.3g", "color": "black",
                                    "vertical": True, "position_x": 0.86, "position_y": 0.15,
                                    "height": 0.7, "n_labels": 7, "title_font_size": 22,
                                    "label_font_size": 18})
        for pt, text, colour in labels:
            p.add_point_labels(np.asarray([pt], float), [text], font_size=18,
                               text_color="white", shape_color=colour, shape_opacity=0.9,
                               point_color=colour, point_size=12,
                               render_points_as_spheres=True, always_visible=True)
        {"iso": p.view_isometric, "top": p.view_xy, "front": p.view_xz,
         "right": p.view_yz}[v]()
        p.reset_camera()
        out[v] = _png(p.screenshot(return_img=True))
        p.close()
    return out


def _png(rgb):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def histogram_png(dev, tol, limit, weights=None, figsize=(7, 3.2), dpi=110):
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=dpi)
    draw_histogram(fig.add_subplot(111), dev, tol, limit, weights=weights)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def draw_histogram(ax, dev, tol, limit, bins=60, dark=False, weights=None):
    cmap = tolerance_colormap(tol, limit)
    d = np.clip(np.asarray(dev), -limit, limit)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    counts, edges = np.histogram(d, bins=bins, range=(-limit, limit), weights=w)
    mids = (edges[:-1] + edges[1:]) / 2
    pct = counts / max(w.sum(), 1e-300) * 100
    ax.bar(mids, pct, width=edges[1] - edges[0], color=cmap((mids + limit) / (2 * limit)),
           edgecolor="none")
    fg = "#d6d8dc" if dark else "#333333"
    for x in (-tol, tol):
        ax.axvline(x, color=fg, lw=1, ls="--")
    ax.set_xlabel("deviation", color=fg)
    ax.set_ylabel("% of surface" if weights is not None else "% of points", color=fg)
    ax.tick_params(colors=fg, labelsize=8)
    for s in ax.spines.values():
        s.set_color(fg)
    if dark:
        ax.set_facecolor("#1f2023")
        ax.figure.set_facecolor("#1f2023")


def stats_rows(s, units="mm"):
    u = f" {units}" if units else ""
    return [
        ("Points compared", f"{s['points']:,}"),
        ("Tolerance", f"&plusmn;{s['tol']:.4g}{u}"),
        ("Within tolerance" + (" (of surface area)" if s.get("by_area") else ""),
         f"<b>{s['within']:.1f}%</b>"),
        ("Above (+, extra material)", f"{s['above']:.1f}%"),
        ("Below (&minus;, missing material)", f"{s['below']:.1f}%"),
        ("Mean", f"{s['mean']:+.4f}{u}"),
        ("Mean absolute", f"{s['mean_abs']:.4f}{u}"),
        ("Standard deviation", f"{s['std']:.4f}{u}"),
        ("RMS", f"{s['rms']:.4f}{u}"),
        ("95% of " + ("the surface" if s.get("by_area") else "points") + " within",
         f"&plusmn;{s['p95_abs']:.4f}{u}"),
        ("Largest +", f"{s['max']:+.4f}{u}"),
        ("Largest &minus;", f"{s['min']:+.4f}{u}"),
    ]


def image_data_uri(data, mime="image/png"):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def build_html(meta, stats, images, histogram, callouts=(), units="mm", branding=None,
               job=None, extremes=(), sections=()):
    """
    meta:      ref, test, alignment, rms, (optional) title
    branding:  company, contact (multi-line), logo (bytes), logo_mime
    job:       job, customer, part, operator, notes  (any may be empty)
    extremes:  (label, point, deviation) for the automatically found worst points
    callouts:  (point, deviation) picked by hand
    sections:  dicts from section.report_entry (title, png, summary)
    """
    esc = html.escape
    branding, job = branding or {}, job or {}

    def img(b, alt):
        return f"<img alt='{alt}' src='{image_data_uri(b)}'>"

    def table(rows):
        return "<table>" + "".join(f"<tr><th>{a}</th><td>{b}</td></tr>" for a, b in rows) + \
            "</table>"

    title = esc(meta.get("title") or "Deviation report")
    head = ""
    if branding.get("company") or branding.get("logo"):
        logo = (f"<img class='logo' alt='logo' src='"
                f"{image_data_uri(branding['logo'], branding.get('logo_mime', 'image/png'))}'>"
                if branding.get("logo") else "")
        contact = "<br>".join(esc(x) for x in (branding.get("contact") or "").splitlines()
                              if x.strip())
        head = (f"<header>{logo}<div class='co'><b>{esc(branding.get('company') or '')}</b>"
                f"<br>{contact}</div></header>")
    job_rows = [(lbl, esc(str(job[k]))) for k, lbl in
                (("job", "Job number"), ("customer", "Customer"), ("part", "Part"),
                 ("operator", "Inspected by")) if job.get(k)]
    job_rows.append(("Date", _dt.datetime.now().strftime("%Y-%m-%d %H:%M")))
    part_rows = [("Reference", esc(str(meta["ref"]))),
                 ("Compared part", esc(str(meta["test"]))),
                 ("Alignment", esc(str(meta["alignment"]))),
                 ("Fit (RMS of best 90%)", f"{meta['rms']:.4f} {units}")]
    views = "".join(f"<figure>{img(b, k)}<figcaption>{k.capitalize()} view</figcaption>"
                    f"</figure>" for k, b in images.items())

    def points_table(heading, rows):
        return (f"<h2>{heading}</h2><table><tr><th></th><th>X</th><th>Y</th><th>Z</th>"
                "<th>Deviation</th></tr>" + "".join(
                    f"<tr><td>{esc(str(lbl))}</td><td>{p[0]:.3f}</td><td>{p[1]:.3f}</td>"
                    f"<td>{p[2]:.3f}</td><td><b>{d:+.4f}</b></td></tr>" for lbl, p, d in rows)
                + "</table>")
    pts = ""
    if extremes:
        pts += points_table("Largest deviations", extremes)
    if callouts:
        pts += points_table("Measured points",
                            [(i, p, d) for i, (p, d) in enumerate(callouts, 1)])
    secs = ""
    if sections:
        secs = "<h2>Sections</h2>" + "".join(
            f"<figure class='section'>{img(sc['png'], esc(sc['title']))}<figcaption>"
            f"<b>{esc(sc['title'])}</b> &middot; largest + {sc['summary']['largest +']:+.4f}"
            f" &middot; largest &minus; {sc['summary']['largest -']:+.4f} &middot; mean"
            f" absolute {sc['summary']['mean abs']:.4f} {units} &middot;"
            f" {sc['summary']['within']:.0f}% of the outline within tolerance"
            f"</figcaption></figure>" for sc in sections)
    notes = (f"<h2>Notes</h2><p>{'<br>'.join(esc(x) for x in job['notes'].splitlines())}</p>"
             if job.get("notes") else "")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
 body {{ font: 15px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color:#222;
        max-width: 1000px; margin: 24px auto; padding: 0 16px; }}
 header {{ display:flex; align-items:center; justify-content:space-between; gap:24px;
          border-bottom: 2px solid #222; padding-bottom: 12px; margin-bottom: 18px; }}
 header .logo {{ max-height: 70px; max-width: 280px; }}
 header .co {{ text-align:right; color:#444; font-size: 13px; }}
 h1 {{ margin-bottom: 4px; }} .sub {{ color:#666; margin-top:0; }}
 table {{ border-collapse: collapse; margin: 8px 0 20px; }}
 th, td {{ text-align:left; padding: 5px 14px 5px 0; border-bottom: 1px solid #e5e5e5; }}
 th {{ font-weight: 600; color:#444; }}
 .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items:start; }}
 figure {{ margin: 0 0 16px; }} figure img, .hist img {{ width:100%; border:1px solid #ddd; }}
 figcaption {{ color:#666; font-size: 13px; }}
 figure.section img {{ width:100%; border:1px solid #ddd; }}
 .views {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap:16px; }}
 footer {{ color:#888; font-size: 12px; margin-top: 30px; border-top: 1px solid #e5e5e5;
          padding-top: 10px; }}
 footer a {{ color:#888; }}
 @media (max-width: 700px) {{ .grid {{ grid-template-columns: 1fr; }} header {{ flex-direction:
   column; align-items:flex-start; }} header .co {{ text-align:left; }} }}
 @media print {{ body {{ margin: 0 auto; }} figure, table {{ break-inside: avoid; }} }}
</style></head><body>
{head}
<h1>{title}</h1>
<p class="sub">Signed distance from each point of the compared part to the reference surface.
Positive (yellow&ndash;red) = extra material, negative (cyan&ndash;blue) = missing material,
green = within tolerance.</p>
<div class="grid"><div><h2>Job</h2>{table(job_rows)}<h2>Parts</h2>{table(part_rows)}</div>
<div><h2>Results</h2>{table(stats_rows(stats, units))}</div></div>
<h2>Distribution</h2><div class="hist">{img(histogram, "histogram")}</div>
<h2>Views</h2><div class="views">{views}</div>
{secs}
{pts}
{notes}
<footer>Report made with <a href="{APP_URL}/?utm_source=3dmeshcompare&utm_medium=report">3D Mesh Compare</a>
{__version__} &middot; <a href="{APP_URL}/?utm_source=3dmeshcompare&utm_medium=report">{APP_URL.split('//')[1]}</a>
</footer>
</body></html>"""


def extreme_labels(extremes):
    """Callout labels for the views: worst + in red, worst - in blue."""
    return [(p, f"{lbl} {d:+.3f}", "#c62828" if d > 0 else "#1565c0")
            for lbl, p, d in extremes]


def write_report(path, meta, mesh, dev, tol, callouts=(), units="mm", branding=None,
                 job=None, auto_extremes=True, ref=None, section_planes=()):
    """section_planes: planes (see section.py) to add as section views; needs ref."""
    from .compare import extreme_points, statistics, vertex_areas

    w = vertex_areas(mesh)
    limit = colour_limit(dev, tol)
    stats = statistics(dev, tol, w)
    extremes = extreme_points(mesh.points, dev) if auto_extremes else []
    labels = extreme_labels(extremes) + [(p, f"{i}: {d:+.3f}", "#202226")
                                         for i, (p, d) in enumerate(callouts, 1)]
    images = render_views(mesh, dev, tol, limit, labels=labels)
    hist = histogram_png(dev, tol, limit, w)
    sections = []
    if section_planes:
        from . import section as S
        for plane in section_planes:
            sec = S.compute(ref, mesh, dev, plane)
            if sec is not None:
                sections.append(S.report_entry(sec, tol, limit))
    Path(path).write_text(build_html(meta, stats, images, hist, callouts, units, branding,
                                     job, extremes, sections), encoding="utf-8")
    return stats
