"""
Location map for the poster: Pine Island Glacier, grounding line, lat/lon grid,
the 20 x 20 km box used for the 10 m beds, and an Antarctica inset.

Runs on your PC, in glyproject (same folder as make_figures.py).
Needs cartopy:   pip install cartopy

Run:
    python make_location_map.py

Saves figures/location_map.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LightSource

from make_figures import HERE, tif, study_versions, fine_files

PS = ccrs.SouthPolarStereo(true_scale_latitude=-71)      # = EPSG:3031
PC = ccrs.PlateCarree()
OCEAN, SHELF, ROCK = "#9ecae1", "#eef4f8", "#8c8c8c"
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 11})


def main():
    label, folder = study_versions()[-1]
    files, _ = fine_files("pig")
    if not files:
        raise SystemExit("No fine beds found. Run:  python make_fine_bed.py res=10")
    fb = tif(files[0])
    bx0, bx1 = float(fb.x.min()), float(fb.x.max())
    by0, by1 = float(fb.y.min()), float(fb.y.max())

    ref = tif(folder / "pig_grounded_250m.tif")
    xs, ys = ref.x.values[::2], ref.y.values[::2]                    # 500 m is plenty for a map
    X, Y = xr.DataArray(xs, dims="x"), xr.DataArray(ys, dims="y")
    bed = tif(sorted(folder.glob("pig_seed*_250m.tif"))[0]).interp(x=X, y=Y).values
    mpath = HERE / "cropped" / "pig_bedmachine_mask.tif"
    if mpath.exists():      # BedMachine: 0 ocean, 1 ice-free land, 2 grounded, 3 floating
        m = tif(mpath).interp(x=X, y=Y, method="nearest").values
    else:
        m = np.where(ref.interp(x=X, y=Y).values > 0.5, 2, 0)
    g = m == 2
    shade = LightSource(315, 40).hillshade(np.where(np.isfinite(bed), bed, np.nanmean(bed)),
                                           vert_exag=3, dx=500, dy=500)
    img = np.empty(bed.shape + (3,))
    img[:] = matplotlib.colors.to_rgb(OCEAN)
    img[m == 3] = matplotlib.colors.to_rgb(SHELF)
    img[m == 1] = matplotlib.colors.to_rgb(ROCK)
    grey = 0.55 + 0.4 * shade
    img[g] = np.stack([grey, grey, grey], -1)[g]
    ext = (xs[0] - 250, xs[-1] + 250, ys[-1] - 250, ys[0] + 250)

    # zoom in on the box and the ice shelf in front of it (square, ~200 km across)
    bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
    view = (bcx - 120e3, bcx + 80e3, bcy - 150e3, bcy + 50e3)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0.08, 0.06, 0.88, 0.86], projection=PS)
    ax.set_extent(view, PS)
    ax.imshow(img, extent=ext, origin="upper", transform=PS, interpolation="nearest")
    ax.contour(xs, ys, g.astype(float), levels=[0.5], colors="black", linewidths=1.2, transform=PS)
    for ec, lw in [("white", 4), ("#d7301f", 2.2)]:
        ax.add_patch(mpatches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, transform=PS, fill=False,
                                        ec=ec, lw=lw, zorder=5))
    ax.text(bx1 + 5e3, bcy, "20 km box\n(our 10 m bed)", transform=PS, fontsize=11,
            fontweight="bold", color="#d7301f", va="center", ha="left", zorder=6, path_effects=HALO)
    ax.text(bx0 - 8e3, by1 + 10e3, "Pine Island Glacier", transform=PS, fontsize=11, ha="center",
            va="bottom", style="italic", zorder=6, path_effects=HALO)
    LATS, LONS = np.arange(-77, -73, 0.5), np.arange(-110, -90, 2)
    ax.gridlines(crs=PC, draw_labels=False, color="#333333", lw=0.4, alpha=0.6, linestyle="--",
                 xlocs=LONS, ylocs=LATS)
    # label each grid line where it meets the edge: latitudes (near-vertical here) at the top,
    # longitudes (near-horizontal here) at the right; skip spots under the inset and legend
    W, Hh = view[1] - view[0], view[3] - view[2]
    pad = 0.02 * W
    fx = lambda q: (q[:, 0] - view[0]) / W
    fy = lambda q: (q[:, 1] - view[2]) / Hh
    def ok(q):
        inside = (fx(q) > 0.02) & (fx(q) < 0.98) & (fy(q) > 0.02) & (fy(q) < 0.98)
        under_inset = (fx(q) < 0.33) & (fy(q) > 0.66)
        under_legend = (fx(q) > 0.62) & (fy(q) < 0.24)
        return inside & ~under_inset & ~under_legend
    box = dict(fc="white", ec="none", alpha=0.85, pad=1.5)
    for lat in LATS:
        q = PS.transform_points(PC, np.linspace(-120, -80, 4000), np.full(4000, lat))[:, :2]
        q = q[ok(q)]
        if len(q) and fy(q).max() > 0.85:
            x, y = q[np.argmax(q[:, 1])]
            ax.text(x, y, f"{abs(lat):g}°S", transform=PS, fontsize=10, ha="center", va="top",
                    bbox=box, zorder=7)
    for lon in LONS:
        q = PS.transform_points(PC, np.full(4000, lon), np.linspace(-80, -70, 4000))[:, :2]
        q = q[ok(q)]
        if len(q) and fx(q).max() > 0.85:
            x, y = q[np.argmax(q[:, 0])]
            ax.text(x, y, f"{abs(lon):g}°W", transform=PS, fontsize=10, ha="right", va="center",
                    bbox=box, zorder=7)
    x0, y0 = view[0] + 0.06 * (view[1] - view[0]), view[2] + 0.05 * (view[3] - view[2])
    ax.plot([x0, x0 + 50e3], [y0, y0], color="black", lw=3, transform=PS, solid_capstyle="butt", zorder=6)
    ax.text(x0 + 25e3, y0 + 3e3, "50 km", transform=PS, ha="center", va="bottom", fontsize=10, zorder=6,
            path_effects=HALO)
    ax.set_title("Study area: Pine Island Glacier", fontsize=13, fontweight="bold")

    # Antarctica inset, top left
    p = ax.get_position()
    s = 0.26 * p.width
    ins = fig.add_axes([p.x0 + 0.005, p.y1 - s - 0.005, s, s], projection=PS)
    ins.set_extent([-180, 180, -90, -64], PC)
    ins.set_facecolor(OCEAN)
    ins.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), facecolor="white", edgecolor="none")
    ins.add_feature(cfeature.NaturalEarthFeature("physical", "antarctic_ice_shelves_polys", "50m"),
                    facecolor=SHELF, edgecolor="#7a8a96", lw=0.2)
    ins.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", "50m"), facecolor="none",
                    edgecolor="#333333", lw=0.3)
    ins.plot(bcx, bcy, "o", color="#d7301f", ms=6, mec="white", mew=1, transform=PS)

    handles = [mpatches.Patch(fc="#bbbbbb", label="Grounded ice"),
               mpatches.Patch(fc=SHELF, ec="#7a8a96", lw=0.4, label="Floating ice shelf"),
               mpatches.Patch(fc=OCEAN, label="Ocean"),
               mlines.Line2D([], [], color="black", lw=1.2, label="Grounding line")]
    ax.legend(handles=handles, loc="lower right", fontsize=9.5, frameon=True, framealpha=0.85,
              edgecolor="none")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "location_map.png", dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved figures/location_map.png")


if __name__ == "__main__":
    main()
