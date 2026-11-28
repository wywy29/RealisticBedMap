"""
Poster 3D figure: DEMOGORGN vs this study's 10 m bed, Pine Island Glacier.
    a  DEMOGORGN realization (500 m), 3D
    b  this study: the same realization, super-resolved and with fine bumps added (10 m), 3D
    plus a 2 x 2 km close-up of each, where the fine bumps can be seen

Both use the same 20 x 20 km box: the one make_fine_bed.py made (fine_beds/).
Runs on your PC, in glyproject (same folder as make_figures.py).

Run (after make_fine_bed.py res=10):
    python make_class_figure.py

Saves figures/class_figure.png (600 dpi)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, Normalize, LinearSegmentedColormap

from make_figures import HERE, tif, pick_box, detrended, study_versions, fill_to, fine_files

R = "pig"
OUT = HERE / "figures"
CMAP = LinearSegmentedColormap.from_list("bed", plt.cm.gist_earth(np.linspace(0.18, 0.92, 256)))
VEX = 8            # vertical exaggeration, whole box
VEX_ZOOM = 4       # vertical exaggeration, close-ups
DRAW = 40.0        # m: the whole 20 km box is drawn every 40 m (500 x 500 facets); close-ups at full 10 m
ZOOM = 2000.0      # m, close-up size

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7.5, "pdf.fonttype": 42})


def surface(ax, z, res, norm, vex, title, sub):
    ny, nx = z.shape
    size = nx * res
    X, Y = np.meshgrid(np.arange(nx) * res / 1000, np.arange(ny)[::-1] * res / 1000)
    rgb = LightSource(azdeg=315, altdeg=35).shade(z, cmap=CMAP, norm=norm, vert_exag=vex, dx=res, dy=res,
                                                   blend_mode="soft")
    ax.plot_surface(X, Y, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    zr = max(abs(norm.vmin), abs(norm.vmax))
    ax.set_zlim(-zr, zr)
    t = float(np.round(zr / 2, -1 if zr < 300 else -2)) or float(np.round(zr / 2, 0))
    ax.set_zticks([-t, 0, t])
    ax.set_box_aspect((1, 1, vex * 2 * zr / size))
    ax.view_init(elev=32, azim=-62)
    ax.set_xlabel("km", fontsize=6.5, labelpad=-6)
    ax.set_ylabel("km", fontsize=6.5, labelpad=-6)
    ax.set_zlabel("m", fontsize=6.5, labelpad=-6)
    ax.tick_params(labelsize=5.5, pad=-2)
    ax.text2D(0.04, 0.97, title, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold")
    ax.text2D(0.04, 0.89, sub, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="#333333")


def main():
    OUT.mkdir(exist_ok=True)
    label, folder = study_versions()[-1]
    files, res = fine_files(R)
    if not files:
        raise SystemExit("No fine beds found. Run:  python make_fine_bed.py res=10")
    print(f"loading {files[0].name} and DEMOGORGN for the same box ...")
    fine = tif(files[0])
    xs, ys = fine.x.values, fine.y.values
    z_ours = fine.values.astype("float64")
    z_dem = fill_to(tif(sorted((HERE / "demogorgn_real").glob(f"{R}_seed*.tif"))[0]), xs, ys)
    try:
        _, speed = pick_box(R, folder)
    except Exception:
        speed = None

    # whole box, drawn every 40 m; overall slope removed
    k = max(1, int(round(DRAW / res)))
    big = [detrended(z[::k, ::k]) for z in (z_dem, z_ours)]
    lim = max(np.nanpercentile(np.abs(z), 99.5) for z in big)
    norm = Normalize(-lim, lim)
    # close-up: 2 km square in the middle, full resolution, its own slope removed
    n = int(round(ZOOM / res))
    i0 = (z_ours.shape[0] - n) // 2
    zoom = [detrended(z[i0:i0 + n, i0:i0 + n]) for z in (z_dem, z_ours)]
    zlim = max(np.nanpercentile(np.abs(z), 99.5) for z in zoom)
    znorm = Normalize(-zlim, zlim)
    box_km = len(xs) * res / 1000

    fig = plt.figure(figsize=(8.0, 7.0))
    surface(fig.add_axes([0.02, 0.47, 0.43, 0.45], projection="3d"), big[0], res * k, norm, VEX,
            "a  DEMOGORGN (500 m)", f"{box_km:g} × {box_km:g} km")
    surface(fig.add_axes([0.46, 0.47, 0.43, 0.45], projection="3d"), big[1], res * k, norm, VEX,
            f"b  This study ({res:g} m)", f"the same realization, {box_km:g} × {box_km:g} km")
    surface(fig.add_axes([0.02, 0.0, 0.43, 0.45], projection="3d"), zoom[0], res, znorm, VEX_ZOOM,
            "c  DEMOGORGN, close-up", f"{ZOOM / 1000:g} × {ZOOM / 1000:g} km in the middle of a")
    surface(fig.add_axes([0.46, 0.0, 0.43, 0.45], projection="3d"), zoom[1], res, znorm, VEX_ZOOM,
            "d  This study, close-up", f"{ZOOM / 1000:g} × {ZOOM / 1000:g} km in the middle of b")
    for (y0, nm, lab) in [(0.56, norm, "Bed height (m),\noverall slope removed"),
                          (0.09, znorm, "Bed height (m),\noverall slope removed")]:
        cax = fig.add_axes([0.905, y0, 0.012, 0.27])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=nm, cmap=CMAP), cax=cax, extend="both")
        cb.set_label(lab, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    fig.suptitle("Bed under Pine Island Glacier: DEMOGORGN vs. this study", fontsize=10, fontweight="bold", y=0.99)
    sub = "overall slope removed · vertical exaggeration " + f"{VEX}× (a, b), {VEX_ZOOM}× (c, d)"
    if speed is not None:
        sub = f"grounded ice flowing ~{speed:.0f} m/yr · " + sub
    fig.text(0.5, 0.955, sub, ha="center", fontsize=7, color="#333333")
    fig.savefig(OUT / "class_figure.png", dpi=600)
    plt.close(fig)
    print("Saved figures/class_figure.png")


if __name__ == "__main__":
    main()
