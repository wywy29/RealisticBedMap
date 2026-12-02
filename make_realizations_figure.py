"""
Figure of all 10 m bed realizations for the same 20 x 20 km box, side by side.
Shows how the realizations differ (uncertainty) while all being realistically rough.

Runs on your PC, in glyproject (after make_fine_bed.py res=10).

Run:
    python make_realizations_figure.py

Saves figures/realizations_10m_pig.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, Normalize

from make_figures import HERE, tif, fine_files, detrended

R = "pig"
STEP = 4            # draw every 4th 10 m cell (40 m) so the figure stays a sensible size


def main():
    files, res = fine_files(R)
    if not files:
        raise SystemExit("No fine beds found. Run:  python make_fine_bed.py res=10")
    beds = [detrended(tif(f).values.astype("float64")[::STEP, ::STEP]) for f in files]
    lim = max(np.nanpercentile(np.abs(b), 99) for b in beds)
    norm = Normalize(-lim, lim)
    ls = LightSource(azdeg=315, altdeg=35)
    km = beds[0].shape[0] * res * STEP / 1000

    n = len(beds)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.6 * rows + 0.8), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i >= n:
            continue
        rgb = ls.shade(beds[i], cmap=plt.cm.gist_earth, norm=norm, vert_exag=2, dx=res * STEP,
                       dy=res * STEP, blend_mode="soft")
        ax.imshow(rgb, extent=(0, km, 0, km))
        ax.set_title(f"Realization {i + 1}", fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.18, wspace=0.04, hspace=0.12)
    cax = fig.add_axes([0.3, 0.10, 0.4, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=plt.cm.gist_earth), cax=cax,
                      orientation="horizontal", extend="both")
    cb.set_label("Bed height (m), overall slope removed", fontsize=9)
    fig.suptitle(f"{n} realizations of the 10 m bed, the same {km:g} × {km:g} km under Pine Island Glacier",
                 fontsize=12, fontweight="bold")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / f"realizations_10m_{R}.png", dpi=200)
    plt.close(fig)
    print(f"Saved figures/realizations_10m_{R}.png")


if __name__ == "__main__":
    main()
