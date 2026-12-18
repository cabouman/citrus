"""Compare CITRUS with the Geant4 + NCrystal reference (and the Python Monte Carlo) on one view of the phantom.

Usage: python compare_g4.py <geant4_production_dir> <citrus.npz> <python_mc.npz> <figure.png>
"""

from __future__ import annotations

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phantom import GEOMETRY  # noqa: E402

if __name__ == "__main__":
    production, citrus_path, mc_path, figure = sys.argv[1:5]
    rows, cols = GEOMETRY.num_det_rows, GEOMETRY.num_det_channels
    scatter = np.zeros((rows, cols))
    primary = np.zeros((rows, cols))
    histories = 0
    for info in sorted(glob.glob(os.path.join(production, "*_info.txt"))):
        prefix = info[:-len("_info.txt")]
        histories += int(open(info).read().split("histories ")[1].split()[0])
        scatter += np.fromfile(prefix + "_scatter.bin").reshape(rows, cols)
        primary += np.fromfile(prefix + "_primary.bin").reshape(rows, cols)
    open_per_pixel = histories * GEOMETRY.delta_det_row * GEOMETRY.delta_det_channel / (
        GEOMETRY.num_det_rows * GEOMETRY.delta_det_row * GEOMETRY.num_det_channels * GEOMETRY.delta_det_channel)
    noise = np.sqrt(scatter) / open_per_pixel  # Poisson, per pixel
    g4 = {"scatter": scatter / open_per_pixel, "primary": primary / open_per_pixel}
    ci, mc = np.load(citrus_path), np.load(mc_path)
    print(f"Geant4 histories {histories:.3g}")
    for name, ref in (("Geant4+NCrystal", g4), ("Python MC", mc)):
        for k in ("scatter", "primary"):
            print(f"CITRUS / {name} {k}: mean ratio {ci[k].mean() / ref[k].mean():.4f}, "
                  f"relative L2 {np.linalg.norm(ci[k] - ref[k]) / np.linalg.norm(ref[k]):.4f}")
    print(f"Geant4 / Python MC scatter mean ratio {g4['scatter'].mean() / mc['scatter'].mean():.4f}")
    print(f"expected relative L2 from Geant4 noise alone {np.linalg.norm(noise) / np.linalg.norm(g4['scatter']):.4f}")
    chi = (ci["scatter"] - g4["scatter"]) / noise
    print(f"(CITRUS - Geant4) / noise: mean {chi.mean():.2f}, std {chi.std():.2f}")

    u = (np.arange(cols) - (cols - 1) / 2) * GEOMETRY.delta_det_channel
    ext = [u[0] - 0.125, u[-1] + 0.125, -rows * GEOMETRY.delta_det_row / 2, rows * GEOMETRY.delta_det_row / 2]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    vmax = max(ci["scatter"].max(), g4["scatter"].max())
    for a, img, title in ((ax[0, 0], ci["scatter"], "CITRUS scatter / open field"),
                          (ax[0, 1], g4["scatter"], f"Geant4 + NCrystal scatter / open field ({histories / 1e6:.0f}M)")):
        im = a.imshow(img, origin="lower", extent=ext, vmin=0, vmax=vmax)
        a.set_title(title)
        a.set_xlabel("u (cm)")
        a.set_ylabel("v (cm)")
        fig.colorbar(im, ax=a, shrink=0.8)
    im = ax[0, 2].imshow(ci["scatter"] / g4["scatter"], origin="lower", extent=ext, vmin=0.85, vmax=1.15, cmap="RdBu_r")
    ax[0, 2].set_title("Scatter ratio CITRUS / Geant4")
    ax[0, 2].set_xlabel("u (cm)")
    fig.colorbar(im, ax=ax[0, 2], shrink=0.8)
    ax[1, 0].plot(u, ci["scatter"].mean(0), "-", label="CITRUS")
    ax[1, 0].plot(u, g4["scatter"].mean(0), "o", ms=4, label="Geant4 + NCrystal")
    ax[1, 0].plot(u, mc["scatter"].mean(0), "x", ms=4, label="Python MC")
    ax[1, 0].set_ylim(0, None)
    ax[1, 0].set_title("Scatter, averaged over rows")
    ax[1, 0].set_xlabel("u (cm)")
    ax[1, 0].legend()
    ax[1, 1].plot(u, ci["primary"].mean(0), "-", label="CITRUS")
    ax[1, 1].plot(u, g4["primary"].mean(0), "o", ms=4, label="Geant4 + NCrystal")
    ax[1, 1].set_title("Primary / open field, averaged over rows")
    ax[1, 1].set_xlabel("u (cm)")
    ax[1, 1].legend()
    ratio = ci["scatter"].mean(0) / g4["scatter"].mean(0)
    band = np.sqrt((noise ** 2).sum(0)) / g4["scatter"].sum(0)
    ax[1, 2].fill_between(u, 1 - 2 * band, 1 + 2 * band, color="0.85", label="Geant4 noise, 2 sigma")
    ax[1, 2].plot(u, ratio, "k.-", label="CITRUS / Geant4")
    ax[1, 2].axhline(1, color="gray", lw=0.8)
    ax[1, 2].set_ylim(0.9, 1.1)
    ax[1, 2].set_title("Row-averaged scatter ratio")
    ax[1, 2].set_xlabel("u (cm)")
    ax[1, 2].legend(loc="upper right")
    fig.suptitle("Neutron CITRUS vs Geant4 + NCrystal (QGSP_BIC_HP): 5 cm quartz cylinder, 2 cm fluorapatite core, "
                 "293.6 K Maxwellian, one view")
    fig.tight_layout()
    fig.savefig(figure, dpi=110)
