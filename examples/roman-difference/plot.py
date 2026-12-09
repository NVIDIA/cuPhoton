# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plot the reference, target and signed difference on the common grid."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Circle


def triptych(path, fit, target, title, blank_sigma, xy=None):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4.6),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    lo, hi = np.nanpercentile(fit.matched, [3, 99.8])
    norm = AsinhNorm(
        linear_width=max((hi - lo) * 0.05, 1e-10), vmin=lo, vmax=hi
    )
    axes[0].imshow(
        fit.matched,
        origin="lower",
        interpolation="nearest",
        cmap="gray",
        norm=norm,
    )
    im = axes[1].imshow(
        np.where(target.usable, target.image, np.nan),
        origin="lower",
        interpolation="nearest",
        cmap="gray",
        norm=norm,
    )
    diff = axes[2].imshow(
        fit.residual,
        origin="lower",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-5 * blank_sigma,
        vmax=5 * blank_sigma,
    )
    titles = (
        "Matched reference",
        "Target + injection" if xy else "Target",
        "Target − matched reference",
    )
    for ax, heading in zip(axes, titles, strict=True):
        ax.set_title(heading, fontsize=12)
        ax.set_facecolor("#d8cca9")
        ax.set_xlabel("Cutout x [pixel]")
    axes[0].set_ylabel("Cutout y [pixel]")
    if xy is not None:
        axes[0].set_xlim(xy[0] - 15, xy[0] + 15)
        axes[0].set_ylim(xy[1] - 15, xy[1] + 15)
        title += "  ·  injection site"
        for ax in axes[1:]:
            ax.add_patch(
                Circle(xy, 5, fill=False, edgecolor="#f3ab26", linewidth=1.2)
            )
    fig.colorbar(
        im,
        ax=axes[:2],
        location="bottom",
        shrink=0.63,
        label="Surface brightness [MJy/sr]",
    )
    fig.colorbar(
        diff,
        ax=axes[2],
        location="bottom",
        shrink=0.95,
        label="Difference [MJy/sr]",
    )
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)
