"""
Functions for plotting ants images
"""


__all__ = [
    "plot_hist"
]

import fnmatch
import math
import os
import warnings

from matplotlib import gridspec
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.animation as animation
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


import numpy as np
from ants.decorators import image_method

@image_method
def plot_hist(
    image,
    threshold=0.0,
    fit_line=False,
    normfreq=True,
    ## plot label arguments
    title=None,
    grid=True,
    xlabel=None,
    ylabel=None,
    ## other plot arguments
    facecolor="green",
    alpha=0.75,
):
    """
    Plot a histogram from an ANTsImage

    Arguments
    ---------
    image : ANTsImage
        image from which histogram will be created

    normfreq : boolean or numeric scalar
        If true (or nonzero), show a probability density with total bar area
        one. If false (or zero), show voxel counts.

    fit_line : boolean
        Overlay a fitted normal density, scaled to counts when normfreq=False.
        If the retained intensities have zero variance, warn and omit the fit.
    """
    img_arr = image.numpy().flatten()
    img_arr = img_arr[np.abs(img_arr) > threshold]

    if img_arr.size == 0:
        raise ValueError("No image intensities remain above threshold")
    density = bool(normfreq)
    n, bins, patches = plt.hist(
        img_arr, 50, density=density, facecolor=facecolor, alpha=alpha
    )

    if fit_line:
        mean = img_arr.mean(dtype=np.float64)
        std = img_arr.std(dtype=np.float64)
        if std == 0 or not np.isfinite(std):
            warnings.warn("Cannot fit a normal density to intensities with zero or nonfinite variance")
        else:
            y = np.exp(-0.5 * ((bins - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
            if not density:
                y *= img_arr.size * (bins[1] - bins[0])
            plt.plot(bins, y, "r--", linewidth=1)

    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)

    plt.grid(grid)
    plt.show()
