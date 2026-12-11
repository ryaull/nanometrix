"""
An alternative contact-splitting strategy for `SegmentationParams.split_fn`.

`segmentation.py`'s own split step (`_split_watershed`) finds likely particle
centres by smoothing the distance transform and taking its local maxima, then
grows each one out to the particle's true boundary with a marker-controlled
watershed. Swapping `SegmentationParams.split_touching` to `False` (see
`validate.py`'s `exp_boundary_detector`) demonstrates that the split step is
pluggable, but it only ever toggled a parameter *inside* `segmentation.py` --
it never actually exercised a different implementation. This module is that:
a second, independent way to split a touching cluster into one label per
particle, whose code does not live inside `segmentation.py` and does not call
`skimage`'s `watershed()` or `peak_local_max()` at all.

The idea
--------
Touching particles are joined only at a narrow neck. Eroding the binary mask
by roughly a particle radius shrinks that neck away before it shrinks the
particle interiors away, so each particle becomes its own connected
component of the eroded mask -- these are the "seeds". Every foreground pixel
of the *original*, un-eroded mask is then handed to whichever seed is
geometrically nearest to it: an exact-Euclidean nearest-seed assignment,
computed in one call to `scipy.ndimage.distance_transform_edt`'s
index-returning mode, which grows every seed back out to fill the particle it
belongs to without ever crossing into a neighbour's territory.

This is a genuinely different algorithm from watershed-on-a-gradient: it
never climbs a cost surface built from pixel intensities or distance values,
so there is no flood boundary and nothing resembling peak suppression to
tune. Its only knob is how far to erode
(`SegmentationParams.erosion_radius_frac`), which plays the same practical
role `peak_min_distance_frac` plays for the watershed splitter: too small and
a touching cluster does not separate, too large and a real particle's own
seed can itself be eroded away entirely -- handled below by falling back to
one seed per surviving connected component of the un-eroded mask when erosion
deletes every seed.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ._native_deps import require_cv2

cv2 = require_cv2()


def erosion_split(binary: np.ndarray, radius_px: float, params) -> np.ndarray:
    """Split touching particles by eroding the mask down to per-particle
    seeds, then assigning every foreground pixel to its nearest seed.

    Matches the `SplitFn` signature in `nanometrix.segmentation`:
    `(binary, radius_px, params) -> labels`. `params` is typically a
    `SegmentationParams`, but only its `erosion_radius_frac` attribute is
    read (via `getattr`, with the same 0.35 default `SegmentationParams`
    itself uses) -- this module intentionally avoids importing
    `segmentation.py`, so it stays swappable in without creating a
    dependency back on the module it is replacing a step of.
    """
    frac = getattr(params, "erosion_radius_frac", 0.35)
    erosion_radius = max(int(round(radius_px * frac)), 1)

    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erosion_radius + 1, 2 * erosion_radius + 1)
    )
    eroded = cv2.erode(binary.astype(np.uint8), k).astype(bool)

    seeds, n_seeds = ndi.label(eroded)
    if n_seeds == 0:
        # Erosion ate every particle (a cluster thinner, end to end, than one
        # erosion radius) -- fall back to one seed per surviving connected
        # component of the un-eroded mask rather than returning nothing.
        seeds, n_seeds = ndi.label(binary)
        if n_seeds == 0:
            return np.zeros(binary.shape, dtype=np.int32)

    # Nearest-seed assignment: for every pixel, find the coordinates of the
    # closest seed pixel (computed once, for the whole image, via the
    # distance transform's index-return mode), then look up that seed's
    # label. Restricting the result to `binary` afterwards keeps growth
    # inside the original mask's footprint, the same way watershed's
    # `mask=binary` argument does.
    _, (ind_r, ind_c) = ndi.distance_transform_edt(
        seeds == 0, return_indices=True
    )
    return np.where(binary, seeds[ind_r, ind_c], 0).astype(np.int32)
