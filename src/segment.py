# FILE: segment.py
# DESCRIPTION: Functions for segmenting structures in 3D volumes: the largest connected
#              region, the region at a seed point, regions touching another mask, and
#              closing openings so that enclosed cavities can be filled.

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
from scipy import ndimage
from skimage.morphology import ball

# ---------------------------------------------------------------------------
# Connected regions
# ---------------------------------------------------------------------------
def largest_region(mask: np.ndarray) -> np.ndarray:
    """
    Largest connected region of a binary mask, with its enclosed holes filled.

    Used to keep one object (e.g. the dense tooth) and drop small, unconnected pieces
    such as noise or partial-volume voxels elsewhere in the box.

    Parameters
    ----------
    mask : np.ndarray
        3D binary mask, e.g. inside & (ct_a3 > DENSE_HU).

    Returns
    -------
    np.ndarray
        Binary mask of the largest region, with fully enclosed holes filled.

    Example
    -------
    >>> obj = largest_region(inside & (ct_a3 > 300))
    """
    labels, _ = ndimage.label(mask)                         # Number each connected region
    sizes = np.bincount(labels.ravel())[1:]                 # Voxels in each region (skip 0 = background)
    largest = labels == (np.argmax(sizes) + 1)              # Region with the most voxels
    return ndimage.binary_fill_holes(largest)


def region_at_seed(mask: np.ndarray, seed: tuple, search: int = 2) -> np.ndarray:
    """
    Connected region of a binary mask at (or within `search` voxels of) a seed point.

    The region is chosen from a point instead of a label number, because label numbers
    change when a threshold changes. If several regions are near the seed, the one with
    the most voxels in the search box is used.

    Parameters
    ----------
    mask : np.ndarray
        3D binary mask, e.g. inside & (ct_a3 < LOW_HU) for air.
    seed : tuple of int
        Point (z, y, x) in voxels inside the wanted region, chosen in the viewer.
    search : int
        Half-size of the box around the seed that is searched. Default is 2 voxels.

    Returns
    -------
    np.ndarray
        Binary mask of the region.

    Example
    -------
    >>> bubble_core = region_at_seed(inside & (ct_a3 < -200), seed=(108, 34, 40))
    """
    labels, _ = ndimage.label(mask)
    box = tuple(slice(max(c - search, 0), c + search + 1) for c in seed)   # Small box around the seed
    found = labels[box][labels[box] > 0]                    # Region labels inside that box
    if found.size == 0:
        raise ValueError(f"No region near {seed}, check the seed in the viewer")
    return labels == np.bincount(found).argmax()            # The region most present near the seed


def largest_touching(mask: np.ndarray, other: np.ndarray, distance: int = 2) -> np.ndarray:
    """
    Largest connected region of a mask that touches another mask.

    Used to find the air core of the pulp: the largest air-like region within
    `distance` voxels of the tooth.

    Parameters
    ----------
    mask : np.ndarray
        3D binary mask of candidate regions, e.g. inside & (ct_a3 < LOW_HU).
    other : np.ndarray
        3D binary mask the region must touch, e.g. the tooth.
    distance : int
        How close (in voxels) a region must come to `other`. Default is 2.

    Returns
    -------
    np.ndarray
        Binary mask of the largest touching region.

    Example
    -------
    >>> air_core = largest_touching(inside & (ct_a3 < -200), obj)
    """
    labels, _ = ndimage.label(mask)
    near_other = ndimage.binary_dilation(other, iterations=distance)
    touching = np.unique(labels[near_other])                # Regions that reach near `other`
    touching = touching[touching > 0]
    sizes = np.bincount(labels.ravel())                     # Voxels in each region
    return labels == touching[np.argmax(sizes[touching])]   # The largest of them

# ---------------------------------------------------------------------------
# Closing openings
# ---------------------------------------------------------------------------
def close_and_fill(mask: np.ndarray, radius: int) -> np.ndarray:
    """
    Close openings in a mask with a ball of the given radius, then fill enclosed holes.

    `binary_fill_holes` only fills cavities that are fully enclosed. A cavity with small
    openings (e.g. the pulp of a tooth, open at the root tips) is first sealed by a
    morphological closing, which closes gaps narrower than about 2 × radius. The mask is
    padded first, so the closing is not affected by the edge of the volume.

    Parameters
    ----------
    mask : np.ndarray
        3D binary mask, e.g. the tooth material.
    radius : int
        Radius of the ball in voxels.

    Returns
    -------
    np.ndarray
        The mask with its openings closed and enclosed cavities filled (always contains `mask`).

    Example
    -------
    >>> tooth = close_and_fill(obj, radius=2)
    >>> cavity = tooth & ~obj
    """
    p = radius + 2                                          # Padding, so the ball fits at the edges
    m = np.pad(mask, p)
    m = ndimage.binary_closing(m, structure=ball(radius))   # Seal small openings
    m = ndimage.binary_fill_holes(m)                        # Fill the now enclosed cavities
    return m[p:-p, p:-p, p:-p] | mask                       # Remove the padding, keep the original mask
