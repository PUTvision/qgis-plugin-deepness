from types import SimpleNamespace

import numpy as np
from qgis.core import QgsRectangle

from deepness.processing.tile_params import TileParams

# 3 x 3 tiles of 100 px with a stride of 80 px (20 px overlap): the full image is 260 x 260 px.
# Tile (x, y) covers pixels [80 * x, 80 * x + 100) in each direction.
TILE_SIZE_PX = 100
STRIDE_PX = 80
BINS = 3
IMAGE_SIZE_PX = (BINS - 1) * STRIDE_PX + TILE_SIZE_PX


def _tile(x_bin_number: int, y_bin_number: int) -> TileParams:
    params = SimpleNamespace(tile_size_px=TILE_SIZE_PX, processing_stride_px=STRIDE_PX)
    return TileParams(
        x_bin_number=x_bin_number, y_bin_number=y_bin_number,
        x_bins_number=BINS, y_bins_number=BINS,
        params=params,
        rlayer_units_per_pixel=1,
        processing_extent=QgsRectangle(0, 0, IMAGE_SIZE_PX, IMAGE_SIZE_PX))


def _empty_mask() -> np.ndarray:
    return np.zeros((IMAGE_SIZE_PX, IMAGE_SIZE_PX), dtype=np.uint8)


def _kept_tiles(mask_img) -> set:
    return {(x, y) for y in range(BINS) for x in range(BINS) if _tile(x, y).is_tile_within_mask(mask_img)}


def test_no_mask_keeps_all_tiles():
    assert len(_kept_tiles(None)) == BINS * BINS


def test_empty_mask_skips_all_tiles():
    assert _kept_tiles(_empty_mask()) == set()


def test_tile_far_from_mask_is_skipped():
    mask = _empty_mask()
    mask[230:250, 230:250] = 255  # only inside the bottom-right tile

    assert not _tile(0, 0).is_tile_within_mask(mask)
    assert _tile(2, 2).is_tile_within_mask(mask)


def test_only_tiles_overlapping_the_mask_are_kept():
    mask = _empty_mask()
    mask[230:250, 230:250] = 255

    assert _kept_tiles(mask) == {(2, 2)}


def test_tile_touching_mask_only_in_its_overlap_is_kept():
    # Pixel (85, 85) is inside tile (1, 1) [80, 180), but in the overlap part, not in the part of the tile
    # that is copied to the result. The tile is still processed, because e.g. detections from the overlap
    # are kept and only filtered by the mask later.
    mask = _empty_mask()
    mask[85, 85] = 255

    assert _kept_tiles(mask) == {(0, 0), (1, 1), (0, 1), (1, 0)}


def test_mask_in_memmap_file(tmp_path):
    # with a temp files handler, the area mask is a np.memmap
    mask = np.memmap(tmp_path / 'mask.dat', dtype=np.uint8, mode='w+', shape=(IMAGE_SIZE_PX, IMAGE_SIZE_PX))
    mask[230:250, 230:250] = 255

    assert _kept_tiles(mask) == {(2, 2)}
