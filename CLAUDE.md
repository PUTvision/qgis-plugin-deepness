# About Deepness
Deepness ("Deep Neural Remote Sensing") is a free, open-source QGIS plugin that runs deep learning models (ONNX) directly on map data inside QGIS. Any raster layer (satellite imagery, aerial orthophotos, UAV maps, online tile providers) can be fed to a model without leaving the GIS workflow.

Supported model types: segmentation, regression, detection (incl. rotated/OBB and instance), super-resolution, recognition. There is also a training-data export tool (raster + mask tiles).

## Repository layout
- `src/deepness/` – the plugin itself (this directory is what gets packaged/symlinked into the QGIS plugins dir)
  - `deepness.py` – plugin entry point; `deepness_dockwidget.py/.ui` – main UI
  - `processing/models/` – ONNX model wrappers (`model_base.py`, `segmentor.py`, `detector.py`, ...); `model_types.py` maps each `ModelType` to its model class, parameters class and map processor
  - `processing/map_processor/` – `MapProcessor` (a `QgsTask`) tiles the raster and runs inference; one subclass per model type
  - `common/processing_parameters/` – dataclasses with parameters for each processing type
  - `dialogs/packages_installer/` – installs runtime deps (onnxruntime, opencv) into `src/deepness/python3.X/` (gitignored)
  - `python_requirements/` – `requirements.txt` (runtime) and `requirements_development.txt` (tests, lint, docs)
- `test/` – pytest tests (`test_*.py`, run in CI) and `manual_test_*.py` (need external models, not run in CI); test data and dummy ONNX models in `test/data/`
- `docs/` – Sphinx documentation (user, model creators, developer guides)
- `tools/add_model_metadata.py` – example of embedding plugin metadata (model_type, class_names, resolution, tiles_size, ...) in an ONNX model

## Development
- Branch from and open PRs against `devel` (`master` is for releases).
- Runtime package versions live only in `requirements.txt` - the packages installer (`dialogs/packages_installer/packages_installer_dialog.py`) reads them from there with a simple parser (comments on separate lines only).
- Heavy deps (`cv2`, `onnxruntime`) are imported lazily via `common/lazy_package_loader.py`, because they may not be installed when the plugin starts. Don't import them at module top level directly.
- When adding a new model type, register it in `processing/models/model_types.py` (model class + parameters class + map processor).

## Testing
Tests need a working QGIS Python install (`qgis` importable). Run locally from repo root:
```
export PYTHONPATH="$PYTHONPATH:$(pwd)/src:$(pwd)"
python3 -m pytest test/                      # all tests
python3 -m pytest test/test_map_processor_segmentation.py   # single file
```
- Use `xvfb-run -e /dev/stdout python3 -m pytest ...` when no display is available (QGIS crashes otherwise).
- If tests fail with Qt/opencv conflicts, use `opencv-python-headless` instead of `opencv-python`.
- CI (`.github/workflows/python-app-ubuntu.yml`) runs flake8 and pytest on Ubuntu 22.04, 24.04 and 26.04 (QGIS from Ubuntu repos: 3.22 / 3.34 / 3.40; numpy 1.x on the first two, numpy 2.x on 26.04) for every push/PR to `master`/`devel`; it must pass before a PR can be merged.
- The plugin must work with both numpy 1.x and 2.x - numpy comes with the user's QGIS. Don't install a numpy of a different major version than the system one (CI enforces this via `PIP_CONSTRAINT`), and keep `opencv-python-headless<4.12` (newer requires numpy 2).

## Lint
```
python3 -m flake8 src/deepness/ --count --select=E9,F63,F7,F82 --show-source --statistics   # blocking
python3 -m flake8 src/deepness/ --max-line-length=127                                       # style (warnings)
```

## Notes
- Version is set in `src/deepness/metadata.txt`.
- Do not commit scratch files from the repo root (`*.shp`, `*.csv`, `*.qmd`, etc.) or `src/deepness/python3.X/`.
