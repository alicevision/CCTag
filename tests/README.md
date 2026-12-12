# Marker detection tests

This directory contains the marker detection sanity application, its tests,
and bundled PNG datasets. The application validates detected marker IDs and
center positions and writes a JSON summary.

## Datasets

- `datasets/markers_small/`: 32 individual three-ring markers generated with
  `--radius 40`.
- `datasets/grid_small/`: two 4-by-4 grids containing the same 32 markers, generated
  with `--grid 4,4 --radius 40 --margin 80`.

Each dataset has a `ground_truth.json` mapping image filename stems to marker
IDs and `center_png` coordinates measured from the top-left image edge. See
the [generator guide](../markersToPrint/generators/README.md) for the format
and generation options.

## Tests

With `CCTAG_BUILD_TESTS=ON`, CMake builds `marker_detection_sanity` and
registers these tests:

- `ground_truth_test`: unit tests for JSON parsing and one-to-one marker
  matching, including repeated IDs.
- `ground_truth_cli_test`: runs the application on a copied marker image
  with generated ground-truth JSON. It checks successful validation,
  localization warnings, wrong and missing detections, invalid input, and
  protection against overwriting the ground-truth file. Its working files
  are written under the build directory.
- `marker_detection_sanity`: validates individual markers with three trials,
  a 0.15-pixel tolerance, and strict failure reporting. It uses
  `datasets/markers_small/` by default, inferring IDs and centers from each image
  rather than reading ground truth. Set `CCTAG_MARKER_VALIDATION_INPUT` to
  another image directory or an empty string to disable this test. The grid
  dataset is not registered as a CTest test.

For example, from the repository root, using an out-of-tree build directory:

```sh
cmake -S . -B /path/to/build -DCCTAG_BUILD_TESTS=ON -DCCTAG_WITH_CUDA=OFF
cmake --build /path/to/build --target marker_detection_sanity ground_truth_test
ctest --test-dir /path/to/build --output-on-failure \
  -R '^(ground_truth_test|ground_truth_cli_test|marker_detection_sanity)$'
```

> [!IMPORTANT] 
> `center_png` uses image-edge coordinates (where pixel `(0, 0)` has
> center `(0.5, 0.5)`), whereas CCTag's detector (`marker.x()`, `marker.y()` and
> the `detection` CLI output) reports pixel-center coordinates. When validating
> with `--ground-truth`, `marker_detection_sanity` adds `+ 0.5` to both
> detected coordinates before comparing against `center_png`. If you build a
> `ground_truth.json` from `detection` CLI output instead of `generate.py`, add
> `0.5` to each `x` and `y` coordinate (otherwise every marker will show a
> `~0.707 px` offset).