# Marker generator

Run the generator from this directory so it can find the marker definitions.
Install the Python dependencies first:

```sh
python3 -m pip install -r requirements.txt
python3 generate.py --rings 3 --outdir ./output
```

Alternatively, use the repository's [uv](https://docs.astral.sh/uv/) project.
From this directory, uv finds the project at the repository root and manages
its environment and dependencies:

```sh
uv run python generate.py --rings 3 --outdir ./output
```

By default, the script generates all markers as SVG files, named by their
zero-padded ID (for example, `0000.svg`).
Select IDs with `--markers`:

```sh
python3 generate.py --rings 3 --markers 1,4,12-18,2 --outdir ./output
```

Ranges are inclusive. IDs must exist in the selected definition file:
three-ring markers currently use IDs 0–31, and four-ring markers use 0–127.

Use `--grid ROWS,COLUMNS` to arrange all or selected markers on grids:

```sh
uv run python generate.py --markers 0-7 --grid 2,3 --outdir ./output
```

Markers are placed in ID order, left to right and top to bottom. If they do not
fit on one grid, additional files are created (`grid_0001.svg`,
`grid_0002.svg`, etc.); the last grid may contain empty cells. Each cell has
the same size and margin as an individual marker. PNG and PDF options apply
to each grid.

Use `--radius` and `--margin` to change the dimensions.
You can also:

- add the ID printed in the top-left corner with `--addId`
- add a cross in the center with of the marker using `--addCross`
- set the background outside the marker to white (instead of transparent) with `--whiteBackground`

Add `--generatePng` or `--generatePdf` to produce those formats alongside SVG.
PNG generation may require a ReportLab rendering backend.

Run `python3 generate.py --help` for all options.

## Tests

From this directory, run the CLI tests with the installed dependencies:

```sh
python3 -m unittest -v test_generate
```

Or run them with uv:

```sh
uv run python -m unittest -v test_generate
```
