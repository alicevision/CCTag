#!/usr/bin/env python3
"""Generate SVG, PNG, and PDF files for CCTag marker definitions.

The script reads marker definitions from ``cctag3.txt`` or ``cctag4.txt`` in
the current working directory. Each non-empty definition line produces one
marker whose output filename is a zero-padded marker ID, starting at
``0000.svg``. The input files describe circle radii for a marker whose outer
radius is 100; the radii are scaled to the value supplied with ``--radius``.

Run this script from ``markersToPrint/generators`` so that the marker
definition files can be found::

    ./generate.py --rings 3 --outdir ../3Crowns --generate-png --generate-pdf

SVG output is always generated. PNG and PDF output are optional and require
the corresponding command-line flag. The output directory is created when it
does not already exist. Use ``--markers 1,4,12-18,2`` to generate only those
IDs in the given order; ranges can ascend or descend and include both
endpoints. Grids preserve repeated IDs; individual files are generated once
per ID. Without ``--markers``, all markers in the selected definition file are
generated.
Use ``--grid 2,3`` to arrange markers in grids with two rows and three
columns. Multiple numbered grids are generated when the number of markers does
not fit. Use ``--ground-truth`` to write marker IDs and SVG center coordinates
to ``ground_truth.json`` in the output directory. With ``--generate-png``, the
file also includes PNG pixel coordinates.
"""

import argparse
import json
import os
import re
from typing import Final, NotRequired, TypedDict

import svgwrite
from reportlab.graphics import renderPDF, renderPM
from svglib.svglib import svg2rlg
from svgwrite.base import BaseElement

DEFAULT_RINGS: Final[int] = 3
SUPPORTED_RINGS: Final[tuple[int, int]] = (3, 4)
DEFAULT_OUTDIR: Final[str] = "./"
DEFAULT_MARGIN: Final[int] = 400
DEFAULT_RADIUS: Final[int] = 500
MARKER_DEFINITION_RADIUS: Final[int] = 100
MARKER_ID_START: Final[int] = 0
ID_TEXT_POSITION: Final[tuple[int, int]] = (5, 50)
ID_FONT_SCALE: Final[float] = 0.037
DEFAULT_CROSS_HALF_SIZE: Final[int] = 10
RING_DEFINITION_COUNTS: Final[dict[int, int]] = {3: 5, 4: 7}
RING_DEFINITION_FILES: Final[dict[int, str]] = {3: "cctag3.txt", 4: "cctag4.txt"}
GROUND_TRUTH_FILENAME: Final[str] = "ground_truth.json"


class MarkerGroundTruth(TypedDict):
    """Marker ID and centers in SVG units and, when generated, PNG pixels."""

    id: int
    center: tuple[float, float]
    center_png: NotRequired[tuple[float, float]]


def parse_grid(value: str) -> tuple[int, int]:
    """Parse positive grid dimensions in rows,columns order.

    Args:
        value: Two positive decimal integers separated by a comma.

    Returns:
        The requested row and column counts.

    Raises:
        argparse.ArgumentTypeError: If the value is malformed or not positive.
    """
    match = re.fullmatch(r"\s*([0-9]+)\s*,\s*([0-9]+)\s*", value)
    if match is None:
        raise argparse.ArgumentTypeError(
            "grid must be two positive integers: rows,columns"
        )
    try:
        rows, columns = int(match.group(1)), int(match.group(2))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "grid dimensions must be positive integers"
        ) from error
    if rows < 1 or columns < 1:
        raise argparse.ArgumentTypeError("grid dimensions must be positive integers")
    return rows, columns


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the marker generator.

    Returns:
        The configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Generate the SVG files for CCTag markers."
    )
    parser.add_argument(
        "--rings",
        metavar="N",
        type=int,
        default=DEFAULT_RINGS,
        choices=SUPPORTED_RINGS,
        help="the number of rings (possible values {%(choices)s}, default: %(default)s)",
    )
    parser.add_argument(
        "--markers",
        metavar="IDS",
        help="ordered IDs and inclusive ranges (e.g. 1,15-8,2); grids retain repeats; default: all",
    )
    parser.add_argument(
        "--grid",
        metavar="ROWS,COLUMNS",
        type=parse_grid,
        help="arrange markers in grids; additional numbered files are created when needed",
    )
    parser.add_argument(
        "--ground-truth",
        action="store_true",
        help="write marker IDs and SVG/PNG center coordinates to ground_truth.json",
    )
    parser.add_argument(
        "--outdir",
        metavar="dir",
        type=str,
        default=DEFAULT_OUTDIR,
        help="the directory where to save the files (default: %(default)s)",
    )
    parser.add_argument(
        "--margin",
        metavar="N",
        type=int,
        default=DEFAULT_MARGIN,
        help="the margin to add around the external ring (default: %(default)s)",
    )
    parser.add_argument(
        "--radius",
        metavar="N",
        type=int,
        default=DEFAULT_RADIUS,
        help="the radius of the outer circle (default: %(default)s)",
    )
    parser.add_argument(
        "--add-id",
        action="store_true",
        help="add the marker ID in the top-left corner",
    )
    parser.add_argument(
        "--add-cross",
        action="store_true",
        help="add a small cross in the center of the marker",
    )
    parser.add_argument(
        "--generate-png",
        action="store_true",
        help="also generate a PNG file",
    )
    parser.add_argument(
        "--generate-pdf",
        action="store_true",
        help="also generate a PDF file",
    )
    parser.add_argument(
        "--white-background",
        action="store_true",
        help="set the background outside the marker to white instead of transparent",
    )
    return parser


def parse_marker_selection(selection: str, marker_count: int) -> list[int]:
    """Parse marker IDs and inclusive ranges against the selected definition file.

    Whitespace around entries and range separators is permitted. Repeated and
    overlapping IDs are preserved in order.

    Args:
        selection: Comma-separated non-negative IDs or inclusive ranges in either direction.
        marker_count: Number of available marker definitions, indexed from zero.

    Returns:
        The requested marker IDs in the order specified, including repeats.

    Raises:
        argparse.ArgumentTypeError: If an entry is malformed or any ID is
            outside the available marker definitions.
    """
    selected: list[int] = []
    for entry in selection.split(","):
        match = re.fullmatch(r"\s*([0-9]+)\s*(?:-\s*([0-9]+)\s*)?", entry)
        if match is None:
            raise argparse.ArgumentTypeError(
                f"invalid marker selection entry: {entry!r}"
            )

        try:
            first = int(match.group(1))
            last = int(match.group(2)) if match.group(2) is not None else first
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"invalid marker selection entry: {entry!r}"
            ) from error
        if (
            min(first, last) < MARKER_ID_START
            or max(first, last) >= MARKER_ID_START + marker_count
        ):
            raise argparse.ArgumentTypeError(
                f"marker selection {entry!r} is outside the available range "
                f"{MARKER_ID_START}-{MARKER_ID_START + marker_count - 1}"
            )
        step = 1 if first <= last else -1
        selected.extend(range(first, last + step, step))

    return selected


def marker_cell_size(args: argparse.Namespace) -> int:
    """Return the width and height of a marker cell in SVG user units.

    Args:
        args: Parsed options specifying marker radius and margin.

    Returns:
        The side length of a marker cell.
    """
    return 2 * args.radius + args.margin


def draw_marker(
    drawing: svgwrite.Drawing,
    container: BaseElement,
    marker_id: int,
    definition: str,
    args: argparse.Namespace,
) -> None:
    """Draw a marker into a drawing or a translated grid cell.

    The center cross, when requested, scales with the marker radius.

    Args:
        drawing: SVG drawing used to create elements.
        container: Drawing or group that receives the marker elements.
        marker_id: ID to print when requested.
        definition: Space-separated radii from the marker definition file.
        args: Parsed generator options.

    Raises:
        AssertionError: If the definition has an unexpected number of radii.
        ValueError: If a radius is not an integer.
    """
    marker_size = 2 * args.radius
    scale = args.radius / MARKER_DEFINITION_RADIUS
    cell_size = marker_cell_size(args)
    font_size = int(ID_FONT_SCALE * cell_size)
    center = (cell_size / 2, cell_size / 2)
    if args.white_background and args.grid is None:
        container.add(
            drawing.rect(
                insert=(0, 0), size=("100%", "100%"), rx=None, ry=None, fill="white"
            )
        )
    if args.add_id:
        container.add(
            drawing.text(
                text=str(marker_id), insert=ID_TEXT_POSITION, font_size=font_size
            )
        )

    container.add(drawing.circle(center=center, r=marker_size / 2, fill="black"))

    fill_color = "white"
    circle_count = 0
    for radius_value in definition.split():
        radius = int(radius_value)
        container.add(drawing.circle(center=center, r=scale * radius, fill=fill_color))
        fill_color = "black" if fill_color == "white" else "white"
        circle_count += 1

    assert circle_count == RING_DEFINITION_COUNTS[args.rings]

    if args.add_cross:
        cross_half_size = DEFAULT_CROSS_HALF_SIZE * args.radius / DEFAULT_RADIUS
        container.add(
            drawing.line(
                start=(center[0] - cross_half_size, center[1]),
                end=(center[0] + cross_half_size, center[1]),
                stroke="gray",
            )
        )
        container.add(
            drawing.line(
                start=(center[0], center[1] - cross_half_size),
                end=(center[0], center[1] + cross_half_size),
                stroke="gray",
            )
        )


def save_drawing(
    drawing: svgwrite.Drawing,
    base_filename: str,
    args: argparse.Namespace,
    svg_size: tuple[int, int],
) -> tuple[float, float, float] | None:
    """Save an SVG drawing and any requested converted formats.

    Args:
        drawing: Complete SVG drawing whose filename is ``base_filename.svg``.
        base_filename: Output path without an extension.
        args: Parsed generator options controlling PNG and PDF output.
        svg_size: Width and height of the generated SVG in user units.

    Returns:
        PNG x and y scale factors and vertical offset in pixels, or None when
        PNG output is not requested.

    Raises:
        OSError: If an output file cannot be written.
        ValueError: If the saved SVG cannot be parsed for conversion.
    """
    drawing.save(pretty=True)
    if args.generate_png or args.generate_pdf:
        rendered_drawing = svg2rlg(base_filename + ".svg")
        if rendered_drawing is None:
            raise ValueError(f"Could not parse SVG: {base_filename}.svg")
        if args.generate_pdf:
            renderPDF.drawToFile(rendered_drawing, base_filename + ".pdf")
        if args.generate_png:
            canvas = renderPM.drawToPMCanvas(rendered_drawing)
            canvas.saveToFile(base_filename + ".png", fmt="PNG")
            # ReportLab anchors the drawing at the rounded canvas's bottom edge.
            return (
                rendered_drawing.width / svg_size[0],
                rendered_drawing.height / svg_size[1],
                canvas.height - rendered_drawing.height,
            )
    return None


def add_png_centers(
    markers: list[MarkerGroundTruth], transform: tuple[float, float, float]
) -> None:
    """Add PNG pixel centers using the renderer's scale and canvas offset.

    Args:
        markers: Marker records with centers in SVG user units; updated in place.
        transform: PNG x and y scales and vertical offset returned by
            :func:`save_drawing`.
    """
    scale_x, scale_y, offset_y = transform
    for marker in markers:
        x, y = marker["center"]
        marker["center_png"] = (x * scale_x, y * scale_y + offset_y)


def generate_markers(args: argparse.Namespace) -> None:
    """Generate marker or grid files according to parsed command-line arguments.

    Grids are filled in selection order, or ascending marker-ID order when no
    selection is provided, left to right and top to bottom, including repeated
    IDs. Any remaining cells on the last grid are left empty. Individual files
    are generated once per ID. If requested, a JSON file maps each generated
    SVG filename without its extension to its marker IDs and centers in SVG
    user units. When PNG output is requested, each record also includes its
    center in PNG pixels. Both coordinate systems start at the top-left; PNG
    centers may be fractional. The JSON replaces any existing ground-truth
    file after the drawings have been saved.

    Args:
        args: Parsed options returned by :func:`build_parser`.

    Raises:
        AssertionError: If a marker definition has an unexpected number of radii.
        argparse.ArgumentTypeError: If the marker selection is invalid.
        OSError: If an input or output file cannot be accessed.
        ValueError: If a radius in the definition file is not an integer.
    """
    with open(RING_DEFINITION_FILES[args.rings]) as definitions:
        lines = definitions.readlines()
    selected = (
        parse_marker_selection(args.markers, len(lines))
        if args.markers is not None
        else list(range(MARKER_ID_START, MARKER_ID_START + len(lines)))
    )
    if args.grid is None:
        selected = list(dict.fromkeys(selected))
    markers = [
        (marker_id, lines[marker_id - MARKER_ID_START]) for marker_id in selected
    ]

    if args.outdir and not os.path.isdir(args.outdir):
        os.makedirs(args.outdir)

    cell_size = marker_cell_size(args)
    ground_truth: dict[str, list[MarkerGroundTruth]] = {}
    if args.grid is None:
        for marker_id, definition in markers:
            base_filename = os.path.join(args.outdir, str(marker_id).zfill(4))
            drawing = svgwrite.Drawing(
                base_filename + ".svg", profile="tiny", size=(cell_size, cell_size)
            )
            draw_marker(drawing, drawing, marker_id, definition, args)
            png_transform = save_drawing(
                drawing, base_filename, args, (cell_size, cell_size)
            )
            if args.ground_truth:
                marker_truth: list[MarkerGroundTruth] = [
                    {"id": marker_id, "center": (cell_size / 2, cell_size / 2)}
                ]
                if png_transform is not None:
                    add_png_centers(marker_truth, png_transform)
                ground_truth[os.path.basename(base_filename)] = marker_truth
    else:
        rows, columns = args.grid
        capacity = rows * columns
        for start in range(0, len(markers), capacity):
            base_filename = os.path.join(
                args.outdir, f"grid_{start // capacity + 1:04d}"
            )
            drawing = svgwrite.Drawing(
                base_filename + ".svg",
                profile="tiny",
                size=(columns * cell_size, rows * cell_size),
            )
            if args.white_background:
                drawing.add(
                    drawing.rect(
                        insert=(0, 0),
                        size=("100%", "100%"),
                        rx=None,
                        ry=None,
                        fill="white",
                    )
                )
            grid_markers: list[MarkerGroundTruth] = []
            for index, (marker_id, definition) in enumerate(
                markers[start : start + capacity]
            ):
                row, column = divmod(index, columns)
                group = drawing.g(
                    transform=f"translate({column * cell_size},{row * cell_size})"
                )
                draw_marker(drawing, group, marker_id, definition, args)
                drawing.add(group)
                if args.ground_truth:
                    grid_markers.append(
                        {
                            "id": marker_id,
                            "center": (
                                column * cell_size + cell_size / 2,
                                row * cell_size + cell_size / 2,
                            ),
                        }
                    )
            png_transform = save_drawing(
                drawing, base_filename, args, (columns * cell_size, rows * cell_size)
            )
            if args.ground_truth:
                if png_transform is not None:
                    add_png_centers(grid_markers, png_transform)
                ground_truth[os.path.basename(base_filename)] = grid_markers

    if args.ground_truth:
        with open(os.path.join(args.outdir, GROUND_TRUTH_FILENAME), "w") as output:
            json.dump(ground_truth, output, indent=2)
            output.write("\n")


def main() -> int:
    """Parse arguments and generate the requested CCTag marker files.

    Returns:
        Zero after successful generation.
    """
    parser = build_parser()
    args = parser.parse_args()
    try:
        generate_markers(args)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
