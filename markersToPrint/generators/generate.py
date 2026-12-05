#!/usr/bin/env python3
"""Generate SVG, PNG, and PDF files for CCTag marker definitions.

The script reads marker definitions from ``cctag3.txt`` or ``cctag4.txt`` in
the current working directory. Each non-empty definition line produces one
marker whose output filename is a zero-padded marker ID, starting at
``0000.svg``. The input files describe circle radii for a marker whose outer
radius is 100; the radii are scaled to the value supplied with ``--radius``.

Run this script from ``markersToPrint/generators`` so that the marker
definition files can be found::

    ./generate.py --rings 3 --outdir ../3Crowns --generatePng --generatePdf

SVG output is always generated. PNG and PDF output are optional and require
the corresponding command-line flag. The output directory is created when it
does not already exist. Use ``--markers 1,4,12-18,2`` to generate only those
IDs; ranges include both endpoints. Without ``--markers``, all markers in the
selected definition file are generated.
"""

import argparse
import os
import re
from typing import Final

import svgwrite
from reportlab.graphics import renderPDF, renderPM
from svglib.svglib import svg2rlg

DEFAULT_RINGS: Final[int] = 3
SUPPORTED_RINGS: Final[tuple[int, int]] = (3, 4)
DEFAULT_OUTDIR: Final[str] = "./"
DEFAULT_MARGIN: Final[int] = 400
DEFAULT_RADIUS: Final[int] = 500
MARKER_DEFINITION_RADIUS: Final[int] = 100
MARKER_ID_START: Final[int] = 0
ID_TEXT_POSITION: Final[tuple[int, int]] = (5, 50)
ID_FONT_SCALE: Final[float] = 0.037
CROSS_HALF_SIZE: Final[int] = 10
RING_DEFINITION_COUNTS: Final[dict[int, int]] = {3: 5, 4: 7}
RING_DEFINITION_FILES: Final[dict[int, str]] = {3: "cctag3.txt", 4: "cctag4.txt"}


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
        help="comma-separated marker IDs and inclusive ranges (e.g. 1,4,12-18,2); default: all",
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
        "--addId",
        action="store_true",
        help="add the marker ID in the top-left corner",
    )
    parser.add_argument(
        "--addCross",
        action="store_true",
        help="add a small cross in the center of the marker",
    )
    parser.add_argument(
        "--generatePng",
        action="store_true",
        help="also generate a PNG file",
    )
    parser.add_argument(
        "--generatePdf",
        action="store_true",
        help="also generate a PDF file",
    )
    parser.add_argument(
        "--whiteBackground",
        action="store_true",
        help="set the background outside the marker to white instead of transparent",
    )
    return parser


def parse_marker_selection(selection: str, marker_count: int) -> set[int]:
    """Parse marker IDs and inclusive ranges against the selected definition file.

    Whitespace around entries and range separators is permitted. Repeated and
    overlapping IDs are returned once.

    Args:
        selection: Comma-separated non-negative IDs or ascending ranges.
        marker_count: Number of available marker definitions, indexed from zero.

    Returns:
        The requested marker IDs.

    Raises:
        argparse.ArgumentTypeError: If an entry is malformed, a range descends,
            or any ID is outside the available marker definitions.
    """
    selected: set[int] = set()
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
        if first > last:
            raise argparse.ArgumentTypeError(
                f"marker range must be ascending: {entry!r}"
            )
        if first < MARKER_ID_START or last >= MARKER_ID_START + marker_count:
            raise argparse.ArgumentTypeError(
                f"marker selection {entry!r} is outside the available range "
                f"{MARKER_ID_START}-{MARKER_ID_START + marker_count - 1}"
            )
        selected.update(range(first, last + 1))

    return selected


def generate_markers(args: argparse.Namespace) -> None:
    """Generate marker files according to parsed command-line arguments.

    Args:
        args: Parsed options returned by :func:`build_parser`.

    Raises:
        AssertionError: If a marker definition has an unexpected number of
            circle radii.
        argparse.ArgumentTypeError: If the marker selection is invalid or
            references an unavailable marker.
        OSError: If an input or output file cannot be accessed.
    """
    marker_size = 2 * args.radius
    scale = args.radius / MARKER_DEFINITION_RADIUS
    width = marker_size + args.margin
    height = marker_size + args.margin
    font_size = int(ID_FONT_SCALE * height)
    center = (width / 2, height / 2)
    input_file = RING_DEFINITION_FILES[args.rings]
    expected_circle_count = RING_DEFINITION_COUNTS[args.rings]

    with open(input_file) as definitions:
        lines = definitions.readlines()

    selected = (
        parse_marker_selection(args.markers, len(lines))
        if args.markers is not None
        else None
    )

    if args.outdir and not os.path.isdir(args.outdir):
        os.makedirs(args.outdir)

    for marker_id, line in enumerate(lines, start=MARKER_ID_START):
        if selected is None or marker_id in selected:
            base_filename = os.path.join(args.outdir, str(marker_id).zfill(4))
            svg_filename = base_filename + ".svg"

            drawing = svgwrite.Drawing(
                svg_filename,
                profile="tiny",
                size=(width, height),
            )
            if args.whiteBackground:
                drawing.add(
                    drawing.rect(
                        insert=(0, 0),
                        size=("100%", "100%"),
                        rx=None,
                        ry=None,
                        fill="white",
                    )
                )
            if args.addId:
                drawing.add(
                    drawing.text(
                        text=str(marker_id),
                        insert=ID_TEXT_POSITION,
                        font_size=font_size,
                    )
                )

            drawing.add(drawing.circle(center=center, r=marker_size / 2, fill="black"))

            fill_color = "white"
            circle_count = 0
            for radius_value in line.split():
                radius = int(radius_value)
                drawing.add(
                    drawing.circle(
                        center=center,
                        r=scale * radius,
                        fill=fill_color,
                    )
                )
                fill_color = "black" if fill_color == "white" else "white"
                circle_count += 1

            assert circle_count == expected_circle_count

            if args.addCross:
                drawing.add(
                    drawing.line(
                        start=(center[0] - CROSS_HALF_SIZE, center[1]),
                        end=(center[0] + CROSS_HALF_SIZE, center[1]),
                        stroke="gray",
                    )
                )
                drawing.add(
                    drawing.line(
                        start=(center[0], center[1] - CROSS_HALF_SIZE),
                        end=(center[0], center[1] + CROSS_HALF_SIZE),
                        stroke="gray",
                    )
                )

            drawing.save(pretty=True)

            if args.generatePng or args.generatePdf:
                rendered_drawing = svg2rlg(svg_filename)
                if args.generatePdf:
                    renderPDF.drawToFile(rendered_drawing, base_filename + ".pdf")
                if args.generatePng:
                    renderPM.drawToFile(
                        rendered_drawing, base_filename + ".png", fmt="PNG"
                    )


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
