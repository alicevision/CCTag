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
does not already exist.
"""

import argparse
import os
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
    parser = argparse.ArgumentParser(description="Generate the SVG files for CCTag markers.")
    parser.add_argument(
        "--rings",
        metavar="N",
        type=int,
        default=DEFAULT_RINGS,
        choices=SUPPORTED_RINGS,
        help="the number of rings (possible values {%(choices)s}, default: %(default)s)",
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


def generate_markers(args: argparse.Namespace) -> None:
    """Generate marker files according to parsed command-line arguments.

    Args:
        args: Parsed options returned by :func:`build_parser`.

    Raises:
        AssertionError: If a marker definition has an unexpected number of
            circle radii.
        OSError: If an input or output file cannot be accessed.
    """
    marker_size = 2 * args.radius
    scale = args.radius / MARKER_DEFINITION_RADIUS
    width = marker_size + args.margin
    height = marker_size + args.margin
    font_size = int(ID_FONT_SCALE * height)
    center = (width / 2, height / 2)
    marker_id = MARKER_ID_START

    if args.outdir and not os.path.isdir(args.outdir):
        os.makedirs(args.outdir)

    input_file = RING_DEFINITION_FILES[args.rings]
    expected_circle_count = RING_DEFINITION_COUNTS[args.rings]

    with open(input_file) as definitions:
        for line in definitions:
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
                    renderPM.drawToFile(rendered_drawing, base_filename + ".png", fmt="PNG")

            marker_id += 1


def main() -> int:
    """Parse arguments and generate the requested CCTag marker files.

    Returns:
        Zero after successful generation.
    """
    args = build_parser().parse_args()
    generate_markers(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
