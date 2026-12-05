"""CLI tests for marker selection in the marker generator."""

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

from PIL import Image

GENERATOR: Final[Path] = Path(__file__).with_name("generate.py")
SVG_NAMESPACE: Final[str] = "{http://www.w3.org/2000/svg}"


class MarkerSelectionTests(unittest.TestCase):
    """Verify selection against the active ring definition file."""

    def setUp(self) -> None:
        """Create isolated definition files and an output path for each test."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)
        (self.directory / "cctag3.txt").write_text(
            "".join(f"90 80 70 60 {marker_id + 1}\n" for marker_id in range(20))
        )
        (self.directory / "cctag4.txt").write_text("90 80 70 60 50 40 30\n" * 3)
        self.output = self.directory / "output"

    def run_generator(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run the generator with isolated input definitions.

        Args:
            *arguments: Additional command-line options.

        Returns:
            The completed process, including its captured output.
        """
        return subprocess.run(
            [sys.executable, str(GENERATOR), "--outdir", str(self.output), *arguments],
            cwd=self.directory,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_option_names_in_help(self) -> None:
        """Expose the renamed options in command-line help."""
        result = self.run_generator("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (
            "--add-id",
            "--add-cross",
            "--no-svg",
            "--generate-png",
            "--generate-pdf",
            "--white-background",
        ):
            with self.subTest(option=option):
                self.assertIn(option, result.stdout)

    def test_selected_markers_and_overlapping_ranges(self) -> None:
        """Generate exactly the selected IDs, including range endpoints."""
        result = self.run_generator("--markers", "1, 4,12-18,2, 13-14,18")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {1, 2, 4, 12, 13, 14, 15, 16, 17, 18}
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {f"{marker_id:04d}.svg" for marker_id in expected},
        )
        selected_output = self.output
        self.output = self.directory / "all"
        result = self.run_generator()
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker_id in expected:
            filename = f"{marker_id:04d}.svg"
            self.assertEqual(
                (selected_output / filename).read_text(),
                (self.output / filename).read_text(),
            )

    def test_omitting_markers_generates_all(self) -> None:
        """Preserve the default of generating every definition."""
        result = self.run_generator()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(self.output.glob("*.svg"))), 20)
        self.assertTrue((self.output / "0000.svg").exists())
        self.assertTrue((self.output / "0019.svg").exists())

    def test_invalid_selection_fails_before_output(self) -> None:
        """Reject malformed, negative, and unavailable IDs in either range direction."""
        for selection in ("", "1,,2", "1-", "-1", "0,20", "0-20", "20-0", "abc"):
            with self.subTest(selection=selection):
                result = self.run_generator("--markers", selection)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("error:", result.stderr)
                self.assertFalse(self.output.exists())

    def test_selection_uses_requested_ring_bank_size(self) -> None:
        """Validate IDs against the selected ring bank rather than another bank."""
        result = self.run_generator("--rings", "4", "--markers", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.output / "0002.svg").exists())
        self.output.joinpath("0002.svg").unlink()
        self.output.rmdir()
        result = self.run_generator("--rings", "4", "--markers", "3")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("0-2", result.stderr)
        self.assertFalse(self.output.exists())

    def test_grid_pages_position_and_formats(self) -> None:
        """Fill grid pages row by row and render the requested output formats."""
        result = self.run_generator(
            "--grid",
            "2,2",
            "--markers",
            "8,0,6,2,4",
            "--radius",
            "40",
            "--margin",
            "20",
            "--add-id",
            "--add-cross",
            "--white-background",
            "--generate-png",
            "--generate-pdf",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {
                f"grid_{page:04d}.{extension}"
                for page in (1, 2)
                for extension in ("svg", "png", "pdf")
            },
        )
        for page, expected_ids in ((1, ["8", "0", "6", "2"]), (2, ["4"])):
            svg = ET.parse(self.output / f"grid_{page:04d}.svg").getroot()
            self.assertEqual((svg.get("width"), svg.get("height")), ("200", "200"))
            groups = svg.findall(f"{SVG_NAMESPACE}g")
            self.assertEqual(
                [
                    text.text
                    for group in groups
                    for text in group.findall(f"{SVG_NAMESPACE}text")
                ],
                expected_ids,
            )
            self.assertEqual(
                [group.get("transform") for group in groups],
                [
                    "translate(0,0)",
                    "translate(100,0)",
                    "translate(0,100)",
                    "translate(100,100)",
                ][: len(expected_ids)],
            )
            self.assertTrue(
                all(len(group.findall(f"{SVG_NAMESPACE}line")) == 2 for group in groups)
            )
            self.assertEqual(
                (self.output / f"grid_{page:04d}.pdf").read_bytes()[:4], b"%PDF"
            )
            with Image.open(self.output / f"grid_{page:04d}.png") as image:
                self.assertEqual(image.size, (150, 150))
                self.assertEqual(image.convert("RGB").getpixel((66, 37)), (0, 0, 0))
                if page == 1:
                    self.assertEqual(
                        image.convert("RGB").getpixel((141, 112)), (0, 0, 0)
                    )
                else:
                    self.assertEqual(
                        image.convert("RGB").getpixel((112, 112)), (255, 255, 255)
                    )

    def test_grid_without_selection_includes_all_markers(self) -> None:
        """Generate every marker, including the partially filled last grid."""
        result = self.run_generator("--grid", "3,2")
        self.assertEqual(result.returncode, 0, result.stderr)
        pages = sorted(self.output.glob("*.svg"))
        self.assertEqual(
            [path.name for path in pages], [f"grid_{i:04d}.svg" for i in range(1, 5)]
        )
        self.assertEqual(
            [
                len(ET.parse(path).getroot().findall(f"{SVG_NAMESPACE}g"))
                for path in pages
            ],
            [6, 6, 6, 2],
        )

    def test_selection_order_and_descending_ranges(self) -> None:
        """Keep repeated IDs in order across grid pages and ground truth."""
        result = self.run_generator(
            "--markers",
            "3,15-8,10,1-2,2-2,19-19",
            "--grid",
            "2,3",
            "--add-id",
            "--ground-truth",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected_pages = ([3, 15, 14, 13, 12, 11], [10, 9, 8, 10, 1, 2], [2, 19])
        ground_truth = json.loads((self.output / "ground_truth.json").read_text())
        for page, expected_ids in enumerate(expected_pages, start=1):
            name = f"grid_{page:04d}"
            groups = (
                ET.parse(self.output / f"{name}.svg")
                .getroot()
                .findall(f"{SVG_NAMESPACE}g")
            )
            labels = [group.find(f"{SVG_NAMESPACE}text") for group in groups]
            self.assertTrue(all(label is not None for label in labels))
            self.assertEqual(
                [
                    int(label.text)
                    for label in labels
                    if label is not None and label.text
                ],
                expected_ids,
            )
            self.assertEqual(
                [marker["id"] for marker in ground_truth[name]], expected_ids
            )
            self.assertEqual(
                [marker["center_svg"] for marker in ground_truth[name]],
                [
                    [700.0, 700.0],
                    [2100.0, 700.0],
                    [3500.0, 700.0],
                    [700.0, 2100.0],
                    [2100.0, 2100.0],
                    [3500.0, 2100.0],
                ][: len(expected_ids)],
            )

    def test_individual_ground_truth_follows_selection_order(self) -> None:
        """Preserve first-occurrence order for individual marker output."""
        result = self.run_generator("--markers", "3,2-0,2", "--ground-truth")
        self.assertEqual(result.returncode, 0, result.stderr)
        ground_truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(list(ground_truth), ["0003", "0002", "0001", "0000"])
        self.assertEqual(
            {path.name for path in self.output.glob("*.svg")},
            {"0003.svg", "0002.svg", "0001.svg", "0000.svg"},
        )

    def test_grid_preserves_individual_marker_geometry(self) -> None:
        """Render the same marker shapes and labels in a single-cell grid."""
        options = ("--markers", "2", "--add-id", "--add-cross", "--white-background")
        result = self.run_generator(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        single = ET.parse(self.output / "0002.svg").getroot()
        self.output = self.directory / "grid"
        result = self.run_generator(*options, "--grid", "1,1")
        self.assertEqual(result.returncode, 0, result.stderr)
        grid = ET.parse(self.output / "grid_0001.svg").getroot()
        group = grid.find(f"{SVG_NAMESPACE}g")
        if group is None:
            self.fail("Grid does not contain a marker group")
        single_elements = [
            element
            for element in single
            if element.tag
            in {
                f"{SVG_NAMESPACE}circle",
                f"{SVG_NAMESPACE}line",
                f"{SVG_NAMESPACE}text",
            }
        ]
        self.assertEqual(
            [
                (element.tag, element.attrib, element.text)
                for element in single_elements
            ],
            [(element.tag, element.attrib, element.text) for element in group],
        )

    def test_cross_size_scales_with_radius(self) -> None:
        """Scale both cross arms in individual markers and grids."""
        for radius, half_size in ((40, 0.8), (500, 10.0), (1000, 20.0)):
            for grid in (False, True):
                with self.subTest(radius=radius, grid=grid):
                    options = ["--markers", "2", "--add-cross", "--radius", str(radius)]
                    if grid:
                        options.extend(("--grid", "1,1"))
                    result = self.run_generator(*options)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    filename = "grid_0001.svg" if grid else "0002.svg"
                    root = ET.parse(self.output / filename).getroot()
                    lines = root.findall(f".//{SVG_NAMESPACE}line")
                    self.assertEqual(len(lines), 2)
                    center = radius + 200
                    for line, expected in zip(
                        lines,
                        (
                            (center - half_size, center, center + half_size, center),
                            (center, center - half_size, center, center + half_size),
                        ),
                    ):
                        for attribute, value in zip(("x1", "y1", "x2", "y2"), expected):
                            self.assertAlmostEqual(float(line.attrib[attribute]), value)

    def test_invalid_grid_fails_before_output(self) -> None:
        """Reject malformed or non-positive dimensions before generating files."""
        for grid in ("", "0,2", "2,0", "-1,2", "1", "1,2,3", "1.5,2", "a,2"):
            with self.subTest(grid=grid):
                result = self.run_generator("--grid", grid)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("error:", result.stderr)
                self.assertFalse(self.output.exists())

    def test_ground_truth_for_individual_markers(self) -> None:
        """Record selected SVG basenames, IDs, and fractional center positions."""
        result = self.run_generator(
            "--markers", "1,4", "--radius", "40", "--margin", "21", "--ground-truth"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        ground_truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(
            ground_truth,
            {
                "0001": [{"id": 1, "center_svg": [50.5, 50.5]}],
                "0004": [{"id": 4, "center_svg": [50.5, 50.5]}],
            },
        )
        for filename, markers in ground_truth.items():
            circle = (
                ET.parse(self.output / f"{filename}.svg")
                .getroot()
                .find(f"{SVG_NAMESPACE}circle")
            )
            if circle is None:
                self.fail(f"No marker circle in {filename}")
            self.assertEqual(
                markers[0]["center_svg"],
                [float(circle.attrib["cx"]), float(circle.attrib["cy"])],
            )

    def test_ground_truth_for_paginated_grid(self) -> None:
        """Record each grid's occupied cells in SVG coordinates, not cell coordinates."""
        result = self.run_generator(
            "--markers",
            "0-6",
            "--grid",
            "2,3",
            "--radius",
            "40",
            "--margin",
            "21",
            "--ground-truth",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        ground_truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(
            ground_truth,
            {
                "grid_0001": [
                    {"id": 0, "center_svg": [50.5, 50.5]},
                    {"id": 1, "center_svg": [151.5, 50.5]},
                    {"id": 2, "center_svg": [252.5, 50.5]},
                    {"id": 3, "center_svg": [50.5, 151.5]},
                    {"id": 4, "center_svg": [151.5, 151.5]},
                    {"id": 5, "center_svg": [252.5, 151.5]},
                ],
                "grid_0002": [{"id": 6, "center_svg": [50.5, 50.5]}],
            },
        )
        for filename, markers in ground_truth.items():
            groups = (
                ET.parse(self.output / f"{filename}.svg")
                .getroot()
                .findall(f"{SVG_NAMESPACE}g")
            )
            self.assertEqual(len(markers), len(groups))
            for marker, group in zip(markers, groups):
                circle = group.find(f"{SVG_NAMESPACE}circle")
                if circle is None:
                    self.fail(f"No marker circle in {filename}")
                transform = group.attrib["transform"]
                offset_x, offset_y = map(
                    int,
                    transform.removeprefix("translate(").removesuffix(")").split(","),
                )
                self.assertEqual(
                    marker["center_svg"],
                    [
                        offset_x + float(circle.attrib["cx"]),
                        offset_y + float(circle.attrib["cy"]),
                    ],
                )

    def assert_png_center_matches_image(
        self, filename: str, center: list[float]
    ) -> None:
        """Check a marker's reported center against its rendered dark pixels.

        Args:
            filename: PNG filename inside the output directory.
            center: Expected center measured from the top-left in pixels.
        """
        with Image.open(self.output / filename) as image:
            grayscale = image.convert("L")
            pixels = grayscale.tobytes()
            x_center, y_center = center
            left, top = int(x_center - 34), int(y_center - 34)
            right, bottom = int(x_center + 34), int(y_center + 34)
            total = x_sum = y_sum = 0.0
            for y in range(top, bottom):
                for x in range(left, right):
                    weight = 255 - pixels[y * grayscale.width + x]
                    total += weight
                    x_sum += (x + 0.5) * weight
                    y_sum += (y + 0.5) * weight
            self.assertGreater(total, 0)
            self.assertAlmostEqual(x_sum / total, x_center, delta=0.1)
            self.assertAlmostEqual(y_sum / total, y_center, delta=0.1)

    def test_png_ground_truth_for_individual_marker(self) -> None:
        """Record PNG centers including the vertical rounded-canvas offset."""
        for margin, svg_center, png_center, size in (
            (21, [50.5, 50.5], [37.875, 38.125], (76, 76)),
            (23, [51.5, 51.5], [38.625, 38.375], (77, 77)),
        ):
            with self.subTest(margin=margin):
                result = self.run_generator(
                    "--markers",
                    "1",
                    "--radius",
                    "40",
                    "--margin",
                    str(margin),
                    "--white-background",
                    "--generate-png",
                    "--ground-truth",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                truth = json.loads((self.output / "ground_truth.json").read_text())
                self.assertEqual(
                    truth,
                    {
                        "0001": [
                            {
                                "id": 1,
                                "center_svg": svg_center,
                                "center_png": png_center,
                            }
                        ]
                    },
                )
                with Image.open(self.output / "0001.png") as image:
                    self.assertEqual(image.size, size)
                self.assert_png_center_matches_image("0001.png", png_center)

    def test_png_ground_truth_for_paginated_grid(self) -> None:
        """Record PNG centers for repeated IDs and partially filled grid pages."""
        result = self.run_generator(
            "--markers",
            "1,2,1,3-6",
            "--grid",
            "2,3",
            "--radius",
            "40",
            "--margin",
            "21",
            "--white-background",
            "--generate-png",
            "--ground-truth",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(
            [item["id"] for item in truth["grid_0001"]], [1, 2, 1, 3, 4, 5]
        )
        self.assertEqual([item["id"] for item in truth["grid_0002"]], [6])
        for page in ("grid_0001", "grid_0002"):
            with Image.open(self.output / f"{page}.png") as image:
                self.assertEqual(image.size, (227, 152))
            for index, marker in enumerate(truth[page]):
                row, column = divmod(index, 3)
                self.assertEqual(
                    marker["center_svg"], [50.5 + 101 * column, 50.5 + 101 * row]
                )
                self.assertEqual(
                    marker["center_png"],
                    [37.875 + 75.75 * column, 38.375 + 75.75 * row],
                )
                self.assert_png_center_matches_image(
                    f"{page}.png", marker["center_png"]
                )

    def test_no_svg_preserves_existing_svg_and_png_rendering(self) -> None:
        """Do not replace an existing SVG or use it to render the PNG."""
        options = (
            "--markers",
            "1",
            "--radius",
            "40",
            "--margin",
            "21",
            "--generate-png",
            "--ground-truth",
        )
        result = self.run_generator(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        png_before = (self.output / "0001.png").read_bytes()
        svg = self.output / "0001.svg"
        svg.write_text("pre-existing file")

        result = self.run_generator(*options, "--no-svg")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(svg.read_text(), "pre-existing file")
        self.assertEqual((self.output / "0001.png").read_bytes(), png_before)
        truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(truth, {"0001": [{"id": 1, "center_png": [37.875, 38.125]}]})

    def test_no_svg_grid_generates_png_pdf_and_ground_truth(self) -> None:
        """Generate paginated PNG and PDF grids without any SVG files."""
        result = self.run_generator(
            "--markers",
            "1,2,1",
            "--grid",
            "1,2",
            "--radius",
            "40",
            "--margin",
            "21",
            "--no-svg",
            "--generate-png",
            "--generate-pdf",
            "--ground-truth",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {
                "grid_0001.png",
                "grid_0001.pdf",
                "grid_0002.png",
                "grid_0002.pdf",
                "ground_truth.json",
            },
        )
        truth = json.loads((self.output / "ground_truth.json").read_text())
        self.assertEqual(
            truth,
            {
                "grid_0001": [
                    {"id": 1, "center_png": [37.875, 38.125]},
                    {"id": 2, "center_png": [113.625, 38.125]},
                ],
                "grid_0002": [{"id": 1, "center_png": [37.875, 38.125]}],
            },
        )
        for page in ("grid_0001", "grid_0002"):
            self.assertEqual((self.output / f"{page}.pdf").read_bytes()[:4], b"%PDF")
            with Image.open(self.output / f"{page}.png") as image:
                self.assertEqual(image.size, (152, 76))
            for marker in truth[page]:
                self.assert_png_center_matches_image(
                    f"{page}.png", marker["center_png"]
                )

    def test_no_svg_without_png_omits_center_coordinates(self) -> None:
        """Record IDs without image centers when SVG and PNG are both disabled."""
        for pdf in (False, True):
            with self.subTest(pdf=pdf):
                self.output = self.directory / ("pdf" if pdf else "truth")
                options = ("--generate-pdf",) if pdf else ()
                result = self.run_generator(
                    "--markers", "1", "--no-svg", "--ground-truth", *options
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = (
                    {"ground_truth.json", "0001.pdf"} if pdf else {"ground_truth.json"}
                )
                self.assertEqual(
                    {path.name for path in self.output.iterdir()}, expected
                )
                truth = json.loads((self.output / "ground_truth.json").read_text())
                self.assertEqual(truth, {"0001": [{"id": 1}]})
                if pdf:
                    self.assertEqual(
                        (self.output / "0001.pdf").read_bytes()[:4], b"%PDF"
                    )


if __name__ == "__main__":
    unittest.main()
