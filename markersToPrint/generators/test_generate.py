"""CLI tests for marker selection in the marker generator."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Final

GENERATOR: Final[Path] = Path(__file__).with_name("generate.py")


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
        """Reject malformed, descending, negative, and unavailable IDs."""
        for selection in ("", "1,,2", "1-", "-1", "3-2", "0,20", "0-20", "abc"):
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


if __name__ == "__main__":
    unittest.main()
