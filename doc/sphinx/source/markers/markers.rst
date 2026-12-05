Markers usage
=============

You can find the pdf of the marker to use in the :code:`markersToPrint` of the project root directory.


Print the markers
~~~~~~~~~~~~~~~~~

We recommend to print the markers on a hard, flat and matt surface.

The size of the marker can be chosen considering the minimum size of the marker image that can be detected.
The image of the marker should be roughly no less than 30 pixel of radius for the external ring.
The size of the actual marker to print can be computed considering the distance of the camera w.r.t the marker, the focal length and the resolution of the image.

To **roughly** estimate the (minimum) radius :math:`R` of the marker to print you can use the formula:

.. math::

   R = \frac{m \, u}{f} d

where:

* :math:`m` is minimum size in pixel for the radius (e.g. 30 pixel)

* :math:`u` is the pixel size in mm (that can be found on the specs of the camera)

* :math:`f` is the focal length in mm

* :math:`d` is the distance between the camera and the marker.

For example, for the marker to have a :math:`m=75` pixels radius using a camera with a pixel size of :math:`u=0.00434` mm and a focal length of :math:`f=24` mm and seeing the marker from a distance of :math:`d=5` m, the estimated radius of the actual marker to print is  :math:`R = \frac{75 * 0.00434}{24} \; 5000 = 67.81` mm.



Generate the markers
~~~~~~~~~~~~~~~~~~~~~~

In the :code:`markersToPrint/generators` directory you can also find the
Python program :code:`generate.py` to generate marker files. SVG output is
always generated; PNG and PDF output are optional. Run the script from the
generators directory because it reads :code:`cctag3.txt` or
:code:`cctag4.txt` from the current working directory. You can customize the
marker size, add the marker ID, add a center cross, and choose a white
background. The center cross's arm length scales with the marker radius.

Here is the usage and options:

.. code::

    usage: generate.py [-h] [--rings N] [--markers IDS] [--grid ROWS,COLUMNS]
                       [--ground-truth] [--outdir dir] [--margin N] [--radius N]
                       [--add-id] [--add-cross] [--generate-png] [--generate-pdf]
                       [--white-background]

    Generate the SVG files for CCTag markers.

    optional arguments:
      -h, --help         show this help message and exit
      --rings N          the number of rings (possible values {3, 4}, default: 3)
      --markers IDS      ordered marker IDs and inclusive ascending or descending
                         ranges; default: all
      --grid ROWS,COLUMNS  arrange markers in grids; additional numbered files
                         are created when needed
      --ground-truth     write marker IDs and SVG/PNG center coordinates to ground_truth.json
      --outdir dir       the directory where to save the files (default: ./)
      --margin N         the margin to add around the external ring (default: 400)
      --radius N         the radius of the outer circle (default: 500)
      --add-id           add the marker ID in the top-left corner
      --add-cross        add a small cross in the center of the marker
      --generate-png     also generate a PNG file
      --generate-pdf     also generate a PDF file
      --white-background set the background outside the marker to white instead
                         of transparent


For example, calling:

.. code:: shell

   cd markersToPrint/generators
   ./generate.py --rings 3 --outdir ../3Crowns --margin 100 --add-id

it will create a directory :code:`markersToPrint/3Crowns` where it saves an
SVG file for each marker with a margin around the marker of 100 and with the
ID of the marker printed in the top-left corner. Marker files are named with
four-digit IDs, starting at :code:`0000.svg`.

To generate pdf and/or png file, use the flags :code:`--generate-pdf` and :code:`--generate-png` .

Use :code:`--markers 0,4,15-8` to select marker IDs and
:code:`--grid 2,3` to place them on grids of two rows and three columns.
Ranges are inclusive in either direction. Grids preserve repeated IDs and are
filled in selection order (ascending ID order if no selection is given);
individual files are generated once per ID. Grids are written to numbered files such as
:code:`grid_0001.svg` and :code:`grid_0002.svg`. If the final grid is not full,
its remaining cells are empty. PNG and PDF options apply to each grid.

Use :code:`--ground-truth` to write :code:`ground_truth.json` in the output
directory. It maps each SVG filename generated in the current run, without
the :code:`.svg` extension, to a list of objects with an :code:`id` and a
:code:`center` pair :code:`[x, y]`.
Centers use SVG user units. If :code:`--generate-png` is also specified, each
object includes :code:`center_png`, the corresponding center in PNG pixels;
these coordinates may be fractional. Both use a top-left origin, with x
increasing rightwards and y downwards. PNG canvas rounding may introduce a
fractional vertical offset. An existing ground-truth file is replaced.