#pragma once

#include <iosfwd>
#include <map>
#include <string>
#include <vector>

/// A marker ID and center measured from the top-left image edge, in pixels.
struct MarkerPosition
{
    int id;
    double x;
    double y;
};

using GroundTruth = std::map<std::string, std::vector<MarkerPosition>>;

/// Expected-to-detected assignments; an unmatched expected marker uses detections.size().
struct MarkerMatches
{
    std::vector<std::size_t> detectedForExpected;
    std::vector<std::size_t> unmatchedDetections;
};

/**
 * @brief Read generator ground truth containing PNG coordinates.
 * @param[in] path JSON file mapping image stems to nonempty marker arrays.
 * @return Marker positions keyed by image stem.
 * @throws std::runtime_error if the file or a marker record is invalid.
 */
GroundTruth loadGroundTruth(const std::string& path);

/**
 * @brief Parse generator ground-truth JSON from a stream.
 * @param[in,out] input Stream containing the JSON document.
 * @return Marker positions keyed by image stem.
 * @throws std::runtime_error for malformed or incomplete ground truth.
 */
GroundTruth parseGroundTruth(std::istream& input);

/**
 * @brief Match equal IDs one-to-one, minimizing total center distance per ID.
 * @param[in] expected Expected markers in ground-truth order.
 * @param[in] detected Reliable detections in detector order.
 * @return Assignments and unmatched detection indices.
 */
MarkerMatches matchMarkers(const std::vector<MarkerPosition>& expected,
                           const std::vector<MarkerPosition>& detected);
