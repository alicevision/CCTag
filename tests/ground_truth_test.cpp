/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#define BOOST_TEST_MODULE testGroundTruth
#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

#include "GroundTruth.hpp"

#include <sstream>
#include <stdexcept>

BOOST_AUTO_TEST_SUITE(ground_truth)

BOOST_AUTO_TEST_CASE(parse_png_centers_and_duplicates)
{
    std::istringstream input(
      R"({"grid_0001":[{"id":15,"center_png":[60.5,120]},{"id":15,"center_png":[180,120]}]})");
    const GroundTruth truth = parseGroundTruth(input);
    BOOST_REQUIRE_EQUAL(truth.at("grid_0001").size(), 2);
    BOOST_CHECK_EQUAL(truth.at("grid_0001")[0].id, 15);
    BOOST_CHECK_EQUAL(truth.at("grid_0001")[0].x, 60.5);
    BOOST_CHECK_EQUAL(truth.at("grid_0001")[1].x, 180);
}

BOOST_AUTO_TEST_CASE(reject_invalid_ground_truth)
{
    for(const std::string& json : {"not json", "{}", R"({"a":[]})",
                                   R"({"a":[{"id":1,"center_svg":[1,2]}]})",
                                   R"({"a":[{"id":-1,"center_png":[1,2]}]})",
                                   R"({"a":[{"id":1,"center_png":[1,"bad"]}]})",
                                   R"({"../bad":[{"id":1,"center_png":[1,2]}]})"})
    {
        std::istringstream input(json);
        BOOST_CHECK_THROW(parseGroundTruth(input), std::runtime_error);
    }
}

BOOST_AUTO_TEST_CASE(assignment_is_one_to_one_and_globally_minimal)
{
    const std::vector<MarkerPosition> expected{{7, 0, 0}, {7, 10, 0}, {9, 0, 0}};
    const std::vector<MarkerPosition> detected{{7, 9, 0}, {7, 11, 0}, {10, 0, 0}};
    const MarkerMatches result = matchMarkers(expected, detected);
    BOOST_REQUIRE_EQUAL(result.detectedForExpected.size(), 3);
    BOOST_CHECK_EQUAL(result.detectedForExpected[0], 0);
    BOOST_CHECK_EQUAL(result.detectedForExpected[1], 1);
    BOOST_CHECK_EQUAL(result.detectedForExpected[2], detected.size());
    BOOST_REQUIRE_EQUAL(result.unmatchedDetections.size(), 1);
    BOOST_CHECK_EQUAL(result.unmatchedDetections[0], 2);
}

BOOST_AUTO_TEST_CASE(fewer_detections_match_nearest_duplicate)
{
    const std::vector<MarkerPosition> expected{{7, 0, 0}, {7, 100, 0}};
    const std::vector<MarkerPosition> detected{{7, 99, 0}};
    const MarkerMatches result = matchMarkers(expected, detected);
    BOOST_CHECK_EQUAL(result.detectedForExpected[0], detected.size());
    BOOST_CHECK_EQUAL(result.detectedForExpected[1], 0);
    BOOST_CHECK(result.unmatchedDetections.empty());
}

BOOST_AUTO_TEST_SUITE_END()
