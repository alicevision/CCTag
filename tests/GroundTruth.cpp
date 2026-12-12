/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */
#include "GroundTruth.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

GroundTruth loadGroundTruth(const std::string& path)
{
    std::ifstream input(path);
    if(!input)
    {
        throw std::runtime_error("cannot open ground-truth file: " + path);
    }

    return parseGroundTruth(input);
}

GroundTruth parseGroundTruth(std::istream& input)
{
    nlohmann::json document;
    try
    {
        input >> document;
    }
    catch(const nlohmann::json::exception& e)
    {
        throw std::runtime_error("invalid ground-truth JSON: " + std::string(e.what()));
    }
    if(!document.is_object() || document.empty())
    {
        throw std::runtime_error("ground truth must be a nonempty object mapping image stems to markers");
    }

    GroundTruth result;
    for(auto image = document.begin(); image != document.end(); ++image)
    {
        if(image.key().empty() || image.key() == "." || image.key() == ".." ||
           image.key().find_first_of("/\\") != std::string::npos ||
           !image.value().is_array() || image.value().empty())
        {
            throw std::runtime_error("ground-truth entry '" + image.key() + "' must be a nonempty marker array");
        }
        std::vector<MarkerPosition> markers;
        for(const auto& marker : image.value())
        {
            if(!marker.is_object() || !marker.contains("id") || !marker["id"].is_number_integer() ||
               !marker.contains("center_png") || !marker["center_png"].is_array() ||
               marker["center_png"].size() != 2 || !marker["center_png"][0].is_number() ||
               !marker["center_png"][1].is_number())
            {
                throw std::runtime_error("ground-truth entry '" + image.key() +
                                         "' requires an integer id and numeric center_png [x, y]");
            }
            const auto& idValue = marker["id"];
            if(idValue.is_number_unsigned())
            {
                if(idValue.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                {
                    throw std::runtime_error("ground-truth ID out of range in '" + image.key() + "'");
                }
            }
            else if(idValue.get<std::int64_t>() < 0 ||
                    idValue.get<std::int64_t>() > std::numeric_limits<int>::max())
            {
                throw std::runtime_error("ground-truth ID out of range in '" + image.key() + "'");
            }
            const double x = marker["center_png"][0].get<double>();
            const double y = marker["center_png"][1].get<double>();
            if(!std::isfinite(x) || !std::isfinite(y))
            {
                throw std::runtime_error("ground-truth coordinates must be finite in '" + image.key() + "'");
            }
            markers.push_back({idValue.get<int>(), x, y});
        }
        result.emplace(image.key(), std::move(markers));
    }
    return result;
}

namespace
{
/**
 * @brief Assign every row to a distinct column with minimum total distance.
 * @param[in] rows Smaller marker group.
 * @param[in] columns Larger marker group.
 * @return Column index for each row.
 */
std::vector<std::size_t> minimumDistanceAssignment(const std::vector<MarkerPosition>& rows,
                                                    const std::vector<MarkerPosition>& columns)
{
    const std::size_t n = rows.size();
    const std::size_t m = columns.size();
    std::vector<double> rowPotential(n + 1, 0.0), columnPotential(m + 1, 0.0);
    std::vector<std::size_t> assignedRow(m + 1, 0), predecessor(m + 1, 0);
    for(std::size_t row = 1; row <= n; ++row)
    {
        assignedRow[0] = row;
        std::size_t column = 0;
        std::vector<double> minimum(m + 1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(m + 1, false);
        do
        {
            used[column] = true;
            const std::size_t activeRow = assignedRow[column];
            double delta = std::numeric_limits<double>::infinity();
            std::size_t nextColumn = 0;
            for(std::size_t candidate = 1; candidate <= m; ++candidate)
            {
                if(used[candidate])
                    continue;
                const double distance = std::hypot(rows[activeRow - 1].x - columns[candidate - 1].x,
                                                   rows[activeRow - 1].y - columns[candidate - 1].y);
                const double cost = distance - rowPotential[activeRow] - columnPotential[candidate];
                if(cost < minimum[candidate])
                {
                    minimum[candidate] = cost;
                    predecessor[candidate] = column;
                }
                if(minimum[candidate] < delta)
                {
                    delta = minimum[candidate];
                    nextColumn = candidate;
                }
            }
            for(std::size_t candidate = 0; candidate <= m; ++candidate)
            {
                if(used[candidate])
                {
                    rowPotential[assignedRow[candidate]] += delta;
                    columnPotential[candidate] -= delta;
                }
                else
                    minimum[candidate] -= delta;
            }
            column = nextColumn;
        } while(assignedRow[column] != 0);
        do
        {
            const std::size_t previous = predecessor[column];
            assignedRow[column] = assignedRow[previous];
            column = previous;
        } while(column != 0);
    }
    std::vector<std::size_t> assignment(n, m);
    for(std::size_t column = 1; column <= m; ++column)
    {
        if(assignedRow[column] != 0)
            assignment[assignedRow[column] - 1] = column - 1;
    }
    return assignment;
}
}

MarkerMatches matchMarkers(const std::vector<MarkerPosition>& expected,
                           const std::vector<MarkerPosition>& detected)
{
    MarkerMatches result;
    result.detectedForExpected.assign(expected.size(), detected.size());
    std::vector<bool> used(detected.size(), false);
    std::map<int, std::vector<std::size_t>> expectedById, detectedById;
    for(std::size_t i = 0; i < expected.size(); ++i)
        expectedById[expected[i].id].push_back(i);
    for(std::size_t i = 0; i < detected.size(); ++i)
        detectedById[detected[i].id].push_back(i);
    for(const auto& group : expectedById)
    {
        const auto found = detectedById.find(group.first);
        if(found == detectedById.end())
            continue;
        const auto& expectedIndices = group.second;
        const auto& detectedIndices = found->second;
        const bool expectedRows = expectedIndices.size() <= detectedIndices.size();
        std::vector<MarkerPosition> rows, columns;
        for(const auto index : (expectedRows ? expectedIndices : detectedIndices))
            rows.push_back(expectedRows ? expected[index] : detected[index]);
        for(const auto index : (expectedRows ? detectedIndices : expectedIndices))
            columns.push_back(expectedRows ? detected[index] : expected[index]);
        const auto assignment = minimumDistanceAssignment(rows, columns);
        for(std::size_t i = 0; i < assignment.size(); ++i)
        {
            const std::size_t expectedIndex = expectedRows ? expectedIndices[i] : expectedIndices[assignment[i]];
            const std::size_t detectedIndex = expectedRows ? detectedIndices[assignment[i]] : detectedIndices[i];
            result.detectedForExpected[expectedIndex] = detectedIndex;
            used[detectedIndex] = true;
        }
    }
    for(std::size_t i = 0; i < detected.size(); ++i)
        if(!used[i])
            result.unmatchedDetections.push_back(i);
    return result;
}
