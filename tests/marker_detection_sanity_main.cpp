/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/.
 */

#include "cctag/Detection.hpp"
#include "GroundTruth.hpp"

#ifdef CCTAG_WITH_CUDA
#include "cctag/cuda/debug_macros.hpp"
#endif

#include <boost/archive/xml_iarchive.hpp>
#include <boost/filesystem.hpp>
#include <boost/program_options.hpp>
#include <boost/ptr_container/ptr_list.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace bfs = boost::filesystem;
namespace po = boost::program_options;

constexpr std::size_t markerRingCount{3};
constexpr double defaultTolerance{0.5};
constexpr std::size_t progressBarWidth{10};
constexpr int detectionPipeId{0};
constexpr int jsonPrecision{std::numeric_limits<double>::max_digits10};
constexpr int summaryPrecision{3};
constexpr int summaryImageColumnWidth{18};
constexpr int summaryIdColumnWidth{8};
constexpr int summaryNumericColumnWidth{12};
constexpr int summaryMultipleTrialsColumnWidth{13};
constexpr int summaryWideColumnWidth{15};
constexpr int summaryStatusColumnWidth{16};

namespace validationStatus
{
constexpr const char* ok = "OK";
constexpr const char* warning = "WARNING";
constexpr const char* noDetection = "NO DETECTION";
constexpr const char* wrongDetection = "WRONG DETECTION";
constexpr const char* unreadable = "UNREADABLE";
}

enum class TrialClassification
{
    expectedDetection,
    noDetection,
    wrongDetection
};

/**
 * @brief Values parsed from the command line for dataset validation.
 *
 * Defaults match the executable's behavior when an optional option is omitted.
 * The output and display compatibility options are accepted but do not affect
 * validation. Progress is enabled by default on an interactive terminal and
 * can be disabled with @c --no-progress. @c --fail-on-warning makes any
 * validation issue produce a failure exit code after the JSON summary is
 * written.
 */
struct CmdLine
{
    /// Path to one marker image or a directory containing marker images.
    std::string inputPath;
    /// Optional marker-bank file. An empty path uses the default marker bank.
    std::string bankFile;
    /// Optional XML archive containing a serialized CCTag parameter object.
    std::string paramsFile;
    /// Accepted for compatibility; this executable does not use it.
    std::string outputFolder;
    /// Accepted for compatibility; this executable does not save images.
    bool saveDetectedImage{false};
    /// Accepted for compatibility; this executable does not display detections.
    bool showUnreliableDetections{false};
    /// Error threshold in pixels for the median check and separate mean warning.
    double tolerance{defaultTolerance};
    /// Number of detection attempts made for each readable image.
    int trials{1};
    /// JSON file receiving the per-marker validation summary.
    std::string jsonOutput{"marker_detection_sanity.json"};
    /// Optional generator JSON containing expected IDs and PNG centers.
    std::string groundTruthPath;
    /// Whether ground-truth validation was requested.
    bool useGroundTruth{false};
    /// Disable progress output, including when stdout is an interactive terminal.
    bool noProgress{false};
    /// Return failure after writing the summary if validation found any issue.
    bool failOnWarning{false};

#ifdef CCTAG_WITH_CUDA
    /// Run CUDA operations synchronously when CUDA support is compiled in.
    bool switchSync{false};
    /// Select GPU detection instead of CPU detection.
    bool useCuda{false};
    /// Optional directory for intermediate GPU debug images.
    std::string debugDir;
    /// Accepted when CUDA support is enabled; this executable does not use it.
    int parallel{1};
#endif
};

/**
 * @brief Parse command-line options into @p cmd and populate their descriptions.
 *
 * The required input path is supplied with @c --input; this parser does not
 * validate its existence or type. The number of detection trials defaults to
 * one; other optional values retain the defaults in @p cmd unless specified.
 * The @c --help option and an invocation with no arguments are treated as
 * requests to print the option description.
 * If parsing, required-option validation, or notification fails, the exception
 * message is written to standard error and this function returns @c false.
 *
 * The function appends the required and optional option groups to @p allParams.
 * CUDA-specific options are present only when the executable is built with
 * @c CCTAG_WITH_CUDA.
 *
 * @param[in] argc Argument count from the process entry point.
 * @param[in] argv Argument vector from the process entry point.
 * @param[out] cmd Receives parsed values; defaults for unspecified values are
 *                 retained.
 * @param[in,out] allParams Receives the required and optional option groups,
 *                          appended to any groups already in the description.
 * @return @c true if parsing and option notification succeed and help was not
 *         requested; @c false for help, no arguments, or a parsing error.
 */
bool parseCmdLine(int argc, char** argv, CmdLine& cmd, po::options_description& allParams)
{
    po::options_description required("Required input parameters");
    required.add_options()
      ("input,i", po::value<std::string>(&cmd.inputPath)->required(), "Path to a PNG image or directory (without ground truth: ####.png)");

    po::options_description optional("Optional parameters");
    optional.add_options()
      ("bank,b", po::value<std::string>(&cmd.bankFile)->default_value(cmd.bankFile), "Path to a bank parameter file, e.g. 4Crowns/ids.txt")
      ("params,p", po::value<std::string>(&cmd.paramsFile)->default_value(cmd.paramsFile), "Path to configuration XML file")
            ("output,o", po::value<std::string>(&cmd.outputFolder)->default_value(cmd.outputFolder), "Output folder name (unused in this executable)")
            ("save-detected-image,s", po::bool_switch(&cmd.saveDetectedImage), "Unused compatibility option")
            ("show-unreliable,u", po::bool_switch(&cmd.showUnreliableDetections), "Unused compatibility option")
      ("tolerance,t", po::value<double>(&cmd.tolerance)->default_value(defaultTolerance), "Median error threshold in pixels; mean above it also warns")
      ("trials", po::value<int>(&cmd.trials)->default_value(cmd.trials),
       "Number of detection trials per image")
      ("json-output", po::value<std::string>(&cmd.jsonOutput)->default_value(cmd.jsonOutput),
       "JSON file receiving the detection summary (default: marker_detection_sanity.json)")
      ("ground-truth", po::value<std::string>(&cmd.groundTruthPath),
       "Generator JSON with expected marker IDs and center_png coordinates")
      ("no-progress", po::bool_switch(&cmd.noProgress),
       "Disable per-image trial progress output")
      ("fail-on-warning", po::bool_switch(&cmd.failOnWarning),
       "Return failure after writing JSON if validation reports any warning or failure")
      ("help,h", "Show help message");

#ifdef CCTAG_WITH_CUDA
    optional.add_options()
      ("sync", po::bool_switch(&cmd.switchSync), "CUDA debug option, run all CUDA ops synchronously")
      ("use-cuda", po::bool_switch(&cmd.useCuda), "Select GPU code instead of CPU code")
      ("debug-dir", po::value<std::string>(&cmd.debugDir)->default_value(cmd.debugDir), "Path storing image to debug intermediate GPU results")
      ("parallel", po::value<int>(&cmd.parallel)->default_value(cmd.parallel), "Use <n> CUDA pipes concurrently (default 1)");
#endif

    allParams.add(required).add(optional);

    po::variables_map vm;
    try
    {
        po::store(po::parse_command_line(argc, argv, allParams), vm);
        if(vm.count("help") || argc == 1)
        {
            return false;
        }
        po::notify(vm);
        cmd.useGroundTruth = vm.count("ground-truth") != 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Format marker IDs as a comma-separated list.
 *
 * IDs are emitted in input order, separated by comma and one space. Duplicate
 * IDs are preserved. An empty input is represented by the literal @c "none".
 *
 * @param[in] ids IDs to format.
 * @return @c "none" for an empty vector; otherwise, the decimal IDs joined by
 *         @c ", ".
 */
std::string markerIdsToString(const std::vector<int>& ids)
{
    if(ids.empty())
    {
        return "none";
    }

    std::ostringstream oss;
    for(std::size_t i = 0; i < ids.size(); ++i)
    {
        if(i > 0)
        {
            oss << ", ";
        }
        oss << ids[i];
    }
    return oss.str();
}

/**
 * @brief Summary statistics for measured marker-center errors, in pixels.
 */
struct ErrorStatistics
{
    /// Arithmetic mean of all measured errors.
    double mean{0.0};
    /// Middle value, or average of the two middle values, after sorting.
    double median{0.0};
    /// Smallest measured error.
    double minimum{0.0};
    /// Largest measured error.
    double maximum{0.0};
};

/**
 * @brief Detection outcomes and measurements for one named marker image.
 */
struct MarkerImageResult
{
    /// Filename shown in the summary table.
    std::string fileName;
    /// Expected ID from ground truth or the four-digit filename stem.
    int expectedId{0};
    /// True for markers described by a supplied ground-truth file.
    bool hasGroundTruth{false};
    /// Expected center in PNG image-edge coordinates.
    double expectedCenterX{0.0};
    double expectedCenterY{0.0};
    /// Number of detection attempts requested for this image.
    std::size_t trialCount{0};
    /// Trials with no reliable detections.
    std::size_t noDetectionTrials{0};
    /// Trials with reliable detections but without the expected ID.
    std::size_t wrongDetectionTrials{0};
    /// Whether the image was successfully loaded as grayscale.
    bool readable{false};
    /// Center errors for trials that detected the expected reliable marker.
    std::vector<double> centerErrors;
    /// Trials with excess detections, or multiple detections in legacy mode.
    std::size_t multipleDetectionTrials{0};
    /// Multiple-detection trials containing an ID other than expectedId.
    std::size_t multipleDetectionTrialsWithOtherIds{0};
    /// Unique excess reliable IDs, or other IDs in legacy mode.
    std::vector<int> otherReliableIds;
    /// Unique reliable IDs observed in trials classified as wrong detections.
    std::vector<int> wrongReliableIds;
    /// Sum of CCTag detection-call durations across all trials, in milliseconds.
    double totalDetectionTimeMs{0.0};
    /// Mean CCTag detection-call duration per trial, in milliseconds.
    double meanDetectionTimeMs{0.0};
};

/**
 * @brief Classify one trial using only reliable marker IDs.
 *
 * A trial containing the expected ID is expected even if it also contains
 * other IDs. A trial with no reliable IDs is a miss; otherwise it is a wrong
 * detection.
 *
 * @param[in] reliableIds Reliable marker IDs found in the trial.
 * @param[in] expectedId Marker ID expected for the image.
 * @return The trial's expected, missing, or wrong-detection classification.
 */
TrialClassification classifyTrial(const std::vector<int>& reliableIds, int expectedId)
{
    if(std::find(reliableIds.begin(), reliableIds.end(), expectedId) != reliableIds.end())
    {
        return TrialClassification::expectedDetection;
    }
    return reliableIds.empty() ? TrialClassification::noDetection
                               : TrialClassification::wrongDetection;
}

/**
 * @brief Print progress for the detection trials of one image.
 *
 * The bar always contains ten characters and is updated in place until the
 * requested number of trials is complete.
 *
 * @param[in] fileName Image filename shown next to the progress bar.
 * @param[in] completedTrials Number of completed detection trials.
 * @param[in] trialCount Total number of detection trials; must be positive.
 */
void printTrialProgress(const std::string& fileName,
                        std::size_t completedTrials,
                        std::size_t trialCount)
{
    const std::size_t filled =
      std::min(progressBarWidth, (completedTrials * progressBarWidth) / trialCount);
    std::cout << '\r' << "Processing " << fileName << " [" << std::string(filled, '#')
              << std::string(progressBarWidth - filled, '-') << "]" << std::flush;
}

/**
 * @brief Determine whether standard output is connected to an interactive terminal.
 *
 * @return @c true if stdout is a terminal; otherwise @c false.
 */
bool standardOutputIsTerminal()
{
#ifdef _WIN32
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

/**
 * @brief Detect reliable markers and measure the expected marker's center error.
 *
 * Runs detection once. If several reliable markers have @p expectedId, the
 * first in detector iteration order is selected. All reliable IDs observed
 * during this run are appended to @p trialReliableIds, including duplicates.
 *
 * @param[in] gray Grayscale source image.
 * @param[in] expectedId Marker ID expected for this image.
 * @param[in] frame Frame number passed to CCTag detection.
 * @param[in] params Detection parameters.
 * @param[in] bank Marker bank used to identify detections.
 * @param[out] trialReliableIds Cleared and filled with every reliable marker
 *                              ID detected in this run, including duplicates.
 * @param[out] detectionTimeMs Duration of the CCTag detection call, in
 *                             milliseconds.
 * @param[out] centerError Euclidean distance, in pixels, from the selected
 *                         marker center to the geometric image center. Written
 *                         only when the expected marker is found.
 * @return The trial classification based on its reliable marker IDs.
 */
TrialClassification detectMarkerCenterError(const cv::Mat& gray,
                                            int expectedId,
                                            std::size_t frame,
                                            const cctag::Parameters& params,
                                            const cctag::CCTagMarkersBank& bank,
                                            std::vector<int>& trialReliableIds,
                                            double& detectionTimeMs,
                                            double& centerError)
{
    trialReliableIds.clear();
    boost::ptr_list<cctag::CCTag> markers;
    const auto detectionStart = std::chrono::steady_clock::now();
    cctag::cctagDetection(markers, detectionPipeId, frame, gray, params, bank, true, nullptr);
    detectionTimeMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - detectionStart).count();

    const cctag::CCTag* selectedMarker{nullptr};
    for(const cctag::CCTag& marker : markers)
    {
        if(marker.getStatus() != cctag::status::id_reliable)
        {
            continue;
        }

        const auto detectedId = marker.id();
        trialReliableIds.push_back(detectedId);
        if(selectedMarker == nullptr && detectedId == expectedId)
        {
            selectedMarker = &marker;
        }
    }

    const auto classification = classifyTrial(trialReliableIds, expectedId);
    if(selectedMarker == nullptr)
    {
        return classification;
    }

    const double centerX = (static_cast<double>(gray.cols) - 1.0) / 2.0;
    const double centerY = (static_cast<double>(gray.rows) - 1.0) / 2.0;
    const double dx = static_cast<double>(selectedMarker->x()) - centerX;
    const double dy = static_cast<double>(selectedMarker->y()) - centerY;
    centerError = std::sqrt(dx * dx + dy * dy);
    return classification;
}

/**
 * @brief Load one marker image and run its requested detection trials.
 *
 * An unreadable image returns a result with @c readable set to @c false and
 * without running any trials. Each trial is classified as an expected
 * detection, no detection, or wrong detection using reliable IDs. Expected
 * detections append one center error; missed and wrong detections increment
 * their own counters. Trials with multiple reliable detections are counted,
 * and unexpected IDs are recorded.
 * Timing covers each @c cctagDetection call, including calls whose expected
 * marker is not found; image loading and summary output are excluded.
 *
 * @param[in] imagePath Path to the image file.
 * @param[in] expectedId Marker ID expected for this image.
 * @param[in] trialCount Positive number of detection attempts to run.
 * @param[in] frame Frame number passed to each detection attempt.
 * @param[in] params Detection parameters.
 * @param[in] bank Marker bank used to identify detections.
 * @param[in] showProgress Whether to display per-trial progress.
 * @return The image's load status, successful center-error measurements,
 *         detection-classification counts, unique unexpected reliable IDs,
 *         multiple-detection counts, and total and mean detection-call times
 *         in milliseconds.
 */
MarkerImageResult processMarkerImage(const bfs::path& imagePath,
                                     int expectedId,
                                     std::size_t trialCount,
                                     std::size_t frame,
                                     const cctag::Parameters& params,
                                     const cctag::CCTagMarkersBank& bank,
                                     bool showProgress)
{
    MarkerImageResult result;
    result.fileName = imagePath.filename().string();
    result.expectedId = expectedId;
    result.trialCount = trialCount;

    const cv::Mat gray = cv::imread(imagePath.string(), cv::IMREAD_GRAYSCALE);
    if(gray.empty())
    {
        if(showProgress)
        {
            printTrialProgress(result.fileName, 0, trialCount);
            std::cout << " unreadable" << std::endl;
        }
        return result;
    }

    result.readable = true;
    result.centerErrors.reserve(trialCount);
    if(showProgress)
    {
        printTrialProgress(result.fileName, 0, trialCount);
    }
    for(std::size_t trial{0}; trial < trialCount; ++trial)
    {
        double centerError{0.0};
        double detectionTimeMs{0.0};
        std::vector<int> trialReliableIds;
        const auto classification = detectMarkerCenterError(gray,
                                                                           expectedId,
                                                                           frame,
                                                                           params,
                                                                           bank,
                                                                           trialReliableIds,
                                                                           detectionTimeMs,
                                                                           centerError);
        if(classification == TrialClassification::expectedDetection)
        {
            result.centerErrors.push_back(centerError);
        }
        else if(classification == TrialClassification::noDetection)
        {
            ++result.noDetectionTrials;
        }
        else
        {
            ++result.wrongDetectionTrials;
            for(const int detectedId : trialReliableIds)
            {
                if(std::find(result.wrongReliableIds.begin(),
                             result.wrongReliableIds.end(),
                             detectedId) == result.wrongReliableIds.end())
                {
                    result.wrongReliableIds.push_back(detectedId);
                }
            }
        }
        for(const int detectedId : trialReliableIds)
        {
            if(detectedId != expectedId &&
               std::find(result.otherReliableIds.begin(),
                         result.otherReliableIds.end(),
                         detectedId) == result.otherReliableIds.end())
            {
                result.otherReliableIds.push_back(detectedId);
            }
        }
        if(trialReliableIds.size() > 1)
        {
            ++result.multipleDetectionTrials;
            bool hasOtherId{false};
            for(const int detectedId : trialReliableIds)
            {
                if(detectedId == expectedId)
                {
                    continue;
                }

                hasOtherId = true;
            }
            if(hasOtherId)
            {
                ++result.multipleDetectionTrialsWithOtherIds;
            }
        }
        result.totalDetectionTimeMs += detectionTimeMs;
        if(showProgress)
        {
            printTrialProgress(result.fileName, trial + 1, trialCount);
        }
    }
    if(showProgress)
    {
        std::cout << std::endl;
    }
    result.meanDetectionTimeMs = result.totalDetectionTimeMs / trialCount;

    return result;
}

/**
 * @brief Compute the median of a vector of values.
 *
 * @tparam T Type of the values.
 * @param[in] values Vector of values to compute the median for.
 * @return Median value.
 */
template<typename T>
T computeMedian(const std::vector<T>& values)
{
    std::vector<T> sortedValues(values);
    std::sort(sortedValues.begin(), sortedValues.end());
    const std::size_t middle = sortedValues.size() / 2;
    if(sortedValues.size() % 2 == 0)
    {
        return (sortedValues[middle - 1] + sortedValues[middle]) / 2.0;
    }
    else
    {
        return sortedValues[middle];
    }
}

/**
 * @brief Calculate mean, median, minimum, and maximum of non-empty errors.
 *
 * @param[in] errors Measured center errors; must not be empty.
 * @return Statistics over all supplied values. For an even number of values,
 *         the median is the arithmetic mean of the two central sorted values.
 */
ErrorStatistics calculateErrorStatistics(const std::vector<double>& errors)
{
    ErrorStatistics statistics;
    statistics.mean = std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
    statistics.median = computeMedian(errors);
    const auto bounds = std::minmax_element(errors.begin(), errors.end());
    statistics.minimum = *bounds.first;
    statistics.maximum = *bounds.second;
    return statistics;
}

/**
 * @brief Derive the validation status for one image using the shared precedence.
 *
 * Unreadable images take precedence over wrong detections, which take
 * precedence over missed trials. Center-error and multiple-detection
 * anomalies use the warning status only when no correctness failure exists.
 *
 * @param[in] result Structured detection results for one image.
 * @param[in] tolerance Maximum accepted center-error mean and median.
 * @return One of @c "UNREADABLE", @c "WRONG DETECTION", @c "NO DETECTION",
 *         @c "WARNING", or @c "OK".
 */
std::string imageStatus(const MarkerImageResult& result, double tolerance)
{
    if(!result.readable)
    {
        return validationStatus::unreadable;
    }
    if(result.wrongDetectionTrials > 0)
    {
        return validationStatus::wrongDetection;
    }
    if(result.noDetectionTrials > 0)
    {
        return validationStatus::noDetection;
    }
    if(result.multipleDetectionTrials > 0)
    {
        return validationStatus::warning;
    }
    if(!result.centerErrors.empty())
    {
        const ErrorStatistics statistics = calculateErrorStatistics(result.centerErrors);
        if(statistics.median > tolerance || statistics.mean > tolerance)
        {
            return validationStatus::warning;
        }
    }
    return validationStatus::ok;
}

/**
 * @brief Write a JSON string with the required characters escaped.
 *
 * @param[out] output Destination stream.
 * @param[in] value String to encode.
 */
void writeJsonString(std::ostream& output, const std::string& value)
{
    output << nlohmann::json(value).dump();
}

/**
 * @brief Write an integer vector as a JSON array.
 *
 * @param[out] output Destination stream.
 * @param[in] values Integer values to encode.
 */
void writeJsonIntArray(std::ostream& output, const std::vector<int>& values)
{
    output << "[";
    for(std::size_t index = 0; index < values.size(); ++index)
    {
        if(index > 0)
        {
            output << ", ";
        }
        output << values[index];
    }
    output << "]";
}

/**
 * @brief Write the per-marker validation table as a JSON document.
 *
 * @param[in] results Per-image detection results in display order.
 * @param[in] tolerance Threshold used for the status checks.
 * @param[in] trials Number of trials conducted for each marker.
 * @param[in] processed Number of matching images successfully processed.
 * @param[in] skipped Number of regular files excluded by the filename rule.
 * @param[in] inputPath Single image or directory supplied to the executable.
 * @param[in] outputPath Destination JSON file.
 * @return @c true if the document was written successfully; otherwise
 *         @c false.
 * @throws nlohmann::json::exception if a string contains invalid UTF-8.
 */
bool writeJsonSummary(const std::vector<MarkerImageResult>& results,
                      double tolerance,
                      int trials,
                      std::size_t processed,
                      std::size_t skipped,
                      const std::string& inputPath,
                      const std::string& outputPath)
{
    std::ofstream output(outputPath);
    if(!output)
    {
        std::cerr << "ERROR: could not open JSON summary file: " << outputPath << std::endl;
        return false;
    }

    output << std::setprecision(jsonPrecision) << "{\n  \"input\": ";
    writeJsonString(output, inputPath);
    output << ",\n  \"tolerance\": " << tolerance << ",\n"
           << "  \"trials\": " << trials << ",\n"
           << "  \"processed\": " << processed << ",\n"
           << "  \"skipped\": " << skipped << ",\n"
           << "  \"markers\": [\n";

    for(std::size_t index = 0; index < results.size(); ++index)
    {
        const auto& result = results[index];
        const bool hasStatistics = !result.centerErrors.empty();
        ErrorStatistics statistics;
        const std::string status = imageStatus(result, tolerance);
        if(hasStatistics)
        {
            statistics = calculateErrorStatistics(result.centerErrors);
        }

        output << "    {\n      \"image\": ";
        writeJsonString(output, result.fileName);
        output << ",\n      \"id\": " << result.expectedId << ",\n";
        if(result.hasGroundTruth)
        {
            output << "      \"expected_center_png\": [" << result.expectedCenterX << ", "
                   << result.expectedCenterY << "],\n";
        }
        output << "      \"readable\": " << (result.readable ? "true" : "false") << ",\n"
               << "      \"found\": ";
        if(result.readable)
        {
            output << result.centerErrors.size();
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"trials\": ";
        if(result.readable)
        {
            output << result.trialCount;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"no_detection_trials\": ";
        if(result.readable)
        {
            output << result.noDetectionTrials;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"wrong_detection_trials\": ";
        if(result.readable)
        {
            output << result.wrongDetectionTrials;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"wrong_marker_ids\": ";
        if(result.readable)
        {
            writeJsonIntArray(output, result.wrongReliableIds);
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"other_reliable_ids\": ";
        if(result.readable)
        {
            writeJsonIntArray(output, result.otherReliableIds);
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"multiple_detections\": ";
        if(result.readable)
        {
            output << result.multipleDetectionTrials;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"multiple_detection_with_other_id\": ";
        if(result.readable)
        {
            output << result.multipleDetectionTrialsWithOtherIds;
        }
        else
        {
            output << "null";
        }
        if(result.hasGroundTruth)
        {
            output << ",\n      \"extra_detection_trials\": ";
            if(result.readable)
                output << result.multipleDetectionTrials;
            else
                output << "null";
            output << ",\n      \"extra_marker_ids\": ";
            if(result.readable)
                writeJsonIntArray(output, result.otherReliableIds);
            else
                output << "null";
        }
        output << ",\n      \"mean\": ";
        if(hasStatistics)
        {
            output << statistics.mean;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"median\": ";
        if(hasStatistics)
        {
            output << statistics.median;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"min\": ";
        if(hasStatistics)
        {
            output << statistics.minimum;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"max\": ";
        if(hasStatistics)
        {
            output << statistics.maximum;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"total_ms\": ";
        if(result.readable)
        {
            output << result.totalDetectionTimeMs;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"mean_ms_per_trial\": ";
        if(result.readable)
        {
            output << result.meanDetectionTimeMs;
        }
        else
        {
            output << "null";
        }
        output << ",\n      \"status\": ";
        writeJsonString(output, status);
        output << "\n    }";
        if(index + 1 < results.size())
        {
            output << ",";
        }
        output << "\n";
    }

    output << "  ]\n}\n";
    output.flush();
    if(!output)
    {
        std::cerr << "ERROR: could not write JSON summary file: " << outputPath << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Print per-image error and runtime statistics followed by diagnostics.
 *
 * Each image receives the shared status determined by @c imageStatus. Missing
 * and wrong detections are reported as correctness failures; multiple
 * detections and center errors above @p tolerance are reported as warnings.
 * The returned count is the number of image rows whose status is not @c OK.
 *
 * @param[in] results Per-image detection results in display order. Runtime
 *                    totals and means cover all attempted detector calls.
 * @param[in] tolerance Threshold in pixels applied to both the median status
 *                      check and the additional mean warning.
 * @param[in] processed Number of matching images successfully loaded and
 *                      submitted to detection.
 * @param[in] skipped Number of regular files excluded by the filename rule.
 * @param[in] inputPath Single image or directory supplied to the executable.
 * @return Number of marker-image rows whose status is not @c OK.
 */
std::size_t printSummary(const std::vector<MarkerImageResult>& results,
                         double tolerance,
                         std::size_t processed,
                         std::size_t skipped,
                         const std::string& inputPath)
{
    std::size_t issueImages = 0;
    std::vector<std::string> messages;

    const bool groundTruthMode = !results.empty() && results.front().hasGroundTruth;
    std::cout << "Skipped " << skipped << (groundTruthMode ? " non-PNG file(s)." :
                                             " file(s) not matching ####.png.") << std::endl;
    std::cout << "Marker image statistics (errors in pixels; tolerance=" << std::fixed
              << std::setprecision(summaryPrecision) << tolerance << "):" << std::endl;
    std::cout << std::left << std::setw(summaryImageColumnWidth) << "Image" << std::right
              << std::setw(summaryIdColumnWidth) << "ID"
              << (groundTruthMode ? "  Expected center" : "")
              << std::setw(summaryNumericColumnWidth) << "Found"
              << std::setw(summaryNumericColumnWidth) << "No detect"
              << std::setw(summaryNumericColumnWidth) << "Wrong det."
              << std::setw(summaryMultipleTrialsColumnWidth) << (groundTruthMode ? "Extra trials" : "Multi trials")
              << std::setw(summaryWideColumnWidth) << (groundTruthMode ? "Extra other ID" : "Multi other ID")
              << std::setw(summaryNumericColumnWidth) << "Mean"
              << std::setw(summaryNumericColumnWidth) << "Median"
              << std::setw(summaryNumericColumnWidth) << "Min"
              << std::setw(summaryNumericColumnWidth) << "Max"
              << std::setw(summaryNumericColumnWidth) << "Total ms"
              << std::setw(summaryWideColumnWidth) << "Mean ms/trial"
              << std::setw(summaryStatusColumnWidth) << "Status" << std::endl;

    for(const MarkerImageResult& result : results)
    {
        const std::string status = imageStatus(result, tolerance);
        ErrorStatistics statistics;
        const bool hasStatistics = !result.centerErrors.empty();

        if(hasStatistics)
        {
            statistics = calculateErrorStatistics(result.centerErrors);
        }

        std::cout << std::left << std::setw(summaryImageColumnWidth) << result.fileName << std::right
                  << std::setw(summaryIdColumnWidth) << result.expectedId;
        if(groundTruthMode)
        {
            std::ostringstream center;
            center << result.expectedCenterX << "," << result.expectedCenterY;
            std::cout << std::setw(17) << center.str();
        }
        std::cout << std::setw(summaryNumericColumnWidth);
        if(result.readable)
        {
            std::cout << (std::to_string(result.centerErrors.size()) + "/" +
                          std::to_string(result.trialCount));
        }
        else
        {
            std::cout << "n/a";
        }
        if(result.readable)
        {
            std::cout << std::setw(summaryNumericColumnWidth) << result.noDetectionTrials
                      << std::setw(summaryNumericColumnWidth) << result.wrongDetectionTrials
                      << std::setw(summaryMultipleTrialsColumnWidth) << result.multipleDetectionTrials
                      << std::setw(summaryWideColumnWidth) << result.multipleDetectionTrialsWithOtherIds;
        }
        else
        {
            std::cout << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryMultipleTrialsColumnWidth) << "n/a"
                      << std::setw(summaryWideColumnWidth) << "n/a";
        }
        if(hasStatistics)
        {
            std::cout << std::setw(summaryNumericColumnWidth) << statistics.mean
                      << std::setw(summaryNumericColumnWidth) << statistics.median
                      << std::setw(summaryNumericColumnWidth) << statistics.minimum
                      << std::setw(summaryNumericColumnWidth) << statistics.maximum;
        }
        else
        {
            std::cout << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryNumericColumnWidth) << "n/a";
        }
        if(result.readable)
        {
            std::cout << std::setw(summaryNumericColumnWidth) << result.totalDetectionTimeMs
                      << std::setw(summaryWideColumnWidth) << result.meanDetectionTimeMs;
        }
        else
        {
            std::cout << std::setw(summaryNumericColumnWidth) << "n/a"
                      << std::setw(summaryWideColumnWidth) << "n/a";
        }
        std::cout << std::setw(summaryStatusColumnWidth) << status << std::endl;

        if(status == validationStatus::ok)
        {
            continue;
        }

        ++issueImages;
        if(!result.readable)
        {
            messages.push_back("ERROR: " + result.fileName +
                               " could not be read as a grayscale image.");
            continue;
        }

        if(result.noDetectionTrials > 0)
        {
            std::ostringstream message;
            message << "ERROR: " << result.fileName
                    << (groundTruthMode ? " had no assigned detection for ID " + std::to_string(result.expectedId) + " in " :
                                          " had no reliable detection in ")
                    << result.noDetectionTrials << " of " << result.trialCount << " trial(s).";
            messages.push_back(message.str());
        }
        if(result.wrongDetectionTrials > 0)
        {
            std::ostringstream message;
            message << "ERROR: " << result.fileName
                    << (groundTruthMode ? " had unmatched detections and no assigned marker for ID " :
                                          " detected reliable IDs without expected ID ")
                    << result.expectedId << " in " << result.wrongDetectionTrials
                    << " trial(s); wrong IDs: " << markerIdsToString(result.wrongReliableIds) << ".";
            messages.push_back(message.str());
        }
        if(result.multipleDetectionTrials > 0)
        {
            std::ostringstream message;
            message << "WARNING: " << result.fileName
                    << (groundTruthMode ? " had unexpected extra reliable detections in " :
                                          " had multiple reliable detections in ")
                    << result.multipleDetectionTrials << " of " << result.trialCount << " trial(s).";
            messages.push_back(message.str());
        }
        if(!result.otherReliableIds.empty() && result.wrongDetectionTrials == 0)
        {
            std::ostringstream message;
            message << "WARNING: " << result.fileName
                    << (groundTruthMode ? " had unexpected extra reliable IDs: " :
                                          " had additional reliable IDs besides expected ID " + std::to_string(result.expectedId) + ": ")
                    << markerIdsToString(result.otherReliableIds) << ".";
            messages.push_back(message.str());
        }
        if(hasStatistics && statistics.median > tolerance)
        {
            std::ostringstream message;
            message << "WARNING: " << result.fileName << " median error=" << statistics.median
                    << " px exceeds tolerance=" << tolerance << " px.";
            messages.push_back(message.str());
        }
        if(hasStatistics && statistics.mean > tolerance)
        {
            std::ostringstream message;
            message << "WARNING: " << result.fileName << " mean error=" << statistics.mean
                    << " px exceeds tolerance=" << tolerance << " px.";
            messages.push_back(message.str());
        }
    }

    std::cout << "Processed " << processed << " marker image(s) from input: " << inputPath
              << std::endl;
    std::cout << (groundTruthMode ? "Validation issue markers: " : "Validation issue images: ")
              << issueImages << std::endl;
    for(const std::string& message : messages)
    {
        std::cerr << message << std::endl;
    }
    return issueImages;
}

/**
 * @brief Validate the scalar command-line settings used by the sanity check.
 *
 * @param[in] cmd Parsed command-line options.
 * @return @c true if tolerance and trial count are valid; otherwise
 *         @c false after reporting the invalid option.
 */
bool validateCommandLine(const CmdLine& cmd)
{
    if(cmd.tolerance < 0.0)
    {
        std::cerr << "ERROR: tolerance must be non-negative." << std::endl;
        return false;
    }

    if(cmd.trials <= 0)
    {
        std::cerr << "ERROR: trial count must be positive." << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Validate and convert the user-supplied input path.
 *
 * @param[in] inputPath User-supplied path.
 * @param[out] resolvedPath Validated path used for filesystem operations.
 * @return @c true if the path exists and is a regular file or directory;
 *         otherwise @c false after reporting an error.
 */
bool validateInputPath(const std::string& inputPath, bfs::path& resolvedPath)
{
    resolvedPath = bfs::path(inputPath);
    if(inputPath.empty() || !bfs::exists(resolvedPath) ||
       (!bfs::is_directory(resolvedPath) && !bfs::is_regular_file(resolvedPath)))
    {
        std::cerr << "ERROR: --input must point to an existing image file or directory." << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Load optional serialized parameters and enforce the fixed ring count.
 *
 * An empty path keeps the caller's initialized parameters. A supplied file
 * must exist, contain a serialized @c CCTagsParams object, and specify the
 * application's required ring count.
 *
 * @param[in] paramsFile Optional XML archive path.
 * @param[in,out] params Receives the deserialized parameters when a file is
 *                       supplied.
 * @return @c true if loading and validation succeed; otherwise @c false after
 *         reporting the error.
 */
bool loadParameters(const std::string& paramsFile, cctag::Parameters& params)
{
    if(paramsFile.empty())
    {
        return true;
    }

    if(!bfs::exists(paramsFile))
    {
        std::cerr << "ERROR: parameter file not found: " << paramsFile << std::endl;
        return false;
    }

    try
    {
        std::ifstream ifs(paramsFile);
        boost::archive::xml_iarchive ia(ifs);
        ia >> boost::serialization::make_nvp("CCTagsParams", params);
    }
    catch(const boost::archive::archive_exception& e)
    {
        std::cerr << "ERROR: failed to parse parameter file: " << e.what() << std::endl;
        return false;
    }

    if(params._nCrowns != markerRingCount)
    {
        std::cerr << "ERROR: parameter file ring count is " << params._nCrowns
                  << ", expected " << markerRingCount << "." << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Find and filter marker image paths from the validated input path.
 *
 * Without ground truth, filenames must match @c ####.png. With ground truth,
 * any lowercase PNG filename is accepted. Other regular files are skipped.
 * Results are sorted by path before being returned.
 *
 * @param[in] inputPath Validated single-file or directory path.
 * @param[in] groundTruthMode Whether arbitrary PNG filenames are accepted.
 * @param[out] images Matching image paths in sorted order.
 * @param[out] skipped Number of regular directory files excluded by name.
 * @return @c true if image discovery succeeds; @c false if direct file input
 *         has a non-matching filename.
 */
bool collectImagePaths(const bfs::path& inputPath,
                       bool groundTruthMode,
                       std::vector<bfs::path>& images,
                       std::size_t& skipped)
{
    const std::regex fileNameRe("^[0-9]{4}\\.png$");
    skipped = 0;
    images.clear();

    if(bfs::is_regular_file(inputPath))
    {
        if(groundTruthMode ? inputPath.extension().string() != ".png" :
                             !std::regex_match(inputPath.filename().string(), fileNameRe))
        {
            std::cerr << (groundTruthMode ? "ERROR: ground-truth input must be a PNG file." :
                          "ERROR: a single input image filename must match ####.png.") << std::endl;
            return false;
        }
        images.push_back(inputPath);
    }
    else
    {
        for(const auto& entry : bfs::directory_iterator(inputPath))
        {
            if(!bfs::is_regular_file(entry.path()))
            {
                continue;
            }

            if(groundTruthMode ? entry.path().extension().string() == ".png" :
                                 std::regex_match(entry.path().filename().string(), fileNameRe))
            {
                images.push_back(entry.path());
            }
            else
            {
                ++skipped;
            }
        }
    }
    std::sort(images.begin(), images.end());

    return true;
}

/**
 * @brief Detect once per trial and match all ground-truth markers in an image.
 *
 * Expected centers use PNG image-edge coordinates; CCTag's pixel-center
 * coordinates are converted by adding half a pixel. Excess reliable detections
 * are warnings; unmatched expected markers are misses unless excess detections
 * are present, in which case they are wrong detections.
 *
 * @param[in] imagePath Input PNG file.
 * @param[in] expected Expected markers in ground-truth order.
 * @param[in] trialCount Positive number of trials.
 * @param[in] frame Frame number used by the detector.
 * @param[in] params Detection parameters.
 * @param[in] bank Marker bank.
 * @param[in] showProgress Whether to show trial progress.
 * @return One result per expected marker, in ground-truth order.
 * @throws std::runtime_error for out-of-image coordinates or non-finite detections.
 */
std::vector<MarkerImageResult> processGroundTruthImage(const bfs::path& imagePath,
                                                        const std::vector<MarkerPosition>& expected,
                                                        std::size_t trialCount,
                                                        std::size_t frame,
                                                        const cctag::Parameters& params,
                                                        const cctag::CCTagMarkersBank& bank,
                                                        bool showProgress)
{
    std::vector<MarkerImageResult> results(expected.size());
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        results[i].fileName = imagePath.filename().string();
        results[i].expectedId = expected[i].id;
        results[i].hasGroundTruth = true;
        results[i].expectedCenterX = expected[i].x;
        results[i].expectedCenterY = expected[i].y;
        results[i].trialCount = trialCount;
    }

    const cv::Mat gray = cv::imread(imagePath.string(), cv::IMREAD_GRAYSCALE);
    if(gray.empty())
    {
        return results;
    }
    for(const auto& marker : expected)
    {
        if(marker.x < 0 || marker.x >= gray.cols || marker.y < 0 || marker.y >= gray.rows)
        {
            throw std::runtime_error("ground-truth center is outside image " + imagePath.string());
        }
    }
    for(auto& result : results)
    {
        result.readable = true;
        result.centerErrors.reserve(trialCount);
    }
    if(showProgress)
        printTrialProgress(imagePath.filename().string(), 0, trialCount);

    for(std::size_t trial = 0; trial < trialCount; ++trial)
    {
        boost::ptr_list<cctag::CCTag> markers;
        const auto start = std::chrono::steady_clock::now();
        cctag::cctagDetection(markers, detectionPipeId, frame, gray, params, bank, true, nullptr);
        const double elapsed =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::vector<MarkerPosition> detections;
        for(const cctag::CCTag& marker : markers)
        {
            if(marker.getStatus() != cctag::status::id_reliable)
                continue;
            const double x = static_cast<double>(marker.x()) + 0.5;
            const double y = static_cast<double>(marker.y()) + 0.5;
            if(!std::isfinite(x) || !std::isfinite(y))
                throw std::runtime_error("non-finite detected center in " + imagePath.string());
            detections.push_back({marker.id(), x, y});
        }
        const MarkerMatches matches = matchMarkers(expected, detections);
        std::vector<int> extraIds;
        for(const auto index : matches.unmatchedDetections)
        {
            const int id = detections[index].id;
            if(std::find(extraIds.begin(), extraIds.end(), id) == extraIds.end())
                extraIds.push_back(id);
        }
        for(std::size_t i = 0; i < results.size(); ++i)
        {
            auto& result = results[i];
            const auto matched = matches.detectedForExpected[i];
            if(matched != detections.size())
            {
                result.centerErrors.push_back(std::hypot(detections[matched].x - expected[i].x,
                                                         detections[matched].y - expected[i].y));
            }
            else if(extraIds.empty())
            {
                ++result.noDetectionTrials;
            }
            else
            {
                ++result.wrongDetectionTrials;
                for(const int id : extraIds)
                    if(std::find(result.wrongReliableIds.begin(), result.wrongReliableIds.end(), id) ==
                       result.wrongReliableIds.end())
                        result.wrongReliableIds.push_back(id);
            }
            if(!extraIds.empty())
            {
                ++result.multipleDetectionTrials;
                if(std::any_of(extraIds.begin(), extraIds.end(),
                               [&](int id) { return id != result.expectedId; }))
                    ++result.multipleDetectionTrialsWithOtherIds;
                for(const int id : extraIds)
                    if(std::find(result.otherReliableIds.begin(), result.otherReliableIds.end(), id) ==
                       result.otherReliableIds.end())
                        result.otherReliableIds.push_back(id);
            }
            result.totalDetectionTimeMs += elapsed;
        }
        if(showProgress)
            printTrialProgress(imagePath.filename().string(), trial + 1, trialCount);
    }
    if(showProgress)
        std::cout << std::endl;
    for(auto& result : results)
        result.meanDetectionTimeMs = result.totalDetectionTimeMs / trialCount;
    return results;
}

/**
 * @brief Validate image coverage and process each ground-truth marker.
 * @param[in] images Selected PNG paths.
 * @param[in] inputPath Original file or directory input.
 * @param[in] groundTruth Marker data indexed by filename stem.
 * @param[in] trialCount Number of detector runs per image.
 * @param[in] params Detection parameters.
 * @param[in] bank Marker bank.
 * @param[in] showProgress Whether to show progress.
 * @param[out] processed Number of readable images.
 * @return Marker results ordered by image path and ground-truth order.
 * @throws std::runtime_error if an image lacks ground truth or matching fails.
 */
std::vector<MarkerImageResult> processGroundTruthImages(const std::vector<bfs::path>& images,
                                                        const bfs::path& inputPath,
                                                        const GroundTruth& groundTruth,
                                                        std::size_t trialCount,
                                                        const cctag::Parameters& params,
                                                        const cctag::CCTagMarkersBank& bank,
                                                        bool showProgress,
                                                        std::size_t& processed)
{
    if(images.empty())
        throw std::runtime_error("no PNG images found for ground-truth validation");
    for(const auto& image : images)
    {
        if(groundTruth.count(image.stem().string()) == 0)
            throw std::runtime_error("no ground-truth entry for image " + image.string());
    }
    if(bfs::is_directory(inputPath))
    {
        for(const auto& entry : groundTruth)
        {
            const bfs::path expectedPath = inputPath / (entry.first + ".png");
            if(!bfs::is_regular_file(expectedPath))
                throw std::runtime_error("ground-truth image is missing: " + expectedPath.string());
        }
    }
    processed = 0;
    std::vector<MarkerImageResult> results;
    for(const auto& image : images)
    {
        auto imageResults = processGroundTruthImage(image, groundTruth.at(image.stem().string()),
                                                     trialCount, processed, params, bank, showProgress);
        if(imageResults.front().readable)
            ++processed;
        results.insert(results.end(),
                       std::make_move_iterator(imageResults.begin()),
                       std::make_move_iterator(imageResults.end()));
    }
    return results;
}

/**
 * @brief Process the sorted marker images and count successfully loaded files.
 *
 * Frame numbers follow the number of images successfully loaded for detection,
 * matching the original processing behavior when unreadable images occur.
 *
 * @param[in] images Matching image paths in sorted order.
 * @param[in] trialCount Number of detection attempts per readable image.
 * @param[in] params Detection parameters.
 * @param[in] bank Marker bank used to identify detections.
 * @param[in] showProgress Whether to show per-trial progress.
 * @param[out] processed Number of images successfully loaded as grayscale.
 * @return Per-image results in the same order as @p images.
 */
std::vector<MarkerImageResult> processImages(const std::vector<bfs::path>& images,
                                             std::size_t trialCount,
                                             const cctag::Parameters& params,
                                             const cctag::CCTagMarkersBank& bank,
                                             bool showProgress,
                                             std::size_t& processed)
{
    processed = 0;
    std::vector<MarkerImageResult> results;
    results.reserve(images.size());

    for(const bfs::path& imagePath : images)
    {
        const int expectedId = std::stoi(imagePath.stem().string());
        MarkerImageResult result =
          processMarkerImage(imagePath, expectedId, trialCount, processed, params, bank, showProgress);
        if(result.readable)
        {
            ++processed;
        }
        results.push_back(std::move(result));
    }

    return results;
}

/**
 * @brief Print validation output, write JSON, and apply strict-mode exit status.
 *
 * JSON is written before strict-mode validation issues can cause failure.
 *
 * @param[in] results Per-image detection results.
 * @param[in] cmd Parsed command-line options.
 * @param[in] processed Number of images successfully loaded as grayscale.
 * @param[in] skipped Number of regular files excluded by the filename rule.
 * @param[in] processingTimeSeconds Time spent processing candidate images.
 * @return @c EXIT_FAILURE if JSON writing fails or strict mode finds an issue;
 *         otherwise @c EXIT_SUCCESS.
 */
int reportResults(const std::vector<MarkerImageResult>& results,
                  const CmdLine& cmd,
                  std::size_t processed,
                  std::size_t skipped,
                  double processingTimeSeconds)
{
    const auto issueImages = printSummary(results, cmd.tolerance, processed, skipped, cmd.inputPath);
    std::cout << "Total processing time: " << processingTimeSeconds << " second(s)." << std::endl;
    try
    {
        if(!writeJsonSummary(results,
                             cmd.tolerance,
                             cmd.trials,
                             processed,
                             skipped,
                             cmd.inputPath,
                             cmd.jsonOutput))
            return EXIT_FAILURE;
    }
    catch(const nlohmann::json::exception& e)
    {
        std::cerr << "ERROR: could not encode JSON summary: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    if(cmd.failOnWarning && issueImages > 0)
    {
        std::cerr << "ERROR: validation reported " << issueImages
                  << (cmd.useGroundTruth ? " marker(s)" : " image(s)")
                  << " with failures or warnings." << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

/**
 * @brief Run the sanity check after command-line parsing.
 *
 * @param[in] cmd Parsed command-line options.
 * @return @c EXIT_FAILURE for invalid configuration, input, or JSON output,
 *         or for validation issues when strict mode is enabled. Otherwise
 *         returns @c EXIT_SUCCESS.
 */
int runSanityCheck(const CmdLine& cmd)
{
    if(!validateCommandLine(cmd))
    {
        return EXIT_FAILURE;
    }

    const bool showProgress = !cmd.noProgress && standardOutputIsTerminal();
    bfs::path inputPath;
    if(!validateInputPath(cmd.inputPath, inputPath))
    {
        return EXIT_FAILURE;
    }

#ifdef CCTAG_WITH_CUDA
    cctag::pop_cuda_only_sync_calls(cmd.switchSync);
#endif

    cctag::Parameters params(markerRingCount);
    if(!loadParameters(cmd.paramsFile, params))
    {
        return EXIT_FAILURE;
    }

    cctag::CCTagMarkersBank bank(markerRingCount);
    if(!cmd.bankFile.empty())
    {
        bank = cctag::CCTagMarkersBank(cmd.bankFile);
    }

#ifdef CCTAG_WITH_CUDA
    params.setUseCuda(cmd.useCuda);
    if(!cmd.debugDir.empty())
    {
        params.setDebugDir(cmd.debugDir);
    }
#endif

    std::vector<bfs::path> images;
    std::size_t skipped{0};
    if(!collectImagePaths(inputPath, cmd.useGroundTruth, images, skipped))
    {
        return EXIT_FAILURE;
    }

    std::size_t processed{0};
    const auto processingStart = std::chrono::steady_clock::now();
    std::vector<MarkerImageResult> results;
    try
    {
        if(cmd.useGroundTruth)
        {
            if(bfs::exists(cmd.jsonOutput) && bfs::exists(cmd.groundTruthPath) &&
               bfs::equivalent(cmd.jsonOutput, cmd.groundTruthPath))
                throw std::runtime_error("JSON output must not overwrite the ground-truth file");
            const GroundTruth groundTruth = loadGroundTruth(cmd.groundTruthPath);
            results = processGroundTruthImages(images, inputPath, groundTruth,
                                                static_cast<std::size_t>(cmd.trials),
                                                params, bank, showProgress, processed);
        }
        else
        {
            results = processImages(images, static_cast<std::size_t>(cmd.trials),
                                    params, bank, showProgress, processed);
        }
    }
    catch(const std::runtime_error& e)
    {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    const double processingTimeSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - processingStart).count();

    return reportResults(results, cmd, processed, skipped, processingTimeSeconds);
}

/**
 * @brief Run the marker detection sanity check on one image or a directory.
 *
 * Without @c --ground-truth, the input may be either a regular image file or a directory. A single image
 * must have a complete filename matching @c ####.png (four decimal digits
 * followed by the lowercase @c .png extension); otherwise the executable
 * returns failure. For directory input, only regular files matching that
 * pattern are candidates and all other regular files are counted as skipped.
 * Candidate paths are sorted before processing. Each readable candidate is
 * loaded as grayscale; its four-digit filename stem is the expected marker ID.
 * Detection is repeated @c --trials times (default one), and only markers with
 * @c cctag::status::id_reliable are considered. Each trial is classified as
 * @c EXPECTED_DETECTION when the expected ID is present, @c NO_DETECTION when
 * no reliable marker is present, or @c WRONG_DETECTION when other reliable
 * markers are present but the expected ID is absent. A trial containing both
 * the expected ID and other reliable IDs counts as an expected detection and
 * a multiple-detection warning. The first detected instance of the expected
 * ID is used to calculate its Euclidean distance to the image center,
 * @c ((width - 1.0) / 2.0, (height - 1.0) / 2.0).
 * The table reports total detector-call time and mean time per trial for each
 * readable image; both include trials that failed to find the expected ID and
 * exclude image loading and summary output.
 *
 * With @c --ground-truth, lowercase PNG files are matched by stem to the
 * supplied generator JSON. Each entry must contain at least one marker with an
 * integer ID and @c center_png coordinates, measured from the top-left image
 * edge. Missing entries, missing images for directory input, malformed
 * records, and out-of-image centers fail explicitly. Multiple expected
 * markers per image and repeated IDs are supported: equal IDs are matched
 * one-to-one with minimum total center distance. Detector coordinates are
 * shifted by half a pixel to compare with image-edge coordinates. The table
 * and JSON contain one row per expected marker, including its expected center;
 * per-trial timing is the shared image detection time. Unmatched expected
 * markers are misses unless unmatched reliable detections exist, in which
 * case they are wrong detections. Unmatched detections are warnings.
 * After the summary table, the total elapsed processing time for all candidate
 * marker images is printed in seconds.
 *
 * Mean, median, minimum, and maximum are calculated from expected detections;
 * no-detection and wrong-detection trials contribute no error value. The
 * median and mean are each compared with @c --tolerance. Table and JSON status
 * precedence is @c "UNREADABLE", @c "WRONG DETECTION", @c "NO DETECTION",
 * @c "WARNING", then @c "OK". The table and JSON expose no-detection and
 * wrong-detection trial counts, and JSON also records wrong marker IDs.
 *
 * Progress is shown by default when stdout is an interactive terminal;
 * @c --no-progress disables it. It is automatically disabled when stdout is
 * redirected. Non-matching regular files are counted as skipped; non-regular
 * directory entries are ignored and are not counted. Ground-truth mode skips
 * regular files without a lowercase PNG extension.
 *
 * Without @c --fail-on-warning, a completed scan writes JSON and returns
 * @c EXIT_SUCCESS even if it reports validation failures or warnings. With
 * @c --fail-on-warning, any unreadable image, missed or wrong detection,
 * multiple detection, or center-error warning returns @c EXIT_FAILURE after
 * JSON is written. Configuration, input, and JSON-output errors always fail
 * immediately.
 *
 * This executable always uses three rings. Tolerance must not be negative,
 * the trial count must be positive, and the input must be an existing
 * directory or regular image file. Zero tolerance is accepted; no finiteness
 * check is performed on the tolerance.
 * A supplied parameter file must exist and contain an XML archive value named
 * @c CCTagsParams; after deserialization, its ring count must be three or the
 * executable returns failure. An archive exception during deserialization is
 * reported and causes failure. A non-empty bank path constructs the marker
 * bank from that file; otherwise, the default three-ring bank is initialized.
 * Under @c CCTAG_WITH_CUDA, the @c --sync, @c --use-cuda, and @c --debug-dir
 * options control synchronous calls, GPU use, and the optional debug
 * directory; @c --parallel is accepted but unused.
 *
 * @param[in] argc Argument count from the process entry point.
 * @param[in] argv Argument vector from the process entry point.
 * @return @c EXIT_FAILURE if command-line parsing/help fails, configuration
 *         or input validation fails, JSON cannot be written, or
 *         @c --fail-on-warning is enabled and at least one image has a
 *         validation issue. Otherwise returns @c EXIT_SUCCESS. Other
 *         exceptions are not caught here and may propagate.
 */
int main(int argc, char** argv)
{
    CmdLine cmd;
    po::options_description allParams("CCTag marker detection sanity check");
    if(!parseCmdLine(argc, argv, cmd, allParams))
    {
        std::cout << allParams << std::endl;
        return EXIT_FAILURE;
    }

    return runSanityCheck(cmd);
}