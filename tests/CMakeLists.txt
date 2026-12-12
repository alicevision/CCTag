find_package(nlohmann_json 3.11 QUIET CONFIG)
if(NOT nlohmann_json_FOUND)
  message(STATUS "nlohmann_json not found, fetching...")
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
  set(JSON_Install OFF)
  FetchContent_MakeAvailable(nlohmann_json)
endif()
message(STATUS "Using nlohmann_json version: ${nlohmann_json_VERSION}")

add_executable(marker_detection_sanity marker_detection_sanity_main.cpp GroundTruth.cpp)
target_include_directories(marker_detection_sanity PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(marker_detection_sanity PRIVATE
  CCTag
  nlohmann_json::nlohmann_json
  ${OpenCV_LIBS}
  Boost::filesystem Boost::program_options Boost::serialization
  )

add_executable(ground_truth_test ground_truth_test.cpp GroundTruth.cpp)
target_link_libraries(ground_truth_test PRIVATE nlohmann_json::nlohmann_json Boost::unit_test_framework)
add_test(NAME ground_truth_test COMMAND ground_truth_test)
add_test(NAME ground_truth_cli_test
  COMMAND ${CMAKE_COMMAND}
    "-DDETECTOR=$<TARGET_FILE:marker_detection_sanity>"
    "-DIMAGE=${CMAKE_CURRENT_SOURCE_DIR}/datasets/markers_small/0000.png"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/ground_truth_cli"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/ground_truth_cli_test.cmake")

if(NOT CCTAG_MARKER_VALIDATION_INPUT)
  message(STATUS "Marker detection sanity test disabled: CCTAG_MARKER_VALIDATION_INPUT is not set.")
elseif(NOT IS_DIRECTORY "${CCTAG_MARKER_VALIDATION_INPUT}")
  message(WARNING "Marker detection sanity test disabled: input directory does not exist: ${CCTAG_MARKER_VALIDATION_INPUT}")
else()
  add_test(NAME marker_detection_sanity
    COMMAND $<TARGET_FILE:marker_detection_sanity>
      --input "${CCTAG_MARKER_VALIDATION_INPUT}"
      --trials 3
      --tolerance 0.15
      --fail-on-warning
      --no-progress
      --json-output "${CMAKE_BINARY_DIR}/marker_detection_sanity.json")
  set_tests_properties(marker_detection_sanity PROPERTIES
    LABELS "integration;marker-detection")
endif()
