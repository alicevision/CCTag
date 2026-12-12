# CTest invokes this script with DETECTOR (the built executable), IMAGE (marker
# 0000.png), and WORK_DIR (a directory in the build tree). It exercises the
# CLI end to end using a copied image and generated JSON, leaving the bundled
# dataset unchanged. WORK_DIR and its files are reused on subsequent runs.
#
# The fixture contains marker 0 at PNG image-edge coordinates (180, 180).
# Renaming it verifies that ground-truth mode does not infer the ID from the
# filename. A 0.2-pixel tolerance accepts the fixture's detection while
# distinguishing the image-edge and pixel-center coordinate conventions.
file(MAKE_DIRECTORY "${WORK_DIR}")
configure_file("${IMAGE}" "${WORK_DIR}/custom.png" COPYONLY)
set(truth "${WORK_DIR}/truth.json")
set(output "${WORK_DIR}/result.json")

# Run one strict trial and check the exit status. Return stderr to the caller
# so invalid-input cases can also verify the reported reason.
function(run_sanity expected_exit)
  execute_process(
    COMMAND "${DETECTOR}" --input "${WORK_DIR}/custom.png"
      --ground-truth "${truth}" --json-output "${output}"
      --trials 1 --tolerance 0.2 --no-progress --fail-on-warning
    RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
  if(expected_exit STREQUAL "success" AND NOT result EQUAL 0)
    message(FATAL_ERROR "Unexpected failure: ${stdout}\n${stderr}")
  elseif(expected_exit STREQUAL "failure" AND result EQUAL 0)
    message(FATAL_ERROR "Unexpected success: ${stdout}\n${stderr}")
  endif()
  set(sanity_stderr "${stderr}" PARENT_SCOPE)
endfunction()

# The recorded center and ID must produce an OK result with no extra detections.
file(WRITE "${truth}" "{\"custom\":[{\"id\":0,\"center_png\":[180,180]}]}")
run_sanity(success)
file(READ "${output}" summary)
if(NOT summary MATCHES "\"expected_center_png\": \\[180, 180\\]" OR
   NOT summary MATCHES "\"extra_detection_trials\": 0" OR
   NOT summary MATCHES "\"status\": \"OK\"")
  message(FATAL_ERROR "Expected ground-truth center and OK status: ${summary}")
endif()

# A displaced center must fail in strict mode but still write the warning JSON.
file(WRITE "${truth}" "{\"custom\":[{\"id\":0,\"center_png\":[10,10]}]}")
run_sanity(failure)
file(READ "${output}" summary)
if(NOT summary MATCHES "\"status\": \"WARNING\"")
  message(FATAL_ERROR "Expected localization warning in JSON: ${summary}")
endif()

# An unexpected detected ID must be reported as a wrong detection.
file(WRITE "${truth}" "{\"custom\":[{\"id\":31,\"center_png\":[180,180]}]}")
run_sanity(failure)
file(READ "${output}" summary)
if(NOT summary MATCHES "\"status\": \"WRONG DETECTION\"")
  message(FATAL_ERROR "Expected wrong detection in JSON: ${summary}")
endif()

# One detection cannot satisfy two expected instances of the same ID.
file(WRITE "${truth}" "{\"custom\":[{\"id\":0,\"center_png\":[180,180]},{\"id\":0,\"center_png\":[190,180]}]}")
run_sanity(failure)
file(READ "${output}" summary)
if(NOT summary MATCHES "\"status\": \"NO DETECTION\"")
  message(FATAL_ERROR "Expected unmatched duplicate to be a miss: ${summary}")
endif()

# The image must have a ground-truth entry matching its filename stem.
file(WRITE "${truth}" "{\"other\":[{\"id\":0,\"center_png\":[180,180]}]}")
run_sanity(failure)
if(NOT sanity_stderr MATCHES "no ground-truth entry")
  message(FATAL_ERROR "Expected missing-entry error: ${sanity_stderr}")
endif()

# Reject malformed JSON and centers outside the image.
file(WRITE "${truth}" "not json")
run_sanity(failure)
if(NOT sanity_stderr MATCHES "invalid ground-truth JSON")
  message(FATAL_ERROR "Expected malformed-JSON error: ${sanity_stderr}")
endif()

file(WRITE "${truth}" "{\"custom\":[{\"id\":0,\"center_png\":[9999,180]}]}")
run_sanity(failure)
if(NOT sanity_stderr MATCHES "outside image")
  message(FATAL_ERROR "Expected out-of-image error: ${sanity_stderr}")
endif()

# The summary must not overwrite the ground-truth input file.
file(WRITE "${truth}" "{\"custom\":[{\"id\":0,\"center_png\":[180,180]}]}")
execute_process(
  COMMAND "${DETECTOR}" --input "${WORK_DIR}/custom.png"
    --ground-truth "${truth}" --json-output "${truth}" --no-progress
  RESULT_VARIABLE result ERROR_VARIABLE stderr)
if(result EQUAL 0 OR NOT stderr MATCHES "must not overwrite")
  message(FATAL_ERROR "Ground-truth overwrite was not rejected: ${stderr}")
endif()
