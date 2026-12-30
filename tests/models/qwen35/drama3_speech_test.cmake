# Generate two independent clips with one set of weights and check the PCM headers and frame counts.
# Then speak twice in the first clip's voice, on the GPU alone. The second take starts from the kept voice and must match.
if("$ENV{BASALT_DRAMA3_PACK}" STREQUAL "" OR "$ENV{BASALT_DRAMA3_PYTHON}" STREQUAL "")
  message("SKIP Drama 3 speech test needs BASALT_DRAMA3_PACK and BASALT_DRAMA3_PYTHON")
  return()
endif()

execute_process(COMMAND "$ENV{BASALT_DRAMA3_PYTHON}" -B -m unittest discover
                -s tests/models/qwen35 -p drama3_reliability.py
                WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE tests)
if(NOT tests STREQUAL "0")
  message(FATAL_ERROR "Drama 3 recovery or reference sampler test failed")
endif()

string(RANDOM stamp)
set(base "${CMAKE_CURRENT_BINARY_DIR}/drama3-${stamp}")
set(sentence "The sun is shining, and it's a beautiful day.")
execute_process(COMMAND "$ENV{BASALT_DRAMA3_PYTHON}" -B -m src.models.qwen35.drama3
                --model "$ENV{BASALT_DRAMA3_PACK}" --seed 42
                --text "${sentence}" --out "${base}-1.wav" --text "${sentence}" --out "${base}-2.wav"
                WORKING_DIRECTORY "${ROOT}" OUTPUT_VARIABLE reply ERROR_VARIABLE log RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Drama 3 speech failed with status ${status}\n${reply}\n${log}")
endif()
foreach(index 1 2)
  set(wav "${base}-${index}.wav")
  if(NOT reply MATCHES "Wrote [^\r\n]+${stamp}-${index}[.]wav [(]([0-9]+) frames,")
    message(FATAL_ERROR "Missing frame count for ${wav}\n${reply}")
  endif()
  math(EXPR expected "44 + 4096 * ${CMAKE_MATCH_1}")
  file(READ "${wav}" header LIMIT 44 HEX)
  file(SIZE "${wav}" bytes)
  if(NOT header MATCHES "^52494646........57415645666d7420100000000100010044ac0000885801000200100064617461"
      OR NOT bytes EQUAL expected OR bytes LESS 44100)
    message(FATAL_ERROR "Expected mono PCM16 at 44100 Hz with 2048 samples per frame")
  endif()
endforeach()
message("${reply}")

execute_process(COMMAND "$ENV{BASALT_DRAMA3_PYTHON}" -B -m src.models.qwen35.drama3
                --model "$ENV{BASALT_DRAMA3_PACK}" --seed 42 --no-cpu-experts --voice "${base}-1.wav" --voice-text "${sentence}"
                --text "Good night." --out "${base}-3.wav" --text "Good night." --out "${base}-4.wav"
                WORKING_DIRECTORY "${ROOT}" OUTPUT_VARIABLE reply ERROR_VARIABLE log RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Drama 3 speech with a voice failed with status ${status}\n${reply}\n${log}")
endif()
file(SHA256 "${base}-3.wav" fresh)
file(SHA256 "${base}-4.wav" kept)
if(NOT fresh STREQUAL kept)
  message(FATAL_ERROR "A take from the kept voice differs from the first one\n${reply}")
endif()
file(REMOVE "${base}-1.wav" "${base}-2.wav" "${base}-3.wav" "${base}-4.wav")
message("${reply}")
