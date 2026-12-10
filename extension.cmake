# Gemma Scope 2 (sparse autoencoders on Gemma 3) as a gufo decision provider.
#
# Layout follows franzmoca/gemma4-gufo-extension (host library, test helper)
# and ConjunctionCreature/pplx-decider-gufo-extension (decision provider
# registration); see UPSTREAM.md. Only <gufo/ext/...> headers and the
# gufo_ext_* libraries are used.

# Host side: Gemma 3 configuration, tokenizer and chat template, the SAE
# library, the /v1/systemone request contract, the safetensors tensor source,
# the scalar Gemma 3 reference forward (transferred from gemma4's
# reference.cpp), the artifact probe and the extension registration. No GPU
# code, so probes and diagnostics run anywhere.
gufo_extension_target(
  NAME gufo_gemmascope
  SOURCES
    src/chat_template.cpp
    src/config.cpp
    src/contract.cpp
    src/extension.cpp
    src/parallel.cpp
    src/probe.cpp
    src/reference.cpp
    src/sae.cpp
    src/sae_catalog.cpp
    src/tensor_source.cpp
    src/tokenizer.cpp
    src/tokenizer_loader.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)
if(TARGET gufo_gemmascope)
  target_include_directories(gufo_gemmascope PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  # The SAE products and the reference forward run on the host; keep them
  # optimized in every configuration (a 27B 16k encode is 88 M multiply-adds
  # per token). No contraction into FMA: each reduction's rounding must not
  # depend on the instruction set, so chunked and whole prefill agree bit for
  # bit.
  target_compile_options(gufo_gemmascope PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

# The decision runner, the CPU engine (the scalar reference over the
# checkpoint's safetensors; test tiers only, models above 2 B parameters are
# refused) and the provider registration (docs/STATUS.md).
gufo_extension_target(
  NAME gufo_gemmascope_cpu
  SOURCES
    src/engine_cpu.cpp
    src/provider.cpp
    src/runner.cpp
  LINK_LIBRARIES
    gufo_gemmascope
    gufo_ext_runtime
)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/gufo.txt"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/gemma4.txt"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/pplx-decider.txt"
  DESTINATION share/licenses/gufo/extensions/gemmascope)

# Tests. Host contracts need no model. Model-backed checks read the folders
# named by GUFO_GEMMASCOPE_MODEL (base), GUFO_GEMMASCOPE_SAE_DIR (SAE folders)
# and GUFO_GEMMASCOPE_CAPTURES (reference captures) and skip (77) without
# them. `gemmascope_tests` builds every test binary.
if(BUILD_TESTING AND NOT TARGET gemmascope_tests)
  add_custom_target(gemmascope_tests)
endif()

set(_gemmascope_fixtures "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

# Adapted from gemma4-gufo-extension's _gemma4_test (MIT, Francesco Moca).
function(_gemmascope_test name labels)
  cmake_parse_arguments(ARG "MODEL" "" "SOURCES;LINK_LIBRARIES" ${ARGN})
  set(target gemmascope_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES ${ARG_SOURCES}
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  target_compile_definitions(${target} PRIVATE
    GUFO_GEMMASCOPE_FIXTURES="${_gemmascope_fixtures}")
  add_test(NAME gemmascope.${name} COMMAND ${target})
  set_tests_properties(gemmascope.${name} PROPERTIES
    LABELS "gemmascope;${labels}" SKIP_RETURN_CODE 77)
  if(ARG_MODEL)
    set_tests_properties(gemmascope.${name} PROPERTIES RESOURCE_LOCK gemmascope)
  endif()
  add_dependencies(gemmascope_tests ${target})
endfunction()

_gemmascope_test(sae "cpu;sae"
  SOURCES tests/sae_test.cpp LINK_LIBRARIES gufo_gemmascope)
_gemmascope_test(contract "cpu;contract"
  SOURCES tests/contract_test.cpp LINK_LIBRARIES gufo_gemmascope)
_gemmascope_test(config "cpu;config"
  SOURCES tests/config_test.cpp LINK_LIBRARIES gufo_gemmascope)
_gemmascope_test(chat_template "cpu;chat_template"
  SOURCES tests/chat_template_test.cpp LINK_LIBRARIES gufo_gemmascope)
_gemmascope_test(tokenizer "cpu;tokenization"
  SOURCES tests/tokenizer_test.cpp LINK_LIBRARIES gufo_gemmascope)
if(TARGET gemmascope_tokenizer_test)
  # The same binary against the checkpoint's tokenizer.json.
  add_test(NAME gemmascope.tokenizer_model
    COMMAND gemmascope_tokenizer_test model)
  set_tests_properties(gemmascope.tokenizer_model PROPERTIES
    LABELS "gemmascope;cpu;tokenization;external-model"
    SKIP_RETURN_CODE 77 RESOURCE_LOCK gemmascope)
endif()
_gemmascope_test(runner "cpu;contract;sae"
  SOURCES tests/runner_test.cpp LINK_LIBRARIES gufo_gemmascope_cpu gufo_gemmascope)
_gemmascope_test(model_270m "cpu;sae;quality;external-model" MODEL
  SOURCES tests/model_270m_test.cpp LINK_LIBRARIES gufo_gemmascope_cpu gufo_gemmascope)
_gemmascope_test(reference_tiny "cpu;reference"
  SOURCES tests/reference_tiny_test.cpp LINK_LIBRARIES gufo_gemmascope_cpu gufo_gemmascope)
_gemmascope_test(forward_270m "cpu;reference;quality;external-model" MODEL
  SOURCES tests/forward_270m_test.cpp LINK_LIBRARIES gufo_gemmascope_cpu gufo_gemmascope)
_gemmascope_test(e2e_270m "cpu;reference;contract;steering;external-model" MODEL
  SOURCES tests/e2e_270m_test.cpp LINK_LIBRARIES gufo_gemmascope_cpu gufo_gemmascope)
if(TARGET gemmascope_forward_270m_test)
  # The whole frozen set through the scalar reference takes minutes.
  set_tests_properties(gemmascope.forward_270m PROPERTIES TIMEOUT 3600)
endif()

# The published JSON Schemas against the same goldens (standard-library
# Python; only when an interpreter is on the PATH).
if(BUILD_TESTING)
  find_program(GEMMASCOPE_PYTHON3 NAMES python3)
  if(GEMMASCOPE_PYTHON3)
    add_test(NAME gemmascope.schemas
      COMMAND ${GEMMASCOPE_PYTHON3} -I
        "${GUFO_EXTENSION_BUILD_ROOT}/tools/check_schemas.py"
        "${GUFO_EXTENSION_BUILD_ROOT}")
    set_tests_properties(gemmascope.schemas PROPERTIES
      LABELS "gemmascope;cpu;contract")
  endif()
endif()
