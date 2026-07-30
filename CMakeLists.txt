cmake_minimum_required(VERSION 3.20)

project(VkRenderer VERSION 0.2.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CTest)

# Preserve non-system dependency search directories in installed binaries.
# This matters on macOS when fastgltf uses a package-manager simdjson dylib
# whose install name is @rpath-based.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# AUTO enables validation in Debug configurations and disables it elsewhere.
# ON/OFF are useful for CI and troubleshooting.
set(VKRENDERER_VALIDATION "AUTO" CACHE STRING
  "Vulkan validation layer mode: AUTO, ON, or OFF")
set_property(CACHE VKRENDERER_VALIDATION PROPERTY TYPE STRING)
set_property(CACHE VKRENDERER_VALIDATION PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${VKRENDERER_VALIDATION}" VKRENDERER_VALIDATION)
if(NOT VKRENDERER_VALIDATION MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR
    "VKRENDERER_VALIDATION must be AUTO, ON, or OFF (got '${VKRENDERER_VALIDATION}')")
endif()

# Vulkan 1.2 plus promoted KHR extensions is supported by current desktop
# drivers and MoltenVK. Requiring Vulkan 1.3 excludes otherwise capable Macs.
find_package(Vulkan 1.2 REQUIRED)

# Homebrew's layer manifest uses a bare dylib name. That manifest is visible to
# the Vulkan loader, but dyld does not search /opt/homebrew/lib for a dlopen by
# name. Generate a build-local manifest with an absolute library path instead.
if(APPLE AND NOT VKRENDERER_VALIDATION STREQUAL "OFF")
  find_file(VKRENDERER_VALIDATION_MANIFEST
    NAMES VkLayer_khronos_validation.json
    HINTS
      /opt/homebrew/share/vulkan/explicit_layer.d
      /usr/local/share/vulkan/explicit_layer.d
      "$ENV{VULKAN_SDK}/share/vulkan/explicit_layer.d"
      "$ENV{VULKAN_SDK}/macOS/share/vulkan/explicit_layer.d")
  find_library(VKRENDERER_VALIDATION_LIBRARY
    NAMES VkLayer_khronos_validation
    HINTS
      /opt/homebrew/lib
      /usr/local/lib
      "$ENV{VULKAN_SDK}/lib"
      "$ENV{VULKAN_SDK}/macOS/lib")

  if(VKRENDERER_VALIDATION_MANIFEST AND VKRENDERER_VALIDATION_LIBRARY)
    file(READ "${VKRENDERER_VALIDATION_MANIFEST}" validation_manifest_json)
    string(JSON validation_manifest_json
      SET "${validation_manifest_json}" layer library_path
      "\"${VKRENDERER_VALIDATION_LIBRARY}\"")
    set(VKRENDERER_VALIDATION_LAYER_PATH
      "${CMAKE_BINARY_DIR}/vulkan/explicit_layer.d")
    file(MAKE_DIRECTORY "${VKRENDERER_VALIDATION_LAYER_PATH}")
    file(WRITE
      "${VKRENDERER_VALIDATION_LAYER_PATH}/VkLayer_khronos_validation.json"
      "${validation_manifest_json}")
    message(STATUS
      "Using local Vulkan validation layer: ${VKRENDERER_VALIDATION_LIBRARY}")
  else()
    message(STATUS
      "Local Vulkan validation layer was not found; Debug will run without it")
  endif()
endif()

# Prefer a maintained system simdjson. fastgltf falls back to its downloaded
# single-header dependency when this package is not installed.
find_package(simdjson CONFIG QUIET)
if(TARGET simdjson::simdjson)
  set(FASTGLTF_DOWNLOAD_SIMDJSON OFF CACHE BOOL "" FORCE)
endif()

add_subdirectory(third_party)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_program(GLSL_VALIDATOR
  NAMES glslangValidator
  HINTS /usr/bin /usr/local/bin "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/Bin32"
  REQUIRED)

file(GLOB_RECURSE GLSL_SOURCE_FILES CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/shaders/*.frag"
  "${PROJECT_SOURCE_DIR}/shaders/*.vert"
  "${PROJECT_SOURCE_DIR}/shaders/*.comp")

set(SHADER_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/share/vkrenderer/shaders")
foreach(GLSL IN LISTS GLSL_SOURCE_FILES)
  get_filename_component(FILE_NAME "${GLSL}" NAME)
  set(SPIRV "${SHADER_OUTPUT_DIRECTORY}/${FILE_NAME}.spv")
  add_custom_command(
    OUTPUT "${SPIRV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${SHADER_OUTPUT_DIRECTORY}"
    COMMAND "${GLSL_VALIDATOR}" -V -I"${PROJECT_SOURCE_DIR}/shaders" "${GLSL}" -o "${SPIRV}"
    DEPENDS "${GLSL}"
      "${PROJECT_SOURCE_DIR}/shaders/input_structures.glsl"
      "${PROJECT_SOURCE_DIR}/shaders/lpv_common.glsl"
    VERBATIM)
  list(APPEND SPIRV_BINARY_FILES "${SPIRV}")
endforeach()

add_custom_target(Shaders DEPENDS ${SPIRV_BINARY_FILES})

add_subdirectory(src)
add_dependencies(engine Shaders)

install(TARGETS engine RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY assets/ DESTINATION "${CMAKE_INSTALL_DATADIR}/vkrenderer/assets")
install(FILES ${SPIRV_BINARY_FILES}
  DESTINATION "${CMAKE_INSTALL_DATADIR}/vkrenderer/shaders")
