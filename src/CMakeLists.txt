
# Add source to this project's executable.
add_executable (engine 
  main.cpp
  resource_paths.cpp
  resource_paths.h
  renderer_settings.h
  gltf_support.cpp
  gltf_support.h
  culling.cpp
  culling.h
  cascade_shadows.cpp
  cascade_shadows.h
  lpv.cpp
  lpv.h
  vk_dispatch.cpp
  vk_dispatch.h
  vk_types.h
  vk_initializers.cpp
  vk_initializers.h
  vk_images.h
  vk_images.cpp 
  vk_descriptors.h
  vk_descriptors.cpp
  vk_pipelines.h
  vk_pipelines.cpp
  vk_engine.h
  vk_engine.cpp
  vk_loader.h
  vk_loader.cpp
  camera.cpp
  camera.h
)

set_property(TARGET engine PROPERTY CXX_STANDARD 20)
target_compile_definitions(engine PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE)

if(VKRENDERER_VALIDATION STREQUAL "AUTO")
  set(VKRENDERER_VALIDATION_ENABLED "$<CONFIG:Debug>")
elseif(VKRENDERER_VALIDATION STREQUAL "ON")
  set(VKRENDERER_VALIDATION_ENABLED 1)
else()
  set(VKRENDERER_VALIDATION_ENABLED 0)
endif()

target_compile_definitions(engine PRIVATE
  VKRENDERER_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
  VKRENDERER_SHADER_DIR="${SHADER_OUTPUT_DIRECTORY}"
  VKRENDERER_VALIDATION_DEFAULT=${VKRENDERER_VALIDATION_ENABLED})
if(VKRENDERER_VALIDATION_LAYER_PATH)
  target_compile_definitions(engine PRIVATE
    VKRENDERER_VALIDATION_LAYER_PATH="${VKRENDERER_VALIDATION_LAYER_PATH}")
endif()
target_include_directories(engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(engine PUBLIC vma glm Vulkan::Vulkan fmt::fmt stb_image SDL2::SDL2-static vkbootstrap imgui fastgltf::fastgltf)

target_precompile_headers(engine PUBLIC <optional> <vector> <memory> <string> <vector> <unordered_map> <glm/mat4x4.hpp>  <glm/vec4.hpp> <vulkan/vulkan.h>)

if(BUILD_TESTING)
  add_executable(culling_tests culling_tests.cpp culling.cpp culling.h)
  set_property(TARGET culling_tests PROPERTY CXX_STANDARD 20)
  target_compile_definitions(culling_tests PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE)
  target_include_directories(culling_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(culling_tests PRIVATE glm)
  add_test(NAME culling_tests COMMAND culling_tests)

  add_executable(cascade_shadow_tests
    cascade_shadow_tests.cpp
    cascade_shadows.cpp
    cascade_shadows.h)
  set_property(TARGET cascade_shadow_tests PROPERTY CXX_STANDARD 20)
  target_compile_definitions(cascade_shadow_tests PRIVATE
    GLM_FORCE_DEPTH_ZERO_TO_ONE)
  target_include_directories(cascade_shadow_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(cascade_shadow_tests PRIVATE glm)
  add_test(NAME cascade_shadow_tests COMMAND cascade_shadow_tests)

  add_executable(lpv_tests
    lpv_tests.cpp
    lpv.cpp
    lpv.h)
  set_property(TARGET lpv_tests PROPERTY CXX_STANDARD 20)
  target_compile_definitions(lpv_tests PRIVATE
    GLM_FORCE_DEPTH_ZERO_TO_ONE)
  target_include_directories(lpv_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(lpv_tests PRIVATE glm)
  add_test(NAME lpv_tests COMMAND lpv_tests)

  add_executable(gltf_support_tests
    gltf_support_tests.cpp
    gltf_support.cpp
    gltf_support.h)
  set_property(TARGET gltf_support_tests PROPERTY CXX_STANDARD 20)
  target_compile_definitions(gltf_support_tests PRIVATE
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    VKRENDERER_TEST_ASSET_DIR="${PROJECT_SOURCE_DIR}/tests/assets")
  target_include_directories(gltf_support_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(gltf_support_tests PRIVATE
    fastgltf::fastgltf
    fmt::fmt
    glm)
  add_test(NAME gltf_support_tests COMMAND gltf_support_tests)

endif()
