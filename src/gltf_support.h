#pragma once

#include <cstddef>
#include <string>

#include <glm/mat4x4.hpp>

#include <fastgltf/types.hpp>

namespace vkrenderer::gltf {

struct PreflightResult {
    std::size_t sceneIndex{ 0 };
    std::string error;

    [[nodiscard]] explicit operator bool() const
    {
        return error.empty();
    }
};

[[nodiscard]] glm::mat4 node_local_transform(
    const fastgltf::Node& node);

// Validates both glTF's structural rules and the deliberately small subset
// implemented by this renderer. No Vulkan resources are touched.
[[nodiscard]] PreflightResult preflight(
    const fastgltf::Asset& asset);

} // namespace vkrenderer::gltf
