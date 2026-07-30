#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

namespace vkrenderer::shadows {

inline constexpr std::size_t kCascadeCount = 3;

// All distances are positive view-space depths: a point at depth d has
// camera-view position (x, y, -d). The input camera projection must use
// Vulkan's [0, 1] NDC depth range; it may use either conventional or reversed Z.
struct CascadeShadowConfig {
    float cameraNear{ 0.1f };
    float cameraFar{ 200.f };
    float splitLambda{ 0.7f };
    std::uint32_t shadowMapResolution{ 2048 };

    // The next cascade starts this fraction of the previous cascade's depth
    // span before the split. This overlap is what makes shader-side
    // cross-fading valid instead of sampling outside the next cascade.
    float transitionFraction{ 0.08f };

    // Extends the light-space depth interval on both sides of the receiver
    // slice so nearby casters are not clipped.
    float depthPadding{ 10.f };

    // The renderer uses positive-height Vulkan viewports, so its camera and
    // shadow projections flip Y.
    bool flipProjectionY{ true };
};

struct CascadeShadow {
    glm::mat4 view{ 1.f };
    glm::mat4 projection{ 1.f };
    glm::mat4 viewProjection{ 1.f };

    // Near plane first, then far plane. Within each plane the order is
    // (-x,-y), (+x,-y), (-x,+y), (+x,+y) in NDC.
    std::array<glm::vec3, 8> frustumCornersWorld{};

    float nearDepth{ 0.f };
    float splitDepth{ 0.f };
    float worldUnitsPerTexel{ 0.f };
    float halfExtent{ 0.f };

    // Physical positive distances from the light camera. projection maps
    // nearPlaneDistance to depth 1 and farPlaneDistance to depth 0.
    float nearPlaneDistance{ 0.f };
    float farPlaneDistance{ 0.f };

    // The receiver-slice center after snapping in a fixed light-space basis.
    // Each component is an integer multiple of worldUnitsPerTexel.
    glm::vec2 snappedCenterLightSpace{ 0.f };
};

struct CascadeShadowSet {
    std::array<float, kCascadeCount> splitDepths{};
    // Entry i is where cascade i starts blending toward cascade i + 1.
    // The last entry equals the final split and is not used for blending.
    std::array<float, kCascadeCount> transitionStartDepths{};
    std::array<CascadeShadow, kCascadeCount> cascades{};
};

// Practical split scheme from "Parallel-Split Shadow Maps for Large-scale
// Virtual Environments": lambda=0 is uniform, lambda=1 is logarithmic.
[[nodiscard]] std::array<float, kCascadeCount> practical_split_depths(
    float nearDepth, float farDepth, float lambda);

// Reconstructs a camera-frustum slice without assuming which NDC endpoint is
// near. projection is used to map each requested positive view depth to NDC,
// so this works for both conventional-Z and reversed-Z perspective matrices.
[[nodiscard]] std::array<glm::vec3, 8> frustum_slice_corners(
    const glm::mat4& inverseViewProjection,
    const glm::mat4& projection,
    float nearDepth,
    float farDepth);

// Explicit Vulkan/RH_ZO orthographic projection. nearDistance maps to 1 and
// farDistance maps to 0 (reversed Z), independent of GLM's default clip-space
// macro selection.
[[nodiscard]] glm::mat4 reversed_z_orthographic(
    float halfExtent,
    float nearDistance,
    float farDistance,
    bool flipProjectionY = true);

// directionToLight points from a shaded point toward the directional light.
[[nodiscard]] CascadeShadowSet build_cascade_shadows(
    const glm::mat4& cameraView,
    const glm::mat4& cameraProjection,
    const glm::vec3& directionToLight,
    const CascadeShadowConfig& config = {});

// Equivalent entry point for callers that already retain inverse(viewProjection).
[[nodiscard]] CascadeShadowSet build_cascade_shadows_from_inverse_view_projection(
    const glm::mat4& inverseViewProjection,
    const glm::mat4& cameraProjection,
    const glm::vec3& directionToLight,
    const CascadeShadowConfig& config = {});

} // namespace vkrenderer::shadows
