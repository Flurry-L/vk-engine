#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace vkrenderer::gi {

// CPU and GLSL code use this exact real SH basis order: [L0, Lx, Ly, Lz].
inline constexpr float kShL0 = 0.282094792f;
inline constexpr float kShL1 = 0.488602512f;
inline constexpr float kCosineLobeL0 = 0.886226925f;
inline constexpr float kCosineLobeL1 = 1.02332671f;

// Solid-angle weights for the mature LPV five-face propagation stencil.
// They are divided by pi when transporting radiance.
inline constexpr float kDirectFaceSolidAngle = 0.4006696846f;
inline constexpr float kSideFaceSolidAngle = 0.4234413544f;

struct LpvGrid {
    glm::vec3 minimum{ 0.f };
    glm::uvec3 dimensions{ 0u };
    float cellSize{ 0.f };

    [[nodiscard]] glm::vec3 maximum() const;
    [[nodiscard]] std::size_t voxel_count() const;
};

// Fits an equal-cell grid around the scene AABB. borderCells are reserved on
// both ends of every axis, so injected surfels do not immediately hit an edge.
[[nodiscard]] LpvGrid fit_lpv_grid(
    const glm::vec3& sceneMinimum,
    const glm::vec3& sceneMaximum,
    const glm::uvec3& dimensions,
    std::uint32_t borderCells = 1);

// Integer grid boundaries are voxel boundaries. A voxel center therefore has
// coordinates (cell + 0.5). The represented world interval is [min, max).
[[nodiscard]] glm::vec3 world_to_grid_position(
    const LpvGrid& grid, const glm::vec3& worldPosition);
[[nodiscard]] glm::vec3 world_to_texture_uv(
    const LpvGrid& grid, const glm::vec3& worldPosition);
[[nodiscard]] std::optional<glm::uvec3> world_to_cell(
    const LpvGrid& grid, const glm::vec3& worldPosition);
[[nodiscard]] glm::vec3 cell_center_world(
    const LpvGrid& grid, const glm::uvec3& cell);
[[nodiscard]] std::size_t linear_cell_index(
    const LpvGrid& grid, const glm::uvec3& cell);

// Three vec4s deliberately match the intended std430 SSBO voxel layout.
struct alignas(16) RgbShL1 {
    glm::vec4 red{ 0.f };
    glm::vec4 green{ 0.f };
    glm::vec4 blue{ 0.f };
};

static_assert(sizeof(RgbShL1) == 48);
static_assert(alignof(RgbShL1) == 16);
static_assert(offsetof(RgbShL1, red) == 0);
static_assert(offsetof(RgbShL1, green) == 16);
static_assert(offsetof(RgbShL1, blue) == 32);

[[nodiscard]] glm::vec4 sh_basis_l1(const glm::vec3& direction);
[[nodiscard]] glm::vec4 project_clamped_cosine_lobe(
    const glm::vec3& direction);
[[nodiscard]] float evaluate_sh_l1(
    const glm::vec4& coefficients, const glm::vec3& direction);
[[nodiscard]] RgbShL1 project_clamped_cosine_lobe(
    const glm::vec3& direction, const glm::vec3& radiance);
[[nodiscard]] glm::vec3 evaluate_sh_l1(
    const RgbShL1& coefficients, const glm::vec3& direction);
[[nodiscard]] glm::vec3 evaluate_irradiance_l1(
    const RgbShL1& coefficients, const glm::vec3& surfaceNormal);

// L1 SH coefficients for geometry blocking potential, matching the std430
// vec4 used by the propagation shader.
struct alignas(16) LpvGeometryVoxel {
    glm::vec4 blockingPotential{ 0.f };
};

static_assert(sizeof(LpvGeometryVoxel) == 16);
static_assert(alignof(LpvGeometryVoxel) == 16);
static_assert(offsetof(LpvGeometryVoxel, blockingPotential) == 0);

struct LpvPropagationSettings {
    float propagationFactor{ 1.f };
    float geometryOcclusion{ 1.f };
};

using LpvShVolume = std::vector<RgbShL1>;
using LpvGeometryVolume = std::vector<LpvGeometryVoxel>;

// These functions are a readable CPU specification for the compute shader,
// not the renderer's runtime propagation path.
[[nodiscard]] LpvShVolume propagate_lpv_once_reference(
    const LpvGrid& grid,
    const LpvShVolume& source,
    const LpvGeometryVolume& geometry = {},
    const LpvPropagationSettings& settings = {},
    bool applyGeometryOcclusion = true);

struct LpvPropagationResult {
    LpvShVolume lastIteration;
    // Contains iteration 1 + ... + iteration N. V0 injection is only the
    // source for the first propagation pass.
    LpvShVolume accumulated;
};

// The first propagation iteration intentionally bypasses geometry occlusion,
// matching the shader push constant used to avoid blocking initial surfels.
[[nodiscard]] LpvPropagationResult propagate_lpv_reference(
    const LpvGrid& grid,
    const LpvShVolume& injected,
    const LpvGeometryVolume& geometry,
    std::uint32_t iterationCount,
    const LpvPropagationSettings& settings = {});

struct DirectionalRsmConfig {
    std::uint32_t resolution{ 512 };
    float depthPaddingCells{ 1.f };
    bool flipProjectionY{ true };
};

struct DirectionalRsmCamera {
    glm::mat4 view{ 1.f };
    glm::mat4 projection{ 1.f };
    glm::mat4 viewProjection{ 1.f };
    glm::mat4 inverseViewProjection{ 1.f };

    glm::vec3 directionToLight{ 0.f, 1.f, 0.f };
    float halfExtent{ 0.f };
    float nearPlaneDistance{ 0.f };
    float farPlaneDistance{ 0.f };
    float worldUnitsPerTexel{ 0.f };
    glm::vec2 snappedCenterLightSpace{ 0.f };
};

// Fits a stable square directional-light RSM camera around all LPV cells.
// directionToLight points from a shaded point toward the light.
[[nodiscard]] DirectionalRsmCamera fit_directional_rsm_camera(
    const LpvGrid& grid,
    const glm::vec3& directionToLight,
    const DirectionalRsmConfig& config = {});

} // namespace vkrenderer::gi
