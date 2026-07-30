#include "lpv.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <glm/gtc/type_ptr.hpp>

namespace {

using namespace vkrenderer::gi;

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}

bool close(float left, float right, float tolerance = 0.0001f)
{
    return std::abs(left - right) <= tolerance;
}

bool close(
    const glm::vec3& left,
    const glm::vec3& right,
    float tolerance = 0.0001f)
{
    return close(left.x, right.x, tolerance)
        && close(left.y, right.y, tolerance)
        && close(left.z, right.z, tolerance);
}

bool close(
    const glm::vec4& left,
    const glm::vec4& right,
    float tolerance = 0.0001f)
{
    return close(left.x, right.x, tolerance)
        && close(left.y, right.y, tolerance)
        && close(left.z, right.z, tolerance)
        && close(left.w, right.w, tolerance);
}

bool close(
    const RgbShL1& left,
    const RgbShL1& right,
    float tolerance = 0.0001f)
{
    return close(left.red, right.red, tolerance)
        && close(left.green, right.green, tolerance)
        && close(left.blue, right.blue, tolerance);
}

bool matrix_close(
    const glm::mat4& left,
    const glm::mat4& right,
    float tolerance = 0.0001f)
{
    const float* leftValues = glm::value_ptr(left);
    const float* rightValues = glm::value_ptr(right);
    for (int index = 0; index < 16; ++index) {
        if (!close(leftValues[index], rightValues[index], tolerance)) {
            return false;
        }
    }
    return true;
}

bool non_zero(const RgbShL1& value, float tolerance = 0.000001f)
{
    const auto coefficientNonZero = [tolerance](const glm::vec4& coefficient) {
        return std::abs(coefficient.x) > tolerance
            || std::abs(coefficient.y) > tolerance
            || std::abs(coefficient.z) > tolerance
            || std::abs(coefficient.w) > tolerance;
    };
    return coefficientNonZero(value.red)
        || coefficientNonZero(value.green)
        || coefficientNonZero(value.blue);
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const char* message)
{
    try {
        function();
    } catch (const Exception&) {
        return;
    } catch (...) {
        require(false, message);
    }
    require(false, message);
}

void test_volume_mapping()
{
    const LpvGrid grid{
        .minimum = glm::vec3(-2.f, -3.f, -4.f),
        .dimensions = glm::uvec3(4u, 3u, 2u),
        .cellSize = 2.f
    };
    require(grid.voxel_count() == 24u, "non-cubic LPV voxel count");
    require(close(grid.maximum(), glm::vec3(6.f, 3.f, 0.f)),
        "LPV maximum follows dimensions and cell size");
    require(world_to_cell(grid, grid.minimum)
            == std::optional<glm::uvec3>(glm::uvec3(0u)),
        "LPV minimum is inside the half-open volume");
    require(!world_to_cell(grid, grid.maximum()).has_value(),
        "LPV maximum is outside the half-open volume");

    const glm::vec3 justInside(
        std::nextafter(grid.maximum().x, grid.minimum.x),
        std::nextafter(grid.maximum().y, grid.minimum.y),
        std::nextafter(grid.maximum().z, grid.minimum.z));
    require(world_to_cell(grid, justInside)
            == std::optional<glm::uvec3>(glm::uvec3(3u, 2u, 1u)),
        "next representable point below LPV maximum is in the last cell");
    require(!world_to_cell(
                 grid, grid.minimum - glm::vec3(0.001f)).has_value(),
        "outside LPV positions are rejected instead of clamped");
    require(linear_cell_index(grid, glm::uvec3(3u, 2u, 1u)) == 23u,
        "LPV linear indexing is x + Nx * (y + Ny * z)");

    for (std::uint32_t z = 0; z < grid.dimensions.z; ++z) {
        for (std::uint32_t y = 0; y < grid.dimensions.y; ++y) {
            for (std::uint32_t x = 0; x < grid.dimensions.x; ++x) {
                const glm::uvec3 cell(x, y, z);
                const glm::vec3 center = cell_center_world(grid, cell);
                require(world_to_cell(grid, center)
                        == std::optional<glm::uvec3>(cell),
                    "LPV cell center round trips through world mapping");
                require(close(
                    world_to_grid_position(grid, center),
                    glm::vec3(cell) + glm::vec3(0.5f)),
                    "LPV cell center has a half-cell grid offset");
                require(close(
                    world_to_texture_uv(grid, center),
                    (glm::vec3(cell) + glm::vec3(0.5f))
                        / glm::vec3(grid.dimensions)),
                    "LPV texture UV addresses voxel centers");
            }
        }
    }

    const glm::vec3 sceneMinimum(-2.f, -1.f, -0.5f);
    const glm::vec3 sceneMaximum(2.f, 1.f, 0.5f);
    constexpr std::uint32_t border = 1u;
    const LpvGrid fitted = fit_lpv_grid(
        sceneMinimum,
        sceneMaximum,
        glm::uvec3(8u, 6u, 4u),
        border);
    const glm::vec3 interiorMinimum =
        fitted.minimum + fitted.cellSize * static_cast<float>(border);
    const glm::vec3 interiorMaximum =
        fitted.maximum() - fitted.cellSize * static_cast<float>(border);
    constexpr float tolerance = 0.0001f;
    require(interiorMinimum.x <= sceneMinimum.x + tolerance
            && interiorMinimum.y <= sceneMinimum.y + tolerance
            && interiorMinimum.z <= sceneMinimum.z + tolerance,
        "fitted LPV reserves the lower border outside the scene");
    require(interiorMaximum.x >= sceneMaximum.x - tolerance
            && interiorMaximum.y >= sceneMaximum.y - tolerance
            && interiorMaximum.z >= sceneMaximum.z - tolerance,
        "fitted LPV reserves the upper border outside the scene");

    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_lpv_grid(
                sceneMinimum, sceneMaximum, glm::uvec3(0u, 4u, 4u)));
        },
        "zero LPV dimensions are rejected");
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_lpv_grid(
                sceneMinimum, sceneMaximum, glm::uvec3(2u), 1u));
        },
        "LPV borders cannot consume an entire axis");
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_lpv_grid(
                sceneMaximum, sceneMinimum, glm::uvec3(4u)));
        },
        "inverted LPV scene bounds are rejected");
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_lpv_grid(
                sceneMinimum,
                glm::vec3(sceneMaximum.x, sceneMaximum.y, sceneMinimum.z),
                glm::uvec3(4u)));
        },
        "zero-width LPV scene bounds are rejected");
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(world_to_cell(
                grid,
                glm::vec3(
                    std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f)));
        },
        "NaN world positions are rejected");
    require_throws<std::out_of_range>(
        [&] {
            static_cast<void>(cell_center_world(grid, grid.dimensions));
        },
        "out-of-range LPV cell centers are rejected");
}

void test_sh_projection_and_evaluation()
{
    const glm::vec4 xBasis = sh_basis_l1(glm::vec3(1.f, 0.f, 0.f));
    const glm::vec4 yBasis = sh_basis_l1(glm::vec3(0.f, 1.f, 0.f));
    const glm::vec4 zBasis = sh_basis_l1(glm::vec3(0.f, 0.f, 1.f));
    const glm::vec4 negativeXBasis =
        sh_basis_l1(glm::vec3(-1.f, 0.f, 0.f));
    require(close(xBasis, glm::vec4(kShL0, kShL1, 0.f, 0.f)),
        "SH +X uses [L0, Lx, Ly, Lz]");
    require(close(yBasis, glm::vec4(kShL0, 0.f, kShL1, 0.f)),
        "SH +Y uses [L0, Lx, Ly, Lz]");
    require(close(zBasis, glm::vec4(kShL0, 0.f, 0.f, kShL1)),
        "SH +Z uses [L0, Lx, Ly, Lz]");
    require(close(
        negativeXBasis, glm::vec4(kShL0, -kShL1, 0.f, 0.f)),
        "SH -X preserves the signed Lx coefficient");

    const glm::vec4 cosine =
        project_clamped_cosine_lobe(glm::vec3(1.f, 0.f, 0.f));
    require(close(
        cosine, glm::vec4(kCosineLobeL0, kCosineLobeL1, 0.f, 0.f)),
        "cosine lobe uses the shared SH coefficient order");
    require(close(evaluate_sh_l1(cosine, glm::vec3(1.f, 0.f, 0.f)), 0.75f),
        "cosine lobe raw evaluation is 0.75 in its main direction");
    require(close(evaluate_sh_l1(cosine, glm::vec3(0.f, 1.f, 0.f)), 0.25f),
        "cosine lobe raw evaluation is 0.25 perpendicular to its axis");
    require(close(evaluate_sh_l1(cosine, glm::vec3(-1.f, 0.f, 0.f)), -0.25f),
        "cosine lobe keeps a negative raw back-lobe");

    const RgbShL1 colored = project_clamped_cosine_lobe(
        glm::vec3(0.f, 0.f, 1.f), glm::vec3(2.f, 0.f, 0.5f));
    const glm::vec3 evaluated =
        evaluate_sh_l1(colored, glm::vec3(0.f, 0.f, 1.f));
    require(close(evaluated, glm::vec3(1.5f, 0.f, 0.375f)),
        "RGB SH projection keeps channels isolated and scales linearly");
    require(close(
        evaluate_irradiance_l1(colored, glm::vec3(0.f, 0.f, 1.f)),
        glm::vec3(0.f)),
        "final cosine-convolved irradiance clamps a negative result");

    require_throws<std::invalid_argument>(
        [] {
            static_cast<void>(sh_basis_l1(glm::vec3(0.f)));
        },
        "zero SH direction is rejected");
    require_throws<std::invalid_argument>(
        [] {
            static_cast<void>(project_clamped_cosine_lobe(glm::vec3(
                std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f)));
        },
        "NaN SH direction is rejected");
}

LpvShVolume reverse_volume(
    const LpvGrid& grid, const LpvShVolume& source)
{
    LpvShVolume reversed(source.size());
    for (std::uint32_t z = 0; z < grid.dimensions.z; ++z) {
        for (std::uint32_t y = 0; y < grid.dimensions.y; ++y) {
            for (std::uint32_t x = 0; x < grid.dimensions.x; ++x) {
                const glm::uvec3 destination(x, y, z);
                const glm::uvec3 original(
                    grid.dimensions.x - 1u - x,
                    grid.dimensions.y - 1u - y,
                    grid.dimensions.z - 1u - z);
                RgbShL1 value =
                    source[linear_cell_index(grid, original)];
                value.red.y *= -1.f;
                value.red.z *= -1.f;
                value.red.w *= -1.f;
                value.green.y *= -1.f;
                value.green.z *= -1.f;
                value.green.w *= -1.f;
                value.blue.y *= -1.f;
                value.blue.z *= -1.f;
                value.blue.w *= -1.f;
                reversed[linear_cell_index(grid, destination)] = value;
            }
        }
    }
    return reversed;
}

void test_propagation_invariants()
{
    const LpvGrid grid{
        .minimum = glm::vec3(0.f),
        .dimensions = glm::uvec3(5u),
        .cellSize = 1.f
    };
    const std::size_t center =
        linear_cell_index(grid, glm::uvec3(2u));
    LpvShVolume zero(grid.voxel_count());
    const LpvShVolume propagatedZero =
        propagate_lpv_once_reference(grid, zero);
    require(std::none_of(
                propagatedZero.begin(),
                propagatedZero.end(),
                [](const RgbShL1& value) {
                    return non_zero(value);
                }),
        "zero LPV remains zero after propagation");

    LpvShVolume impulse(grid.voxel_count());
    impulse[center] = project_clamped_cosine_lobe(
        glm::vec3(1.f, 0.f, 0.f), glm::vec3(1.f, 0.f, 0.f));
    const LpvShVolume propagated =
        propagate_lpv_once_reference(grid, impulse);
    for (std::uint32_t z = 0; z < grid.dimensions.z; ++z) {
        for (std::uint32_t y = 0; y < grid.dimensions.y; ++y) {
            for (std::uint32_t x = 0; x < grid.dimensions.x; ++x) {
                const int manhattan =
                    std::abs(static_cast<int>(x) - 2)
                    + std::abs(static_cast<int>(y) - 2)
                    + std::abs(static_cast<int>(z) - 2);
                if (manhattan > 1) {
                    require(!non_zero(propagated[
                                linear_cell_index(
                                    grid, glm::uvec3(x, y, z))]),
                        "one LPV iteration cannot cross more than one cell");
                }
            }
        }
    }

    const RgbShL1& positiveX =
        propagated[linear_cell_index(grid, glm::uvec3(3u, 2u, 2u))];
    const RgbShL1& positiveY =
        propagated[linear_cell_index(grid, glm::uvec3(2u, 3u, 2u))];
    const RgbShL1& negativeX =
        propagated[linear_cell_index(grid, glm::uvec3(1u, 2u, 2u))];
    require(
        positiveX.red.x > positiveY.red.x && positiveY.red.x > 0.f,
        "+X cosine impulse propagates forward more strongly than sideways");
    require(!non_zero(negativeX),
        "+X cosine impulse transports no negative raw radiance backward");
    require(close(positiveX.green, glm::vec4(0.f))
            && close(positiveX.blue, glm::vec4(0.f)),
        "LPV propagation does not mix RGB channels");

    LpvShVolume doubled = impulse;
    doubled[center].red *= 2.f;
    const LpvShVolume doubledResult =
        propagate_lpv_once_reference(grid, doubled);
    require(close(
        doubledResult[linear_cell_index(grid, glm::uvec3(3u, 2u, 2u))].red,
        positiveX.red * 2.f),
        "LPV propagation is linear in source intensity");

    LpvShVolume cornerImpulse(grid.voxel_count());
    cornerImpulse[linear_cell_index(grid, glm::uvec3(0u))] =
        project_clamped_cosine_lobe(
            glm::vec3(1.f, 1.f, 1.f), glm::vec3(1.f));
    const LpvShVolume cornerResult =
        propagate_lpv_once_reference(grid, cornerImpulse);
    require(!non_zero(cornerResult[
                linear_cell_index(grid, glm::uvec3(4u, 0u, 0u))])
            && !non_zero(cornerResult[
                linear_cell_index(grid, glm::uvec3(0u, 4u, 0u))])
            && !non_zero(cornerResult[
                linear_cell_index(grid, glm::uvec3(0u, 0u, 4u))]),
        "LPV boundaries do not wrap to the opposite side");

    LpvShVolume asymmetric(grid.voxel_count());
    asymmetric[linear_cell_index(grid, glm::uvec3(1u, 2u, 3u))] =
        project_clamped_cosine_lobe(
            glm::vec3(1.f, -0.5f, 0.25f), glm::vec3(0.4f, 0.2f, 0.7f));
    const LpvShVolume normalTraversal =
        propagate_lpv_once_reference(grid, asymmetric);
    const LpvShVolume reversedInput =
        reverse_volume(grid, asymmetric);
    const LpvShVolume reversedTraversal =
        reverse_volume(
            grid,
            propagate_lpv_once_reference(grid, reversedInput));
    for (std::size_t index = 0; index < grid.voxel_count(); ++index) {
        require(close(
                    normalTraversal[index], reversedTraversal[index], 0.0002f),
            "LPV propagation is traversal-independent and ping-ponged");
    }

    const std::size_t blockedDestination =
        linear_cell_index(grid, glm::uvec3(3u, 2u, 2u));
    LpvGeometryVolume geometry(
        grid.voxel_count(),
        LpvGeometryVoxel{
            .blockingPotential =
                glm::vec4(1.f / kShL0, 0.f, 0.f, 0.f)
        });
    const LpvShVolume blocked =
        propagate_lpv_once_reference(
            grid, impulse, geometry, {}, true);
    require(!non_zero(blocked[blockedDestination]),
        "isotropic Geometry Volume fully blocks every face contribution");
    const LpvShVolume firstIteration =
        propagate_lpv_once_reference(
            grid, impulse, geometry, {}, false);
    require(close(firstIteration[blockedDestination], positiveX),
        "first LPV propagation iteration bypasses geometry occlusion");

    LpvGeometryVolume oppositeGeometry(grid.voxel_count());
    oppositeGeometry[blockedDestination] = {
        .blockingPotential =
            project_clamped_cosine_lobe(glm::vec3(1.f, 0.f, 0.f))
            * (2.f / 0.75f)
    };
    const LpvShVolume oppositeDirection =
        propagate_lpv_once_reference(
            grid, impulse, oppositeGeometry, {}, true);
    require(close(oppositeDirection[blockedDestination], positiveX),
        "geometry visibility evaluates opposite the contribution direction");

    LpvShVolume sideOnly(grid.voxel_count());
    sideOnly[center].red = glm::vec4(
        0.f, -0.95f / kShL1, 3.f / kShL1, 0.f);
    const LpvShVolume unblockedSide =
        propagate_lpv_once_reference(grid, sideOnly);
    require(non_zero(unblockedSide[blockedDestination]),
        "constructed SH signal reaches +X only through its +Y side face");
    const glm::vec3 sideEvaluation =
        glm::normalize(glm::vec3(2.f, 1.f, 0.f));
    const glm::vec3 sideSample =
        glm::vec3(2.f) + sideEvaluation * 0.5f;
    const float sideSampleWeight =
        (1.f - (sideSample.x - 2.f)) * (sideSample.y - 2.f);
    LpvGeometryVolume sideGeometry(grid.voxel_count());
    sideGeometry[linear_cell_index(
        grid, glm::uvec3(2u, 3u, 2u))] = {
        .blockingPotential = glm::vec4(
            1.f / (sideSampleWeight * kShL0), 0.f, 0.f, 0.f)
    };
    const LpvShVolume blockedSide = propagate_lpv_once_reference(
        grid, sideOnly, sideGeometry, {}, true);
    require(!non_zero(blockedSide[blockedDestination]),
        "each side face samples Geometry Volume along its own direction");

    const LpvPropagationResult accumulated =
        propagate_lpv_reference(grid, impulse, geometry, 1u);
    require(!non_zero(accumulated.accumulated[center]),
        "LPV accumulation excludes the injected V0 volume");
    require(!non_zero(accumulated.lastIteration[center]),
        "first propagated iteration is separate from injected radiance");
    require(close(
        accumulated.accumulated[
            linear_cell_index(grid, glm::uvec3(3u, 2u, 2u))],
        positiveX),
        "first accumulated propagation bypasses geometry occlusion");

    const LpvPropagationResult twoIterations =
        propagate_lpv_reference(grid, impulse, geometry, 2u);
    require(!non_zero(twoIterations.accumulated[
                linear_cell_index(grid, glm::uvec3(4u, 2u, 2u))]),
        "geometry occlusion is enabled after the first propagation");

    const LpvPropagationResult noIterations =
        propagate_lpv_reference(grid, impulse, geometry, 0u);
    require(!non_zero(noIterations.accumulated[center]),
        "zero LPV iterations produce an empty accumulated volume");
    require(close(noIterations.lastIteration[center], impulse[center]),
        "zero LPV iterations retain injection as the current source");
    require(close(
        evaluate_irradiance_l1(
            accumulated.accumulated[
                linear_cell_index(grid, glm::uvec3(3u, 2u, 2u))],
            glm::vec3(-1.f, 0.f, 0.f)),
        glm::max(
            glm::vec3(
                glm::dot(
                    positiveX.red,
                    project_clamped_cosine_lobe(
                        glm::vec3(1.f, 0.f, 0.f))),
                glm::dot(
                    positiveX.green,
                    project_clamped_cosine_lobe(
                        glm::vec3(1.f, 0.f, 0.f))),
                glm::dot(
                    positiveX.blue,
                    project_clamped_cosine_lobe(
                        glm::vec3(1.f, 0.f, 0.f)))),
            glm::vec3(0.f))),
        "LPV receiver cosine-convolves radiance into irradiance");

    constexpr float pi = 3.14159265358979323846f;
    const glm::vec3 constantRadiance(0.25f, 0.5f, 0.75f);
    const RgbShL1 constantRadianceSh{
        .red = glm::vec4(
            4.f * pi * kShL0 * constantRadiance.r, 0.f, 0.f, 0.f),
        .green = glm::vec4(
            4.f * pi * kShL0 * constantRadiance.g, 0.f, 0.f, 0.f),
        .blue = glm::vec4(
            4.f * pi * kShL0 * constantRadiance.b, 0.f, 0.f, 0.f)
    };
    require(close(
        evaluate_irradiance_l1(
            constantRadianceSh, glm::normalize(glm::vec3(1.f, 2.f, 3.f))),
        constantRadiance * pi,
        0.0002f),
        "constant incident radiance integrates to pi times radiance");

    const RgbShL1 positiveXIncident = project_clamped_cosine_lobe(
        glm::vec3(1.f, 0.f, 0.f), glm::vec3(1.f));
    const glm::vec3 facingIrradiance = evaluate_irradiance_l1(
        positiveXIncident, glm::vec3(-1.f, 0.f, 0.f));
    const glm::vec3 backFacingIrradiance = evaluate_irradiance_l1(
        positiveXIncident, glm::vec3(1.f, 0.f, 0.f));
    require(facingIrradiance.x > 0.f
            && close(backFacingIrradiance, glm::vec3(0.f)),
        "+X incident radiance illuminates only a surface facing -X");

    LpvShVolume invalid = zero;
    invalid.front().red.x = std::numeric_limits<float>::quiet_NaN();
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(
                propagate_lpv_once_reference(grid, invalid));
        },
        "non-finite LPV coefficients are rejected");

    LpvGeometryVolume invalidGeometry(grid.voxel_count());
    invalidGeometry.front().blockingPotential.x =
        std::numeric_limits<float>::quiet_NaN();
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(propagate_lpv_once_reference(
                grid, zero, invalidGeometry));
        },
        "non-finite LPV geometry SH coefficients are rejected");
}

void test_directional_rsm_camera()
{
    const LpvGrid grid = fit_lpv_grid(
        glm::vec3(-8.f, -3.f, -5.f),
        glm::vec3(7.f, 6.f, 9.f),
        glm::uvec3(32u),
        1u);
    DirectionalRsmConfig config;
    config.resolution = 512u;
    config.depthPaddingCells = 1.5f;
    const glm::vec3 directionToLight =
        glm::normalize(glm::vec3(-0.4f, 0.85f, 0.25f));
    const DirectionalRsmCamera camera =
        fit_directional_rsm_camera(grid, directionToLight, config);

    const glm::vec3 maximum = grid.maximum();
    for (float z : { grid.minimum.z, maximum.z }) {
        for (float y : { grid.minimum.y, maximum.y }) {
            for (float x : { grid.minimum.x, maximum.x }) {
                const glm::vec4 clip =
                    camera.viewProjection * glm::vec4(x, y, z, 1.f);
                require(std::abs(clip.w) > 0.000001f,
                    "RSM grid corner has valid clip W");
                const glm::vec3 ndc = glm::vec3(clip) / clip.w;
                constexpr float tolerance = 0.0005f;
                require(ndc.x >= -1.f - tolerance
                        && ndc.x <= 1.f + tolerance
                        && ndc.y >= -1.f - tolerance
                        && ndc.y <= 1.f + tolerance,
                    "RSM camera contains every LPV corner in XY");
                require(ndc.z >= -tolerance
                        && ndc.z <= 1.f + tolerance,
                    "RSM camera contains every LPV corner in Vulkan depth");
            }
        }
    }

    const glm::vec4 nearClip =
        camera.projection
        * glm::vec4(0.f, 0.f, -camera.nearPlaneDistance, 1.f);
    const glm::vec4 farClip =
        camera.projection
        * glm::vec4(0.f, 0.f, -camera.farPlaneDistance, 1.f);
    require(close(nearClip.z / nearClip.w, 1.f),
        "RSM physical near plane maps to reversed depth one");
    require(close(farClip.z / farClip.w, 0.f),
        "RSM physical far plane maps to reversed depth zero");
    require(matrix_close(
        camera.inverseViewProjection * camera.viewProjection,
        glm::mat4(1.f),
        0.0002f),
        "RSM inverse view-projection round trips");

    const DirectionalRsmCamera scaledDirection =
        fit_directional_rsm_camera(
            grid, directionToLight * 7.f, config);
    require(matrix_close(
        camera.viewProjection,
        scaledDirection.viewProjection,
        0.0002f),
        "RSM camera normalizes the light direction");

    const glm::vec3 center =
        grid.minimum
        + glm::vec3(grid.dimensions) * grid.cellSize * 0.5f;
    const glm::vec3 centerInView =
        glm::vec3(camera.view * glm::vec4(center, 1.f));
    const float shiftInLightX =
        -centerInView.x + camera.worldUnitsPerTexel * 0.1f;
    const glm::vec3 lightRight(
        camera.view[0][0],
        camera.view[1][0],
        camera.view[2][0]);
    LpvGrid shifted = grid;
    shifted.minimum += lightRight * shiftInLightX;
    const DirectionalRsmCamera shiftedCamera =
        fit_directional_rsm_camera(
            shifted, directionToLight, config);
    require(matrix_close(
        camera.viewProjection,
        shiftedCamera.viewProjection,
        0.0003f),
        "sub-texel LPV translation keeps the snapped RSM matrix stable");

    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_directional_rsm_camera(
                grid, glm::vec3(0.f), config));
        },
        "zero RSM light direction is rejected");
    DirectionalRsmConfig invalidResolution = config;
    invalidResolution.resolution = 1u;
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(fit_directional_rsm_camera(
                grid, directionToLight, invalidResolution));
        },
        "invalid RSM resolution is rejected");
}

} // namespace

int main()
{
    test_volume_mapping();
    test_sh_projection_and_evaluation();
    test_propagation_invariants();
    test_directional_rsm_camera();
    std::cout << "LPV tests passed\n";
    return 0;
}
