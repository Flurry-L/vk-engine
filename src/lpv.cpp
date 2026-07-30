#include "lpv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace vkrenderer::gi {
namespace {

constexpr float kMinimumLength = 1.0e-6f;
constexpr float kPi = 3.14159265358979323846f;

bool finite(float value)
{
    return std::isfinite(value);
}

bool finite(const glm::vec3& value)
{
    return finite(value.x) && finite(value.y) && finite(value.z);
}

bool finite(const glm::vec4& value)
{
    return finite(value.x) && finite(value.y)
        && finite(value.z) && finite(value.w);
}

bool finite(const glm::mat4& matrix)
{
    const float* values = glm::value_ptr(matrix);
    return std::all_of(values, values + 16, [](float value) {
        return finite(value);
    });
}

bool finite(const RgbShL1& coefficients)
{
    return finite(coefficients.red)
        && finite(coefficients.green)
        && finite(coefficients.blue);
}

std::size_t checked_voxel_count(const glm::uvec3& dimensions)
{
    if (dimensions.x == 0u || dimensions.y == 0u || dimensions.z == 0u) {
        throw std::invalid_argument("LPV dimensions must be non-zero");
    }

    constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
    std::size_t count = dimensions.x;
    if (count > maximum / dimensions.y) {
        throw std::overflow_error("LPV voxel count does not fit size_t");
    }
    count *= dimensions.y;
    if (count > maximum / dimensions.z) {
        throw std::overflow_error("LPV voxel count does not fit size_t");
    }
    return count * dimensions.z;
}

void validate_grid(const LpvGrid& grid)
{
    checked_voxel_count(grid.dimensions);
    if (!finite(grid.minimum)
        || !finite(grid.cellSize)
        || grid.cellSize <= 0.f
        || !finite(grid.maximum())) {
        throw std::invalid_argument(
            "LPV grid must have finite bounds and a positive cell size");
    }
}

void validate_cell(const LpvGrid& grid, const glm::uvec3& cell)
{
    validate_grid(grid);
    if (cell.x >= grid.dimensions.x
        || cell.y >= grid.dimensions.y
        || cell.z >= grid.dimensions.z) {
        throw std::out_of_range("LPV cell is outside the grid");
    }
}

glm::vec3 normalized_direction(const glm::vec3& direction)
{
    if (!finite(direction)) {
        throw std::invalid_argument("direction must be finite");
    }
    const float lengthSquared = glm::dot(direction, direction);
    if (!finite(lengthSquared)
        || lengthSquared <= kMinimumLength * kMinimumLength) {
        throw std::invalid_argument("direction must be non-zero");
    }
    return direction / std::sqrt(lengthSquared);
}

void add_assign(RgbShL1& target, const RgbShL1& value)
{
    target.red += value.red;
    target.green += value.green;
    target.blue += value.blue;
}

void validate_volume(
    const LpvGrid& grid,
    const LpvShVolume& source,
    const LpvGeometryVolume& geometry,
    const LpvPropagationSettings& settings)
{
    validate_grid(grid);
    const std::size_t voxelCount = grid.voxel_count();
    if (source.size() != voxelCount) {
        throw std::invalid_argument(
            "LPV SH volume size must match the grid");
    }
    if (!geometry.empty() && geometry.size() != voxelCount) {
        throw std::invalid_argument(
            "LPV geometry volume size must match the grid");
    }
    if (!finite(settings.propagationFactor)
        || settings.propagationFactor < 0.f) {
        throw std::invalid_argument(
            "LPV propagation factor must be finite and non-negative");
    }
    if (!finite(settings.geometryOcclusion)
        || settings.geometryOcclusion < 0.f
        || settings.geometryOcclusion > 1.f) {
        throw std::invalid_argument(
            "LPV geometry occlusion must be in [0, 1]");
    }

    for (const RgbShL1& voxel : source) {
        if (!finite(voxel)) {
            throw std::invalid_argument(
                "LPV SH coefficients must be finite");
        }
    }
    for (const LpvGeometryVoxel& voxel : geometry) {
        if (!finite(voxel.blockingPotential)) {
            throw std::invalid_argument(
                "LPV geometry SH coefficients must be finite");
        }
    }
}

std::array<glm::vec3, 4> side_directions(const glm::vec3& mainDirection)
{
    if (std::abs(mainDirection.x) > 0.5f) {
        return {
            glm::vec3(0.f, 1.f, 0.f),
            glm::vec3(0.f, -1.f, 0.f),
            glm::vec3(0.f, 0.f, 1.f),
            glm::vec3(0.f, 0.f, -1.f)
        };
    }
    if (std::abs(mainDirection.y) > 0.5f) {
        return {
            glm::vec3(1.f, 0.f, 0.f),
            glm::vec3(-1.f, 0.f, 0.f),
            glm::vec3(0.f, 0.f, 1.f),
            glm::vec3(0.f, 0.f, -1.f)
        };
    }
    return {
        glm::vec3(1.f, 0.f, 0.f),
        glm::vec3(-1.f, 0.f, 0.f),
        glm::vec3(0.f, 1.f, 0.f),
        glm::vec3(0.f, -1.f, 0.f)
    };
}

glm::vec4 sample_geometry_volume(
    const LpvGrid& grid,
    const LpvGeometryVolume& geometry,
    const glm::vec3& cellPosition)
{
    if (geometry.empty()) {
        return glm::vec4(0.f);
    }

    const glm::ivec3 baseCell(glm::floor(cellPosition));
    const glm::vec3 fraction = cellPosition - glm::vec3(baseCell);
    glm::vec4 result(0.f);
    for (int z = 0; z <= 1; ++z) {
        for (int y = 0; y <= 1; ++y) {
            for (int x = 0; x <= 1; ++x) {
                const glm::ivec3 offset(x, y, z);
                const glm::vec3 cornerWeight = glm::mix(
                    glm::vec3(1.f) - fraction,
                    fraction,
                    glm::vec3(offset));
                const float weight =
                    cornerWeight.x * cornerWeight.y * cornerWeight.z;
                if (weight <= 0.f) {
                    continue;
                }

                const glm::ivec3 sampleCell = baseCell + offset;
                if (sampleCell.x < 0 || sampleCell.y < 0 || sampleCell.z < 0
                    || sampleCell.x >= static_cast<int>(grid.dimensions.x)
                    || sampleCell.y >= static_cast<int>(grid.dimensions.y)
                    || sampleCell.z >= static_cast<int>(grid.dimensions.z)) {
                    continue;
                }
                result += geometry[linear_cell_index(
                    grid, glm::uvec3(sampleCell))].blockingPotential * weight;
            }
        }
    }
    return result;
}

float geometry_visibility(
    const LpvGrid& grid,
    const LpvGeometryVolume& geometry,
    const glm::ivec3& sourceCell,
    const glm::vec3& evaluationDirection,
    float occlusionStrength,
    bool applyGeometryOcclusion)
{
    if (!applyGeometryOcclusion
        || geometry.empty()
        || occlusionStrength == 0.f) {
        return 1.f;
    }

    const glm::vec4 blockingPotential = sample_geometry_volume(
        grid,
        geometry,
        glm::vec3(sourceCell) + evaluationDirection * 0.5f);
    const float occlusion = std::clamp(
        glm::dot(
            blockingPotential,
            sh_basis_l1(-evaluationDirection))
            * occlusionStrength,
        0.f,
        1.f);
    return 1.f - occlusion;
}

void propagate_face(
    RgbShL1& destination,
    const RgbShL1& source,
    const glm::vec3& evaluationDirection,
    const glm::vec3& outputDirection,
    float weight)
{
    const glm::vec3 incoming =
        glm::max(evaluate_sh_l1(source, evaluationDirection), glm::vec3(0.f));
    add_assign(destination,
        project_clamped_cosine_lobe(outputDirection, incoming * weight));
}

glm::vec3 choose_light_up(const glm::vec3& directionToLight)
{
    const glm::vec3 lightForward = -directionToLight;
    return std::abs(glm::dot(
               lightForward, glm::vec3(0.f, 1.f, 0.f))) > 0.95f
        ? glm::vec3(0.f, 0.f, 1.f)
        : glm::vec3(0.f, 1.f, 0.f);
}

std::array<glm::vec3, 8> grid_corners(const LpvGrid& grid)
{
    const glm::vec3 maximum = grid.maximum();
    std::array<glm::vec3, 8> corners{};
    std::size_t index = 0;
    for (float z : { grid.minimum.z, maximum.z }) {
        for (float y : { grid.minimum.y, maximum.y }) {
            for (float x : { grid.minimum.x, maximum.x }) {
                corners[index++] = glm::vec3(x, y, z);
            }
        }
    }
    return corners;
}

} // namespace

glm::vec3 LpvGrid::maximum() const
{
    return minimum + glm::vec3(dimensions) * cellSize;
}

std::size_t LpvGrid::voxel_count() const
{
    return checked_voxel_count(dimensions);
}

LpvGrid fit_lpv_grid(
    const glm::vec3& sceneMinimum,
    const glm::vec3& sceneMaximum,
    const glm::uvec3& dimensions,
    std::uint32_t borderCells)
{
    if (!finite(sceneMinimum) || !finite(sceneMaximum)) {
        throw std::invalid_argument("LPV scene bounds must be finite");
    }
    const glm::vec3 sceneExtent = sceneMaximum - sceneMinimum;
    if (sceneExtent.x <= 0.f
        || sceneExtent.y <= 0.f
        || sceneExtent.z <= 0.f) {
        throw std::invalid_argument(
            "LPV scene maximum must be greater than its minimum");
    }
    checked_voxel_count(dimensions);

    const std::uint64_t borderWidth =
        static_cast<std::uint64_t>(borderCells) * 2u;
    if (borderWidth >= dimensions.x
        || borderWidth >= dimensions.y
        || borderWidth >= dimensions.z) {
        throw std::invalid_argument(
            "LPV border must leave at least one interior cell per axis");
    }

    const glm::uvec3 interiorDimensions(
        dimensions.x - static_cast<std::uint32_t>(borderWidth),
        dimensions.y - static_cast<std::uint32_t>(borderWidth),
        dimensions.z - static_cast<std::uint32_t>(borderWidth));
    const glm::vec3 requiredCellSizes =
        sceneExtent / glm::vec3(interiorDimensions);
    const float cellSize = std::max({
        requiredCellSizes.x,
        requiredCellSizes.y,
        requiredCellSizes.z
    });
    if (!finite(cellSize) || cellSize <= 0.f) {
        throw std::invalid_argument(
            "LPV fitting produced an invalid cell size");
    }

    const glm::vec3 sceneCenter =
        sceneMinimum + sceneExtent * 0.5f;
    const glm::vec3 volumeExtent =
        glm::vec3(dimensions) * cellSize;
    LpvGrid result{
        .minimum = sceneCenter - volumeExtent * 0.5f,
        .dimensions = dimensions,
        .cellSize = cellSize
    };
    validate_grid(result);
    return result;
}

glm::vec3 world_to_grid_position(
    const LpvGrid& grid, const glm::vec3& worldPosition)
{
    validate_grid(grid);
    if (!finite(worldPosition)) {
        throw std::invalid_argument("LPV world position must be finite");
    }
    return (worldPosition - grid.minimum) / grid.cellSize;
}

glm::vec3 world_to_texture_uv(
    const LpvGrid& grid, const glm::vec3& worldPosition)
{
    return world_to_grid_position(grid, worldPosition)
        / glm::vec3(grid.dimensions);
}

std::optional<glm::uvec3> world_to_cell(
    const LpvGrid& grid, const glm::vec3& worldPosition)
{
    const glm::vec3 gridPosition =
        world_to_grid_position(grid, worldPosition);
    const glm::vec3 maximum = grid.maximum();
    if (worldPosition.x < grid.minimum.x
        || worldPosition.y < grid.minimum.y
        || worldPosition.z < grid.minimum.z
        || worldPosition.x >= maximum.x
        || worldPosition.y >= maximum.y
        || worldPosition.z >= maximum.z) {
        return std::nullopt;
    }

    const auto index = [](float coordinate, std::uint32_t dimension) {
        const auto floored =
            static_cast<std::uint64_t>(std::floor(coordinate));
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(floored, dimension - 1u));
    };
    return glm::uvec3(
        index(gridPosition.x, grid.dimensions.x),
        index(gridPosition.y, grid.dimensions.y),
        index(gridPosition.z, grid.dimensions.z));
}

glm::vec3 cell_center_world(
    const LpvGrid& grid, const glm::uvec3& cell)
{
    validate_cell(grid, cell);
    return grid.minimum
        + (glm::vec3(cell) + glm::vec3(0.5f)) * grid.cellSize;
}

std::size_t linear_cell_index(
    const LpvGrid& grid, const glm::uvec3& cell)
{
    validate_cell(grid, cell);
    return static_cast<std::size_t>(cell.x)
        + static_cast<std::size_t>(grid.dimensions.x)
            * (static_cast<std::size_t>(cell.y)
                + static_cast<std::size_t>(grid.dimensions.y)
                    * static_cast<std::size_t>(cell.z));
}

glm::vec4 sh_basis_l1(const glm::vec3& direction)
{
    const glm::vec3 unitDirection = normalized_direction(direction);
    return glm::vec4(
        kShL0,
        kShL1 * unitDirection.x,
        kShL1 * unitDirection.y,
        kShL1 * unitDirection.z);
}

glm::vec4 project_clamped_cosine_lobe(
    const glm::vec3& direction)
{
    const glm::vec3 unitDirection = normalized_direction(direction);
    return glm::vec4(
        kCosineLobeL0,
        kCosineLobeL1 * unitDirection.x,
        kCosineLobeL1 * unitDirection.y,
        kCosineLobeL1 * unitDirection.z);
}

float evaluate_sh_l1(
    const glm::vec4& coefficients, const glm::vec3& direction)
{
    if (!finite(coefficients)) {
        throw std::invalid_argument("SH coefficients must be finite");
    }
    return glm::dot(coefficients, sh_basis_l1(direction));
}

RgbShL1 project_clamped_cosine_lobe(
    const glm::vec3& direction, const glm::vec3& radiance)
{
    if (!finite(radiance)) {
        throw std::invalid_argument("SH radiance must be finite");
    }
    const glm::vec4 lobe = project_clamped_cosine_lobe(direction);
    return {
        .red = lobe * radiance.r,
        .green = lobe * radiance.g,
        .blue = lobe * radiance.b
    };
}

glm::vec3 evaluate_sh_l1(
    const RgbShL1& coefficients, const glm::vec3& direction)
{
    if (!finite(coefficients)) {
        throw std::invalid_argument("RGB SH coefficients must be finite");
    }
    const glm::vec4 basis = sh_basis_l1(direction);
    return glm::vec3(
        glm::dot(coefficients.red, basis),
        glm::dot(coefficients.green, basis),
        glm::dot(coefficients.blue, basis));
}

glm::vec3 evaluate_irradiance_l1(
    const RgbShL1& coefficients, const glm::vec3& surfaceNormal)
{
    if (!finite(coefficients)) {
        throw std::invalid_argument("RGB SH coefficients must be finite");
    }
    const glm::vec4 cosineLobe =
        project_clamped_cosine_lobe(-surfaceNormal);
    return glm::max(
        glm::vec3(
            glm::dot(coefficients.red, cosineLobe),
            glm::dot(coefficients.green, cosineLobe),
            glm::dot(coefficients.blue, cosineLobe)),
        glm::vec3(0.f));
}

LpvShVolume propagate_lpv_once_reference(
    const LpvGrid& grid,
    const LpvShVolume& source,
    const LpvGeometryVolume& geometry,
    const LpvPropagationSettings& settings,
    bool applyGeometryOcclusion)
{
    validate_volume(grid, source, geometry, settings);
    LpvShVolume destination(grid.voxel_count());
    if (settings.propagationFactor == 0.f) {
        return destination;
    }

    constexpr std::array<glm::ivec3, 6> neighborOffsets{
        glm::ivec3(-1, 0, 0),
        glm::ivec3(1, 0, 0),
        glm::ivec3(0, -1, 0),
        glm::ivec3(0, 1, 0),
        glm::ivec3(0, 0, -1),
        glm::ivec3(0, 0, 1)
    };
    constexpr float directWeight =
        kDirectFaceSolidAngle / kPi;
    constexpr float sideWeight =
        kSideFaceSolidAngle / kPi;

    for (std::uint32_t z = 0; z < grid.dimensions.z; ++z) {
        for (std::uint32_t y = 0; y < grid.dimensions.y; ++y) {
            for (std::uint32_t x = 0; x < grid.dimensions.x; ++x) {
                const glm::uvec3 destinationCell(x, y, z);
                const std::size_t destinationIndex =
                    linear_cell_index(grid, destinationCell);
                RgbShL1 gathered{};

                for (const glm::ivec3& neighborOffset : neighborOffsets) {
                    const glm::ivec3 sourceCell =
                        glm::ivec3(destinationCell) + neighborOffset;
                    if (sourceCell.x < 0 || sourceCell.y < 0 || sourceCell.z < 0
                        || sourceCell.x
                            >= static_cast<int>(grid.dimensions.x)
                        || sourceCell.y
                            >= static_cast<int>(grid.dimensions.y)
                        || sourceCell.z
                            >= static_cast<int>(grid.dimensions.z)) {
                        continue;
                    }

                    const std::size_t sourceIndex =
                        linear_cell_index(grid, glm::uvec3(sourceCell));
                    const glm::vec3 sourceToDestination =
                        -glm::vec3(neighborOffset);
                    const float directVisibility = geometry_visibility(
                        grid,
                        geometry,
                        sourceCell,
                        sourceToDestination,
                        settings.geometryOcclusion,
                        applyGeometryOcclusion);
                    if (directVisibility > 0.f) {
                        propagate_face(
                            gathered,
                            source[sourceIndex],
                            sourceToDestination,
                            sourceToDestination,
                            directWeight
                                * settings.propagationFactor
                                * directVisibility);
                    }

                    for (const glm::vec3& side :
                        side_directions(sourceToDestination)) {
                        const glm::vec3 evaluationDirection =
                            glm::normalize(
                                2.f * sourceToDestination + side);
                        const float sideVisibility = geometry_visibility(
                            grid,
                            geometry,
                            sourceCell,
                            evaluationDirection,
                            settings.geometryOcclusion,
                            applyGeometryOcclusion);
                        if (sideVisibility > 0.f) {
                            propagate_face(
                                gathered,
                                source[sourceIndex],
                                evaluationDirection,
                                side,
                                sideWeight
                                    * settings.propagationFactor
                                    * sideVisibility);
                        }
                    }
                }
                destination[destinationIndex] = gathered;
            }
        }
    }
    return destination;
}

LpvPropagationResult propagate_lpv_reference(
    const LpvGrid& grid,
    const LpvShVolume& injected,
    const LpvGeometryVolume& geometry,
    std::uint32_t iterationCount,
    const LpvPropagationSettings& settings)
{
    validate_volume(grid, injected, geometry, settings);
    LpvPropagationResult result{
        .lastIteration = injected,
        .accumulated = LpvShVolume(grid.voxel_count())
    };

    for (std::uint32_t iteration = 0;
         iteration < iterationCount;
        ++iteration) {
        LpvShVolume next = propagate_lpv_once_reference(
            grid,
            result.lastIteration,
            geometry,
            settings,
            iteration != 0u);
        for (std::size_t index = 0;
             index < result.accumulated.size();
             ++index) {
            add_assign(result.accumulated[index], next[index]);
            if (!finite(result.accumulated[index])) {
                throw std::overflow_error(
                    "LPV propagation produced non-finite coefficients");
            }
        }
        result.lastIteration = std::move(next);
    }
    return result;
}

DirectionalRsmCamera fit_directional_rsm_camera(
    const LpvGrid& grid,
    const glm::vec3& directionToLight,
    const DirectionalRsmConfig& config)
{
    validate_grid(grid);
    if (config.resolution < 2u) {
        throw std::invalid_argument(
            "RSM resolution must be at least two");
    }
    if (!finite(config.depthPaddingCells)
        || config.depthPaddingCells < 0.f) {
        throw std::invalid_argument(
            "RSM depth padding must be finite and non-negative");
    }
    const glm::vec3 lightDirection =
        normalized_direction(directionToLight);

    const glm::vec3 volumeExtent =
        glm::vec3(grid.dimensions) * grid.cellSize;
    const glm::vec3 center =
        grid.minimum + volumeExtent * 0.5f;
    const float radius = glm::length(volumeExtent) * 0.5f;
    if (!finite(radius) || radius <= kMinimumLength) {
        throw std::invalid_argument(
            "LPV grid cannot define an RSM camera extent");
    }

    DirectionalRsmCamera result;
    result.directionToLight = lightDirection;
    result.halfExtent =
        radius
        / (1.f - 1.f / static_cast<float>(config.resolution));
    result.worldUnitsPerTexel =
        2.f * result.halfExtent
        / static_cast<float>(config.resolution);

    const glm::vec3 up = choose_light_up(lightDirection);
    const glm::mat4 lightBasis =
        glm::lookAtRH(glm::vec3(0.f), -lightDirection, up);
    const glm::vec3 centerInLightSpace =
        glm::vec3(lightBasis * glm::vec4(center, 1.f));
    result.snappedCenterLightSpace =
        glm::round(
            glm::vec2(centerInLightSpace)
            / result.worldUnitsPerTexel)
        * result.worldUnitsPerTexel;

    const glm::vec3 lightSpaceCorrection(
        result.snappedCenterLightSpace.x - centerInLightSpace.x,
        result.snappedCenterLightSpace.y - centerInLightSpace.y,
        0.f);
    const glm::vec3 snappedCenter =
        center
        + glm::transpose(glm::mat3(lightBasis))
            * lightSpaceCorrection;

    const float depthPadding =
        config.depthPaddingCells * grid.cellSize;
    const float depthSafety =
        std::max(0.001f, result.halfExtent * 0.0001f);
    const float eyeDistance =
        radius + depthPadding + depthSafety;
    result.view = glm::lookAtRH(
        snappedCenter + lightDirection * eyeDistance,
        snappedCenter,
        up);

    float nearestDistance = std::numeric_limits<float>::max();
    float farthestDistance = std::numeric_limits<float>::lowest();
    for (const glm::vec3& corner : grid_corners(grid)) {
        const float distance =
            -(result.view * glm::vec4(corner, 1.f)).z;
        nearestDistance = std::min(nearestDistance, distance);
        farthestDistance = std::max(farthestDistance, distance);
    }
    result.nearPlaneDistance =
        std::max(depthSafety, nearestDistance - depthPadding);
    result.farPlaneDistance =
        std::max(
            result.nearPlaneDistance + depthSafety,
            farthestDistance + depthPadding);

    result.projection = glm::orthoRH_ZO(
        -result.halfExtent,
        result.halfExtent,
        -result.halfExtent,
        result.halfExtent,
        result.farPlaneDistance,
        result.nearPlaneDistance);
    if (config.flipProjectionY) {
        result.projection[1][1] *= -1.f;
    }
    result.viewProjection = result.projection * result.view;
    const float determinant = glm::determinant(result.viewProjection);
    if (!finite(result.viewProjection)
        || !finite(determinant)
        || determinant == 0.f) {
        throw std::runtime_error(
            "RSM fitting produced a non-invertible matrix");
    }
    result.inverseViewProjection =
        glm::inverse(result.viewProjection);
    if (!finite(result.inverseViewProjection)) {
        throw std::runtime_error(
            "RSM fitting produced a non-finite inverse matrix");
    }
    return result;
}

} // namespace vkrenderer::gi
