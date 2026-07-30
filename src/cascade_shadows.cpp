#include "cascade_shadows.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace vkrenderer::shadows {
namespace {

constexpr float kMinimumLength = 1.0e-5f;
constexpr double kExtentQuantization = 16.0;

bool finite(float value)
{
    return std::isfinite(value);
}

bool finite(const glm::mat4& matrix)
{
    const float* values = glm::value_ptr(matrix);
    return std::all_of(values, values + 16, [](float value) {
        return finite(value);
    });
}

void validate_depth_interval(float nearDepth, float farDepth)
{
    if (!finite(nearDepth) || !finite(farDepth)
        || nearDepth <= 0.f || farDepth <= nearDepth) {
        throw std::invalid_argument(
            "cascade depths must be finite, positive, and ordered");
    }
}

void validate_config(const CascadeShadowConfig& config)
{
    validate_depth_interval(config.cameraNear, config.cameraFar);
    if (!finite(config.splitLambda)
        || config.splitLambda < 0.f || config.splitLambda > 1.f) {
        throw std::invalid_argument("cascade split lambda must be in [0, 1]");
    }
    if (config.shadowMapResolution < 2) {
        throw std::invalid_argument("cascade shadow-map resolution must be at least 2");
    }
    if (!finite(config.transitionFraction)
        || config.transitionFraction < 0.f
        || config.transitionFraction > 0.5f) {
        throw std::invalid_argument(
            "cascade transition fraction must be in [0, 0.5]");
    }
    if (!finite(config.depthPadding) || config.depthPadding < 0.f) {
        throw std::invalid_argument("cascade depth padding must be finite and non-negative");
    }
}

float view_depth_to_ndc(const glm::mat4& projection, float depth)
{
    const glm::vec4 clip = projection * glm::vec4(0.f, 0.f, -depth, 1.f);
    if (!finite(clip.w) || std::abs(clip.w) <= kMinimumLength) {
        throw std::invalid_argument("camera projection cannot map the requested view depth");
    }
    const float ndcDepth = clip.z / clip.w;
    if (!finite(ndcDepth)) {
        throw std::invalid_argument("camera projection produced a non-finite NDC depth");
    }
    return ndcDepth;
}

glm::vec3 unproject(
    const glm::mat4& inverseViewProjection, float x, float y, float z)
{
    const glm::vec4 homogeneous =
        inverseViewProjection * glm::vec4(x, y, z, 1.f);
    if (!finite(homogeneous.w) || std::abs(homogeneous.w) <= kMinimumLength) {
        throw std::invalid_argument("inverse view-projection cannot reconstruct a frustum corner");
    }
    const glm::vec3 result = glm::vec3(homogeneous) / homogeneous.w;
    if (!finite(result.x) || !finite(result.y) || !finite(result.z)) {
        throw std::invalid_argument("frustum reconstruction produced a non-finite corner");
    }
    return result;
}

glm::vec3 choose_light_up(const glm::vec3& directionToLight)
{
    const glm::vec3 lightForward = -directionToLight;
    return std::abs(glm::dot(lightForward, glm::vec3(0.f, 1.f, 0.f))) > 0.95f
        ? glm::vec3(0.f, 0.f, 1.f)
        : glm::vec3(0.f, 1.f, 0.f);
}

float stable_half_extent(
    const std::array<glm::vec3, 8>& corners,
    const glm::vec3& center,
    std::uint32_t resolution)
{
    float radius = 0.f;
    for (const glm::vec3& corner : corners) {
        radius = std::max(radius, glm::length(corner - center));
    }
    if (!finite(radius) || radius <= kMinimumLength) {
        throw std::invalid_argument("camera frustum slice has no finite extent");
    }

    // The sphere makes the XY extent invariant under camera rotation. Reserve
    // half a texel per axis before snapping the center, then quantize upward to
    // 1/16 world unit to prevent tiny floating-point changes from resizing it.
    const double conservativeRadius =
        static_cast<double>(radius)
        / (1.0 - 1.0 / static_cast<double>(resolution));
    return static_cast<float>(
        std::ceil(conservativeRadius * kExtentQuantization)
        / kExtentQuantization);
}

CascadeShadow build_one_cascade(
    const std::array<glm::vec3, 8>& corners,
    float nearDepth,
    float splitDepth,
    const glm::vec3& directionToLight,
    const CascadeShadowConfig& config)
{
    CascadeShadow cascade;
    cascade.frustumCornersWorld = corners;
    cascade.nearDepth = nearDepth;
    cascade.splitDepth = splitDepth;

    glm::vec3 center(0.f);
    for (const glm::vec3& corner : corners) {
        center += corner;
    }
    center /= static_cast<float>(corners.size());

    cascade.halfExtent =
        stable_half_extent(corners, center, config.shadowMapResolution);
    cascade.worldUnitsPerTexel =
        (2.f * cascade.halfExtent)
        / static_cast<float>(config.shadowMapResolution);

    const glm::vec3 up = choose_light_up(directionToLight);

    // A rotation-only, world-anchored light basis is used for snapping. If the
    // frustum moves by less than one texel, its snapped world-space center and
    // therefore its light view-projection remain unchanged.
    const glm::mat4 lightBasis =
        glm::lookAtRH(glm::vec3(0.f), -directionToLight, up);
    const glm::vec3 centerInLightSpace =
        glm::vec3(lightBasis * glm::vec4(center, 1.f));
    cascade.snappedCenterLightSpace = glm::round(
        glm::vec2(centerInLightSpace) / cascade.worldUnitsPerTexel)
        * cascade.worldUnitsPerTexel;

    const glm::vec3 lightSpaceCorrection(
        cascade.snappedCenterLightSpace.x - centerInLightSpace.x,
        cascade.snappedCenterLightSpace.y - centerInLightSpace.y,
        0.f);
    const glm::mat3 lightToWorld = glm::transpose(glm::mat3(lightBasis));
    const glm::vec3 snappedWorldCenter =
        center + lightToWorld * lightSpaceCorrection;

    const float depthSafety = std::max(0.001f, cascade.halfExtent * 0.0001f);
    const float eyeDistance =
        cascade.halfExtent + config.depthPadding + depthSafety;
    cascade.view = glm::lookAtRH(
        snappedWorldCenter + directionToLight * eyeDistance,
        snappedWorldCenter,
        up);

    float nearestDistance = std::numeric_limits<float>::max();
    float farthestDistance = std::numeric_limits<float>::lowest();
    for (const glm::vec3& corner : corners) {
        const float distance =
            -(cascade.view * glm::vec4(corner, 1.f)).z;
        nearestDistance = std::min(nearestDistance, distance);
        farthestDistance = std::max(farthestDistance, distance);
    }

    cascade.nearPlaneDistance =
        std::max(depthSafety, nearestDistance - config.depthPadding);
    cascade.farPlaneDistance =
        std::max(cascade.nearPlaneDistance + depthSafety,
            farthestDistance + config.depthPadding);
    cascade.projection = reversed_z_orthographic(
        cascade.halfExtent,
        cascade.nearPlaneDistance,
        cascade.farPlaneDistance,
        config.flipProjectionY);
    cascade.viewProjection = cascade.projection * cascade.view;
    return cascade;
}

} // namespace

std::array<float, kCascadeCount> practical_split_depths(
    float nearDepth, float farDepth, float lambda)
{
    validate_depth_interval(nearDepth, farDepth);
    if (!finite(lambda) || lambda < 0.f || lambda > 1.f) {
        throw std::invalid_argument("cascade split lambda must be in [0, 1]");
    }

    std::array<float, kCascadeCount> splits{};
    for (std::size_t cascade = 0; cascade < kCascadeCount; ++cascade) {
        const float fraction =
            static_cast<float>(cascade + 1) / static_cast<float>(kCascadeCount);
        const float logarithmic =
            nearDepth * std::pow(farDepth / nearDepth, fraction);
        const float uniform = nearDepth + (farDepth - nearDepth) * fraction;
        splits[cascade] =
            lambda * logarithmic + (1.f - lambda) * uniform;
    }

    // Avoid accumulating arithmetic error at the last boundary.
    splits.back() = farDepth;
    return splits;
}

std::array<glm::vec3, 8> frustum_slice_corners(
    const glm::mat4& inverseViewProjection,
    const glm::mat4& projection,
    float nearDepth,
    float farDepth)
{
    validate_depth_interval(nearDepth, farDepth);
    if (!finite(inverseViewProjection) || !finite(projection)) {
        throw std::invalid_argument("frustum matrices must be finite");
    }

    const std::array<float, 2> ndcDepths{
        view_depth_to_ndc(projection, nearDepth),
        view_depth_to_ndc(projection, farDepth)
    };

    std::array<glm::vec3, 8> corners{};
    std::size_t index = 0;
    for (float ndcDepth : ndcDepths) {
        for (float y : { -1.f, 1.f }) {
            for (float x : { -1.f, 1.f }) {
                corners[index++] =
                    unproject(inverseViewProjection, x, y, ndcDepth);
            }
        }
    }
    return corners;
}

glm::mat4 reversed_z_orthographic(
    float halfExtent,
    float nearDistance,
    float farDistance,
    bool flipProjectionY)
{
    if (!finite(halfExtent) || halfExtent <= 0.f) {
        throw std::invalid_argument("orthographic half extent must be finite and positive");
    }
    validate_depth_interval(nearDistance, farDistance);

    // Explicit RH_ZO avoids depending on whether this translation unit was
    // compiled with GLM_FORCE_DEPTH_ZERO_TO_ONE. Swapping near/far implements
    // reversed Z: physical near -> 1, physical far -> 0.
    glm::mat4 projection = glm::orthoRH_ZO(
        -halfExtent, halfExtent,
        -halfExtent, halfExtent,
        farDistance, nearDistance);
    if (flipProjectionY) {
        projection[1][1] *= -1.f;
    }
    return projection;
}

CascadeShadowSet build_cascade_shadows(
    const glm::mat4& cameraView,
    const glm::mat4& cameraProjection,
    const glm::vec3& directionToLight,
    const CascadeShadowConfig& config)
{
    if (!finite(cameraView) || !finite(cameraProjection)) {
        throw std::invalid_argument("camera matrices must be finite");
    }
    const glm::mat4 viewProjection = cameraProjection * cameraView;
    const float determinant = glm::determinant(viewProjection);
    if (!finite(determinant) || std::abs(determinant) <= kMinimumLength) {
        throw std::invalid_argument("camera view-projection must be invertible");
    }
    return build_cascade_shadows_from_inverse_view_projection(
        glm::inverse(viewProjection),
        cameraProjection,
        directionToLight,
        config);
}

CascadeShadowSet build_cascade_shadows_from_inverse_view_projection(
    const glm::mat4& inverseViewProjection,
    const glm::mat4& cameraProjection,
    const glm::vec3& directionToLight,
    const CascadeShadowConfig& config)
{
    validate_config(config);
    if (!finite(inverseViewProjection) || !finite(cameraProjection)) {
        throw std::invalid_argument("camera matrices must be finite");
    }
    if (!finite(directionToLight.x)
        || !finite(directionToLight.y)
        || !finite(directionToLight.z)
        || glm::dot(directionToLight, directionToLight)
            <= kMinimumLength * kMinimumLength) {
        throw std::invalid_argument("direction to light must be finite and non-zero");
    }
    const glm::vec3 normalizedDirection = glm::normalize(directionToLight);

    CascadeShadowSet result;
    result.splitDepths = practical_split_depths(
        config.cameraNear, config.cameraFar, config.splitLambda);

    float logicalSliceNear = config.cameraNear;
    for (std::size_t index = 0; index < kCascadeCount; ++index) {
        const float sliceFar = result.splitDepths[index];
        const float sliceSpan = sliceFar - logicalSliceNear;
        result.transitionStartDepths[index] =
            index + 1 < kCascadeCount
            ? sliceFar - config.transitionFraction * sliceSpan
            : sliceFar;

        // Cascade i overlaps the transition at the end of cascade i - 1.
        // Without this expanded near plane, shader-side cross-fading would
        // sample cascade i outside the volume it was fitted to cover.
        const float fittedSliceNear =
            index == 0
            ? logicalSliceNear
            : result.transitionStartDepths[index - 1];
        const auto corners = frustum_slice_corners(
            inverseViewProjection, cameraProjection, fittedSliceNear, sliceFar);
        result.cascades[index] = build_one_cascade(
            corners,
            fittedSliceNear,
            sliceFar,
            normalizedDirection,
            config);
        logicalSliceNear = sliceFar;
    }
    return result;
}

} // namespace vkrenderer::shadows
