#include "cascade_shadows.h"

#include <cmath>
#include <cstdlib>
#include <iostream>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace {

using namespace vkrenderer::shadows;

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

bool matrix_finite(const glm::mat4& matrix)
{
    const float* values = glm::value_ptr(matrix);
    for (int index = 0; index < 16; ++index) {
        if (!std::isfinite(values[index])) {
            return false;
        }
    }
    return true;
}

glm::vec3 average_corners(const std::array<glm::vec3, 8>& corners)
{
    glm::vec3 center(0.f);
    for (const glm::vec3& corner : corners) {
        center += corner;
    }
    return center / static_cast<float>(corners.size());
}

void test_practical_splits()
{
    constexpr float nearDepth = 0.1f;
    constexpr float farDepth = 300.f;
    const auto practical = practical_split_depths(nearDepth, farDepth, 0.7f);
    require(practical[0] > nearDepth, "first practical split follows camera near");
    require(practical[0] < practical[1] && practical[1] < practical[2],
        "practical splits are strictly monotonic");
    require(close(practical.back(), farDepth), "last practical split equals camera far");

    const auto uniform = practical_split_depths(nearDepth, farDepth, 0.f);
    require(close(uniform[0], nearDepth + (farDepth - nearDepth) / 3.f),
        "lambda zero selects uniform split");

    const auto logarithmic = practical_split_depths(nearDepth, farDepth, 1.f);
    require(close(logarithmic[0],
        nearDepth * std::pow(farDepth / nearDepth, 1.f / 3.f)),
        "lambda one selects logarithmic split");
}

void test_reversed_z_orthographic()
{
    constexpr float nearDistance = 2.f;
    constexpr float farDistance = 50.f;
    const glm::mat4 projection =
        reversed_z_orthographic(10.f, nearDistance, farDistance, true);
    const glm::vec4 nearClip =
        projection * glm::vec4(0.f, 0.f, -nearDistance, 1.f);
    const glm::vec4 farClip =
        projection * glm::vec4(0.f, 0.f, -farDistance, 1.f);
    require(close(nearClip.z / nearClip.w, 1.f),
        "reversed-Z orthographic near plane maps to one");
    require(close(farClip.z / farClip.w, 0.f),
        "reversed-Z orthographic far plane maps to zero");
}

void test_corners_and_clip_containment()
{
    constexpr float nearDepth = 0.2f;
    constexpr float farDepth = 150.f;
    const glm::vec3 cameraPosition(7.f, 3.f, 11.f);
    const glm::mat4 view = glm::lookAtRH(
        cameraPosition, glm::vec3(0.f, 1.f, -5.f), glm::vec3(0.f, 1.f, 0.f));

    // Explicit RH_ZO matches the renderer's GLM_FORCE_DEPTH_ZERO_TO_ONE build
    // definition. Swapped physical planes produce its reversed-Z camera.
    glm::mat4 projection = glm::perspectiveRH_ZO(
        glm::radians(67.f), 16.f / 9.f, farDepth, nearDepth);
    projection[1][1] *= -1.f;

    CascadeShadowConfig config;
    config.cameraNear = nearDepth;
    config.cameraFar = farDepth;
    config.splitLambda = 0.65f;
    config.shadowMapResolution = 2048;
    config.depthPadding = 20.f;

    const glm::vec3 directionToLight =
        glm::normalize(glm::vec3(-0.4f, 0.85f, 0.3f));
    const CascadeShadowSet shadows =
        build_cascade_shadows(view, projection, directionToLight, config);

    for (std::size_t index = 0; index < kCascadeCount; ++index) {
        const CascadeShadow& cascade = shadows.cascades[index];
        require(matrix_finite(cascade.viewProjection),
            "cascade view-projection is finite");
        require(cascade.worldUnitsPerTexel > 0.f
                && std::isfinite(cascade.worldUnitsPerTexel),
            "cascade world-units-per-texel is finite and positive");
        require(cascade.nearDepth < cascade.splitDepth,
            "cascade positive view-depth interval is ordered");
        if (index + 1 < kCascadeCount) {
            require(shadows.transitionStartDepths[index]
                    < shadows.splitDepths[index],
                "cascade transition starts before its split");
            require(close(
                    shadows.cascades[index + 1].nearDepth,
                    shadows.transitionStartDepths[index],
                    0.0001f),
                "next cascade covers the complete transition interval");
        }

        for (std::size_t cornerIndex = 0; cornerIndex < 8; ++cornerIndex) {
            const glm::vec3& corner = cascade.frustumCornersWorld[cornerIndex];
            const glm::vec4 cameraSpace = view * glm::vec4(corner, 1.f);
            const float expectedDepth =
                cornerIndex < 4 ? cascade.nearDepth : cascade.splitDepth;
            require(close(-cameraSpace.z, expectedDepth, 0.003f),
                "reconstructed corner preserves requested positive view depth");

            const glm::vec4 clip =
                cascade.viewProjection * glm::vec4(corner, 1.f);
            require(std::abs(clip.w) > 0.00001f,
                "cascade corner has a valid clip W");
            const glm::vec3 ndc = glm::vec3(clip) / clip.w;
            constexpr float containmentTolerance = 0.0005f;
            require(ndc.x >= -1.f - containmentTolerance
                    && ndc.x <= 1.f + containmentTolerance,
                "cascade corner is inside shadow clip X");
            require(ndc.y >= -1.f - containmentTolerance
                    && ndc.y <= 1.f + containmentTolerance,
                "cascade corner is inside shadow clip Y");
            require(ndc.z >= -containmentTolerance
                    && ndc.z <= 1.f + containmentTolerance,
                "cascade corner is inside Vulkan shadow clip Z");
        }
    }
}

void test_texel_snapping_stability()
{
    constexpr float nearDepth = 0.1f;
    constexpr float farDepth = 100.f;
    const glm::vec3 cameraPosition(2.f, 4.f, 8.f);
    const glm::vec3 cameraTarget(2.f, 3.f, -5.f);
    const glm::mat4 view = glm::lookAtRH(
        cameraPosition, cameraTarget, glm::vec3(0.f, 1.f, 0.f));
    glm::mat4 projection = glm::perspectiveRH_ZO(
        glm::radians(60.f), 16.f / 10.f, farDepth, nearDepth);
    projection[1][1] *= -1.f;

    CascadeShadowConfig config;
    config.cameraNear = nearDepth;
    config.cameraFar = farDepth;
    config.splitLambda = 0.6f;
    config.shadowMapResolution = 1024;
    config.depthPadding = 12.f;

    const glm::vec3 directionToLight =
        glm::normalize(glm::vec3(0.35f, 0.9f, -0.2f));
    const CascadeShadowSet first =
        build_cascade_shadows(view, projection, directionToLight, config);

    for (const CascadeShadow& cascade : first.cascades) {
        const glm::vec2 texelCoordinate =
            cascade.snappedCenterLightSpace / cascade.worldUnitsPerTexel;
        require(close(texelCoordinate.x, std::round(texelCoordinate.x), 0.001f)
                && close(texelCoordinate.y, std::round(texelCoordinate.y), 0.001f),
            "light-space center is snapped to whole texels");
    }

    // Move the camera so cascade zero's unsnapped center lands 0.1 texel from
    // its existing snapped center. This remains within the same snap cell.
    const CascadeShadow& firstCascade = first.cascades[0];
    const glm::vec3 unsnappedCenter =
        average_corners(firstCascade.frustumCornersWorld);
    const glm::vec3 unsnappedCenterInView =
        glm::vec3(firstCascade.view * glm::vec4(unsnappedCenter, 1.f));
    const float shiftInLightX =
        -unsnappedCenterInView.x + firstCascade.worldUnitsPerTexel * 0.1f;
    const glm::vec3 lightRight(
        firstCascade.view[0][0],
        firstCascade.view[1][0],
        firstCascade.view[2][0]);
    const glm::vec3 cameraShift = lightRight * shiftInLightX;
    const glm::mat4 shiftedView = glm::lookAtRH(
        cameraPosition + cameraShift,
        cameraTarget + cameraShift,
        glm::vec3(0.f, 1.f, 0.f));
    const CascadeShadowSet shifted =
        build_cascade_shadows(
            shiftedView, projection, directionToLight, config);

    require(matrix_close(
        first.cascades[0].viewProjection,
        shifted.cascades[0].viewProjection,
        0.0002f),
        "sub-texel camera translation leaves cascade matrix stable");
    require(close(
        first.cascades[0].snappedCenterLightSpace.x,
        shifted.cascades[0].snappedCenterLightSpace.x,
        0.0002f),
        "sub-texel camera translation keeps snapped center");
}

} // namespace

int main()
{
    test_practical_splits();
    test_reversed_z_orthographic();
    test_corners_and_clip_containment();
    test_texel_snapping_stability();
    std::cout << "cascade shadow tests passed\n";
    return 0;
}
