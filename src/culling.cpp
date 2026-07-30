#include "culling.h"

#include <cmath>

Bounds Bounds::from_min_max(const glm::vec3& minimum, const glm::vec3& maximum)
{
    return Bounds{
        .center = (minimum + maximum) * 0.5f,
        .extents = glm::max((maximum - minimum) * 0.5f, glm::vec3(0.f))
    };
}

Bounds Bounds::transformed(const glm::mat4& transform) const
{
    Bounds result;
    result.center = glm::vec3(transform * glm::vec4(center, 1.f));

    // The world AABB of an affine transformed AABB is abs(M3x3) * extents.
    for (int axis = 0; axis < 3; ++axis) {
        result.extents[axis] =
            std::abs(transform[0][axis]) * extents.x
            + std::abs(transform[1][axis]) * extents.y
            + std::abs(transform[2][axis]) * extents.z;
    }
    return result;
}

Frustum::Frustum(const glm::mat4& viewProjection)
{
    const auto row = [&](int index) {
        return glm::vec4(
            viewProjection[0][index],
            viewProjection[1][index],
            viewProjection[2][index],
            viewProjection[3][index]);
    };

    const glm::vec4 row0 = row(0);
    const glm::vec4 row1 = row(1);
    const glm::vec4 row2 = row(2);
    const glm::vec4 row3 = row(3);
    _planes = {
        row3 + row0, // left
        row3 - row0, // right
        row3 + row1, // bottom
        row3 - row1, // top
        row2,        // z >= 0
        row3 - row2  // z <= w
    };

    for (auto& plane : _planes) {
        const float length = glm::length(glm::vec3(plane));
        if (length > 0.000001f) {
            plane /= length;
        }
    }
}

bool Frustum::intersects(const Bounds& bounds) const
{
    for (const glm::vec4& plane : _planes) {
        const glm::vec3 normal(plane);
        const float projectedRadius = glm::dot(glm::abs(normal), bounds.extents);
        const float signedDistance = glm::dot(normal, bounds.center) + plane.w;
        if (signedDistance + projectedRadius < 0.f) {
            return false;
        }
    }
    return true;
}
