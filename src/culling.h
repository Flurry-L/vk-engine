#pragma once

#include <array>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

struct Bounds {
    glm::vec3 center{ 0.f };
    glm::vec3 extents{ 0.f };

    static Bounds from_min_max(const glm::vec3& minimum, const glm::vec3& maximum);
    [[nodiscard]] Bounds transformed(const glm::mat4& transform) const;
};

// Six normalized clip planes extracted for Vulkan's x/y [-w,w], z [0,w]
// clip volume. The same extraction works for conventional and reversed Z.
class Frustum {
public:
    explicit Frustum(const glm::mat4& viewProjection);

    [[nodiscard]] bool intersects(const Bounds& bounds) const;

private:
    std::array<glm::vec4, 6> _planes;
};
