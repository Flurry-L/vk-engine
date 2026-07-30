#include "culling.h"

#include <cmath>
#include <cstdlib>
#include <iostream>

#include <glm/gtc/matrix_transform.hpp>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}

bool close(float left, float right)
{
    return std::abs(left - right) < 0.0001f;
}
}

int main()
{
    const Bounds unit = Bounds::from_min_max(glm::vec3(-1.f), glm::vec3(1.f));
    const glm::mat4 transform =
        glm::translate(glm::mat4(1.f), glm::vec3(3.f, 4.f, 5.f))
        * glm::rotate(glm::mat4(1.f), glm::radians(90.f), glm::vec3(0.f, 0.f, 1.f))
        * glm::scale(glm::mat4(1.f), glm::vec3(2.f, 1.f, 0.5f));
    const Bounds transformed = unit.transformed(transform);
    require(close(transformed.center.x, 3.f) && close(transformed.center.y, 4.f),
        "transformed center");
    require(close(transformed.extents.x, 1.f) && close(transformed.extents.y, 2.f)
        && close(transformed.extents.z, 0.5f), "transformed extents");

    const Bounds visible{ .center = glm::vec3(0.f, 0.f, -5.f), .extents = glm::vec3(0.5f) };
    const Bounds outsideSide{ .center = glm::vec3(100.f, 0.f, -5.f), .extents = glm::vec3(0.5f) };
    const Bounds behindCamera{ .center = glm::vec3(0.f, 0.f, 5.f), .extents = glm::vec3(0.5f) };
    const Bounds beyondFar{ .center = glm::vec3(0.f, 0.f, -200.f), .extents = glm::vec3(0.5f) };

    const glm::mat4 conventional = glm::perspective(glm::radians(70.f), 16.f / 9.f, 0.1f, 100.f);
    const Frustum conventionalFrustum(conventional);
    require(conventionalFrustum.intersects(visible), "visible box in conventional-Z frustum");
    require(!conventionalFrustum.intersects(outsideSide), "side plane rejection");
    require(!conventionalFrustum.intersects(behindCamera), "near plane rejection");
    require(!conventionalFrustum.intersects(beyondFar), "far plane rejection");

    const glm::mat4 reversed = glm::perspective(glm::radians(70.f), 16.f / 9.f, 100.f, 0.1f);
    const Frustum reversedFrustum(reversed);
    require(reversedFrustum.intersects(visible), "visible box in reversed-Z frustum");
    require(!reversedFrustum.intersects(beyondFar), "reversed-Z far plane rejection");

    std::cout << "culling tests passed\n";
    return 0;
}
