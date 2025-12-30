#include <camera.h>
#include <glm/gtx/transform.hpp>
#include <glm/gtx/quaternion.hpp>

void Camera::update()
{
    velocity.z = 0.f;
    velocity.x = 0.f;
    if (_inputState.forward) velocity.z -= 1.0f;
    if (_inputState.backward) velocity.z += 1.0f;
    if (_inputState.left) velocity.x -= 1.0f;
    if (_inputState.right) velocity.x += 1.0f;
    glm::mat4 cameraRotation = getRotationMatrix();
    position += glm::vec3(cameraRotation * glm::vec4(velocity * 0.5f, 0.f));
}

void Camera::processSDLEvent(SDL_Event& e)
{
    if (e.type == SDL_KEYDOWN || e.type == SDL_KEYUP) {
        bool bPressed = (e.type == SDL_KEYDOWN);
        if (e.key.keysym.sym == SDLK_w) { _inputState.forward = bPressed; }
        if (e.key.keysym.sym == SDLK_s) { _inputState.backward = bPressed; }
        if (e.key.keysym.sym == SDLK_a) { _inputState.left = bPressed; }
        if (e.key.keysym.sym == SDLK_d) { _inputState.right = bPressed; }
    }

    if (e.type == SDL_MOUSEMOTION) {
        yaw += (float)e.motion.xrel / 200.f;
        pitch -= (float)e.motion.yrel / 200.f;
    }
}

glm::mat4 Camera::getViewMatrix()
{
    // to create a correct model view, we need to move the world in opposite
    // direction to the camera
    //  so we will create the camera model matrix and invert
    glm::mat4 cameraTranslation = glm::translate(glm::mat4(1.f), position);
    glm::mat4 cameraRotation = getRotationMatrix();
    return glm::inverse(cameraTranslation * cameraRotation);
}

glm::mat4 Camera::getRotationMatrix()
{
    // fairly typical FPS style camera. we join the pitch and yaw rotations into
    // the final rotation matrix

    glm::quat pitchRotation = glm::angleAxis(pitch, glm::vec3 { 1.f, 0.f, 0.f });
    glm::quat yawRotation = glm::angleAxis(yaw, glm::vec3 { 0.f, -1.f, 0.f });

    return glm::toMat4(yawRotation) * glm::toMat4(pitchRotation);
}