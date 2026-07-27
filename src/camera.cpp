#include <camera.h>
#include <glm/gtx/transform.hpp>
#include <glm/gtx/quaternion.hpp>

void Camera::update(float deltaTime)
{
    velocity = glm::vec3(0.f);
    if (_inputState.forward) velocity.z -= 1.0f;
    if (_inputState.backward) velocity.z += 1.0f;
    if (_inputState.left) velocity.x -= 1.0f;
    if (_inputState.right) velocity.x += 1.0f;

    if (glm::dot(velocity, velocity) > 0.f) {
        velocity = glm::normalize(velocity);
    }

    glm::mat4 cameraRotation = getRotationMatrix();
    float frameTime = glm::clamp(deltaTime, 0.f, 0.05f);
    position += glm::vec3(cameraRotation * glm::vec4(velocity * moveSpeed * frameTime, 0.f));
}

void Camera::processSDLEvent(SDL_Event& e, bool uiWantsMouse, bool uiWantsKeyboard)
{
    if (e.type == SDL_KEYDOWN || e.type == SDL_KEYUP) {
        bool bPressed = (e.type == SDL_KEYDOWN);
        if (!bPressed || !uiWantsKeyboard) {
            if (e.key.keysym.sym == SDLK_w) { _inputState.forward = bPressed; }
            if (e.key.keysym.sym == SDLK_s) { _inputState.backward = bPressed; }
            if (e.key.keysym.sym == SDLK_a) { _inputState.left = bPressed; }
            if (e.key.keysym.sym == SDLK_d) { _inputState.right = bPressed; }
        }
    }

    if (e.type == SDL_MOUSEBUTTONDOWN && e.button.button == SDL_BUTTON_RIGHT && !uiWantsMouse) {
        _lookActive = true;
        SDL_SetRelativeMouseMode(SDL_TRUE);
    }
    if (e.type == SDL_MOUSEBUTTONUP && e.button.button == SDL_BUTTON_RIGHT) {
        _lookActive = false;
        SDL_SetRelativeMouseMode(SDL_FALSE);
    }
    if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
        _lookActive = false;
        _inputState = {};
        SDL_SetRelativeMouseMode(SDL_FALSE);
    }

    if (e.type == SDL_MOUSEMOTION && _lookActive) {
        yaw += (float)e.motion.xrel / 200.f;
        pitch -= (float)e.motion.yrel / 200.f;
        pitch = glm::clamp(pitch, -1.553343f, 1.553343f);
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
