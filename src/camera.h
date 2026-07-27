#include <vk_types.h>
#include <SDL_events.h>

class Camera {
public:
    struct {
        bool forward { false };
        bool backward { false };
        bool left { false };
        bool right { false };
    } _inputState;
    glm::vec3 velocity;
    glm::vec3 position;
    // vertical rotation
    float pitch { 0.f };
    // horizontal rotation
    float yaw { 0.f };
    float moveSpeed { 3.f };
    bool _lookActive { false };

    glm::mat4 getViewMatrix();
    glm::mat4 getRotationMatrix();

    void processSDLEvent(SDL_Event& e, bool uiWantsMouse, bool uiWantsKeyboard);

    void update(float deltaTime);
};
