// vulkan_guide.h : Include file for standard system include files,
// or project specific include files.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <span>
#include <array>
#include <cstddef>
#include <functional>
#include <deque>

#include <culling.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_enum_string_helper.h>
#include <vk_mem_alloc.h>

#include <fmt/core.h>

#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>


#define VK_CHECK(x)                                                     \
    do {                                                                \
        VkResult err = x;                                               \
        if (err) {                                                      \
            fmt::println("Detected Vulkan error: {}", string_VkResult(err)); \
            abort();                                                    \
        }                                                               \
    } while (0)

struct AllocatedImage {
    VkImage image{}; // 资源的句柄
    VkImageView imageView{}; // 视图，定义了如何解释图像数据
    VmaAllocation allocation{}; // 真正的显存占用，记录了图像在显存中的具体位置、偏移量以及大小
    VkExtent3D imageExtent{}; // 尺寸
    VkFormat imageFormat{}; // 存储格式
};

struct AllocatedBuffer {
    VkBuffer buffer{};
    VmaAllocation allocation{};
    VmaAllocationInfo info{};
};

struct Vertex {
    glm::vec3 position;
    float uv_x;
    glm::vec3 normal;
    float uv_y;
    glm::vec4 color;
    // glTF stores tangent.xyz plus the bitangent handedness in tangent.w.
    // A zero w marks primitives that do not carry a tangent accessor.
    glm::vec4 tangent;
};

static_assert(sizeof(Vertex) == 64);
static_assert(offsetof(Vertex, position) == 0);
static_assert(offsetof(Vertex, uv_x) == 12);
static_assert(offsetof(Vertex, normal) == 16);
static_assert(offsetof(Vertex, uv_y) == 28);
static_assert(offsetof(Vertex, color) == 32);
static_assert(offsetof(Vertex, tangent) == 48);

// holds the resources needed for a mesh
struct GPUMeshBuffers {

    AllocatedBuffer indexBuffer;
    AllocatedBuffer vertexBuffer;
    VkDeviceAddress vertexBufferAddress;
};

// push constants for our mesh object draws
struct GPUDrawPushConstants {
    glm::mat4 worldMatrix;
    // 每次 vkCmdDraw 更新 buffer
    VkDeviceAddress vertexBuffer;
};
static_assert(sizeof(GPUDrawPushConstants) <= 128);

enum class MaterialPass :uint8_t {
    MainColor,
    Transparent
};

struct MaterialPipeline {
    VkPipeline pipeline;
    VkPipelineLayout layout;
};

struct MaterialInstance {
    MaterialPipeline* pipeline{};
    MaterialPipeline* msaaPipeline{};
    VkDescriptorSet materialSet{};
    MaterialPass passType{};
    bool doubleSided{};
};

struct DrawContext;

// base class for a renderable dynamic object
class IRenderable {

    virtual void Draw(const glm::mat4& topMatrix, DrawContext& ctx) = 0;
};

// implementation of a drawable scene node.
// the scene node can hold children and will also keep a transform to propagate
// to them
struct Node : public IRenderable {

    // parent pointer must be a weak pointer to avoid circular dependencies
    std::weak_ptr<Node> parent;
    std::vector<std::shared_ptr<Node>> children;

    glm::mat4 localTransform;
    glm::mat4 worldTransform;

    void refreshTransform(const glm::mat4& parentMatrix)
    {
        worldTransform = parentMatrix * localTransform;
        for (auto c : children) {
            c->refreshTransform(worldTransform);
        }
    }

    virtual void Draw(const glm::mat4& topMatrix, DrawContext& ctx)
    {
        // draw children
        for (auto& c : children) {
            c->Draw(topMatrix, ctx);
        }
    }
};
