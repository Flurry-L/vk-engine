#pragma once
#include <vk_types.h>
#include <vk_descriptors.h>

struct GLTFMaterial {
    MaterialInstance data;
};

struct GeoSurface {
    uint32_t startIndex;
    uint32_t count;
    std::shared_ptr<GLTFMaterial> material;
    Bounds bounds;
};

struct MeshAsset {
    std::string name;
    std::vector<GeoSurface> surfaces; // 定义了如何从 meshBuffer 取数据，以及材质模板
    GPUMeshBuffers meshBuffers;
};

//forward declaration
class VulkanEngine;

struct LoadedGLTF : public IRenderable {

    // storage for all the data on a given glTF file
    std::vector<std::shared_ptr<MeshAsset>> meshes;
    std::vector<AllocatedImage> images;

    // nodes that dont have a parent, for iterating through the file in tree order
    std::vector<std::shared_ptr<Node>> topNodes;

    std::vector<VkSampler> samplers;

    DescriptorAllocatorGrowable descriptorPool;

    AllocatedBuffer materialDataBuffer;

    VulkanEngine* creator;

    ~LoadedGLTF() { clearAll(); };

    virtual void Draw(const glm::mat4& topMatrix, DrawContext& ctx);

private:

    void clearAll();
};

std::optional<std::shared_ptr<LoadedGLTF>> loadGltf(VulkanEngine* engine, std::string_view filePath);
