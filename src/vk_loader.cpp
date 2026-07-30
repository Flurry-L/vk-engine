#include <vk_loader.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <filesystem>
#include <limits>

#include "gltf_support.h"
#include "vk_engine.h"
#include "vk_types.h"

#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/parser.hpp>
#include <fastgltf/tools.hpp>

std::optional<AllocatedImage> load_image(
    VulkanEngine* engine, fastgltf::Asset& asset, fastgltf::Image& image,
    VkFormat format, const std::filesystem::path& baseDirectory)
{
    AllocatedImage newImage {};

    int width = 0;
    int height = 0;
    int nrChannels = 0;
    auto upload = [&](unsigned char* pixels) {
        if (!pixels) return;
        VkExtent3D imageSize{
            static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1
        };
        newImage = engine->create_image(
            pixels, imageSize, format, VK_IMAGE_USAGE_SAMPLED_BIT, true);
        stbi_image_free(pixels);
    };

    std::visit(
        fastgltf::visitor {
            [](auto& arg) {},
            [&](fastgltf::sources::URI& filePath) {
                if (filePath.fileByteOffset != 0
                    || !filePath.uri.isLocalPath()) {
                    return;
                }

                const std::string path(filePath.uri.path().begin(),
                    filePath.uri.path().end()); // Thanks C++.
                const std::filesystem::path resolvedPath =
                    std::filesystem::path(path).is_absolute()
                    ? std::filesystem::path(path)
                    : baseDirectory / path;
                unsigned char* data = stbi_load(
                    resolvedPath.string().c_str(),
                    &width, &height, &nrChannels, 4);
                upload(data);
            },
            [&](fastgltf::sources::Vector& vector) {
                unsigned char* data = stbi_load_from_memory(vector.bytes.data(), static_cast<int>(vector.bytes.size()),
                    &width, &height, &nrChannels, 4);
                upload(data);
            },
            [&](fastgltf::sources::BufferView& view) {
                auto& bufferView = asset.bufferViews[view.bufferViewIndex];
                auto& buffer = asset.buffers[bufferView.bufferIndex];

                std::visit(fastgltf::visitor { // We only care about VectorWithMime here, because we
                                               // specify LoadExternalBuffers, meaning all buffers
                                               // are already loaded into a vector.
                               [](auto& arg) {},
                               [&](fastgltf::sources::Vector& vector) {
                                   unsigned char* data = stbi_load_from_memory(vector.bytes.data() + bufferView.byteOffset,
                                       static_cast<int>(bufferView.byteLength),
                                       &width, &height, &nrChannels, 4);
                                   upload(data);
                               } },
                    buffer.data);
            },
        },
        image.data);

    // if any of the attempts to load the data failed, we havent written the image
    // so handle is null
    if (newImage.image == VK_NULL_HANDLE) {
        return {};
    } else {
        return newImage;
    }
}

VkFilter extract_filter(fastgltf::Filter filter)
{
    switch (filter) {
        // nearest samplers
        case fastgltf::Filter::Nearest:
        case fastgltf::Filter::NearestMipMapNearest:
        case fastgltf::Filter::NearestMipMapLinear:
            return VK_FILTER_NEAREST;

            // linear samplers
        case fastgltf::Filter::Linear:
        case fastgltf::Filter::LinearMipMapNearest:
        case fastgltf::Filter::LinearMipMapLinear:
        default:
            return VK_FILTER_LINEAR;
    }
}

VkSamplerMipmapMode extract_mipmap_mode(fastgltf::Filter filter)
{
    switch (filter) {
        case fastgltf::Filter::NearestMipMapNearest:
        case fastgltf::Filter::LinearMipMapNearest:
            return VK_SAMPLER_MIPMAP_MODE_NEAREST;

        case fastgltf::Filter::NearestMipMapLinear:
        case fastgltf::Filter::LinearMipMapLinear:
        default:
            return VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
}

bool filter_uses_mipmaps(fastgltf::Filter filter)
{
    return filter != fastgltf::Filter::Nearest
        && filter != fastgltf::Filter::Linear;
}

VkSamplerAddressMode extract_address_mode(fastgltf::Wrap wrap)
{
    switch (wrap) {
        case fastgltf::Wrap::ClampToEdge:
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case fastgltf::Wrap::MirroredRepeat:
            return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case fastgltf::Wrap::Repeat:
        default:
            return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

std::optional<std::shared_ptr<LoadedGLTF>> loadGltf(VulkanEngine* engine, std::string_view filePath)
{
    fmt::println("Loading glTF: {}", filePath);

    fastgltf::Parser parser {
        fastgltf::Extensions::KHR_materials_emissive_strength
        | fastgltf::Extensions::KHR_texture_transform
    };

    constexpr auto gltfOptions =
        fastgltf::Options::LoadGLBBuffers
        | fastgltf::Options::LoadExternalBuffers;

    const std::filesystem::path path(filePath);
    fastgltf::GltfDataBuffer data;
    if (!data.loadFromFile(path)) {
        fmt::println(stderr, "Failed to read glTF file: {}", path.string());
        return {};
    }

    fastgltf::Asset gltf;

    auto type = fastgltf::determineGltfFileType(&data);
    if (type == fastgltf::GltfType::glTF) {
        auto load = parser.loadGLTF(&data, path.parent_path(), gltfOptions);
        if (load) {
            gltf = std::move(load.get());
        } else {
            fmt::println(stderr, "Failed to load glTF ({}): {}",
                fastgltf::getErrorName(load.error()),
                fastgltf::getErrorMessage(load.error()));
            return {};
        }
    } else if (type == fastgltf::GltfType::GLB) {
        auto load = parser.loadBinaryGLTF(&data, path.parent_path(), gltfOptions);
        if (load) {
            gltf = std::move(load.get());
        } else {
            fmt::println(stderr, "Failed to load GLB ({}): {}",
                fastgltf::getErrorName(load.error()),
                fastgltf::getErrorMessage(load.error()));
            return {};
        }
    } else {
        fmt::println(stderr, "Failed to determine glTF container");
        return {};
    }

    const vkrenderer::gltf::PreflightResult support =
        vkrenderer::gltf::preflight(gltf);
    if (!support) {
        fmt::println(stderr, "{}", support.error);
        return {};
    }

    const std::size_t selectedSceneIndex = support.sceneIndex;

    std::shared_ptr<LoadedGLTF> scene = std::make_shared<LoadedGLTF>();
    scene->creator = engine;
    LoadedGLTF& file = *scene;

    // we can estimate the descriptors we will need accurately
    std::vector<DescriptorAllocatorGrowable::PoolSizeRatio> sizes = { { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 } };

    // glTF primitives may legally omit material. Reserve one additional
    // descriptor set and uniform slot for the specification's default
    // metallic-roughness material, including assets with no material array.
    const size_t materialSlotCount = gltf.materials.size() + 1;
    file.descriptorPool.init(
        engine->_device, static_cast<uint32_t>(materialSlotCount), sizes);

    // load samplers
    for (fastgltf::Sampler& sampler : gltf.samplers) {

        VkSamplerCreateInfo sampl = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .pNext = nullptr};
        sampl.minLod = 0;

        const fastgltf::Filter minFilter =
            sampler.minFilter.value_or(
                fastgltf::Filter::LinearMipMapLinear);
        sampl.magFilter = extract_filter(
            sampler.magFilter.value_or(fastgltf::Filter::Linear));
        sampl.minFilter = extract_filter(minFilter);

        sampl.mipmapMode = extract_mipmap_mode(minFilter);
        sampl.maxLod = filter_uses_mipmaps(minFilter)
            ? VK_LOD_CLAMP_NONE : 0.f;
        sampl.addressModeU = extract_address_mode(sampler.wrapS);
        sampl.addressModeV = extract_address_mode(sampler.wrapT);
        sampl.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;

        VkSampler newSampler{};
        VK_CHECK(vkCreateSampler(
            engine->_device, &sampl, nullptr, &newSampler));

        file.samplers.push_back(newSampler);
    }

    // texture.sampler is optional in glTF. The required fallback uses repeat
    // wrapping and automatic linear filtering over the complete mip chain.
    VkSamplerCreateInfo defaultSamplerInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO
    };
    defaultSamplerInfo.magFilter = VK_FILTER_LINEAR;
    defaultSamplerInfo.minFilter = VK_FILTER_LINEAR;
    defaultSamplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    defaultSamplerInfo.addressModeU =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSamplerInfo.addressModeV =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSamplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    defaultSamplerInfo.minLod = 0.f;
    defaultSamplerInfo.maxLod = VK_LOD_CLAMP_NONE;
    VkSampler defaultGltfSampler{};
    VK_CHECK(vkCreateSampler(
        engine->_device, &defaultSamplerInfo, nullptr,
        &defaultGltfSampler));
    // Keep explicit sampler indices unchanged by appending the fallback.
    file.samplers.push_back(defaultGltfSampler);

    // Working arrays used while creating the loaded scene.
    std::vector<std::shared_ptr<MeshAsset>>& meshes = file.meshes;
    std::vector<std::shared_ptr<Node>> nodes;
    std::vector<AllocatedImage>& images = file.images;
    std::vector<std::shared_ptr<GLTFMaterial>> materials;

    // A glTF image may be referenced by multiple textures and those textures
    // may have different transfer functions. Base color and emissive are sRGB;
    // metallic-roughness and normal data are linear.
    struct ImageRoles {
        bool srgb{ false };
        bool linear{ false };
    };
    std::vector<ImageRoles> imageRoles(gltf.images.size());
    auto markTextureRole = [&](size_t textureIndex, bool srgb) {
        if (textureIndex >= gltf.textures.size()) {
            return;
        }
        const fastgltf::Texture& texture = gltf.textures[textureIndex];
        if (texture.imageIndex.has_value()
                && *texture.imageIndex < imageRoles.size()) {
            ImageRoles& roles = imageRoles[*texture.imageIndex];
            roles.srgb |= srgb;
            roles.linear |= !srgb;
        }
    };
    for (const fastgltf::Material& material : gltf.materials) {
        if (material.pbrData.baseColorTexture.has_value()) {
            markTextureRole(
                material.pbrData.baseColorTexture->textureIndex, true);
        }
        if (material.pbrData.metallicRoughnessTexture.has_value()) {
            markTextureRole(
                material.pbrData.metallicRoughnessTexture->textureIndex, false);
        }
        if (material.normalTexture.has_value()) {
            markTextureRole(material.normalTexture->textureIndex, false);
        }
        if (material.emissiveTexture.has_value()) {
            markTextureRole(material.emissiveTexture->textureIndex, true);
        }
    }

    std::vector<VkImageView> linearImageViews(
        gltf.images.size(), engine->_errorCheckerboardImage.imageView);
    std::vector<VkImageView> srgbImageViews(
        gltf.images.size(), engine->_errorCheckerboardImage.imageView);

    for (size_t imageIndex = 0; imageIndex < gltf.images.size(); ++imageIndex) {
        fastgltf::Image& image = gltf.images[imageIndex];
        const ImageRoles roles = imageRoles[imageIndex];
        if (!roles.linear && !roles.srgb) {
            continue;
        }

        // Cache one upload per (imageIndex, VkFormat). Only an image that is
        // actually shared between color and data slots gets two VkImages.
        // This duplication is required because correctly filtered sRGB and
        // linear data also need different mip chains.
        auto loadVariant = [&](VkFormat format, VkImageView& view) {
            std::optional<AllocatedImage> loaded = load_image(
                engine, gltf, image, format, path.parent_path());
            if (!loaded.has_value()) {
                fmt::println(stderr,
                    "Failed to load glTF texture '{}' as {}",
                    image.name, string_VkFormat(format));
                return false;
            }
            view = loaded->imageView;
            images.push_back(*loaded);
            return true;
        };

        if (roles.linear
            && !loadVariant(
                VK_FORMAT_R8G8B8A8_UNORM,
                linearImageViews[imageIndex])) {
            return {};
        }
        if (roles.srgb
            && !loadVariant(
                VK_FORMAT_R8G8B8A8_SRGB,
                srgbImageViews[imageIndex])) {
            return {};
        }
    }

    // create buffer to hold the material data
    file.materialDataBuffer = engine->create_buffer(
        sizeof(GLTFMetallic_Roughness::MaterialConstants) * materialSlotCount,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    int data_index = 0;
    GLTFMetallic_Roughness::MaterialConstants* sceneMaterialConstants = (GLTFMetallic_Roughness::MaterialConstants*)file.materialDataBuffer.info.pMappedData;

    for (fastgltf::Material& mat : gltf.materials) {
        std::shared_ptr<GLTFMaterial> newMat = std::make_shared<GLTFMaterial>();
        materials.push_back(newMat);

        GLTFMetallic_Roughness::MaterialConstants constants{};
        constants.colorFactors.x = mat.pbrData.baseColorFactor[0];
        constants.colorFactors.y = mat.pbrData.baseColorFactor[1];
        constants.colorFactors.z = mat.pbrData.baseColorFactor[2];
        constants.colorFactors.w = mat.pbrData.baseColorFactor[3];

        constants.metal_rough_factors.x = mat.pbrData.metallicFactor;
        constants.metal_rough_factors.y = mat.pbrData.roughnessFactor;
        const float emissiveStrength =
            static_cast<float>(mat.emissiveStrength.value_or(1.0));
        constants.emissiveFactors = glm::vec4(
            mat.emissiveFactor[0] * emissiveStrength,
            mat.emissiveFactor[1] * emissiveStrength,
            mat.emissiveFactor[2] * emissiveStrength,
            1.f);
        float alphaMode = 0.f;
        if (mat.alphaMode == fastgltf::AlphaMode::Mask) alphaMode = 1.f;
        if (mat.alphaMode == fastgltf::AlphaMode::Blend) alphaMode = 2.f;
        const float normalScale = mat.normalTexture.has_value()
            ? static_cast<float>(mat.normalTexture->scale) : 1.f;
        constants.materialSettings = glm::vec4(
            static_cast<float>(mat.alphaCutoff), alphaMode, normalScale,
            mat.doubleSided ? 1.f : 0.f);
        // write material parameters to buffer
        sceneMaterialConstants[data_index] = constants;

        MaterialPass passType = MaterialPass::MainColor;
        if (mat.alphaMode == fastgltf::AlphaMode::Blend) {
            passType = MaterialPass::Transparent;
        }

        GLTFMetallic_Roughness::MaterialResources materialResources;
        // default the material textures
        materialResources.colorImageView = engine->_whiteImage.imageView;
        materialResources.colorSampler = defaultGltfSampler;
        materialResources.metalRoughImageView = engine->_whiteImage.imageView;
        materialResources.metalRoughSampler = defaultGltfSampler;
        materialResources.normalImageView = engine->_flatNormalImage.imageView;
        materialResources.normalSampler = defaultGltfSampler;
        materialResources.emissiveImageView = engine->_whiteImage.imageView;
        materialResources.emissiveSampler = defaultGltfSampler;

        // set the uniform buffer for the material data
        materialResources.dataBuffer = file.materialDataBuffer.buffer;
        materialResources.dataBufferOffset = data_index * sizeof(GLTFMetallic_Roughness::MaterialConstants);
        auto assignTexture = [&](size_t textureIndex, bool srgb,
                                 VkImageView& targetImageView,
                                 VkSampler& targetSampler) {
            const fastgltf::Texture& texture = gltf.textures[textureIndex];
            if (texture.imageIndex.has_value()) {
                const size_t imageIndex = *texture.imageIndex;
                if (imageIndex < gltf.images.size()) {
                    targetImageView = srgb
                        ? srgbImageViews[imageIndex]
                        : linearImageViews[imageIndex];
                }
            }
            if (texture.samplerIndex.has_value()) {
                targetSampler = file.samplers[*texture.samplerIndex];
            }
        };

        if (mat.pbrData.baseColorTexture.has_value()) {
            assignTexture(mat.pbrData.baseColorTexture->textureIndex, true,
                materialResources.colorImageView,
                materialResources.colorSampler);
        }
        if (mat.pbrData.metallicRoughnessTexture.has_value()) {
            assignTexture(
                mat.pbrData.metallicRoughnessTexture->textureIndex, false,
                materialResources.metalRoughImageView,
                materialResources.metalRoughSampler);
        }
        if (mat.normalTexture.has_value()) {
            assignTexture(mat.normalTexture->textureIndex, false,
                materialResources.normalImageView,
                materialResources.normalSampler);
        }
        if (mat.emissiveTexture.has_value()) {
            assignTexture(mat.emissiveTexture->textureIndex, true,
                materialResources.emissiveImageView,
                materialResources.emissiveSampler);
        }
        // build material
        newMat->data = engine->metalRoughMaterial.write_material(
            engine->_device, passType, mat.doubleSided, materialResources,
            file.descriptorPool);

        data_index++;
    }

    // glTF 2.0 defines an implicit default material for primitives without a
    // material index: white base color, metallic=1, roughness=1, no emissive,
    // opaque, and single-sided.
    std::shared_ptr<GLTFMaterial> defaultMaterial =
        std::make_shared<GLTFMaterial>();
    GLTFMetallic_Roughness::MaterialConstants defaultConstants{};
    defaultConstants.colorFactors = glm::vec4(1.f);
    defaultConstants.metal_rough_factors = glm::vec4(1.f, 1.f, 0.f, 0.f);
    defaultConstants.emissiveFactors = glm::vec4(0.f, 0.f, 0.f, 1.f);
    defaultConstants.materialSettings =
        glm::vec4(0.5f, 0.f, 1.f, 0.f);
    sceneMaterialConstants[data_index] = defaultConstants;

    GLTFMetallic_Roughness::MaterialResources defaultResources{};
    defaultResources.colorImageView = engine->_whiteImage.imageView;
    defaultResources.colorSampler = defaultGltfSampler;
    defaultResources.metalRoughImageView = engine->_whiteImage.imageView;
    defaultResources.metalRoughSampler = defaultGltfSampler;
    defaultResources.normalImageView = engine->_flatNormalImage.imageView;
    defaultResources.normalSampler = defaultGltfSampler;
    defaultResources.emissiveImageView = engine->_whiteImage.imageView;
    defaultResources.emissiveSampler = defaultGltfSampler;
    defaultResources.dataBuffer = file.materialDataBuffer.buffer;
    defaultResources.dataBufferOffset =
        data_index * sizeof(GLTFMetallic_Roughness::MaterialConstants);
    defaultMaterial->data = engine->metalRoughMaterial.write_material(
        engine->_device, MaterialPass::MainColor, false,
        defaultResources, file.descriptorPool);

    engine->flush_buffer(file.materialDataBuffer);

    for (fastgltf::Mesh& mesh : gltf.meshes) {
        std::shared_ptr<MeshAsset> newmesh = std::make_shared<MeshAsset>();
        meshes.push_back(newmesh);
        newmesh->name = mesh.name;

        std::vector<uint32_t> indices;
        std::vector<Vertex> vertices;

        for (auto&& p : mesh.primitives) {
            const auto positionAttribute =
                p.findAttribute("POSITION");
            fastgltf::Accessor& posAccessor =
                gltf.accessors[positionAttribute->second];

            GeoSurface surface;
            surface.startIndex = static_cast<uint32_t>(indices.size());
            surface.count = static_cast<uint32_t>(
                p.indicesAccessor.has_value()
                ? gltf.accessors[*p.indicesAccessor].count
                : posAccessor.count);
            surface.material = p.materialIndex.has_value()
                ? materials[*p.materialIndex]
                : defaultMaterial;
            size_t firstVertex = vertices.size();
            glm::vec3 minimum(std::numeric_limits<float>::max());
            glm::vec3 maximum(std::numeric_limits<float>::lowest());

            // load indexes
            if (p.indicesAccessor.has_value()) {
                fastgltf::Accessor& indexaccessor =
                    gltf.accessors[*p.indicesAccessor];
                indices.reserve(indices.size() + indexaccessor.count);

                fastgltf::iterateAccessor<std::uint32_t>(gltf, indexaccessor,
                    [&](std::uint32_t idx) {
                        indices.push_back(static_cast<uint32_t>(firstVertex) + idx);
                    });
            } else {
                indices.reserve(indices.size() + posAccessor.count);
                for (std::size_t vertex = 0;
                     vertex < posAccessor.count;
                     ++vertex) {
                    indices.push_back(
                        static_cast<std::uint32_t>(
                            firstVertex + vertex));
                }
            }

            // load vertex positions
            {
                vertices.resize(vertices.size() + posAccessor.count);

                fastgltf::iterateAccessorWithIndex<glm::vec3>(gltf, posAccessor,
                    [&](glm::vec3 v, size_t index) {
                        Vertex newvtx{};
                        newvtx.position = v;
                        minimum = glm::min(minimum, v);
                        maximum = glm::max(maximum, v);
                        newvtx.normal = { 1, 0, 0 };
                        newvtx.color = glm::vec4 { 1.f };
                        newvtx.tangent = glm::vec4(0.f);
                        vertices[firstVertex + index] = newvtx;
                    });
            }

            // NORMAL was required by the preflight above.
            auto normals = p.findAttribute("NORMAL");
            fastgltf::iterateAccessorWithIndex<glm::vec3>(
                gltf, gltf.accessors[(*normals).second],
                [&](glm::vec3 v, size_t index) {
                    vertices[firstVertex + index].normal = v;
                });

            auto tangents = p.findAttribute("TANGENT");
            if (tangents != p.attributes.end()) {
                fastgltf::iterateAccessorWithIndex<glm::vec4>(
                    gltf, gltf.accessors[tangents->second],
                    [&](glm::vec4 v, size_t index) {
                        vertices[firstVertex + index].tangent = v;
                    });
            }

            // load UVs
            auto uv = p.findAttribute("TEXCOORD_0");
            if (uv != p.attributes.end()) {

                fastgltf::iterateAccessorWithIndex<glm::vec2>(gltf, gltf.accessors[(*uv).second],
                    [&](glm::vec2 v, size_t index) {
                        vertices[firstVertex + index].uv_x = v.x;
                        vertices[firstVertex + index].uv_y = v.y;
                    });
            }

            // load vertex colors
            auto colors = p.findAttribute("COLOR_0");
            if (colors != p.attributes.end()) {
                const fastgltf::Accessor& colorAccessor =
                    gltf.accessors[(*colors).second];
                if (colorAccessor.type == fastgltf::AccessorType::Vec3) {
                    fastgltf::iterateAccessorWithIndex<glm::vec3>(
                        gltf, colorAccessor,
                        [&](glm::vec3 v, size_t index) {
                            vertices[firstVertex + index].color =
                                glm::vec4(v, 1.f);
                        });
                } else {
                    fastgltf::iterateAccessorWithIndex<glm::vec4>(
                        gltf, colorAccessor,
                        [&](glm::vec4 v, size_t index) {
                            vertices[firstVertex + index].color = v;
                        });
                }
            }
            surface.bounds = Bounds::from_min_max(minimum, maximum);
            newmesh->surfaces.push_back(surface);
        }

        newmesh->meshBuffers = engine->uploadMesh(indices, vertices);
    }

    // load all nodes and their meshes
    for (fastgltf::Node& node : gltf.nodes) {
        std::shared_ptr<Node> newNode;

        // find if the node has a mesh, and if it does hook it to the mesh pointer and allocate it with the meshnode class
        if (node.meshIndex.has_value()) {
            newNode = std::make_shared<MeshNode>();
            static_cast<MeshNode*>(newNode.get())->mesh = meshes[*node.meshIndex];
        } else {
            newNode = std::make_shared<Node>();
        }

        nodes.push_back(newNode);
        newNode->localTransform =
            vkrenderer::gltf::node_local_transform(node);
    }
    // run loop again to setup transform hierarchy
    for (int i = 0; i < gltf.nodes.size(); i++) {
        fastgltf::Node& node = gltf.nodes[i];
        std::shared_ptr<Node>& sceneNode = nodes[i];

        for (auto& c : node.children) {
            sceneNode->children.push_back(nodes[c]);
            nodes[c]->parent = sceneNode;
        }
    }

    // Render only roots from the selected glTF scene. If no default scene is
    // declared, scene zero is the viewer policy for this small renderer.
    for (const std::size_t rootNodeIndex :
         gltf.scenes[selectedSceneIndex].nodeIndices) {
        std::shared_ptr<Node>& rootNode = nodes[rootNodeIndex];
        file.topNodes.push_back(rootNode);
        rootNode->refreshTransform(glm::mat4 { 1.f });
    }
    return scene;
}

void LoadedGLTF::Draw(const glm::mat4& topMatrix, DrawContext& ctx)
{
    // create renderables from the scenenodes
    for (auto& n : topNodes) {
        n->Draw(topMatrix, ctx);
    }
}

void LoadedGLTF::clearAll()
{
    VkDevice dv = creator->_device;

    descriptorPool.destroy_pools(dv);
    creator->destroy_buffer(materialDataBuffer);

    for (const auto& mesh : meshes) {
        creator->destroy_buffer(mesh->meshBuffers.indexBuffer);
        creator->destroy_buffer(mesh->meshBuffers.vertexBuffer);
    }

    for (const AllocatedImage& image : images) {
        if (image.image == creator->_errorCheckerboardImage.image) {
            //dont destroy the default images
            continue;
        }
        creator->destroy_image(image);
    }

    for (auto& sampler : samplers) {
        vkDestroySampler(dv, sampler, nullptr);
    }
}
