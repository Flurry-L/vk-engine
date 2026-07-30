#include "gltf_support.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include <fmt/core.h>

#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/parser.hpp>
#include <fastgltf/tools.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

namespace vkrenderer::gltf {
namespace {

template <typename TextureInfo>
bool texture_coordinates_are_supported(
    const std::optional<TextureInfo>& textureInfo)
{
    return !textureInfo.has_value()
        || (textureInfo->texCoordIndex == 0
            && textureInfo->transform == nullptr);
}

PreflightResult reject(std::string message)
{
    return PreflightResult{ .error = std::move(message) };
}

} // namespace

glm::mat4 node_local_transform(const fastgltf::Node& node)
{
    return std::visit(
        fastgltf::visitor {
            [](const fastgltf::Node::TransformMatrix& matrix) {
                glm::mat4 transform(1.f);
                for (std::size_t element = 0;
                     element < matrix.size();
                     ++element) {
                    transform[element / 4][element % 4] =
                        static_cast<float>(matrix[element]);
                }
                return transform;
            },
            [](const fastgltf::Node::TRS& trs) {
                const glm::vec3 translation(
                    trs.translation[0],
                    trs.translation[1],
                    trs.translation[2]);
                const glm::quat rotation(
                    trs.rotation[3],
                    trs.rotation[0],
                    trs.rotation[1],
                    trs.rotation[2]);
                const glm::vec3 scale(
                    trs.scale[0], trs.scale[1], trs.scale[2]);
                return glm::translate(glm::mat4(1.f), translation)
                    * glm::toMat4(rotation)
                    * glm::scale(glm::mat4(1.f), scale);
            }
        },
        node.transform);
}

PreflightResult preflight(const fastgltf::Asset& asset)
{
    const fastgltf::Error validationError =
        fastgltf::validate(asset);
    if (validationError != fastgltf::Error::None) {
        return reject(fmt::format(
            "glTF validation failed ({}): {}",
            fastgltf::getErrorName(validationError),
            fastgltf::getErrorMessage(validationError)));
    }

    if (asset.materials.size()
        >= std::numeric_limits<std::uint32_t>::max()) {
        return reject(
            "Unsupported glTF: too many materials for Vulkan descriptors");
    }

    std::vector<bool> materialUsesTextures(
        asset.materials.size(), false);
    std::vector<bool> materialUsesNormalTexture(
        asset.materials.size(), false);
    for (std::size_t materialIndex = 0;
         materialIndex < asset.materials.size();
         ++materialIndex) {
        const fastgltf::Material& material =
            asset.materials[materialIndex];
        if (!texture_coordinates_are_supported(
                material.pbrData.baseColorTexture)
            || !texture_coordinates_are_supported(
                material.pbrData.metallicRoughnessTexture)
            || !texture_coordinates_are_supported(
                material.normalTexture)
            || !texture_coordinates_are_supported(
                material.emissiveTexture)) {
            return reject(fmt::format(
                "Unsupported glTF material {}: only untransformed "
                "TEXCOORD_0 textures are supported",
                materialIndex));
        }
        if (material.occlusionTexture.has_value()) {
            return reject(fmt::format(
                "Unsupported glTF material {}: occlusion textures are not "
                "implemented",
                materialIndex));
        }
        materialUsesTextures[materialIndex] =
            material.pbrData.baseColorTexture.has_value()
            || material.pbrData.metallicRoughnessTexture.has_value()
            || material.normalTexture.has_value()
            || material.emissiveTexture.has_value();
        materialUsesNormalTexture[materialIndex] =
            material.normalTexture.has_value();
    }

    for (std::size_t meshIndex = 0;
         meshIndex < asset.meshes.size();
         ++meshIndex) {
        const fastgltf::Mesh& mesh = asset.meshes[meshIndex];
        std::uint64_t meshVertexCount = 0;
        std::uint64_t meshIndexCount = 0;

        for (std::size_t primitiveIndex = 0;
             primitiveIndex < mesh.primitives.size();
             ++primitiveIndex) {
            const fastgltf::Primitive& primitive =
                mesh.primitives[primitiveIndex];
            if (!primitive.targets.empty()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: morph targets "
                    "are not implemented",
                    meshIndex, primitiveIndex));
            }
            if (primitive.type
                != fastgltf::PrimitiveType::Triangles) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: only triangle "
                    "lists are supported",
                    meshIndex, primitiveIndex));
            }

            const auto positionAttribute =
                primitive.findAttribute("POSITION");
            if (positionAttribute == primitive.attributes.end()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: POSITION is "
                    "required",
                    meshIndex, primitiveIndex));
            }
            const auto normalAttribute =
                primitive.findAttribute("NORMAL");
            if (normalAttribute == primitive.attributes.end()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: NORMAL is "
                    "required because flat-normal generation is not "
                    "implemented",
                    meshIndex, primitiveIndex));
            }

            const fastgltf::Accessor& positionAccessor =
                asset.accessors[positionAttribute->second];
            const fastgltf::Accessor* indexAccessor = nullptr;
            if (primitive.indicesAccessor.has_value()) {
                if (*primitive.indicesAccessor
                    >= asset.accessors.size()) {
                    return reject(fmt::format(
                        "Invalid glTF mesh {} primitive {}: index accessor "
                        "is out of range",
                        meshIndex, primitiveIndex));
                }
                indexAccessor =
                    &asset.accessors[*primitive.indicesAccessor];
                const bool supportedIndexType =
                    indexAccessor->type
                        == fastgltf::AccessorType::Scalar
                    && (indexAccessor->componentType
                            == fastgltf::ComponentType::UnsignedByte
                        || indexAccessor->componentType
                            == fastgltf::ComponentType::UnsignedShort
                        || indexAccessor->componentType
                            == fastgltf::ComponentType::UnsignedInt);
                if (!supportedIndexType
                    || indexAccessor->count % 3 != 0) {
                    return reject(fmt::format(
                        "Invalid glTF mesh {} primitive {}: triangle-list "
                        "indices must be unsigned scalar triples",
                        meshIndex, primitiveIndex));
                }
            } else if (positionAccessor.count % 3 != 0) {
                return reject(fmt::format(
                    "Invalid glTF mesh {} primitive {}: a non-indexed "
                    "triangle list must contain vertex triples",
                    meshIndex, primitiveIndex));
            }

            const auto attributeCountMatches =
                [&](const auto& attribute) {
                    return attribute == primitive.attributes.end()
                        || asset.accessors[attribute->second].count
                            == positionAccessor.count;
                };
            const auto uvAttribute =
                primitive.findAttribute("TEXCOORD_0");
            const auto colorAttribute =
                primitive.findAttribute("COLOR_0");
            const auto tangentAttribute =
                primitive.findAttribute("TANGENT");
            if (!attributeCountMatches(normalAttribute)
                || !attributeCountMatches(uvAttribute)
                || !attributeCountMatches(colorAttribute)
                || !attributeCountMatches(tangentAttribute)) {
                return reject(fmt::format(
                    "Invalid glTF mesh {} primitive {}: supported vertex "
                    "attributes must have the POSITION accessor count",
                    meshIndex, primitiveIndex));
            }
            if (tangentAttribute != primitive.attributes.end()) {
                const fastgltf::Accessor& tangentAccessor =
                    asset.accessors[tangentAttribute->second];
                if (tangentAccessor.type
                        != fastgltf::AccessorType::Vec4
                    || tangentAccessor.componentType
                        != fastgltf::ComponentType::Float) {
                    return reject(fmt::format(
                        "Invalid glTF mesh {} primitive {}: TANGENT must be "
                        "a floating-point VEC4 accessor",
                        meshIndex, primitiveIndex));
                }
                bool invalidTangent = false;
                fastgltf::iterateAccessor<glm::vec4>(
                    asset, tangentAccessor,
                    [&](const glm::vec4& tangent) {
                        const float tangentLengthSquared =
                            glm::dot(glm::vec3(tangent), glm::vec3(tangent));
                        invalidTangent |=
                            !std::isfinite(tangent.x)
                            || !std::isfinite(tangent.y)
                            || !std::isfinite(tangent.z)
                            || !std::isfinite(tangent.w)
                            || tangentLengthSquared <= 0.000001f
                            || std::abs(std::abs(tangent.w) - 1.f)
                                > 0.001f;
                    });
                if (invalidTangent) {
                    return reject(fmt::format(
                        "Invalid glTF mesh {} primitive {}: TANGENT xyz "
                        "must be finite and non-zero, and w must be -1 or 1",
                        meshIndex, primitiveIndex));
                }
            }

            if (indexAccessor) {
                bool indexOutOfRange = false;
                fastgltf::iterateAccessor<std::uint32_t>(
                    asset, *indexAccessor,
                    [&](std::uint32_t index) {
                        indexOutOfRange |=
                            index >= positionAccessor.count;
                    });
                if (indexOutOfRange) {
                    return reject(fmt::format(
                        "Invalid glTF mesh {} primitive {}: an index exceeds "
                        "the POSITION accessor",
                        meshIndex, primitiveIndex));
                }
            }

            if (primitive.materialIndex.has_value()
                && *primitive.materialIndex >= asset.materials.size()) {
                return reject(fmt::format(
                    "Invalid glTF mesh {} primitive {}: material index is "
                    "out of range",
                    meshIndex, primitiveIndex));
            }
            const bool usesTextures =
                primitive.materialIndex.has_value()
                && materialUsesTextures[*primitive.materialIndex];
            if (usesTextures
                && uvAttribute == primitive.attributes.end()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: its material "
                    "uses textures but TEXCOORD_0 is missing",
                    meshIndex, primitiveIndex));
            }
            const bool usesNormalTexture =
                primitive.materialIndex.has_value()
                && materialUsesNormalTexture[*primitive.materialIndex];
            if (usesNormalTexture
                && tangentAttribute == primitive.attributes.end()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {} primitive {}: normal-mapped "
                    "materials require a TANGENT accessor because tangent "
                    "generation is not implemented",
                    meshIndex, primitiveIndex));
            }

            const std::uint64_t drawIndexCount =
                indexAccessor
                ? indexAccessor->count
                : positionAccessor.count;
            meshVertexCount += positionAccessor.count;
            meshIndexCount += drawIndexCount;
            if (meshVertexCount
                    > std::numeric_limits<std::uint32_t>::max()
                || meshIndexCount
                    > std::numeric_limits<std::uint32_t>::max()) {
                return reject(fmt::format(
                    "Unsupported glTF mesh {}: vertex or index offsets "
                    "exceed 32-bit draw limits",
                    meshIndex));
            }
        }
    }

    if (asset.scenes.empty()) {
        return reject(
            "Unsupported glTF: the asset does not define a scene");
    }
    const std::size_t selectedSceneIndex =
        asset.defaultScene.value_or(0);
    if (selectedSceneIndex >= asset.scenes.size()) {
        return reject(fmt::format(
            "Invalid glTF default scene index: {}",
            selectedSceneIndex));
    }

    std::vector<std::uint32_t> parentCounts(
        asset.nodes.size(), 0);
    for (std::size_t nodeIndex = 0;
         nodeIndex < asset.nodes.size();
         ++nodeIndex) {
        for (const std::size_t childIndex :
             asset.nodes[nodeIndex].children) {
            if (childIndex >= asset.nodes.size()) {
                return reject(fmt::format(
                    "Invalid glTF scene graph: node {} references child {} "
                    "outside the node array",
                    nodeIndex, childIndex));
            }
            if (++parentCounts[childIndex] > 1) {
                return reject(fmt::format(
                    "Invalid glTF scene graph: node {} has multiple parents",
                    childIndex));
            }
        }
    }

    for (std::size_t sceneIndex = 0;
         sceneIndex < asset.scenes.size();
         ++sceneIndex) {
        for (const std::size_t rootNodeIndex :
             asset.scenes[sceneIndex].nodeIndices) {
            if (rootNodeIndex < parentCounts.size()
                && parentCounts[rootNodeIndex] != 0) {
                return reject(fmt::format(
                    "Invalid glTF scene graph: scene {} root {} is also "
                    "a child",
                    sceneIndex, rootNodeIndex));
            }
        }
    }

    std::vector<std::uint8_t> graphState(asset.nodes.size(), 0);
    std::function<bool(std::size_t)> validateAcyclic;
    validateAcyclic = [&](std::size_t nodeIndex) {
        if (graphState[nodeIndex] == 1) {
            return false;
        }
        if (graphState[nodeIndex] == 2) {
            return true;
        }
        graphState[nodeIndex] = 1;
        for (const std::size_t childIndex :
             asset.nodes[nodeIndex].children) {
            if (!validateAcyclic(childIndex)) {
                return false;
            }
        }
        graphState[nodeIndex] = 2;
        return true;
    };
    for (std::size_t nodeIndex = 0;
         nodeIndex < asset.nodes.size();
         ++nodeIndex) {
        if (!validateAcyclic(nodeIndex)) {
            return reject(fmt::format(
                "Invalid glTF scene graph: a cycle includes node {}",
                nodeIndex));
        }
    }

    std::vector<std::uint8_t> visitState(asset.nodes.size(), 0);
    std::string hierarchyError;
    std::function<bool(std::size_t, const glm::mat4&)> validateNode;
    validateNode = [&](std::size_t nodeIndex,
                       const glm::mat4& parentTransform) {
        if (nodeIndex >= asset.nodes.size()) {
            hierarchyError = fmt::format(
                "Invalid glTF scene graph: node index {} is out of range",
                nodeIndex);
            return false;
        }
        if (visitState[nodeIndex] != 0) {
            hierarchyError = fmt::format(
                "Invalid glTF scene graph: node {} is cyclic or referenced "
                "more than once by the selected scene",
                nodeIndex);
            return false;
        }
        visitState[nodeIndex] = 1;

        const fastgltf::Node& node = asset.nodes[nodeIndex];
        if (node.skinIndex.has_value()) {
            hierarchyError = fmt::format(
                "Unsupported glTF node {}: skinning is not implemented",
                nodeIndex);
            return false;
        }

        const glm::mat4 worldTransform =
            parentTransform * node_local_transform(node);
        if (node.meshIndex.has_value()) {
            const glm::mat3 linearTransform(worldTransform);
            const float determinant =
                glm::determinant(linearTransform);
            const double basisVolume =
                static_cast<double>(glm::length(linearTransform[0]))
                * static_cast<double>(glm::length(linearTransform[1]))
                * static_cast<double>(glm::length(linearTransform[2]));
            const double normalizedDeterminant =
                basisVolume > 0.0
                ? static_cast<double>(determinant) / basisVolume
                : 0.0;
            if (!std::isfinite(determinant)
                || !std::isfinite(basisVolume)
                || std::abs(normalizedDeterminant) <= 0.000001) {
                hierarchyError = fmt::format(
                    "Unsupported glTF node {}: mesh transform is singular",
                    nodeIndex);
                return false;
            }
            if (determinant < 0.f) {
                hierarchyError = fmt::format(
                    "Unsupported glTF node {}: mirrored mesh transforms "
                    "require opposite-winding pipeline variants",
                    nodeIndex);
                return false;
            }
        }

        for (const std::size_t childIndex : node.children) {
            if (!validateNode(childIndex, worldTransform)) {
                return false;
            }
        }
        visitState[nodeIndex] = 2;
        return true;
    };

    for (const std::size_t rootNodeIndex :
         asset.scenes[selectedSceneIndex].nodeIndices) {
        if (!validateNode(rootNodeIndex, glm::mat4(1.f))) {
            return reject(std::move(hierarchyError));
        }
    }

    return PreflightResult{ .sceneIndex = selectedSceneIndex };
}

} // namespace vkrenderer::gltf
