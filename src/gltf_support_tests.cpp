#include "gltf_support.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string_view>

#include <fastgltf/parser.hpp>

namespace {

void require(bool condition, std::string_view message)
{
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}

fastgltf::Asset load_asset(std::string_view name)
{
    const std::filesystem::path path =
        std::filesystem::path(VKRENDERER_TEST_ASSET_DIR) / name;
    fastgltf::GltfDataBuffer data;
    require(data.loadFromFile(path), "test glTF file can be read");

    fastgltf::Parser parser{
        fastgltf::Extensions::KHR_materials_emissive_strength
        | fastgltf::Extensions::KHR_texture_transform
    };
    auto loaded = parser.loadGLTF(
        &data, path.parent_path(),
        fastgltf::Options::LoadExternalBuffers);
    require(loaded.error() == fastgltf::Error::None,
        "test glTF file can be parsed");
    return std::move(loaded.get());
}

void test_non_indexed_triangle_is_supported()
{
    fastgltf::Asset asset = load_asset("non-indexed.gltf");
    require(!asset.meshes[0].primitives[0].indicesAccessor.has_value(),
        "fixture is genuinely non-indexed");
    const auto result = vkrenderer::gltf::preflight(asset);
    require(static_cast<bool>(result),
        "non-indexed triangle lists are supported");
}

void test_small_valid_scale_is_not_singular()
{
    fastgltf::Asset asset = load_asset("non-indexed.gltf");
    auto& trs = std::get<fastgltf::Node::TRS>(
        asset.nodes[0].transform);
    trs.scale = { 0.008f, 0.008f, 0.008f };
    const auto result = vkrenderer::gltf::preflight(asset);
    require(static_cast<bool>(result),
        "uniform 0.008 scale remains invertible");
}

void test_missing_normals_are_rejected()
{
    const auto result = vkrenderer::gltf::preflight(
        load_asset("missing-normal.gltf"));
    require(!result && result.error.find("NORMAL") != std::string::npos,
        "missing normals produce an explicit error");
}

void test_mirrored_transforms_are_rejected()
{
    const auto result = vkrenderer::gltf::preflight(
        load_asset("mirrored.gltf"));
    require(!result && result.error.find("mirrored") != std::string::npos,
        "negative determinant transforms produce an explicit error");
}

void test_non_triangle_topology_is_rejected()
{
    fastgltf::Asset asset = load_asset("non-indexed.gltf");
    asset.meshes[0].primitives[0].type =
        fastgltf::PrimitiveType::Lines;
    const auto result = vkrenderer::gltf::preflight(asset);
    require(!result
            && result.error.find("triangle lists")
                != std::string::npos,
        "non-triangle topology produces an explicit error");
}

void test_normal_map_requires_asset_tangents()
{
    fastgltf::Asset asset =
        load_asset("normal-map-with-tangent.gltf");
    require(static_cast<bool>(vkrenderer::gltf::preflight(asset)),
        "normal-mapped primitives with glTF tangents are supported");

    auto tangent =
        asset.meshes[0].primitives[0].findAttribute("TANGENT");
    tangent->first = "_IGNORED_TANGENT";
    const auto result = vkrenderer::gltf::preflight(asset);
    require(!result
            && result.error.find("TANGENT") != std::string::npos,
        "normal maps without an asset tangent basis are rejected");
}

} // namespace

int main()
{
    test_non_indexed_triangle_is_supported();
    test_small_valid_scale_is_not_singular();
    test_missing_normals_are_rejected();
    test_mirrored_transforms_are_rejected();
    test_non_triangle_topology_is_rejected();
    test_normal_map_requires_asset_tangents();
    std::cout << "glTF support tests passed\n";
    return 0;
}
