//> includes
#include "vk_engine.h"

#include <SDL.h>
#include <SDL_vulkan.h>

#include <vk_initializers.h>
#include <vk_types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#include "VkBootstrap.h"
#include "vk_images.h"
#include "vk_dispatch.h"

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"

#include <vk_pipelines.h>

#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_vulkan.h"

#include <glm/gtx/transform.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/packing.hpp>

VulkanEngine* loadedEngine = nullptr;
#ifndef VKRENDERER_VALIDATION_DEFAULT
#define VKRENDERER_VALIDATION_DEFAULT 0
#endif
constexpr bool bUseValidationLayers = VKRENDERER_VALIDATION_DEFAULT != 0;

namespace {
constexpr float kCameraNear = 0.1f;
constexpr float kCameraFar = 10000.f;
constexpr float kCameraVerticalFovDegrees = 70.f;
constexpr int kLpvStatsMaxIterations = 16;
constexpr std::size_t kLpvStatsVoxelCount =
    static_cast<std::size_t>(kLpvGridDimension)
    * kLpvGridDimension * kLpvGridDimension;
constexpr VkDeviceSize kLpvAtomicBytes =
    kLpvStatsVoxelCount * sizeof(AtomicLpvVoxel);
constexpr VkDeviceSize kLpvShBytes =
    kLpvStatsVoxelCount * sizeof(vkrenderer::gi::RgbShL1);
constexpr VkDeviceSize kLpvGeometryBytes =
    kLpvStatsVoxelCount * sizeof(glm::vec4);
constexpr VkDeviceSize kLpvStatsInitialOffset = kLpvAtomicBytes;
constexpr VkDeviceSize kLpvStatsAccumulationOffset =
    kLpvStatsInitialOffset
    + (kLpvStatsMaxIterations + 1) * kLpvShBytes;
constexpr VkDeviceSize kLpvStatsGeometryOffset =
    kLpvStatsAccumulationOffset + kLpvShBytes;
constexpr VkDeviceSize kLpvStatsReadbackBytes =
    kLpvStatsGeometryOffset + kLpvGeometryBytes;

constexpr VkDeviceSize lpv_stats_stage_offset(int stage)
{
    return kLpvStatsInitialOffset
        + static_cast<VkDeviceSize>(stage) * kLpvShBytes;
}

struct LpvEnergyStats {
    std::array<double, 3> integratedRgb{};
    double luminance{ 0.0 };
    float maximumL0{ 0.f };
    float maximumAbsoluteCoefficient{ 0.f };
    std::size_t nonzeroVoxels{ 0 };
};

LpvEnergyStats summarize_lpv_volume(
    const vkrenderer::gi::RgbShL1* voxels)
{
    LpvEnergyStats result;
    for (std::size_t index = 0; index < kLpvStatsVoxelCount; ++index) {
        const std::array<const glm::vec4*, 3> channels{
            &voxels[index].red,
            &voxels[index].green,
            &voxels[index].blue
        };
        bool nonzero = false;
        for (std::size_t channel = 0; channel < channels.size(); ++channel) {
            result.integratedRgb[channel] +=
                static_cast<double>((*channels[channel])[0])
                / vkrenderer::gi::kShL0;
            result.maximumL0 = std::max(
                result.maximumL0, (*channels[channel])[0]);
            for (int coefficient = 0; coefficient < 4; ++coefficient) {
                const float magnitude =
                    std::abs((*channels[channel])[coefficient]);
                result.maximumAbsoluteCoefficient = std::max(
                    result.maximumAbsoluteCoefficient, magnitude);
                nonzero = nonzero || magnitude > 1e-7f;
            }
        }
        result.nonzeroVoxels += nonzero ? 1u : 0u;
    }
    result.luminance =
        0.2126 * result.integratedRgb[0]
        + 0.7152 * result.integratedRgb[1]
        + 0.0722 * result.integratedRgb[2];
    return result;
}

LpvEnergyStats summarize_atomic_lpv(
    const AtomicLpvVoxel* voxels,
    std::int64_t& maximumAbsoluteInteger,
    std::size_t& nearOverflowComponents,
    std::int32_t& maximumSampleCount)
{
    constexpr double inverseFixedPointScale = 1.0 / 4096.0;
    LpvEnergyStats result;
    maximumAbsoluteInteger = 0;
    nearOverflowComponents = 0;
    maximumSampleCount = 0;
    for (std::size_t index = 0; index < kLpvStatsVoxelCount; ++index) {
        const std::int32_t sampleCount =
            std::max(voxels[index].metadata.x, 0);
        maximumSampleCount = std::max(maximumSampleCount, sampleCount);
        const double voxelScale = sampleCount > 0
            ? inverseFixedPointScale / static_cast<double>(sampleCount)
            : 0.0;
        const std::array<const glm::ivec4*, 3> channels{
            &voxels[index].red,
            &voxels[index].green,
            &voxels[index].blue
        };
        bool nonzero = false;
        for (std::size_t channel = 0; channel < channels.size(); ++channel) {
            result.integratedRgb[channel] +=
                static_cast<double>((*channels[channel])[0])
                * voxelScale
                / vkrenderer::gi::kShL0;
            result.maximumL0 = std::max(
                result.maximumL0,
                    static_cast<float>(
                        static_cast<double>((*channels[channel])[0])
                        * voxelScale));
            for (int coefficient = 0; coefficient < 4; ++coefficient) {
                const std::int64_t magnitude = std::llabs(
                    static_cast<std::int64_t>(
                        (*channels[channel])[coefficient]));
                maximumAbsoluteInteger = std::max(
                    maximumAbsoluteInteger, magnitude);
                nearOverflowComponents +=
                    magnitude >= (std::numeric_limits<std::int32_t>::max() / 2)
                    ? 1u : 0u;
                result.maximumAbsoluteCoefficient = std::max(
                    result.maximumAbsoluteCoefficient,
                    static_cast<float>(
                        static_cast<double>(magnitude)
                        * voxelScale));
                nonzero = nonzero || magnitude != 0;
            }
        }
        result.nonzeroVoxels += nonzero ? 1u : 0u;
    }
    result.luminance =
        0.2126 * result.integratedRgb[0]
        + 0.7152 * result.integratedRgb[1]
        + 0.0722 * result.integratedRgb[2];
    return result;
}

bool is_depth_format(VkFormat format)
{
    switch (format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return true;
        default:
            return false;
    }
}

VkFormat choose_depth_format(VkPhysicalDevice gpu)
{
    constexpr VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat candidate : {
            VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D16_UNORM }) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(gpu, candidate, &properties);
        if ((properties.optimalTilingFeatures & required) == required) {
            return candidate;
        }
    }
    throw std::runtime_error(
        "Selected GPU has no sampled depth-only attachment format for shadows");
}

VkSampleCountFlags supported_sample_counts(
    VkPhysicalDevice gpu, VkFormat format, VkImageUsageFlags usage)
{
    VkImageFormatProperties formatProperties{};
    VkResult result = vkGetPhysicalDeviceImageFormatProperties(
        gpu,
        format,
        VK_IMAGE_TYPE_2D,
        VK_IMAGE_TILING_OPTIMAL,
        usage,
        0,
        &formatProperties);
    return result == VK_SUCCESS ? formatProperties.sampleCounts : 0;
}

VkSampleCountFlagBits choose_msaa_sample_count(
    VkPhysicalDevice gpu, VkFormat depthFormat)
{
    VkPhysicalDeviceProperties deviceProperties{};
    vkGetPhysicalDeviceProperties(gpu, &deviceProperties);

    VkSampleCountFlags supported =
        deviceProperties.limits.framebufferColorSampleCounts
        & deviceProperties.limits.framebufferDepthSampleCounts;
    supported &= supported_sample_counts(
        gpu, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    supported &= supported_sample_counts(
        gpu, depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);

    for (VkSampleCountFlagBits candidate :
        { VK_SAMPLE_COUNT_4_BIT, VK_SAMPLE_COUNT_2_BIT }) {
        if ((supported & candidate) != 0) {
            return candidate;
        }
    }
    return VK_SAMPLE_COUNT_1_BIT;
}

void require_hdr_post_process_support(VkPhysicalDevice gpu)
{
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(
        gpu, VK_FORMAT_R16G16B16A16_SFLOAT, &properties);
    constexpr VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    if ((properties.optimalTilingFeatures & required) != required) {
        throw std::runtime_error(
            "Selected GPU lacks RGBA16F color, storage, or linear-filter support "
            "required by the HDR post-process passes");
    }
}
}

VulkanEngine& VulkanEngine::Get() { return *loadedEngine; }
void VulkanEngine::init(const EngineConfig& config)
{
    // only one engine initialization is allowed with the application.
    assert(loadedEngine == nullptr);
    loadedEngine = this;

    _config = config;
    _resources = ResourcePaths::discover(config.executablePath, config.resourceRoot);

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
    }

    SDL_WindowFlags window_flags = (SDL_WindowFlags)(SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);

    _window = SDL_CreateWindow(
        "VkRenderer",
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        _windowExtent.width,
        _windowExtent.height,
        window_flags);
    if (!_window) {
        throw std::runtime_error(std::string("SDL_CreateWindow failed: ") + SDL_GetError());
    }

    init_vulkan();
    init_swapchain();
    init_commands();
    init_sync_structures();
    init_gi_resources();

    init_descriptors();
    init_pipelines();

    init_imgui();

    init_default_data();

    mainCamera.velocity = glm::vec3(0.f);
    mainCamera.position = glm::vec3(2.5f, 2.5f, 0.f);

    mainCamera.pitch = 0;
    mainCamera.yaw = -1.5707963f;

    // From this point onward cleanup() can release every initialized Vulkan
    // subsystem. Mark the engine live before scene loading so a rejected glTF
    // is also cleaned up by the destructor.
    _isInitialized = true;

    const auto scenePath = config.scene.is_absolute()
        ? config.scene : _resources.asset(config.scene.string());
    auto sceneFile = loadGltf(this, scenePath.string());
    if (!sceneFile.has_value()) {
        throw std::runtime_error("Failed to load scene: " + scenePath.string());
    }

    loadedScenes["sponza"] = *sceneFile;
}

void VulkanEngine::init_descriptors() {
    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        _gpuSceneDataDescriptorLayout = builder.build(_device, static_cast<VkShaderStageFlagBits>(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        _shadowSceneDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_VERTEX_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        _rsmDescriptorLayout = builder.build(
            _device,
            static_cast<VkShaderStageFlagBits>(
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        _lpvInjectDescriptorLayout =
            builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        builder.add_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        _lpvPrepareDescriptorLayout =
            builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
        _lpvPropagationDescriptorLayout =
            builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        _toneMapDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        _bloomDescriptorLayout =
            builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        _fxaaDescriptorLayout =
            builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    _mainDeletionQueue.push_function([&]() {
        vkDestroyDescriptorSetLayout(_device, _gpuSceneDataDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _shadowSceneDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _rsmDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _lpvInjectDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _lpvPrepareDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(
            _device, _lpvPropagationDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _bloomDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _toneMapDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _fxaaDescriptorLayout, nullptr);
    });

    for (int i = 0; i < FRAME_OVERLAP; i++) {
        // create a descriptor pool
        std::vector<DescriptorAllocatorGrowable::PoolSizeRatio> frame_sizes = {
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24 },
        };

        _frames[i]._frameDescriptors = DescriptorAllocatorGrowable{};
        _frames[i]._frameDescriptors.init(_device, 1000, frame_sizes);

        _mainDeletionQueue.push_function([&, i]() {
            _frames[i]._frameDescriptors.destroy_pools(_device);
        });
    }
}

void VulkanEngine::init_pipelines() {
    metalRoughMaterial.build_pipelines(this);
    init_shadow_pipeline();
    init_gi_pipelines();
    init_post_process_pipelines();
}

void VulkanEngine::init_shadow_pipeline() {
    VkPipelineLayoutCreateInfo layoutInfo = vkinit::pipeline_layout_create_info();
    VkDescriptorSetLayout descriptorLayouts[] = {
        _shadowSceneDescriptorLayout, metalRoughMaterial.materialLayout
    };
    layoutInfo.setLayoutCount = 2;
    layoutInfo.pSetLayouts = descriptorLayouts;

    VkPushConstantRange pushRange{};
    pushRange.offset = 0;
    pushRange.size = sizeof(GPUDrawPushConstants);
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(_device, &layoutInfo, nullptr, &_shadowPipelineLayout));

    VkShaderModule shadowShader;
    if (!vkutil::load_shader_module(_resources.shader("shadow.vert.spv"), _device, &shadowShader)) {
        fmt::println("Unable to load the shadow shader");
        abort();
    }

    VkShaderModule shadowFragmentShader;
    if (!vkutil::load_shader_module(_resources.shader("shadow.frag.spv"), _device, &shadowFragmentShader)) {
        fmt::println("Unable to load the shadow fragment shader");
        abort();
    }

    PipelineBuilder builder;
    builder.set_shaders(shadowShader, shadowFragmentShader);
    builder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    builder.set_polygon_mode(VK_POLYGON_MODE_FILL);
    builder.set_multisampling_none();
    builder.disable_color_attachment();
    builder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);
    builder.set_depth_format(_shadowDepthImage.imageFormat);
    builder._pipelineLayout = _shadowPipelineLayout;
    builder.set_cull_mode(
        VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    _shadowPipeline = builder.build_pipeline(_device);
    builder.set_cull_mode(
        VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    _shadowDoubleSidedPipeline = builder.build_pipeline(_device);
    vkDestroyShaderModule(_device, shadowShader, nullptr);
    vkDestroyShaderModule(_device, shadowFragmentShader, nullptr);

    _mainDeletionQueue.push_function([this]() {
        vkDestroyPipeline(_device, _shadowPipeline, nullptr);
        vkDestroyPipeline(_device, _shadowDoubleSidedPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _shadowPipelineLayout, nullptr);
    });
}

void VulkanEngine::init_gi_pipelines()
{
    VkPushConstantRange drawPushRange{};
    drawPushRange.offset = 0;
    drawPushRange.size = sizeof(GPUDrawPushConstants);
    drawPushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayout rsmLayouts[] = {
        _rsmDescriptorLayout, metalRoughMaterial.materialLayout
    };
    VkPipelineLayoutCreateInfo rsmLayoutInfo =
        vkinit::pipeline_layout_create_info();
    rsmLayoutInfo.setLayoutCount = 2;
    rsmLayoutInfo.pSetLayouts = rsmLayouts;
    rsmLayoutInfo.pushConstantRangeCount = 1;
    rsmLayoutInfo.pPushConstantRanges = &drawPushRange;
    VK_CHECK(vkCreatePipelineLayout(
        _device, &rsmLayoutInfo, nullptr, &_rsmPipelineLayout));

    VkShaderModule rsmVertexShader{};
    VkShaderModule rsmFragmentShader{};
    if (!vkutil::load_shader_module(
            _resources.shader("rsm.vert.spv"),
            _device, &rsmVertexShader)
        || !vkutil::load_shader_module(
            _resources.shader("rsm.frag.spv"),
            _device, &rsmFragmentShader)) {
        throw std::runtime_error("Unable to load RSM shaders");
    }

    PipelineBuilder rsmBuilder;
    rsmBuilder.set_shaders(rsmVertexShader, rsmFragmentShader);
    rsmBuilder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    rsmBuilder.set_polygon_mode(VK_POLYGON_MODE_FILL);
    rsmBuilder.set_multisampling_none();
    const std::array<VkFormat, 2> rsmFormats{
        _rsmNormalImage.imageFormat,
        _rsmFluxImage.imageFormat
    };
    rsmBuilder.set_color_attachment_formats(rsmFormats);
    rsmBuilder.disable_blending();
    rsmBuilder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);
    rsmBuilder.set_depth_format(_rsmDepthImage.imageFormat);
    rsmBuilder._pipelineLayout = _rsmPipelineLayout;
    // glTF uses CCW front faces. Every renderer projection flips Y for Vulkan,
    // so all passes must keep the same post-projection front-face convention.
    rsmBuilder.set_cull_mode(
        VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    _rsmPipeline = rsmBuilder.build_pipeline(_device);
    rsmBuilder.set_cull_mode(
        VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    _rsmDoubleSidedPipeline = rsmBuilder.build_pipeline(_device);
    vkDestroyShaderModule(_device, rsmVertexShader, nullptr);
    vkDestroyShaderModule(_device, rsmFragmentShader, nullptr);

    auto createComputeLayout = [&](
            VkDescriptorSetLayout descriptorLayout,
            VkPipelineLayout& pipelineLayout,
            const VkPushConstantRange* pushRange = nullptr) {
        VkPipelineLayoutCreateInfo info =
            vkinit::pipeline_layout_create_info();
        info.setLayoutCount = 1;
        info.pSetLayouts = &descriptorLayout;
        if (pushRange) {
            info.pushConstantRangeCount = 1;
            info.pPushConstantRanges = pushRange;
        }
        VK_CHECK(vkCreatePipelineLayout(
            _device, &info, nullptr, &pipelineLayout));
    };
    createComputeLayout(
        _lpvInjectDescriptorLayout, _lpvInjectPipelineLayout);
    createComputeLayout(
        _lpvPrepareDescriptorLayout, _lpvPreparePipelineLayout);
    VkPushConstantRange propagationPushRange{};
    propagationPushRange.offset = 0;
    propagationPushRange.size = sizeof(LpvPropagationPushConstants);
    propagationPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    createComputeLayout(
        _lpvPropagationDescriptorLayout,
        _lpvPropagationPipelineLayout,
        &propagationPushRange);

    auto createComputePipeline = [&](
            const char* shaderName,
            VkPipelineLayout layout,
            VkPipeline& pipeline) {
        VkShaderModule shader{};
        if (!vkutil::load_shader_module(
                _resources.shader(shaderName), _device, &shader)) {
            throw std::runtime_error(
                std::string("Unable to load GI shader: ") + shaderName);
        }
        VkComputePipelineCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
        };
        info.stage = vkinit::pipeline_shader_stage_create_info(
            VK_SHADER_STAGE_COMPUTE_BIT, shader);
        info.layout = layout;
        VK_CHECK(vkCreateComputePipelines(
            _device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline));
        vkDestroyShaderModule(_device, shader, nullptr);
    };
    createComputePipeline(
        "lpv_inject.comp.spv",
        _lpvInjectPipelineLayout,
        _lpvInjectPipeline);
    createComputePipeline(
        "lpv_prepare.comp.spv",
        _lpvPreparePipelineLayout,
        _lpvPreparePipeline);
    createComputePipeline(
        "lpv_propagate.comp.spv",
        _lpvPropagationPipelineLayout,
        _lpvPropagationPipeline);

    _mainDeletionQueue.push_function([this]() {
        vkDestroyPipeline(_device, _lpvPropagationPipeline, nullptr);
        vkDestroyPipeline(_device, _lpvPreparePipeline, nullptr);
        vkDestroyPipeline(_device, _lpvInjectPipeline, nullptr);
        vkDestroyPipeline(_device, _rsmDoubleSidedPipeline, nullptr);
        vkDestroyPipeline(_device, _rsmPipeline, nullptr);
        vkDestroyPipelineLayout(
            _device, _lpvPropagationPipelineLayout, nullptr);
        vkDestroyPipelineLayout(
            _device, _lpvPreparePipelineLayout, nullptr);
        vkDestroyPipelineLayout(
            _device, _lpvInjectPipelineLayout, nullptr);
        vkDestroyPipelineLayout(_device, _rsmPipelineLayout, nullptr);
    });
}

void VulkanEngine::init_post_process_pipelines() {
    auto createLayout = [&](VkDescriptorSetLayout descriptorLayout, VkPipelineLayout& pipelineLayout) {
        VkPipelineLayoutCreateInfo layoutInfo = vkinit::pipeline_layout_create_info();
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorLayout;
        VK_CHECK(vkCreatePipelineLayout(_device, &layoutInfo, nullptr, &pipelineLayout));
    };
    createLayout(_toneMapDescriptorLayout, _toneMapPipelineLayout);

    VkPushConstantRange bloomPushRange{};
    bloomPushRange.offset = 0;
    bloomPushRange.size = sizeof(BloomPushConstants);
    bloomPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkPipelineLayoutCreateInfo bloomLayoutInfo =
        vkinit::pipeline_layout_create_info();
    bloomLayoutInfo.setLayoutCount = 1;
    bloomLayoutInfo.pSetLayouts = &_bloomDescriptorLayout;
    bloomLayoutInfo.pushConstantRangeCount = 1;
    bloomLayoutInfo.pPushConstantRanges = &bloomPushRange;
    VK_CHECK(vkCreatePipelineLayout(
        _device, &bloomLayoutInfo, nullptr, &_bloomPipelineLayout));

    VkPushConstantRange fxaaPushRange{};
    fxaaPushRange.offset = 0;
    fxaaPushRange.size = sizeof(FxaaPushConstants);
    fxaaPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkPipelineLayoutCreateInfo fxaaLayoutInfo =
        vkinit::pipeline_layout_create_info();
    fxaaLayoutInfo.setLayoutCount = 1;
    fxaaLayoutInfo.pSetLayouts = &_fxaaDescriptorLayout;
    fxaaLayoutInfo.pushConstantRangeCount = 1;
    fxaaLayoutInfo.pPushConstantRanges = &fxaaPushRange;
    VK_CHECK(vkCreatePipelineLayout(
        _device, &fxaaLayoutInfo, nullptr, &_fxaaPipelineLayout));

    auto createPipeline = [&](const std::filesystem::path& shaderPath, VkPipelineLayout layout, VkPipeline& pipeline) {
        VkShaderModule shaderModule;
        if (!vkutil::load_shader_module(shaderPath, _device, &shaderModule)) {
            fmt::println("Unable to load post-process shader: {}", shaderPath.string());
            abort();
        }

        VkComputePipelineCreateInfo pipelineInfo{ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipelineInfo.layout = layout;
        pipelineInfo.stage = vkinit::pipeline_shader_stage_create_info(VK_SHADER_STAGE_COMPUTE_BIT, shaderModule);
        VK_CHECK(vkCreateComputePipelines(_device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));
        vkDestroyShaderModule(_device, shaderModule, nullptr);
    };

    createPipeline(
        _resources.shader("bloom.comp.spv"),
        _bloomPipelineLayout,
        _bloomPipeline);
    createPipeline(_resources.shader("tonemap.comp.spv"), _toneMapPipelineLayout, _toneMapPipeline);
    createPipeline(_resources.shader("fxaa.comp.spv"), _fxaaPipelineLayout, _fxaaPipeline);

    _mainDeletionQueue.push_function([this]() {
        vkDestroyPipeline(_device, _bloomPipeline, nullptr);
        vkDestroyPipeline(_device, _toneMapPipeline, nullptr);
        vkDestroyPipeline(_device, _fxaaPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _bloomPipelineLayout, nullptr);
        vkDestroyPipelineLayout(_device, _toneMapPipelineLayout, nullptr);
        vkDestroyPipelineLayout(_device, _fxaaPipelineLayout, nullptr);
    });
}

void VulkanEngine::cleanup()
{
    if (_isInitialized) {
        vkDeviceWaitIdle(_device);
        loadedScenes.clear();
        for (auto & _frame : _frames) {
            vkDestroyCommandPool(_device, _frame._commandPool, nullptr);
            vkDestroyFence(_device, _frame._renderFence, nullptr);
            vkDestroySemaphore(_device ,_frame._swapchainSemaphore, nullptr);

            _frame._deletionQueue.flush();
        }

        metalRoughMaterial.clear_resources(_device);
        _mainDeletionQueue.flush();

        destroy_swapchain();

        vkDestroySurfaceKHR(_instance, _surface, nullptr);
        vkDestroyDevice(_device, nullptr);

        vkb::destroy_debug_utils_messenger(_instance, _debugMessenger);
        vkDestroyInstance(_instance, nullptr);

        SDL_DestroyWindow(_window);
        SDL_Quit();
        _window = nullptr;
        _isInitialized = false;
    }

    // clear engine pointer
    loadedEngine = nullptr;
}

void VulkanEngine::draw()
{
    VkExtent2D nextDrawExtent{
        std::max(1u, static_cast<uint32_t>(
            std::min(_swapchainExtent.width, _drawImage.imageExtent.width)
            * rendererSettings.renderScale)),
        std::max(1u, static_cast<uint32_t>(
            std::min(_swapchainExtent.height, _drawImage.imageExtent.height)
            * rendererSettings.renderScale))
    };
    _drawExtent = nextDrawExtent;

    update_scene();
    // 使用 fence 等待绘制命令完成
    VK_CHECK(vkWaitForFences(_device, 1, &get_current_frame()._renderFence, true, 1000000000));
    get_current_frame()._deletionQueue.flush();
    get_current_frame()._frameDescriptors.clear_pools(_device);
    // 从交换链获取图像，使用 swapchain semaphore 做同步
    uint32_t swapchainImageIndex;
    VkResult acquireResult = vkAcquireNextImageKHR(
        _device, _swapchain, 1000000000,
        get_current_frame()._swapchainSemaphore, nullptr, &swapchainImageIndex);
    if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR) {
        resize_requested = true;
        return ;
    }
    if (acquireResult == VK_SUBOPTIMAL_KHR) {
        resize_requested = true;
    } else {
        VK_CHECK(acquireResult);
    }
    // Only reset after image acquisition succeeds. An early return must leave the fence signaled.
    VK_CHECK(vkResetFences(_device, 1, &get_current_frame()._renderFence));
    VkSemaphore renderSemaphore = _renderSemaphores[swapchainImageIndex];

    VkCommandBuffer cmd = get_current_frame()._mainCommandBuffer;
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo cmdBeginInfo = vkinit::command_buffer_begin_info(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);

    // drawImage: 显存容量的最大; swapchain: 交换链大小; drawExtent: 实际绘制显存
    // 将 drawImage 中的 drawExtent 区域，拉伸复制到 swapchain 上
    VK_CHECK(vkBeginCommandBuffer(cmd, &cmdBeginInfo));

    update_light_matrices();
    draw_shadow_map(cmd);
    if (rendererSettings.lpvGi) {
        AllocatedBuffer lpvFrameBuffer = upload_lpv_frame_data();
        draw_rsm(cmd, lpvFrameBuffer);
        run_lpv(cmd, lpvFrameBuffer);
    }

    const bool useMsaa =
        rendererSettings.antiAliasing == AntiAliasingMode::Msaa
        && _msaaSamples != VK_SAMPLE_COUNT_1_BIT;
    if (useMsaa) {
        vkutil::transition_image(cmd, _msaaColorImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        // Dynamic Rendering resolves the multisampled attachment into the
        // single-sample HDR image when draw_geometry ends.
        vkutil::transition_image(cmd, _drawImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        vkutil::transition_image(cmd, _msaaDepthImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    } else {
        vkutil::transition_image(cmd, _drawImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        vkutil::transition_image(cmd, _depthImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    draw_geometry(cmd);

    VkImage finalImage = draw_post_process(cmd);
    vkutil::transition_image(cmd, _swapchainImages[swapchainImageIndex], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    vkutil::copy_image_to_image(cmd, finalImage, _swapchainImages[swapchainImageIndex], _drawExtent, _swapchainExtent);
    vkutil::transition_image(cmd, _swapchainImages[swapchainImageIndex], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    draw_imgui(cmd, _swapchainImageViews[swapchainImageIndex]);

    vkutil::transition_image(cmd, _swapchainImages[swapchainImageIndex], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    VK_CHECK(vkEndCommandBuffer(cmd));

    // submit
    VkCommandBufferSubmitInfo cmdinfo = vkinit::command_buffer_submit_info(cmd);
    // 等待 swapchain 拿到了就能开始执行，执行结束后释放 render semaphore，说明可以放上屏幕了
    VkSemaphoreSubmitInfo waitInfo = vkinit::semaphore_submit_info(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        get_current_frame()._swapchainSemaphore);
    VkSemaphoreSubmitInfo signalInfo = vkinit::semaphore_submit_info(
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, renderSemaphore);

    VkSubmitInfo2 submit = vkinit::submit_info(&cmdinfo,&signalInfo,&waitInfo);

    // submit to the queue and execute
    // 结束执行前锁住 fence，防止 cpu 使用本帧
    VK_CHECK(vkapi::queue_submit2(_graphicsQueue, 1, &submit, get_current_frame()._renderFence));

    // present
    VkPresentInfoKHR presentInfo = {};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.pNext = nullptr;
    presentInfo.pSwapchains = &_swapchain;
    presentInfo.swapchainCount = 1;

    presentInfo.pWaitSemaphores = &renderSemaphore;
    presentInfo.waitSemaphoreCount = 1;

    presentInfo.pImageIndices = &swapchainImageIndex;

    VkResult presentResult = vkQueuePresentKHR(_graphicsQueue, &presentInfo);
    if (presentResult == VK_ERROR_OUT_OF_DATE_KHR || presentResult == VK_SUBOPTIMAL_KHR) {
        resize_requested = true;
    } else {
        VK_CHECK(presentResult);
    }

    if (_config.lpvStats
        && _lpvStatsCaptured
        && !_lpvStatsReported) {
        VK_CHECK(vkWaitForFences(
            _device,
            1,
            &get_current_frame()._renderFence,
            true,
            std::numeric_limits<std::uint64_t>::max()));
        report_lpv_stats();
    }

    _frameNumber++;
}

void VulkanEngine::update_light_matrices() {
    const glm::vec3 lightDirection =
        glm::normalize(glm::vec3(sceneData.sunlightDirection));

    // A full scene diagonal is deliberately conservative: when a cascade
    // contains a receiver in the scene, this padding also contains every
    // scene caster along the light direction. The selected depth-only format
    // retains enough precision for this small renderer, and no off-frustum
    // caster is silently clipped only because it lies outside the camera slice.
    glm::vec3 sceneMinimum(std::numeric_limits<float>::max());
    glm::vec3 sceneMaximum(std::numeric_limits<float>::lowest());
    bool hasCaster = false;
    for (const RenderObject& object : mainDrawContext.OpaqueSurfaces) {
        sceneMinimum = glm::min(
            sceneMinimum, object.bounds.center - object.bounds.extents);
        sceneMaximum = glm::max(
            sceneMaximum, object.bounds.center + object.bounds.extents);
        hasCaster = true;
    }
    const float casterDepthPadding = hasCaster
        ? std::max(glm::length(sceneMaximum - sceneMinimum), 5.f)
        : 5.f;
    if (!hasCaster) {
        sceneMinimum = glm::vec3(-1.f);
        sceneMaximum = glm::vec3(1.f);
    } else {
        const glm::vec3 center = (sceneMinimum + sceneMaximum) * 0.5f;
        const glm::vec3 halfExtent = glm::max(
            (sceneMaximum - sceneMinimum) * 0.5f,
            glm::vec3(0.05f));
        sceneMinimum = center - halfExtent;
        sceneMaximum = center + halfExtent;
    }

    _lpvGrid = vkrenderer::gi::fit_lpv_grid(
        sceneMinimum,
        sceneMaximum,
        glm::uvec3(kLpvGridDimension),
        1u);
    vkrenderer::gi::DirectionalRsmConfig rsmConfig;
    rsmConfig.resolution = kRsmResolution;
    rsmConfig.depthPaddingCells = 1.f;
    _rsmCamera = vkrenderer::gi::fit_directional_rsm_camera(
        _lpvGrid, lightDirection, rsmConfig);

    const float rsmTexelWorldSize =
        (2.f * _rsmCamera.halfExtent)
        / static_cast<float>(kRsmResolution);
    const float geometrySurfelWeight =
        (rsmTexelWorldSize * rsmTexelWorldSize)
        / (_lpvGrid.cellSize * _lpvGrid.cellSize);
    _rsmLpvFrameData.lightViewProjection =
        _rsmCamera.viewProjection;
    _rsmLpvFrameData.inverseLightViewProjection =
        _rsmCamera.inverseViewProjection;
    _rsmLpvFrameData.volumeMinimumCellSize =
        glm::vec4(_lpvGrid.minimum, _lpvGrid.cellSize);
    _rsmLpvFrameData.gridDimensionsRsmResolution =
        glm::uvec4(_lpvGrid.dimensions, kRsmResolution);
    _rsmLpvFrameData.lightDirectionIntensity =
        glm::vec4(lightDirection, rendererSettings.sunIntensity);
    _rsmLpvFrameData.lightColorPropagation =
        glm::vec4(
            glm::vec3(sceneData.sunlightColor),
            rendererSettings.lpvPropagationFactor);
    _rsmLpvFrameData.injectionParameters = glm::vec4(
        4096.f,
        rendererSettings.lpvGeometryOcclusion,
        rendererSettings.lpvInjectionBias,
        geometrySurfelWeight);

    sceneData.lpvMinimumCellSize =
        _rsmLpvFrameData.volumeMinimumCellSize;
    sceneData.lpvGridIntensity = glm::vec4(
        glm::vec3(_lpvGrid.dimensions),
        rendererSettings.lpvGi ? rendererSettings.giIntensity : 0.f);

    vkrenderer::shadows::CascadeShadowConfig config;
    config.cameraNear = kCameraNear;
    config.cameraFar = glm::clamp(
        rendererSettings.shadowDistance,
        kCameraNear + 0.01f,
        kCameraFar);
    config.splitLambda = rendererSettings.shadowSplitLambda;
    config.transitionFraction =
        rendererSettings.shadowTransitionFraction;
    config.shadowMapResolution = _shadowExtent.width;
    config.depthPadding = casterDepthPadding;

    _cascadeShadows = vkrenderer::shadows::build_cascade_shadows(
        sceneData.view,
        _cameraProjection,
        lightDirection,
        config);

    sceneData.cascadeSplits = glm::vec4(0.f);
    sceneData.cascadeTransitionStarts = glm::vec4(0.f);
    sceneData.cascadeWorldUnitsPerTexel = glm::vec4(0.f);
    for (std::size_t cascade = 0;
         cascade < vkrenderer::shadows::kCascadeCount;
         ++cascade) {
        sceneData.lightViewproj[cascade] =
            _cascadeShadows.cascades[cascade].viewProjection;
        sceneData.cascadeSplits[cascade] =
            _cascadeShadows.splitDepths[cascade];
        sceneData.cascadeTransitionStarts[cascade] =
            _cascadeShadows.transitionStartDepths[cascade];
        sceneData.cascadeWorldUnitsPerTexel[cascade] =
            _cascadeShadows.cascades[cascade].worldUnitsPerTexel;
    }
}

AllocatedBuffer VulkanEngine::upload_lpv_frame_data()
{
    AllocatedBuffer frameBuffer = create_buffer(
        sizeof(RsmLpvFrameData),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<RsmLpvFrameData*>(
        frameBuffer.allocation->GetMappedData()) = _rsmLpvFrameData;
    flush_buffer(frameBuffer);
    get_current_frame()._deletionQueue.push_function(
        [=, this]() { destroy_buffer(frameBuffer); });
    return frameBuffer;
}

void VulkanEngine::draw_shadow_map(VkCommandBuffer cmd) {
    vkutil::transition_image(cmd, _shadowDepthImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT);

    for (std::size_t cascadeIndex = 0;
         cascadeIndex < vkrenderer::shadows::kCascadeCount;
         ++cascadeIndex) {
        const auto& cascade = _cascadeShadows.cascades[cascadeIndex];
        ShadowSceneData shadowData{ cascade.viewProjection };
        AllocatedBuffer sceneBuffer = create_buffer(
            sizeof(ShadowSceneData),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_CPU_TO_GPU);
        *static_cast<ShadowSceneData*>(
            sceneBuffer.allocation->GetMappedData()) = shadowData;
        flush_buffer(sceneBuffer);
        get_current_frame()._deletionQueue.push_function(
            [=, this]() { destroy_buffer(sceneBuffer); });

        VkDescriptorSet sceneDescriptor =
            get_current_frame()._frameDescriptors.allocate(
                _device, _shadowSceneDescriptorLayout);
        DescriptorWriter sceneWriter;
        sceneWriter.write_buffer(
            0, sceneBuffer.buffer, sizeof(ShadowSceneData), 0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        sceneWriter.update_set(_device, sceneDescriptor);

        VkRenderingAttachmentInfo depthAttachment =
            vkinit::depth_attachment_info(
                _shadowLayerViews[cascadeIndex],
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        VkRenderingInfo renderInfo =
            vkinit::rendering_info(
                _shadowExtent, nullptr, &depthAttachment);
        vkapi::cmd_begin_rendering(cmd, &renderInfo);

        VkViewport viewport{
            0.f, 0.f,
            static_cast<float>(_shadowExtent.width),
            static_cast<float>(_shadowExtent.height),
            0.f, 1.f
        };
        VkRect2D scissor{ { 0, 0 }, _shadowExtent };
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            _shadowPipelineLayout, 0, 1,
            &sceneDescriptor, 0, nullptr);

        const Frustum lightFrustum(cascade.viewProjection);
        VkPipeline boundPipeline = VK_NULL_HANDLE;
        for (const RenderObject& renderObject :
             mainDrawContext.OpaqueSurfaces) {
            if (rendererSettings.frustumCulling
                && !lightFrustum.intersects(renderObject.bounds)) {
                continue;
            }
            const VkPipeline requiredPipeline =
                renderObject.material->doubleSided
                ? _shadowDoubleSidedPipeline
                : _shadowPipeline;
            if (requiredPipeline != boundPipeline) {
                vkCmdBindPipeline(
                    cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    requiredPipeline);
                boundPipeline = requiredPipeline;
            }
            ++renderStats.shadowDraws;
            vkCmdBindIndexBuffer(
                cmd, renderObject.indexBuffer,
                0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                _shadowPipelineLayout, 1, 1,
                &renderObject.material->materialSet, 0, nullptr);

            GPUDrawPushConstants pushConstants{};
            pushConstants.vertexBuffer =
                renderObject.vertexBufferAddress;
            pushConstants.worldMatrix = renderObject.transform;
            vkCmdPushConstants(
                cmd, _shadowPipelineLayout,
                VK_SHADER_STAGE_VERTEX_BIT, 0,
                sizeof(GPUDrawPushConstants), &pushConstants);
            vkCmdDrawIndexed(
                cmd, renderObject.indexCount, 1,
                renderObject.firstIndex, 0, 0);
        }

        vkapi::cmd_end_rendering(cmd);
    }
    vkutil::transition_image(cmd, _shadowDepthImage.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
}

void VulkanEngine::draw_rsm(
    VkCommandBuffer cmd, const AllocatedBuffer& frameData)
{
    vkutil::transition_image(
        cmd, _rsmDepthImage.image,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    vkutil::transition_image(
        cmd, _rsmNormalImage.image,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vkutil::transition_image(
        cmd, _rsmFluxImage.image,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    VkDescriptorSet frameDescriptor =
        get_current_frame()._frameDescriptors.allocate(
            _device, _rsmDescriptorLayout);
    DescriptorWriter frameWriter;
    frameWriter.write_buffer(
        0, frameData.buffer, sizeof(RsmLpvFrameData), 0,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    frameWriter.update_set(_device, frameDescriptor);

    VkClearValue normalClear{};
    normalClear.color = { { 0.f, 0.f, 0.f, 0.f } };
    VkClearValue fluxClear{};
    fluxClear.color = { { 0.f, 0.f, 0.f, 0.f } };
    std::array<VkRenderingAttachmentInfo, 2> colorAttachments{
        vkinit::attachment_info(
            _rsmNormalImage.imageView,
            &normalClear,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        vkinit::attachment_info(
            _rsmFluxImage.imageView,
            &fluxClear,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
    };
    VkRenderingAttachmentInfo depthAttachment =
        vkinit::depth_attachment_info(
            _rsmDepthImage.imageView,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO
    };
    renderingInfo.renderArea = VkRect2D{
        { 0, 0 }, { kRsmResolution, kRsmResolution }
    };
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount =
        static_cast<uint32_t>(colorAttachments.size());
    renderingInfo.pColorAttachments = colorAttachments.data();
    renderingInfo.pDepthAttachment = &depthAttachment;
    vkapi::cmd_begin_rendering(cmd, &renderingInfo);

    VkViewport viewport{
        0.f, 0.f,
        static_cast<float>(kRsmResolution),
        static_cast<float>(kRsmResolution),
        0.f, 1.f
    };
    VkRect2D scissor{
        { 0, 0 }, { kRsmResolution, kRsmResolution }
    };
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        _rsmPipelineLayout, 0, 1,
        &frameDescriptor, 0, nullptr);

    const Frustum lightFrustum(_rsmCamera.viewProjection);
    VkPipeline boundPipeline = VK_NULL_HANDLE;
    for (const RenderObject& renderObject :
         mainDrawContext.OpaqueSurfaces) {
        if (rendererSettings.frustumCulling
            && !lightFrustum.intersects(renderObject.bounds)) {
            continue;
        }

        const VkPipeline requiredPipeline =
            renderObject.material->doubleSided
            ? _rsmDoubleSidedPipeline
            : _rsmPipeline;
        if (requiredPipeline != boundPipeline) {
            vkCmdBindPipeline(
                cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                requiredPipeline);
            boundPipeline = requiredPipeline;
        }
        vkCmdBindIndexBuffer(
            cmd, renderObject.indexBuffer,
            0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            _rsmPipelineLayout, 1, 1,
            &renderObject.material->materialSet, 0, nullptr);

        GPUDrawPushConstants pushConstants{};
        pushConstants.worldMatrix = renderObject.transform;
        pushConstants.vertexBuffer =
            renderObject.vertexBufferAddress;
        vkCmdPushConstants(
            cmd, _rsmPipelineLayout,
            VK_SHADER_STAGE_VERTEX_BIT, 0,
            sizeof(GPUDrawPushConstants), &pushConstants);
        vkCmdDrawIndexed(
            cmd, renderObject.indexCount, 1,
            renderObject.firstIndex, 0, 0);
        ++renderStats.rsmDraws;
    }
    vkapi::cmd_end_rendering(cmd);

    vkutil::transition_image(
        cmd, _rsmDepthImage.image,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    vkutil::transition_image(
        cmd, _rsmNormalImage.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(
        cmd, _rsmFluxImage.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void VulkanEngine::run_lpv(
    VkCommandBuffer cmd, const AllocatedBuffer& frameData)
{
    const bool captureStats =
        _config.lpvStats && !_lpvStatsCaptured;
    auto copyForStats = [&](const AllocatedBuffer& source,
                            VkDeviceSize size,
                            VkDeviceSize destinationOffset) {
        if (!captureStats) {
            return;
        }
        const VkBufferCopy copy{
            .srcOffset = 0,
            .dstOffset = destinationOffset,
            .size = size
        };
        vkCmdCopyBuffer(
            cmd, source.buffer, _lpvStatsReadback.buffer, 1, &copy);
    };

    constexpr VkPipelineStageFlags2 previousStages =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    constexpr VkAccessFlags2 previousAccess =
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    vkutil::memory_barrier(
        cmd,
        previousStages,
        previousAccess,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT
            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdFillBuffer(
        cmd, _lpvAtomicInjection.buffer,
        0, VK_WHOLE_SIZE, 0);
    vkutil::memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDescriptorSet injectDescriptor =
        get_current_frame()._frameDescriptors.allocate(
            _device, _lpvInjectDescriptorLayout);
    DescriptorWriter injectWriter;
    injectWriter.write_buffer(
        0, frameData.buffer, sizeof(RsmLpvFrameData), 0,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    injectWriter.write_image(
        1, _rsmDepthImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    injectWriter.write_image(
        2, _rsmNormalImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    injectWriter.write_image(
        3, _rsmFluxImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    injectWriter.write_buffer(
        4, _lpvAtomicInjection.buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    injectWriter.update_set(_device, injectDescriptor);
    vkCmdBindPipeline(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        _lpvInjectPipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        _lpvInjectPipelineLayout, 0, 1,
        &injectDescriptor, 0, nullptr);
    vkCmdDispatch(
        cmd,
        (kRsmResolution + 7u) / 8u,
        (kRsmResolution + 7u) / 8u,
        1u);

    vkutil::memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | (captureStats ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : 0),
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | (captureStats ? VK_ACCESS_2_TRANSFER_READ_BIT : 0));
    copyForStats(
        _lpvAtomicInjection, kLpvAtomicBytes, 0);

    VkDescriptorSet prepareDescriptor =
        get_current_frame()._frameDescriptors.allocate(
            _device, _lpvPrepareDescriptorLayout);
    DescriptorWriter prepareWriter;
    prepareWriter.write_buffer(
        0, frameData.buffer, sizeof(RsmLpvFrameData), 0,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    prepareWriter.write_buffer(
        1, _lpvAtomicInjection.buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    prepareWriter.write_buffer(
        2, _lpvPropagation[0].buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    prepareWriter.write_buffer(
        3, _lpvAccumulation.buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    prepareWriter.write_buffer(
        4, _lpvGeometry.buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    prepareWriter.update_set(_device, prepareDescriptor);
    vkCmdBindPipeline(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        _lpvPreparePipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
        _lpvPreparePipelineLayout, 0, 1,
        &prepareDescriptor, 0, nullptr);
    constexpr uint32_t workGroupCount =
        (kLpvGridDimension + 3u) / 4u;
    vkCmdDispatch(
        cmd, workGroupCount, workGroupCount, workGroupCount);

    vkutil::memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | (captureStats ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : 0),
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            | (captureStats ? VK_ACCESS_2_TRANSFER_READ_BIT : 0));
    copyForStats(
        _lpvPropagation[0],
        kLpvShBytes,
        lpv_stats_stage_offset(0));
    copyForStats(
        _lpvGeometry,
        kLpvGeometryBytes,
        kLpvStatsGeometryOffset);
    if (captureStats) {
        vkutil::memory_barrier(
            cmd,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    const int iterationCount = std::clamp(
        rendererSettings.lpvPropagationIterations, 1, 16);
    for (int iteration = 0; iteration < iterationCount; ++iteration) {
        const std::size_t sourceIndex =
            static_cast<std::size_t>(iteration) & 1u;
        const std::size_t destinationIndex =
            sourceIndex ^ 1u;
        VkDescriptorSet propagationDescriptor =
            get_current_frame()._frameDescriptors.allocate(
                _device, _lpvPropagationDescriptorLayout);
        DescriptorWriter propagationWriter;
        propagationWriter.write_buffer(
            0, frameData.buffer, sizeof(RsmLpvFrameData), 0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        propagationWriter.write_buffer(
            1, _lpvPropagation[sourceIndex].buffer,
            VK_WHOLE_SIZE, 0,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        propagationWriter.write_buffer(
            2, _lpvPropagation[destinationIndex].buffer,
            VK_WHOLE_SIZE, 0,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        propagationWriter.write_buffer(
            3, _lpvAccumulation.buffer,
            VK_WHOLE_SIZE, 0,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        propagationWriter.write_buffer(
            4, _lpvGeometry.buffer,
            VK_WHOLE_SIZE, 0,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        propagationWriter.update_set(
            _device, propagationDescriptor);

        vkCmdBindPipeline(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            _lpvPropagationPipeline);
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            _lpvPropagationPipelineLayout, 0, 1,
            &propagationDescriptor, 0, nullptr);
        const LpvPropagationPushConstants pushConstants{
            .applyGeometryOcclusion = iteration == 0 ? 0u : 1u
        };
        vkCmdPushConstants(
            cmd, _lpvPropagationPipelineLayout,
            VK_SHADER_STAGE_COMPUTE_BIT, 0,
            sizeof(pushConstants), &pushConstants);
        vkCmdDispatch(
            cmd, workGroupCount, workGroupCount, workGroupCount);

        vkutil::memory_barrier(
            cmd,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | (captureStats ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : 0),
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                | (captureStats ? VK_ACCESS_2_TRANSFER_READ_BIT : 0));
        copyForStats(
            _lpvPropagation[destinationIndex],
            kLpvShBytes,
            lpv_stats_stage_offset(iteration + 1));
        if (captureStats) {
            vkutil::memory_barrier(
                cmd,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
    }

    vkutil::memory_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
            | (captureStats ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : 0),
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            | (captureStats ? VK_ACCESS_2_TRANSFER_READ_BIT : 0));
    copyForStats(
        _lpvAccumulation,
        kLpvShBytes,
        kLpvStatsAccumulationOffset);
    if (captureStats) {
        vkutil::memory_barrier(
            cmd,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_READ_BIT);
        _lpvStatsIterationCount = iterationCount;
        _lpvStatsCaptured = true;
    }
}

void VulkanEngine::report_lpv_stats()
{
    if (_lpvStatsReadback.info.pMappedData == nullptr) {
        throw std::runtime_error(
            "LPV stats readback buffer is not mapped");
    }
    VK_CHECK(vmaInvalidateAllocation(
        _allocator,
        _lpvStatsReadback.allocation,
        0,
        VK_WHOLE_SIZE));

    const auto* bytes = static_cast<const std::byte*>(
        _lpvStatsReadback.info.pMappedData);
    const auto* atomicVoxels =
        reinterpret_cast<const AtomicLpvVoxel*>(bytes);
    std::int64_t maximumAtomicInteger = 0;
    std::size_t nearOverflowComponents = 0;
    std::int32_t maximumSampleCount = 0;
    const LpvEnergyStats atomic = summarize_atomic_lpv(
        atomicVoxels,
        maximumAtomicInteger,
        nearOverflowComponents,
        maximumSampleCount);

    fmt::println(
        "LPV GPU energy audit (sum of L0 / Y00, {} voxels, {:.1f} MiB readback)",
        kLpvStatsVoxelCount,
        static_cast<double>(kLpvStatsReadbackBytes)
            / (1024.0 * 1024.0));
    fmt::println(
        "  grid    {}^3 cell={:.6g}m propagationReach={:.6g}m",
        kLpvGridDimension,
        _lpvGrid.cellSize,
        _lpvGrid.cellSize
            * static_cast<float>(_lpvStatsIterationCount));
    fmt::println(
        "  atomic  Y={:.9g} RGB=({:.9g}, {:.9g}, {:.9g}) "
        "nonzero={} maxSamples={} maxInt={} nearInt32Overflow={}",
        atomic.luminance,
        atomic.integratedRgb[0],
        atomic.integratedRgb[1],
        atomic.integratedRgb[2],
        atomic.nonzeroVoxels,
        maximumSampleCount,
        maximumAtomicInteger,
        nearOverflowComponents);

    double expectedAccumulatedLuminance = 0.0;
    double initialLuminance = 0.0;
    double previousLuminance = 0.0;
    for (int stage = 0; stage <= _lpvStatsIterationCount; ++stage) {
        const auto* volume =
            reinterpret_cast<const vkrenderer::gi::RgbShL1*>(
                bytes + lpv_stats_stage_offset(stage));
        const LpvEnergyStats stats = summarize_lpv_volume(volume);
        if (stage == 0) {
            initialLuminance = stats.luminance;
        }
        const double previousRatio =
            previousLuminance != 0.0
            ? stats.luminance / previousLuminance
            : 0.0;
        const double initialRatio =
            initialLuminance != 0.0
            ? stats.luminance / initialLuminance
            : 0.0;
        fmt::println(
            "  V{:<2}     Y={:.9g} nonzero={:<6} maxL0={:.9g} "
            "stepRatio={:.6g} V0Ratio={:.6g}",
            stage,
            stats.luminance,
            stats.nonzeroVoxels,
            stats.maximumL0,
            stage == 0 ? 1.0 : previousRatio,
            initialRatio);
        if (stage > 0) {
            expectedAccumulatedLuminance += stats.luminance;
        }
        previousLuminance = stats.luminance;
    }

    const auto* accumulatedVolume =
        reinterpret_cast<const vkrenderer::gi::RgbShL1*>(
            bytes + kLpvStatsAccumulationOffset);
    const LpvEnergyStats accumulated =
        summarize_lpv_volume(accumulatedVolume);
    const double accumulationError =
        expectedAccumulatedLuminance != 0.0
        ? (accumulated.luminance - expectedAccumulatedLuminance)
            / expectedAccumulatedLuminance
        : 0.0;
    fmt::println(
        "  accum   Y={:.9g} nonzero={} maxL0={:.9g} "
        "sum(Vn)={:.9g} relativeError={:.6g}",
        accumulated.luminance,
        accumulated.nonzeroVoxels,
        accumulated.maximumL0,
        expectedAccumulatedLuminance,
        accumulationError);

    const auto* geometry = reinterpret_cast<const glm::vec4*>(
        bytes + kLpvStatsGeometryOffset);
    std::size_t nonzeroGeometry = 0;
    float maximumGeometryCoefficient = 0.f;
    for (std::size_t index = 0;
         index < kLpvStatsVoxelCount;
         ++index) {
        bool nonzero = false;
        for (int coefficient = 0; coefficient < 4; ++coefficient) {
            const float magnitude =
                std::abs(geometry[index][coefficient]);
            maximumGeometryCoefficient = std::max(
                maximumGeometryCoefficient, magnitude);
            nonzero = nonzero || magnitude > 1e-7f;
        }
        nonzeroGeometry += nonzero ? 1u : 0u;
    }
    fmt::println(
        "  geometry nonzero={} maxAbsCoefficient={:.9g}",
        nonzeroGeometry,
        maximumGeometryCoefficient);

    _lpvStatsReported = true;
}

VkImageView VulkanEngine::run_bloom(VkCommandBuffer cmd)
{
    const VkExtent2D bloomExtent{
        (_drawExtent.width + 1) / 2,
        (_drawExtent.height + 1) / 2
    };
    const glm::ivec2 fullSize(
        static_cast<int32_t>(_drawExtent.width),
        static_cast<int32_t>(_drawExtent.height));
    const glm::ivec2 halfSize(
        static_cast<int32_t>(bloomExtent.width),
        static_cast<int32_t>(bloomExtent.height));

    auto dispatch = [&](VkImageView inputView,
                        AllocatedImage& outputImage,
                        const BloomPushConstants& pushConstants) {
        VkDescriptorSet descriptorSet =
            get_current_frame()._frameDescriptors.allocate(
                _device, _bloomDescriptorLayout);
        DescriptorWriter writer;
        writer.write_image(
            0, inputView, _defaultSamplerLinear,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writer.write_image(
            1, outputImage.imageView, VK_NULL_HANDLE,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        writer.update_set(_device, descriptorSet);

        vkCmdBindPipeline(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _bloomPipeline);
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            _bloomPipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        vkCmdPushConstants(
            cmd, _bloomPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(BloomPushConstants), &pushConstants);
        vkCmdDispatch(
            cmd,
            (static_cast<uint32_t>(pushConstants.outputSize.x) + 7) / 8,
            (static_cast<uint32_t>(pushConstants.outputSize.y) + 7) / 8,
            1);
    };

    // Bright extraction and a 2x2 box downsample happen together.
    vkutil::transition_image(
        cmd, _bloomImages[0].image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    dispatch(
        _drawImage.imageView,
        _bloomImages[0],
        BloomPushConstants{
            .sourceSize = fullSize,
            .outputSize = halfSize,
            .direction = glm::ivec2(0),
            .threshold = rendererSettings.bloomThreshold,
            .radius = 0.f
        });
    vkutil::transition_image(
        cmd, _bloomImages[0].image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // The UI radius is expressed in full-resolution pixels; both Gaussian
    // passes operate at half resolution.
    const float halfResolutionRadius =
        std::max(rendererSettings.bloomRadius * 0.5f, 0.5f);
    vkutil::transition_image(
        cmd, _bloomImages[1].image,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    dispatch(
        _bloomImages[0].imageView,
        _bloomImages[1],
        BloomPushConstants{
            .sourceSize = halfSize,
            .outputSize = halfSize,
            .direction = glm::ivec2(1, 0),
            .threshold = 0.f,
            .radius = halfResolutionRadius
        });
    vkutil::transition_image(
        cmd, _bloomImages[1].image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    vkutil::transition_image(
        cmd, _bloomImages[0].image,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_LAYOUT_GENERAL);
    dispatch(
        _bloomImages[1].imageView,
        _bloomImages[0],
        BloomPushConstants{
            .sourceSize = halfSize,
            .outputSize = halfSize,
            .direction = glm::ivec2(0, 1),
            .threshold = 0.f,
            .radius = halfResolutionRadius
        });
    vkutil::transition_image(
        cmd, _bloomImages[0].image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    return _bloomImages[0].imageView;
}

VkImage VulkanEngine::draw_post_process(VkCommandBuffer cmd) {
    vkutil::transition_image(
        cmd, _drawImage.image,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    const bool rawDebug = rendererSettings.debugView != 0;
    VkImageView bloomView = _blackImage.imageView;
    if (!rawDebug && rendererSettings.bloomStrength > 0.f) {
        bloomView = run_bloom(cmd);
    }

    vkutil::transition_image(
        cmd, _toneMappedImage.image,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL);

    ToneMapData toneData{};
    toneData.renderSize = glm::vec4(_drawExtent.width, _drawExtent.height, 0.f, 0.f);
    toneData.settings = glm::vec4(
        rendererSettings.exposure,
        rendererSettings.bloomStrength,
        rawDebug ? 1.f : 0.f,
        0.f);
    AllocatedBuffer toneBuffer = create_buffer(sizeof(ToneMapData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<ToneMapData*>(toneBuffer.allocation->GetMappedData()) = toneData;
    flush_buffer(toneBuffer);
    get_current_frame()._deletionQueue.push_function([=, this]() { destroy_buffer(toneBuffer); });

    VkDescriptorSet toneSet = get_current_frame()._frameDescriptors.allocate(_device, _toneMapDescriptorLayout);
    DescriptorWriter toneWriter;
    toneWriter.write_image(0, _drawImage.imageView, _defaultSamplerLinear, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    toneWriter.write_image(1, _toneMappedImage.imageView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    toneWriter.write_buffer(2, toneBuffer.buffer, sizeof(ToneMapData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    toneWriter.write_image(
        3, bloomView, _defaultSamplerLinear,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    toneWriter.update_set(_device, toneSet);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _toneMapPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _toneMapPipelineLayout,
        0, 1, &toneSet, 0, nullptr);
    vkCmdDispatch(cmd, static_cast<uint32_t>(std::ceil(_drawExtent.width / 8.0)),
        static_cast<uint32_t>(std::ceil(_drawExtent.height / 8.0)), 1);

    vkutil::transition_image(
        cmd, _toneMappedImage.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(
        cmd, _finalImage.image,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorSet fxaaSet =
        get_current_frame()._frameDescriptors.allocate(
            _device, _fxaaDescriptorLayout);
    DescriptorWriter fxaaWriter;
    fxaaWriter.write_image(
        0, _toneMappedImage.imageView, _defaultSamplerLinear,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    fxaaWriter.write_image(
        1, _finalImage.imageView, VK_NULL_HANDLE,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    fxaaWriter.update_set(_device, fxaaSet);

    FxaaPushConstants fxaaData{
        .renderSize = glm::ivec2(
            static_cast<int32_t>(_drawExtent.width),
            static_cast<int32_t>(_drawExtent.height)),
        .enabled = rendererSettings.fxaa
                && rendererSettings.debugView == 0
            ? 1 : 0,
        .encodeSrgb = _swapchainUsesSrgbFormat ? 0 : 1
    };
    vkCmdBindPipeline(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _fxaaPipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _fxaaPipelineLayout,
        0, 1, &fxaaSet, 0, nullptr);
    vkCmdPushConstants(
        cmd, _fxaaPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
        0, sizeof(FxaaPushConstants), &fxaaData);
    vkCmdDispatch(
        cmd,
        (_drawExtent.width + 7) / 8,
        (_drawExtent.height + 7) / 8,
        1);
    vkutil::transition_image(
        cmd, _finalImage.image,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    return _finalImage.image;
}

void VulkanEngine::run()
{
    SDL_Event e;
    bool bQuit = false;

    // main loop
    while (!bQuit) {
        // Handle events on queue
        while (SDL_PollEvent(&e) != 0) {
            // close the window when user alt-f4s or clicks the X button
            if (e.type == SDL_QUIT)
                bQuit = true;

            if (e.type == SDL_WINDOWEVENT) {
                if (e.window.event == SDL_WINDOWEVENT_MINIMIZED) {
                    stop_rendering = true;
                }
                if (e.window.event == SDL_WINDOWEVENT_RESTORED) {
                    stop_rendering = false;
                }
                if (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED
                    || e.window.event == SDL_WINDOWEVENT_RESIZED) {
                    resize_requested = true;
                }
            }

            ImGui_ImplSDL2_ProcessEvent(&e);
            ImGuiIO& io = ImGui::GetIO();
            mainCamera.processSDLEvent(e, io.WantCaptureMouse, io.WantCaptureKeyboard);
        }

        // do not draw if we are minimized
        if (stop_rendering) {
            // throttle the speed to avoid the endless spinning
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        if (resize_requested) {
            resize_swapchain();
        }

        // imgui new frame
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(16.f, 16.f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(390.f, 520.f), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Renderer", nullptr, ImGuiWindowFlags_NoCollapse)) {
            ImGui::PushItemWidth(210.f);
            ImGui::Text("%.1f ms  %.0f FPS", 1000.f / ImGui::GetIO().Framerate, ImGui::GetIO().Framerate);

            ImGui::SliderFloat("Render scale", &rendererSettings.renderScale, 0.3f, 1.f);
            ImGui::SliderFloat("Move speed", &mainCamera.moveSpeed, 0.5f, 10.f, "%.1f");
            ImGui::Checkbox("Frustum culling", &rendererSettings.frustumCulling);
            ImGui::Text("Frustum visible %u / %u",
                renderStats.visibleObjects, renderStats.totalObjects);
            ImGui::Text("Frustum culled: %u", renderStats.frustumCulled);
            ImGui::Text("Draws: main %u  shadow %u  RSM %u",
                renderStats.mainDraws,
                renderStats.shadowDraws,
                renderStats.rsmDraws);

            ImGui::Separator();
            const char* debugViews[] = {
                "Final", "Albedo", "Normal", "Metallic", "Roughness",
                "Direct", "Shadow", "Emissive", "Shadow cascades",
                "Indirect diffuse", "Direct + GI", "LPV irradiance"
            };
            ImGui::Combo("Debug view", &rendererSettings.debugView,
                debugViews, IM_ARRAYSIZE(debugViews));
            ImGui::SliderFloat("Sun intensity", &rendererSettings.sunIntensity, 0.f, 20.f);
            ImGui::SliderFloat("Normal strength", &rendererSettings.normalStrength, 0.f, 2.f);
            ImGui::SliderFloat("Emissive strength", &rendererSettings.emissiveStrength, 0.f, 10.f);
            ImGui::SliderFloat(
                "Shadow distance",
                &rendererSettings.shadowDistance,
                10.f, 300.f, "%.0f");
            ImGui::SliderFloat(
                "Cascade split lambda",
                &rendererSettings.shadowSplitLambda,
                0.f, 1.f, "%.2f");
            ImGui::SliderFloat(
                "Cascade transition",
                &rendererSettings.shadowTransitionFraction,
                0.f, 0.2f, "%.2f");
            ImGui::SliderFloat(
                "Shadow normal bias",
                &rendererSettings.shadowNormalBias,
                0.f, 3.f, "%.2f");

            ImGui::Separator();
            ImGui::Checkbox("LPV GI", &rendererSettings.lpvGi);
            ImGui::SliderFloat(
                "GI intensity",
                &rendererSettings.giIntensity,
                0.f, 4.f, "%.2f");
            ImGui::SliderInt(
                "Propagation iterations",
                &rendererSettings.lpvPropagationIterations,
                1, 16);
            ImGui::SliderFloat(
                "Propagation factor",
                &rendererSettings.lpvPropagationFactor,
                0.f, 1.f, "%.2f");
            ImGui::SliderFloat(
                "Geometry occlusion",
                &rendererSettings.lpvGeometryOcclusion,
                0.f, 1.f, "%.2f");
            ImGui::SliderFloat(
                "Injection bias",
                &rendererSettings.lpvInjectionBias,
                0.f, 2.f, "%.2f");

            ImGui::Separator();
            const char* msaaLabel = _msaaSamples == VK_SAMPLE_COUNT_4_BIT
                ? "MSAA 4x" : "MSAA 2x";
            const char* antiAliasingModes[] = { "Off", msaaLabel };
            int antiAliasingMode =
                rendererSettings.antiAliasing == AntiAliasingMode::Msaa
                ? 1 : 0;
            int antiAliasingModeCount =
                _msaaSamples == VK_SAMPLE_COUNT_1_BIT
                ? 1 : IM_ARRAYSIZE(antiAliasingModes);
            if (ImGui::Combo("Anti-aliasing", &antiAliasingMode,
                    antiAliasingModes, antiAliasingModeCount)) {
                rendererSettings.antiAliasing =
                    antiAliasingMode == 1
                    ? AntiAliasingMode::Msaa
                    : AntiAliasingMode::None;
            }
            if (rendererSettings.antiAliasing == AntiAliasingMode::Msaa
                    && _msaaSamples != VK_SAMPLE_COUNT_1_BIT) {
                ImGui::Text("Hardware coverage MSAA, %ux",
                    static_cast<uint32_t>(_msaaSamples));
            }
            ImGui::Checkbox("FXAA", &rendererSettings.fxaa);
            ImGui::TextUnformatted(
                "MSAA handles geometry coverage; FXAA filters final contrast.");
            ImGui::SliderFloat("Exposure", &rendererSettings.exposure, 0.1f, 5.f);
            ImGui::SliderFloat("Bloom threshold", &rendererSettings.bloomThreshold, 0.f, 5.f);
            ImGui::SliderFloat("Bloom strength", &rendererSettings.bloomStrength, 0.f, 2.f);
            ImGui::SliderFloat("Bloom radius", &rendererSettings.bloomRadius, 1.f, 24.f);
            ImGui::PopItemWidth();
        }
        ImGui::End();

        ImGui::Render();


        draw();
        if (_config.frameLimit.has_value()
            && static_cast<uint64_t>(_frameNumber)
                >= *_config.frameLimit) {
            bQuit = true;
        }
    }
}

// 创建 instance、开启 validation layer、创建 surface、选择 GPU、创建逻辑设备
void VulkanEngine::init_vulkan() {
    // --- 创建 instance
#ifdef VKRENDERER_VALIDATION_LAYER_PATH
    if constexpr (bUseValidationLayers) {
        std::string layerPath = VKRENDERER_VALIDATION_LAYER_PATH;
        if (const char* existingPath = SDL_getenv("VK_LAYER_PATH");
            existingPath && existingPath[0] != '\0') {
#ifdef _WIN32
            layerPath += ';';
#else
            layerPath += ':';
#endif
            layerPath += existingPath;
        }
        if (SDL_setenv("VK_LAYER_PATH", layerPath.c_str(), 1) != 0) {
            throw std::runtime_error(
                std::string("Could not configure Vulkan validation layer path: ")
                + SDL_GetError());
        }
    }
#endif

    auto getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        SDL_Vulkan_GetVkGetInstanceProcAddr());
    if (!getInstanceProcAddr) {
        throw std::runtime_error(
            std::string("SDL could not load the Vulkan loader: ") + SDL_GetError());
    }
    vkb::InstanceBuilder builder{ getInstanceProcAddr };
    // 封装了 instance 创建的过程，总之设置 api version 等、设置 validation layer 以及消息回调
    auto inst_ret = builder.set_app_name("VkRenderer")
        .request_validation_layers(bUseValidationLayers)
        .use_default_debug_messenger()
        .require_api_version(1, 2, 0)
        .build();
    if (!inst_ret) {
        throw std::runtime_error(
            "Failed to create Vulkan instance: " + inst_ret.error().message());
    }
    // 包含了 instance、debug messenger 等
    vkb::Instance vkb_inst = inst_ret.value();
    _instance = vkb_inst.instance;
    _debugMessenger = vkb_inst.debug_messenger;
    // --- 结束创建 instance

    // ---
    if (SDL_Vulkan_CreateSurface(_window, _instance, &_surface) != SDL_TRUE) {
        throw std::runtime_error(std::string("SDL_Vulkan_CreateSurface failed: ") + SDL_GetError());
    }

    VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamicRendering{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR,
        .dynamicRendering = VK_TRUE
    };
    VkPhysicalDeviceSynchronization2FeaturesKHR synchronization2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR,
        .synchronization2 = VK_TRUE
    };

    VkPhysicalDeviceVulkan12Features features12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    features12.bufferDeviceAddress = true;

    // 花括号进行初始化：uniform initialization，禁止 narrowing conversions、初始化更加明确（避免使用括号被当成函数）
    // 使用 vbs 挑选合适的 gpu
    vkb::PhysicalDeviceSelector selector{ vkb_inst };
    auto physicalDeviceResult = selector
        .set_minimum_version(1, 2)
        .add_required_extension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)
        .add_required_extension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)
        .add_required_extension_features(dynamicRendering)
        .add_required_extension_features(synchronization2)
        .set_required_features_12(features12)
        .set_surface(_surface)
        .select();
    if (!physicalDeviceResult) {
        throw std::runtime_error(
            "Failed to select Vulkan device: " + physicalDeviceResult.error().message());
    }
    vkb::PhysicalDevice physicalDevice = physicalDeviceResult.value();
    require_hdr_post_process_support(physicalDevice.physical_device);

    vkb::DeviceBuilder deviceBuilder{ physicalDevice };
    auto deviceResult = deviceBuilder.build();
    if (!deviceResult) {
        throw std::runtime_error(
            "Failed to create Vulkan device: " + deviceResult.error().message());
    }
    vkb::Device vkbDevice = deviceResult.value();

    _device = vkbDevice.device;
    _chosenGPU = physicalDevice.physical_device;
    _depthFormat = choose_depth_format(_chosenGPU);
    _msaaSamples = choose_msaa_sample_count(_chosenGPU, _depthFormat);
    if (_msaaSamples == VK_SAMPLE_COUNT_1_BIT) {
        fmt::println("Hardware MSAA is unavailable for the HDR/depth render-target formats");
    } else {
        fmt::println("Hardware MSAA mode: {}x", static_cast<uint32_t>(_msaaSamples));
    }
    vkapi::load_device_functions(_device);

    // queue
    auto queueResult = vkbDevice.get_queue(vkb::QueueType::graphics);
    auto queueFamilyResult = vkbDevice.get_queue_index(vkb::QueueType::graphics);
    if (!queueResult || !queueFamilyResult) {
        throw std::runtime_error("Failed to obtain Vulkan graphics queue");
    }
    _graphicsQueue = queueResult.value();
    _graphicsQueueFamily = queueFamilyResult.value();
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        _chosenGPU, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(
        _chosenGPU, &queueFamilyCount, queueFamilies.data());
    if (_graphicsQueueFamily >= queueFamilies.size()
        || (queueFamilies[_graphicsQueueFamily].queueFlags
            & VK_QUEUE_COMPUTE_BIT) == 0) {
        throw std::runtime_error(
            "VkRenderer requires one queue family supporting graphics and compute");
    }

    // init vma
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.device = _device;
    allocatorInfo.physicalDevice = _chosenGPU;
    allocatorInfo.instance = _instance;
    allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vmaCreateAllocator(&allocatorInfo, &_allocator));

    _mainDeletionQueue.push_function([&]() {
        vmaDestroyAllocator(_allocator);
    });
}
void VulkanEngine::init_swapchain() {
    int drawableWidth = static_cast<int>(_windowExtent.width);
    int drawableHeight = static_cast<int>(_windowExtent.height);
    SDL_Vulkan_GetDrawableSize(_window, &drawableWidth, &drawableHeight);
    create_swapchain(static_cast<uint32_t>(drawableWidth), static_cast<uint32_t>(drawableHeight));
    create_render_targets();

    _mainDeletionQueue.push_function([this]() { destroy_render_targets(); });
}

void VulkanEngine::init_gi_resources()
{
    const VkExtent3D rsmExtent{
        kRsmResolution, kRsmResolution, 1u
    };
    constexpr VkFormat rsmFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    _rsmDepthImage = create_image(
        rsmExtent,
        _depthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT);
    _rsmNormalImage = create_image(
        rsmExtent,
        rsmFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT);
    _rsmFluxImage = create_image(
        rsmExtent,
        rsmFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT);

    constexpr std::size_t voxelCount =
        static_cast<std::size_t>(kLpvGridDimension)
        * kLpvGridDimension * kLpvGridDimension;
    constexpr VkBufferUsageFlags volumeUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    _lpvAtomicInjection = create_buffer(
        voxelCount * sizeof(AtomicLpvVoxel),
        volumeUsage,
        VMA_MEMORY_USAGE_GPU_ONLY);
    for (AllocatedBuffer& propagation : _lpvPropagation) {
        propagation = create_buffer(
            voxelCount * sizeof(vkrenderer::gi::RgbShL1),
            volumeUsage,
            VMA_MEMORY_USAGE_GPU_ONLY);
    }
    _lpvAccumulation = create_buffer(
        voxelCount * sizeof(vkrenderer::gi::RgbShL1),
        volumeUsage,
        VMA_MEMORY_USAGE_GPU_ONLY);
    _lpvGeometry = create_buffer(
        voxelCount * sizeof(glm::vec4),
        volumeUsage,
        VMA_MEMORY_USAGE_GPU_ONLY);
    if (_config.lpvStats) {
        _lpvStatsReadback = create_buffer(
            kLpvStatsReadbackBytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_GPU_TO_CPU);
    }

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(_chosenGPU, &properties);
    const VkDeviceSize largestBuffer =
        voxelCount * sizeof(AtomicLpvVoxel);
    if (largestBuffer > properties.limits.maxStorageBufferRange) {
        throw std::runtime_error(
            "Selected GPU cannot address the LPV storage-buffer range");
    }

    _mainDeletionQueue.push_function([this]() {
        destroy_buffer(_lpvStatsReadback);
        destroy_buffer(_lpvGeometry);
        destroy_buffer(_lpvAccumulation);
        destroy_buffer(_lpvPropagation[1]);
        destroy_buffer(_lpvPropagation[0]);
        destroy_buffer(_lpvAtomicInjection);
        destroy_image(_rsmFluxImage);
        destroy_image(_rsmNormalImage);
        destroy_image(_rsmDepthImage);
    });
}

void VulkanEngine::create_render_targets()
{
    const VkExtent3D frameExtent{ _swapchainExtent.width, _swapchainExtent.height, 1 };
    constexpr VkFormat hdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

    _drawImage = create_image(frameExtent, hdrFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT);
    _depthImage = create_image(frameExtent, _depthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);

    if (_msaaSamples != VK_SAMPLE_COUNT_1_BIT) {
        // Multisampled images are attachment-only. Dynamic Rendering resolves
        // the finished HDR color into _drawImage.
        _msaaColorImage = create_image(frameExtent, hdrFormat,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            false, _msaaSamples);
        _msaaDepthImage = create_image(frameExtent, _depthFormat,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, false, _msaaSamples);
    }

    const VkExtent3D bloomExtent{
        (frameExtent.width + 1) / 2,
        (frameExtent.height + 1) / 2,
        1
    };
    for (AllocatedImage& bloomImage : _bloomImages) {
        bloomImage = create_image(
            bloomExtent, hdrFormat,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    }
    _toneMappedImage = create_image(frameExtent, hdrFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _finalImage = create_image(frameExtent, hdrFormat,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    const VkExtent3D shadowExtent{ _shadowExtent.width, _shadowExtent.height, 1 };
    _shadowDepthImage = create_image(
        shadowExtent,
        _depthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT,
        false,
        VK_SAMPLE_COUNT_1_BIT,
        static_cast<uint32_t>(vkrenderer::shadows::kCascadeCount),
        VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    for (uint32_t layer = 0;
         layer < static_cast<uint32_t>(_shadowLayerViews.size());
         ++layer) {
        VkImageViewCreateInfo layerViewInfo =
            vkinit::imageview_create_info(
                _depthFormat,
                _shadowDepthImage.image,
                VK_IMAGE_ASPECT_DEPTH_BIT);
        layerViewInfo.subresourceRange.baseArrayLayer = layer;
        layerViewInfo.subresourceRange.layerCount = 1;
        VK_CHECK(vkCreateImageView(
            _device, &layerViewInfo, nullptr,
            &_shadowLayerViews[layer]));
    }

    _drawExtent = _swapchainExtent;
}

void VulkanEngine::destroy_render_targets()
{
    destroy_image(_drawImage);
    destroy_image(_depthImage);
    if (_msaaColorImage.image != VK_NULL_HANDLE) {
        destroy_image(_msaaColorImage);
        destroy_image(_msaaDepthImage);
    }
    destroy_image(_bloomImages[0]);
    destroy_image(_bloomImages[1]);
    destroy_image(_toneMappedImage);
    destroy_image(_finalImage);
    for (VkImageView& layerView : _shadowLayerViews) {
        if (layerView != VK_NULL_HANDLE) {
            vkDestroyImageView(_device, layerView, nullptr);
            layerView = VK_NULL_HANDLE;
        }
    }
    destroy_image(_shadowDepthImage);

    _drawImage = {};
    _depthImage = {};
    _msaaColorImage = {};
    _msaaDepthImage = {};
    _bloomImages[0] = {};
    _bloomImages[1] = {};
    _toneMappedImage = {};
    _finalImage = {};
    _shadowDepthImage = {};
}
void VulkanEngine::init_commands() {
    VkCommandPoolCreateInfo commandPoolInfo = vkinit::command_pool_create_info(_graphicsQueueFamily, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
    // 为每个 frameData 创建 cmd pool 和对应的 cmd buffer
    for (auto & _frame : _frames) {
        VK_CHECK(vkCreateCommandPool(_device, &commandPoolInfo, nullptr, &_frame._commandPool));
        VkCommandBufferAllocateInfo cmdAllocInfo = vkinit::command_buffer_allocate_info(_frame._commandPool, 1);
        VK_CHECK(vkAllocateCommandBuffers(_device, &cmdAllocInfo, &_frame._mainCommandBuffer));
    }

    VK_CHECK(vkCreateCommandPool(_device, &commandPoolInfo, nullptr, &_immCommandPool));
    VkCommandBufferAllocateInfo cmdAllocInfo = vkinit::command_buffer_allocate_info(_immCommandPool, 1);
    VK_CHECK(vkAllocateCommandBuffers(_device, &cmdAllocInfo, &_immCommandBuffer));

    _mainDeletionQueue.push_function([this]() {
        vkDestroyCommandPool(_device, _immCommandPool, nullptr);
    });
}
void VulkanEngine::init_sync_structures() {
    // VK_FENCE_CREATE_SIGNALED_BIT: 允许等待一个新创建的 fence
    VkFenceCreateInfo fenceCreateInfo = vkinit::fence_create_info(VK_FENCE_CREATE_SIGNALED_BIT);
    VkSemaphoreCreateInfo semaphoreCreateInfo = vkinit::semaphore_create_info();

    for (int i = 0; i < FRAME_OVERLAP; i++) {
        VK_CHECK(vkCreateFence(_device, &fenceCreateInfo, nullptr, &_frames[i]._renderFence));
        VK_CHECK(vkCreateSemaphore(_device, &semaphoreCreateInfo, nullptr, &_frames[i]._swapchainSemaphore));
    }

    VK_CHECK(vkCreateFence(_device, &fenceCreateInfo, nullptr, &_immFence));
    _mainDeletionQueue.push_function([this]() {
        vkDestroyFence(_device, _immFence, nullptr);
    });
}

// 立即执行一段 GPU 命令，并阻塞 CPU 直到这段命令结束
void VulkanEngine::immediate_submit(std::function<void(VkCommandBuffer cmd)>&& function) {
    VK_CHECK(vkResetFences(_device, 1, &_immFence));
    VK_CHECK(vkResetCommandBuffer(_immCommandBuffer, 0));

    VkCommandBuffer cmd = _immCommandBuffer;

    VkCommandBufferBeginInfo cmdBeginInfo = vkinit::command_buffer_begin_info(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    VK_CHECK(vkBeginCommandBuffer(cmd, &cmdBeginInfo));
    function(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkCommandBufferSubmitInfo cmdInfo = vkinit::command_buffer_submit_info(cmd);
    VkSubmitInfo2 submit = vkinit::submit_info(&cmdInfo, nullptr, nullptr);

    VK_CHECK(vkapi::queue_submit2(_graphicsQueue, 1, &submit, _immFence));
    VK_CHECK(vkWaitForFences(_device, 1, &_immFence, true, 9999999999));
}

void VulkanEngine::create_swapchain(uint32_t width, uint32_t height) {
    // 设置设备、surface、精度、present mode、分辨率、usage 等
    vkb::SwapchainBuilder swapchain_builder{ _chosenGPU, _device, _surface };
    _swapchainImageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    auto swapchainResult = swapchain_builder
        .set_desired_format(VkSurfaceFormatKHR{ .format = _swapchainImageFormat, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
        .set_desired_extent(width, height)
        .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        .build();
    if (!swapchainResult) {
        throw std::runtime_error(
            "Failed to create Vulkan swapchain: " + swapchainResult.error().message());
    }
    vkb::Swapchain vkbSwapchain = swapchainResult.value();

    _swapchainExtent = vkbSwapchain.extent;
    _swapchainImageFormat = vkbSwapchain.image_format;
    VkFormatProperties swapchainFormatProperties{};
    vkGetPhysicalDeviceFormatProperties(
        _chosenGPU, _swapchainImageFormat, &swapchainFormatProperties);
    if ((swapchainFormatProperties.optimalTilingFeatures
            & VK_FORMAT_FEATURE_BLIT_DST_BIT) == 0) {
        throw std::runtime_error(
            "Selected swapchain format does not support blit destinations");
    }
    _swapchainUsesSrgbFormat = _swapchainImageFormat == VK_FORMAT_B8G8R8A8_SRGB
        || _swapchainImageFormat == VK_FORMAT_R8G8B8A8_SRGB;
    _swapchain = vkbSwapchain.swapchain;
    auto imagesResult = vkbSwapchain.get_images();
    auto imageViewsResult = vkbSwapchain.get_image_views();
    if (!imagesResult || !imageViewsResult) {
        throw std::runtime_error("Failed to obtain Vulkan swapchain images");
    }
    _swapchainImages = imagesResult.value();
    _swapchainImageViews = imageViewsResult.value();

    VkSemaphoreCreateInfo semaphoreInfo = vkinit::semaphore_create_info();
    _renderSemaphores.resize(_swapchainImages.size());
    for (VkSemaphore& semaphore : _renderSemaphores) {
        VK_CHECK(vkCreateSemaphore(_device, &semaphoreInfo, nullptr, &semaphore));
    }

}

void VulkanEngine::destroy_swapchain() {
    for (auto & _swapchainImageView : _swapchainImageViews) {
        vkDestroyImageView(_device, _swapchainImageView, nullptr);
    }
    for (VkSemaphore semaphore : _renderSemaphores) {
        vkDestroySemaphore(_device, semaphore, nullptr);
    }
    vkDestroySwapchainKHR(_device, _swapchain, nullptr);
    _swapchainImageViews.clear();
    _swapchainImages.clear();
    _renderSemaphores.clear();
}

void VulkanEngine::init_imgui() {
	// 1: create descriptor pool for IMGUI
	//  the size of the pool is very oversize, but it's copied from imgui demo
	//  itself.
	VkDescriptorPoolSize pool_sizes[] = { { VK_DESCRIPTOR_TYPE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000 } };

	VkDescriptorPoolCreateInfo pool_info = {};
	pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
	pool_info.maxSets = 1000;
	pool_info.poolSizeCount = (uint32_t)std::size(pool_sizes);
	pool_info.pPoolSizes = pool_sizes;

	VkDescriptorPool imguiPool;
	VK_CHECK(vkCreateDescriptorPool(_device, &pool_info, nullptr, &imguiPool));

	// 2: initialize imgui library

	// this initializes the core structures of imgui
	ImGui::CreateContext();

	// this initializes imgui for SDL
	ImGui_ImplSDL2_InitForVulkan(_window);

	// this initializes imgui for Vulkan
	ImGui_ImplVulkan_InitInfo init_info = {};
	init_info.Instance = _instance;
	init_info.PhysicalDevice = _chosenGPU;
	init_info.Device = _device;
	init_info.Queue = _graphicsQueue;
	init_info.DescriptorPool = imguiPool;
	init_info.MinImageCount = 3;
	init_info.ImageCount = 3;
	init_info.UseDynamicRendering = true;

	//dynamic rendering parameters for imgui to use
	init_info.PipelineRenderingCreateInfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
	init_info.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
	init_info.PipelineRenderingCreateInfo.pColorAttachmentFormats = &_swapchainImageFormat;


	init_info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

	ImGui_ImplVulkan_Init(&init_info);

	ImGui_ImplVulkan_CreateFontsTexture();

	// add the destroy the imgui created structures
		_mainDeletionQueue.push_function([this, imguiPool]() {
		ImGui_ImplVulkan_Shutdown();
		vkDestroyDescriptorPool(_device, imguiPool, nullptr);
	});
}

void VulkanEngine::draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView) {
    VkRenderingAttachmentInfo colorAttachment = vkinit::attachment_info(targetImageView, nullptr, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingInfo renderInfo = vkinit::rendering_info(_swapchainExtent, &colorAttachment, nullptr);

    vkapi::cmd_begin_rendering(cmd, &renderInfo);

    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);

    vkapi::cmd_end_rendering(cmd);
}

void VulkanEngine::draw_geometry(VkCommandBuffer cmd) {
    //allocate a new uniform buffer for the scene data
    AllocatedBuffer gpuSceneDataBuffer = create_buffer(sizeof(GPUSceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);

    //add it to the deletion queue of this frame so it gets deleted once its been used
    get_current_frame()._deletionQueue.push_function([=, this]() {
        destroy_buffer(gpuSceneDataBuffer);
        });

    // CPU 写上 GPU
    GPUSceneData* sceneUniformData = (GPUSceneData*)gpuSceneDataBuffer.allocation->GetMappedData();
    *sceneUniformData = sceneData;
    flush_buffer(gpuSceneDataBuffer);

    // 分配描述符集
    VkDescriptorSet globalDescriptor = get_current_frame()._frameDescriptors.allocate(_device, _gpuSceneDataDescriptorLayout);
    // 绑定描述符和数据
    DescriptorWriter writer;
    writer.write_buffer(0, gpuSceneDataBuffer.buffer, sizeof(GPUSceneData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(1, _shadowDepthImage.imageView, _shadowSampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_buffer(
        2, _lpvAccumulation.buffer, VK_WHOLE_SIZE, 0,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    writer.update_set(_device, globalDescriptor);

    VkClearValue clearValue{};
    clearValue.color = { { 0.02f, 0.02f, 0.025f, 1.f } };
    const bool useMsaa =
        rendererSettings.antiAliasing == AntiAliasingMode::Msaa
        && _msaaSamples != VK_SAMPLE_COUNT_1_BIT;
    VkImageView colorView = useMsaa ? _msaaColorImage.imageView : _drawImage.imageView;
    VkImageView depthView = useMsaa ? _msaaDepthImage.imageView : _depthImage.imageView;
    VkRenderingAttachmentInfo colorAttachment = vkinit::attachment_info(
        colorView, &clearValue, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (useMsaa) {
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colorAttachment.resolveImageView = _drawImage.imageView;
        colorAttachment.resolveImageLayout =
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    VkRenderingAttachmentInfo depthAttachment = vkinit::depth_attachment_info(
        depthView, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    if (useMsaa) {
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }

    VkRenderingInfo renderInfo = vkinit::rendering_info(
        _drawExtent, &colorAttachment, &depthAttachment);
    vkapi::cmd_begin_rendering(cmd, &renderInfo);

    //set dynamic viewport and scissor
    VkViewport viewport = {};
    viewport.x = 0;
    viewport.y = 0;
    viewport.width = static_cast<float>(_drawExtent.width);
    viewport.height = static_cast<float>(_drawExtent.height);
    viewport.minDepth = 0.f;
    viewport.maxDepth = 1.f;

    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor = {};
    scissor.offset.x = 0;
    scissor.offset.y = 0;
    scissor.extent.width = _drawExtent.width;
    scissor.extent.height = _drawExtent.height;

    vkCmdSetScissor(cmd, 0, 1, &scissor);

    auto draw = [&](const RenderObject& draw) {
        MaterialPipeline* pipeline = useMsaa
            ? draw.material->msaaPipeline : draw.material->pipeline;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline->layout, 0, 1, &globalDescriptor, 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipeline->layout, 1, 1, &draw.material->materialSet, 0, nullptr);

        vkCmdBindIndexBuffer(cmd, draw.indexBuffer, 0, VK_INDEX_TYPE_UINT32);

        GPUDrawPushConstants pushConstants{};
        pushConstants.vertexBuffer = draw.vertexBufferAddress;
        pushConstants.worldMatrix = draw.transform;
        vkCmdPushConstants(cmd, pipeline->layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
            sizeof(GPUDrawPushConstants), &pushConstants);

        vkCmdDrawIndexed(cmd, draw.indexCount, 1, draw.firstIndex, 0, 0);
        ++renderStats.mainDraws;
    };

    for (auto& r : visibleDrawContext.OpaqueSurfaces) {
        draw(r);
    }

    for (auto& r : visibleDrawContext.TransparentSurfaces) {
        draw(r);
    }

    vkapi::cmd_end_rendering(cmd);
}

AllocatedBuffer VulkanEngine::create_buffer(size_t allocSize, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage)
{
    // allocate buffer
    VkBufferCreateInfo bufferInfo = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.pNext = nullptr;
    bufferInfo.size = allocSize;

    bufferInfo.usage = usage;

    VmaAllocationCreateInfo vmaallocInfo = {};
    // GPU/CPU 访问权限
    vmaallocInfo.usage = memoryUsage;
    if (memoryUsage != VMA_MEMORY_USAGE_GPU_ONLY) {
        vmaallocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }
    AllocatedBuffer newBuffer;

    // allocate the buffer
    VK_CHECK(vmaCreateBuffer(_allocator, &bufferInfo, &vmaallocInfo, &newBuffer.buffer, &newBuffer.allocation,
        &newBuffer.info));

    return newBuffer;
}

void VulkanEngine::flush_buffer(
    const AllocatedBuffer& buffer, VkDeviceSize offset, VkDeviceSize size)
{
    // VMA makes this a no-op for HOST_COHERENT allocations and handles
    // nonCoherentAtomSize alignment otherwise.
    VK_CHECK(vmaFlushAllocation(
        _allocator, buffer.allocation, offset, size));
}

void VulkanEngine::destroy_buffer(const AllocatedBuffer& buffer)
{
    if (buffer.buffer != VK_NULL_HANDLE
        && buffer.allocation != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            _allocator, buffer.buffer, buffer.allocation);
    }
}

GPUMeshBuffers VulkanEngine::uploadMesh(std::span<uint32_t> indices, std::span<Vertex> vertices)
{
    const size_t vertexBufferSize = vertices.size() * sizeof(Vertex);
    const size_t indexBufferSize = indices.size() * sizeof(uint32_t);

    GPUMeshBuffers newSurface;

    //create vertex buffer
    newSurface.vertexBuffer = create_buffer(vertexBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY);

    //find the adress of the vertex buffer
    VkBufferDeviceAddressInfo deviceAdressInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = newSurface.vertexBuffer.buffer };
    newSurface.vertexBufferAddress = vkGetBufferDeviceAddress(_device, &deviceAdressInfo);

    //create index buffer
    newSurface.indexBuffer = create_buffer(indexBufferSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY);

    // 上面的 buffer 是 GPU only 的，cpu 先写进下面的 buffer
    AllocatedBuffer staging = create_buffer(vertexBufferSize + indexBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_ONLY);

    void* data = staging.allocation->GetMappedData();

    // copy vertex buffer
    memcpy(data, vertices.data(), vertexBufferSize);
    // copy index buffer
    memcpy((char*)data + vertexBufferSize, indices.data(), indexBufferSize);
    flush_buffer(staging);

    // 这里是 immediate_submit 的形参是 lambda，这个 lambda 相当于 std::function<void(VkCommandBuffer cmd)>&& function
    immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy vertexCopy{ 0 };
        vertexCopy.dstOffset = 0;
        vertexCopy.srcOffset = 0;
        vertexCopy.size = vertexBufferSize;

        vkCmdCopyBuffer(cmd, staging.buffer, newSurface.vertexBuffer.buffer, 1, &vertexCopy);

        VkBufferCopy indexCopy{ 0 };
        indexCopy.dstOffset = 0;
        indexCopy.srcOffset = vertexBufferSize;
        indexCopy.size = indexBufferSize;

        vkCmdCopyBuffer(cmd, staging.buffer, newSurface.indexBuffer.buffer, 1, &indexCopy);
    });

    destroy_buffer(staging);

    return newSurface;
}

void VulkanEngine::init_default_data() {
    // Default white texture used by materials with missing inputs.
    uint32_t white = glm::packUnorm4x8(glm::vec4(1, 1, 1, 1));
    _whiteImage = create_image((void*)&white, VkExtent3D{ 1, 1, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT);

    uint32_t black = glm::packUnorm4x8(glm::vec4(0, 0, 0, 0));
    _blackImage = create_image(
        &black, VkExtent3D{ 1, 1, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT);

    //checkerboard image
    uint32_t magenta = glm::packUnorm4x8(glm::vec4(1, 0, 1, 1));
    std::array<uint32_t, 16 * 16 > pixels; //for 16x16 checkerboard texture
    for (int x = 0; x < 16; x++) {
        for (int y = 0; y < 16; y++) {
            pixels[y*16 + x] = ((x % 2) ^ (y % 2)) ? magenta : black;
        }
    }
    _errorCheckerboardImage = create_image(pixels.data(), VkExtent3D{16, 16, 1}, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT);

    uint32_t flatNormal = glm::packUnorm4x8(glm::vec4(0.5f, 0.5f, 1.f, 1.f));
    _flatNormalImage = create_image(&flatNormal, VkExtent3D{ 1, 1, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT);

    VkSamplerCreateInfo sampl = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};

    sampl.magFilter = VK_FILTER_NEAREST;
    sampl.minFilter = VK_FILTER_NEAREST;
    sampl.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampl.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampl.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    VK_CHECK(vkCreateSampler(
        _device, &sampl, nullptr, &_defaultSamplerNearest));

    sampl.magFilter = VK_FILTER_LINEAR;
    sampl.minFilter = VK_FILTER_LINEAR;
    VK_CHECK(vkCreateSampler(
        _device, &sampl, nullptr, &_defaultSamplerLinear));

    VkSamplerCreateInfo shadowSamplerInfo{ .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    shadowSamplerInfo.magFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.minFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    VK_CHECK(vkCreateSampler(
        _device, &shadowSamplerInfo, nullptr, &_shadowSampler));

    _mainDeletionQueue.push_function([&](){
        vkDestroySampler(_device, _defaultSamplerNearest,nullptr);
        vkDestroySampler(_device, _defaultSamplerLinear,nullptr);
        vkDestroySampler(_device, _shadowSampler, nullptr);

        destroy_image(_whiteImage);
        destroy_image(_blackImage);
        destroy_image(_errorCheckerboardImage);
        destroy_image(_flatNormalImage);
    });

}

void VulkanEngine::resize_swapchain()
{
    int drawableWidth = 0;
    int drawableHeight = 0;
    SDL_Vulkan_GetDrawableSize(_window, &drawableWidth, &drawableHeight);
    if (drawableWidth <= 0 || drawableHeight <= 0) {
        return;
    }

    VK_CHECK(vkDeviceWaitIdle(_device));
    destroy_render_targets();
    destroy_swapchain();

    _windowExtent.width = static_cast<uint32_t>(drawableWidth);
    _windowExtent.height = static_cast<uint32_t>(drawableHeight);
    create_swapchain(_windowExtent.width, _windowExtent.height);
    create_render_targets();

    resize_requested = false;
}

AllocatedImage VulkanEngine::create_image(
    VkExtent3D size,
    VkFormat format,
    VkImageUsageFlags usage,
    bool mipmapped,
    VkSampleCountFlagBits samples,
    uint32_t arrayLayers,
    VkImageViewType viewType)
{
    if (arrayLayers == 0) {
        throw std::invalid_argument(
            "Vulkan image must have at least one array layer");
    }
    AllocatedImage newImage;
    newImage.imageFormat = format;
    newImage.imageExtent = size;

    VkImageCreateInfo img_info = vkinit::image_create_info(format, usage, size);
    img_info.samples = samples;
    img_info.arrayLayers = arrayLayers;
    if (mipmapped) {
        assert(samples == VK_SAMPLE_COUNT_1_BIT);
        img_info.mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(size.width, size.height)))) + 1;
    }

    VmaAllocationCreateInfo allocInfo = {};
    allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    allocInfo.requiredFlags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vmaCreateImage(_allocator, &img_info, &allocInfo, &newImage.image, &newImage.allocation, nullptr));

    VkImageAspectFlags aspectFlag = VK_IMAGE_ASPECT_COLOR_BIT;
    if (is_depth_format(format)) {
        aspectFlag = VK_IMAGE_ASPECT_DEPTH_BIT;
    }

    VkImageViewCreateInfo view_info = vkinit::imageview_create_info(format, newImage.image, aspectFlag);
    view_info.viewType = viewType;
    view_info.subresourceRange.levelCount = img_info.mipLevels;
    view_info.subresourceRange.layerCount = arrayLayers;

    VK_CHECK(vkCreateImageView(_device, &view_info, nullptr, &newImage.imageView));

    return newImage;
}

AllocatedImage VulkanEngine::create_image(void *data, VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped) {
    size_t data_size = size.width * size.height * size.depth * 4;
    return create_image(data, data_size, size, format, usage, mipmapped);
}

AllocatedImage VulkanEngine::create_image(const void* data, size_t data_size, VkExtent3D size,
                                          VkFormat format, VkImageUsageFlags usage, bool mipmapped) {
    uint32_t mipLevels = mipmapped
        ? static_cast<uint32_t>(std::floor(std::log2(std::max(size.width, size.height)))) + 1
        : 1;
    AllocatedBuffer uploadbuffer = create_buffer(data_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);

    memcpy(uploadbuffer.info.pMappedData, data, data_size);
    flush_buffer(uploadbuffer);

    AllocatedImage new_image = create_image(size, format, usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mipmapped);

    immediate_submit([&](VkCommandBuffer cmd) {
        vkutil::transition_image(cmd, new_image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        VkBufferImageCopy copyRegion = {};
        copyRegion.bufferOffset = 0;
        copyRegion.bufferRowLength = 0;
        copyRegion.bufferImageHeight = 0;

        copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copyRegion.imageSubresource.mipLevel = 0;
        copyRegion.imageSubresource.baseArrayLayer = 0;
        copyRegion.imageSubresource.layerCount = 1;
        copyRegion.imageExtent = size;

        // copy the buffer into the image
        vkCmdCopyBufferToImage(cmd, uploadbuffer.buffer, new_image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
            &copyRegion);

        if (mipLevels == 1) {
            vkutil::transition_image(cmd, new_image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            return;
        }

        auto transitionMipRange = [&](uint32_t baseMip, uint32_t levelCount,
                                      VkImageLayout oldLayout, VkImageLayout newLayout) {
            VkImageMemoryBarrier2 barrier{ .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                ? VK_PIPELINE_STAGE_2_TRANSFER_BIT
                : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                ? VK_ACCESS_2_TRANSFER_READ_BIT
                : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout = oldLayout;
            barrier.newLayout = newLayout;
            barrier.image = new_image.image;
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.baseMipLevel = baseMip;
            barrier.subresourceRange.levelCount = levelCount;
            barrier.subresourceRange.baseArrayLayer = 0;
            barrier.subresourceRange.layerCount = 1;

            VkDependencyInfo dependency{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.imageMemoryBarrierCount = 1;
            dependency.pImageMemoryBarriers = &barrier;
            vkapi::cmd_pipeline_barrier2(cmd, &dependency);
        };

        int32_t mipWidth = static_cast<int32_t>(size.width);
        int32_t mipHeight = static_cast<int32_t>(size.height);
        for (uint32_t mip = 1; mip < mipLevels; ++mip) {
            transitionMipRange(mip - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            int32_t nextWidth = std::max(mipWidth / 2, 1);
            int32_t nextHeight = std::max(mipHeight / 2, 1);
            VkImageBlit blit{};
            blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1 };
            blit.srcOffsets[1] = { mipWidth, mipHeight, 1 };
            blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 };
            blit.dstOffsets[1] = { nextWidth, nextHeight, 1 };

            vkCmdBlitImage(cmd,
                new_image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                new_image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_LINEAR);

            mipWidth = nextWidth;
            mipHeight = nextHeight;
        }

        transitionMipRange(0, mipLevels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        transitionMipRange(mipLevels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });

    destroy_buffer(uploadbuffer);

    return new_image;

}

void VulkanEngine::destroy_image(const AllocatedImage& img) {
    if (img.imageView != VK_NULL_HANDLE) {
        vkDestroyImageView(_device, img.imageView, nullptr);
    }
    if (img.image != VK_NULL_HANDLE) {
        vmaDestroyImage(_allocator, img.image, img.allocation);
    }
}

void GLTFMetallic_Roughness::build_pipelines(VulkanEngine* engine) {
	VkShaderModule meshFragShader;
	if (!vkutil::load_shader_module(engine->_resources.shader("mesh.frag.spv"), engine->_device, &meshFragShader)) {
		fmt::println("Error when building the triangle fragment shader module");
	}

	VkShaderModule meshVertexShader;
	if (!vkutil::load_shader_module(engine->_resources.shader("mesh.vert.spv"), engine->_device, &meshVertexShader)) {
		fmt::println("Error when building the triangle vertex shader module");
	}

	VkPushConstantRange matrixRange{};
	matrixRange.offset = 0;
	matrixRange.size = sizeof(GPUDrawPushConstants);
	matrixRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    DescriptorLayoutBuilder layoutBuilder;
    layoutBuilder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    layoutBuilder.add_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
	layoutBuilder.add_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
	layoutBuilder.add_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
	layoutBuilder.add_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

    materialLayout = layoutBuilder.build(engine->_device, static_cast<VkShaderStageFlagBits>(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));

	VkDescriptorSetLayout layouts[] = { engine->_gpuSceneDataDescriptorLayout,
        materialLayout };

	VkPipelineLayoutCreateInfo mesh_layout_info = vkinit::pipeline_layout_create_info();
	mesh_layout_info.setLayoutCount = 2;
	mesh_layout_info.pSetLayouts = layouts;
	mesh_layout_info.pPushConstantRanges = &matrixRange;
	mesh_layout_info.pushConstantRangeCount = 1;

	VkPipelineLayout newLayout;
	VK_CHECK(vkCreatePipelineLayout(engine->_device, &mesh_layout_info, nullptr, &newLayout));

    opaquePipeline.layout = newLayout;
    transparentPipeline.layout = newLayout;
    opaqueMsaaPipeline.layout = newLayout;
    transparentMsaaPipeline.layout = newLayout;
    doubleSidedOpaquePipeline.layout = newLayout;
    doubleSidedTransparentPipeline.layout = newLayout;
    doubleSidedOpaqueMsaaPipeline.layout = newLayout;
    doubleSidedTransparentMsaaPipeline.layout = newLayout;

	// build the stage-create-info for both vertex and fragment stages. This lets
	// the pipeline know the shader modules per stage
	PipelineBuilder pipelineBuilder;
	pipelineBuilder.set_shaders(meshVertexShader, meshFragShader);
	pipelineBuilder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
	pipelineBuilder.set_polygon_mode(VK_POLYGON_MODE_FILL);
	// The Forward pass has one HDR color target. In MSAA mode Vulkan resolves it
	// with VK_RESOLVE_MODE_AVERAGE_BIT after opaque and transparent draws.
    pipelineBuilder.set_color_attachment_format(
        engine->_drawImage.imageFormat);
	pipelineBuilder.set_depth_format(engine->_depthImage.imageFormat);

	// use the triangle layout we created
	pipelineBuilder._pipelineLayout = newLayout;

    auto buildVariants = [&](VkSampleCountFlagBits samples,
                             VkCullModeFlags cullMode,
                             MaterialPipeline& opaque,
                             MaterialPipeline& transparent) {
        pipelineBuilder.set_cull_mode(
            cullMode, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        pipelineBuilder.set_multisampling(samples);
        pipelineBuilder.disable_blending();
        pipelineBuilder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);
        opaque.pipeline = pipelineBuilder.build_pipeline(engine->_device);

        pipelineBuilder.enable_blending_alphablend();
        pipelineBuilder.enable_depthtest(false, VK_COMPARE_OP_GREATER_OR_EQUAL);
        transparent.pipeline = pipelineBuilder.build_pipeline(engine->_device);
    };

    buildVariants(
        VK_SAMPLE_COUNT_1_BIT, VK_CULL_MODE_BACK_BIT,
        opaquePipeline, transparentPipeline);
    buildVariants(
        VK_SAMPLE_COUNT_1_BIT, VK_CULL_MODE_NONE,
        doubleSidedOpaquePipeline, doubleSidedTransparentPipeline);
    if (engine->_msaaSamples != VK_SAMPLE_COUNT_1_BIT) {
        buildVariants(
            engine->_msaaSamples, VK_CULL_MODE_BACK_BIT,
            opaqueMsaaPipeline, transparentMsaaPipeline);
        buildVariants(
            engine->_msaaSamples, VK_CULL_MODE_NONE,
            doubleSidedOpaqueMsaaPipeline,
            doubleSidedTransparentMsaaPipeline);
    }

	vkDestroyShaderModule(engine->_device, meshFragShader, nullptr);
	vkDestroyShaderModule(engine->_device, meshVertexShader, nullptr);
}

void GLTFMetallic_Roughness::clear_resources(VkDevice device) {
    vkDestroyPipeline(device, transparentPipeline.pipeline, nullptr);
    vkDestroyPipeline(device, opaquePipeline.pipeline, nullptr);
    vkDestroyPipeline(device, transparentMsaaPipeline.pipeline, nullptr);
    vkDestroyPipeline(device, opaqueMsaaPipeline.pipeline, nullptr);
    vkDestroyPipeline(device, doubleSidedTransparentPipeline.pipeline, nullptr);
    vkDestroyPipeline(device, doubleSidedOpaquePipeline.pipeline, nullptr);
    vkDestroyPipeline(
        device, doubleSidedTransparentMsaaPipeline.pipeline, nullptr);
    vkDestroyPipeline(
        device, doubleSidedOpaqueMsaaPipeline.pipeline, nullptr);
    vkDestroyPipelineLayout(device, opaquePipeline.layout, nullptr);
    vkDestroyDescriptorSetLayout(device, materialLayout, nullptr);
}

MaterialInstance GLTFMetallic_Roughness::write_material(
    VkDevice device, MaterialPass pass, bool doubleSided,
    const MaterialResources& resources,
    DescriptorAllocatorGrowable& descriptorAllocator) {
    MaterialInstance matData;
    matData.passType = pass;
    matData.doubleSided = doubleSided;
    const bool transparent = pass == MaterialPass::Transparent;
    if (doubleSided) {
        matData.pipeline = transparent
            ? &doubleSidedTransparentPipeline : &doubleSidedOpaquePipeline;
        matData.msaaPipeline = transparent
            ? &doubleSidedTransparentMsaaPipeline
            : &doubleSidedOpaqueMsaaPipeline;
    } else {
        matData.pipeline = transparent
            ? &transparentPipeline : &opaquePipeline;
        matData.msaaPipeline = transparent
            ? &transparentMsaaPipeline : &opaqueMsaaPipeline;
    }

    matData.materialSet = descriptorAllocator.allocate(device, materialLayout);

    writer.clear();
    writer.write_buffer(0, resources.dataBuffer, sizeof(MaterialConstants), resources.dataBufferOffset, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(1, resources.colorImageView, resources.colorSampler,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(2, resources.metalRoughImageView,
        resources.metalRoughSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(3, resources.normalImageView, resources.normalSampler,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(4, resources.emissiveImageView,
        resources.emissiveSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

    writer.update_set(device, matData.materialSet);

    return matData;
}

void VulkanEngine::update_scene() {
    mainCamera.update(ImGui::GetIO().DeltaTime);

    glm::mat4 view = mainCamera.getViewMatrix();
    float renderWidth = static_cast<float>(_drawExtent.width);
    float renderHeight = static_cast<float>(_drawExtent.height);
    _cameraProjection = glm::perspectiveRH_ZO(
        glm::radians(kCameraVerticalFovDegrees),
        renderWidth / renderHeight,
        kCameraFar,
        kCameraNear);
    _cameraProjection[1][1] *= -1.f;
    const glm::mat4 viewProjection = _cameraProjection * view;
    sceneData.viewproj = viewProjection;
    sceneData.view = view;

    mainDrawContext.OpaqueSurfaces.clear();
    mainDrawContext.TransparentSurfaces.clear();

    loadedScenes["sponza"]->Draw(glm::mat4{1.f}, mainDrawContext);

    visibleDrawContext.OpaqueSurfaces.clear();
    visibleDrawContext.TransparentSurfaces.clear();
    renderStats = {};
    const Frustum cameraFrustum(viewProjection);
    auto appendVisible = [&](const std::vector<RenderObject>& source,
                             std::vector<RenderObject>& destination) {
        for (const RenderObject& object : source) {
            ++renderStats.totalObjects;
            if (rendererSettings.frustumCulling && !cameraFrustum.intersects(object.bounds)) {
                ++renderStats.frustumCulled;
                continue;
            }
            destination.push_back(object);
            ++renderStats.visibleObjects;
        }
    };
    appendVisible(mainDrawContext.OpaqueSurfaces, visibleDrawContext.OpaqueSurfaces);
    appendVisible(mainDrawContext.TransparentSurfaces, visibleDrawContext.TransparentSurfaces);

    // Conventional alpha blending requires back-to-front order.
    std::sort(visibleDrawContext.TransparentSurfaces.begin(),
        visibleDrawContext.TransparentSurfaces.end(),
        [&](const RenderObject& left, const RenderObject& right) {
            const glm::vec3 leftOffset = left.bounds.center - mainCamera.position;
            const glm::vec3 rightOffset = right.bounds.center - mainCamera.position;
            return glm::dot(leftOffset, leftOffset) > glm::dot(rightOffset, rightOffset);
        });

    //some default lighting parameters
    sceneData.cameraPosition = glm::vec4(mainCamera.position, 1.f);
    sceneData.sunlightColor = glm::vec4(1.f, 0.96f, 0.9f, rendererSettings.sunIntensity);
    sceneData.sunlightDirection = glm::vec4(0,1,0.5,1.f);
    sceneData.renderParams = glm::vec4(
        rendererSettings.shadowNormalBias,
        rendererSettings.normalStrength,
        static_cast<float>(rendererSettings.debugView),
        0.f);
    sceneData.materialParams = glm::vec4(rendererSettings.emissiveStrength, 0.f, 0.f, 0.f);

}

void MeshNode::Draw(const glm::mat4& topMatrix, DrawContext& ctx) {
    glm::mat4 nodeMatrix = topMatrix * worldTransform;

    for (size_t surfaceIndex = 0; surfaceIndex < mesh->surfaces.size(); ++surfaceIndex) {
        auto& s = mesh->surfaces[surfaceIndex];
        RenderObject def;
        def.indexCount = s.count;
        def.firstIndex = s.startIndex;
        def.indexBuffer = mesh->meshBuffers.indexBuffer.buffer;
        def.material = &s.material->data;

        def.transform = nodeMatrix;
        def.bounds = s.bounds.transformed(nodeMatrix);
        def.vertexBufferAddress = mesh->meshBuffers.vertexBufferAddress;

        if (s.material->data.passType == MaterialPass::Transparent) {
            ctx.TransparentSurfaces.push_back(def);
        } else {
            ctx.OpaqueSurfaces.push_back(def);
        }
    }

    // recurse down
    Node::Draw(topMatrix, ctx);
}
