//> includes
#include "vk_engine.h"

#include <SDL.h>
#include <SDL_vulkan.h>

#include <vk_initializers.h>
#include <vk_types.h>

#include <chrono>
#include <thread>

#include "VkBootstrap.h"
#include "vk_images.h"

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"

#include <vk_pipelines.h>

#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_vulkan.h"

#include <glm/gtx/transform.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/gtx/color_space.hpp>

#include <random>

#include "stb_image.h"

VulkanEngine* loadedEngine = nullptr;
constexpr bool bUseValidationLayers = false;

VulkanEngine& VulkanEngine::Get() { return *loadedEngine; }
void VulkanEngine::init()
{
    // only one engine initialization is allowed with the application.
    assert(loadedEngine == nullptr);
    loadedEngine = this;

    // We initialize SDL and create a window with it.
    SDL_Init(SDL_INIT_VIDEO);

    SDL_WindowFlags window_flags = (SDL_WindowFlags)(SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);

    _window = SDL_CreateWindow(
        "Vulkan Engine",
        SDL_WINDOWPOS_UNDEFINED,
        SDL_WINDOWPOS_UNDEFINED,
        _windowExtent.width,
        _windowExtent.height,
        window_flags);

    init_vulkan();
    init_swapchain();
    init_commands();
    init_sync_structures();

    init_descriptors();
    init_pipelines();

    init_imgui();

    init_default_data();

    mainCamera.velocity = glm::vec3(0.f);
    mainCamera.position = glm::vec3(2.5f, 2.5f, 0.f);

    mainCamera.pitch = 0;
    mainCamera.yaw = -1.5707963f;

    std::string scenePath = { "../../assets/sponza.glb" };
    auto sceneFile = loadGltf(this, scenePath);

    assert(sceneFile.has_value());

    loadedScenes["sponza"] = *sceneFile;

    _isInitialized = true;

    _isInitialized = true;
}

void VulkanEngine::init_descriptors() {
    // 创建 descriptor pool，包含 10 sets，每个里面都有一张 image
    std::vector<DescriptorAllocatorGrowable::PoolSizeRatio> sizes = {
    { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 },
    { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
    { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 }
    };
    globalDescriptorAllocator.init(_device, 10, sizes);

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        // 多光源：5 = lights SSBO, 6 = lightsInfo UBO, 7 = spot 阴影 array, 8 = point cube 阴影
        builder.add_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        builder.add_binding(6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        _gpuSceneDataDescriptorLayout = builder.build(_device, static_cast<VkShaderStageFlagBits>(VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        _shadowSceneDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_VERTEX_BIT);
    }

    {
        // SSAO：深度 + 法线 + 噪声 + uniform kernel + 输出 storage
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        _ssaoDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        // SSAO 模糊：输入 raw + 输出 storage + 深度（边缘保持）+ 模糊参数 UBO
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        _ssaoBlurDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        // 延迟光照：scene UBO + lights SSBO + lightsInfo + G-buffer x4 + 深度
        // + 阴影 x3 + IBL x3 + ssao + 输出 storage + ssao raw
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        builder.add_binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(15, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        builder.add_binding(16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        _deferredDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        builder.add_binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        _toneMapDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    {
        DescriptorLayoutBuilder builder;
        builder.add_binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        builder.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        _iblDescriptorLayout = builder.build(_device, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    _mainDeletionQueue.push_function([&]() {
        globalDescriptorAllocator.destroy_pools(_device);
        vkDestroyDescriptorSetLayout(_device, _gpuSceneDataDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _shadowSceneDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _toneMapDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _iblDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _ssaoDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _ssaoBlurDescriptorLayout, nullptr);
        vkDestroyDescriptorSetLayout(_device, _deferredDescriptorLayout, nullptr);
    });

    for (int i = 0; i < FRAME_OVERLAP; i++) {
        // create a descriptor pool
        std::vector<DescriptorAllocatorGrowable::PoolSizeRatio> frame_sizes = {
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6 },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 24 },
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
    init_gbuffer_pipeline();
    init_deferred_pipelines();
    init_post_process_pipelines();
    init_ibl_pipelines();
}

void VulkanEngine::init_gbuffer_pipeline() {
    VkShaderModule meshVertexShader;
    if (!vkutil::load_shader_module("../../shaders/mesh.vert.spv", _device, &meshVertexShader)) {
        fmt::println("Unable to load the mesh vertex shader");
        abort();
    }
    VkShaderModule gbufferFragShader;
    if (!vkutil::load_shader_module("../../shaders/gbuffer.frag.spv", _device, &gbufferFragShader)) {
        fmt::println("Unable to load the gbuffer fragment shader");
        abort();
    }

    // 与 mesh opaque pipeline 相同的配置，只是输出 4 个 MRT；layout 与材质 pipeline 完全兼容
    PipelineBuilder builder;
    builder.set_shaders(meshVertexShader, gbufferFragShader);
    builder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    builder.set_polygon_mode(VK_POLYGON_MODE_FILL);
    builder.set_cull_mode(VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE);
    builder.set_multisampling_none();
    builder.disable_blending();
    builder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);
    builder.set_color_attachment_formats({
        VK_FORMAT_R8G8B8A8_UNORM,       // albedo + alpha
        VK_FORMAT_R16G16B16A16_SFLOAT,  // 世界空间法线
        VK_FORMAT_R8G8B8A8_UNORM,       // metallic + roughness
        VK_FORMAT_R16G16B16A16_SFLOAT   // 自发光
    });
    builder.set_depth_format(_depthImage.imageFormat);
    builder._pipelineLayout = metalRoughMaterial.opaquePipeline.layout;
    _gBufferPipeline = builder.build_pipeline(_device);

    vkDestroyShaderModule(_device, meshVertexShader, nullptr);
    vkDestroyShaderModule(_device, gbufferFragShader, nullptr);

    _mainDeletionQueue.push_function([=]() {
        vkDestroyPipeline(_device, _gBufferPipeline, nullptr);
    });
}

void VulkanEngine::init_deferred_pipelines() {
    auto createLayout = [&](VkDescriptorSetLayout descriptorLayout, VkPipelineLayout& pipelineLayout) {
        VkPipelineLayoutCreateInfo layoutInfo = vkinit::pipeline_layout_create_info();
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorLayout;
        VK_CHECK(vkCreatePipelineLayout(_device, &layoutInfo, nullptr, &pipelineLayout));
    };
    createLayout(_ssaoDescriptorLayout, _ssaoPipelineLayout);
    createLayout(_ssaoBlurDescriptorLayout, _ssaoBlurPipelineLayout);
    createLayout(_deferredDescriptorLayout, _deferredPipelineLayout);

    auto createPipeline = [&](const char* shaderPath, VkPipelineLayout layout, VkPipeline& pipeline) {
        VkShaderModule shaderModule;
        if (!vkutil::load_shader_module(shaderPath, _device, &shaderModule)) {
            fmt::println("Unable to load deferred shader: {}", shaderPath);
            abort();
        }

        VkComputePipelineCreateInfo pipelineInfo{ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipelineInfo.layout = layout;
        pipelineInfo.stage = vkinit::pipeline_shader_stage_create_info(VK_SHADER_STAGE_COMPUTE_BIT, shaderModule);
        VK_CHECK(vkCreateComputePipelines(_device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));
        vkDestroyShaderModule(_device, shaderModule, nullptr);
    };

    createPipeline("../../shaders/ssao.comp.spv", _ssaoPipelineLayout, _ssaoPipeline);
    createPipeline("../../shaders/ssao_blur.comp.spv", _ssaoBlurPipelineLayout, _ssaoBlurPipeline);
    createPipeline("../../shaders/deferred.comp.spv", _deferredPipelineLayout, _deferredPipeline);

    _mainDeletionQueue.push_function([=]() {
        vkDestroyPipeline(_device, _ssaoPipeline, nullptr);
        vkDestroyPipeline(_device, _ssaoBlurPipeline, nullptr);
        vkDestroyPipeline(_device, _deferredPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _ssaoPipelineLayout, nullptr);
        vkDestroyPipelineLayout(_device, _ssaoBlurPipelineLayout, nullptr);
        vkDestroyPipelineLayout(_device, _deferredPipelineLayout, nullptr);
    });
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
    pushRange.size = sizeof(GPUShadowPushConstants);
    pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(_device, &layoutInfo, nullptr, &_shadowPipelineLayout));

    VkShaderModule shadowShader;
    if (!vkutil::load_shader_module("../../shaders/shadow.vert.spv", _device, &shadowShader)) {
        fmt::println("Unable to load the shadow shader");
        abort();
    }

    VkShaderModule shadowFragmentShader;
    if (!vkutil::load_shader_module("../../shaders/shadow.frag.spv", _device, &shadowFragmentShader)) {
        fmt::println("Unable to load the shadow fragment shader");
        abort();
    }

    PipelineBuilder builder;
    builder.set_shaders(shadowShader, shadowFragmentShader);
    builder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    builder.set_polygon_mode(VK_POLYGON_MODE_FILL);
    builder.set_cull_mode(VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE);
    builder.set_multisampling_none();
    builder.disable_color_attachment();
    builder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);
    builder.set_depth_format(_shadowDepthImage.imageFormat);
    builder._pipelineLayout = _shadowPipelineLayout;
    _shadowPipeline = builder.build_pipeline(_device);
    vkDestroyShaderModule(_device, shadowShader, nullptr);
    vkDestroyShaderModule(_device, shadowFragmentShader, nullptr);

    _mainDeletionQueue.push_function([=]() {
        vkDestroyPipeline(_device, _shadowPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _shadowPipelineLayout, nullptr);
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

    auto createPipeline = [&](const char* shaderPath, VkPipelineLayout layout, VkPipeline& pipeline) {
        VkShaderModule shaderModule;
        if (!vkutil::load_shader_module(shaderPath, _device, &shaderModule)) {
            fmt::println("Unable to load post-process shader: {}", shaderPath);
            abort();
        }

        VkComputePipelineCreateInfo pipelineInfo{ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipelineInfo.layout = layout;
        pipelineInfo.stage = vkinit::pipeline_shader_stage_create_info(VK_SHADER_STAGE_COMPUTE_BIT, shaderModule);
        VK_CHECK(vkCreateComputePipelines(_device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));
        vkDestroyShaderModule(_device, shaderModule, nullptr);
    };

    createPipeline("../../shaders/tonemap.comp.spv", _toneMapPipelineLayout, _toneMapPipeline);

    _mainDeletionQueue.push_function([=]() {
        vkDestroyPipeline(_device, _toneMapPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _toneMapPipelineLayout, nullptr);
    });
}

void VulkanEngine::init_ibl_pipelines() {
    VkPushConstantRange pushRange{};
    pushRange.offset = 0;
    pushRange.size = sizeof(IblPushConstants);
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkPipelineLayoutCreateInfo layoutInfo = vkinit::pipeline_layout_create_info();
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &_iblDescriptorLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(_device, &layoutInfo, nullptr, &_iblPipelineLayout));

    auto createPipeline = [&](const char* shaderPath, VkPipeline& pipeline) {
        VkShaderModule shaderModule;
        if (!vkutil::load_shader_module(shaderPath, _device, &shaderModule)) {
            fmt::println("Unable to load IBL shader: {}", shaderPath);
            abort();
        }

        VkComputePipelineCreateInfo pipelineInfo{ .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipelineInfo.layout = _iblPipelineLayout;
        pipelineInfo.stage = vkinit::pipeline_shader_stage_create_info(VK_SHADER_STAGE_COMPUTE_BIT, shaderModule);
        VK_CHECK(vkCreateComputePipelines(_device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));
        vkDestroyShaderModule(_device, shaderModule, nullptr);
    };

    createPipeline("../../shaders/irradiance.comp.spv", _irradiancePipeline);
    createPipeline("../../shaders/prefilter_env.comp.spv", _prefilterEnvironmentPipeline);
    createPipeline("../../shaders/brdf_lut.comp.spv", _brdfLutPipeline);

    _mainDeletionQueue.push_function([=]() {
        vkDestroyPipeline(_device, _irradiancePipeline, nullptr);
        vkDestroyPipeline(_device, _prefilterEnvironmentPipeline, nullptr);
        vkDestroyPipeline(_device, _brdfLutPipeline, nullptr);
        vkDestroyPipelineLayout(_device, _iblPipelineLayout, nullptr);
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
    }

    // clear engine pointer
    loadedEngine = nullptr;
}

void VulkanEngine::draw()
{
    update_scene();
    // 使用 fence 等待绘制命令完成（首帧包含 Metal PSO 编译，超时放宽到 10s）
    VK_CHECK(vkWaitForFences(_device, 1, &get_current_frame()._renderFence, true, 10000000000));
    get_current_frame()._deletionQueue.flush();
    get_current_frame()._frameDescriptors.clear_pools(_device);
    // 从交换链获取图像，使用 swapchain semaphore 做同步
    uint32_t swapchainImageIndex;
    VkResult e = vkAcquireNextImageKHR(_device, _swapchain, 1000000000, get_current_frame()._swapchainSemaphore, nullptr, &swapchainImageIndex);
    if (e == VK_ERROR_OUT_OF_DATE_KHR) {
        resize_requested = true;
        return ;
    }
    // Only reset after image acquisition succeeds. An early return must leave the fence signaled.
    VK_CHECK(vkResetFences(_device, 1, &get_current_frame()._renderFence));
    VkSemaphore renderSemaphore = _renderSemaphores[swapchainImageIndex];

    VkCommandBuffer cmd = get_current_frame()._mainCommandBuffer;
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo cmdBeginInfo = vkinit::command_buffer_begin_info(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);

    // drawImage: 显存容量的最大; swapchain: 交换链大小; drawExtent: 实际绘制显存
    // 将 drawImage 中的 drawExtent 区域，拉伸复制到 swapchain 上
    VkExtent2D nextDrawExtent{
        static_cast<uint32_t>(std::min(_swapchainExtent.width, _drawImage.imageExtent.width) * renderScale),
        static_cast<uint32_t>(std::min(_swapchainExtent.height, _drawImage.imageExtent.height) * renderScale)
    };
    _drawExtent = nextDrawExtent;

    VK_CHECK(vkBeginCommandBuffer(cmd, &cmdBeginInfo));

    update_light_matrices();
    // 阴影 pass：太阳 + 4 盏 spot + 1 盏 point cube
    draw_shadow_map(cmd);

    // 每帧的全局描述符（scene UBO + lights SSBO + lightsInfo），G-buffer 与透明前向共用
    _globalDescriptorSet = prepare_global_descriptors();

    // G-buffer pass：不透明物体写入 4 个 MRT + 深度
    vkutil::transition_image(cmd, _gBufferAlbedo.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vkutil::transition_image(cmd, _gBufferNormal.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vkutil::transition_image(cmd, _gBufferPBR.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vkutil::transition_image(cmd, _gBufferEmissive.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    vkutil::transition_image(cmd, _depthImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    draw_gbuffer(cmd);

    // SSAO：raw + blur
    draw_ssao(cmd);

    // 延迟光照：读 G-buffer + 阴影 + IBL + lights，写入 _drawImage
    draw_deferred_lighting(cmd);

    // 透明物体保留前向路径，叠加在 deferred 结果之上
    draw_transparent(cmd);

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
    VK_CHECK(vkQueueSubmit2(_graphicsQueue, 1, &submit, get_current_frame()._renderFence));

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
    if (presentResult == VK_ERROR_OUT_OF_DATE_KHR) {
        resize_requested = true;
    }

    _frameNumber++;
}

void VulkanEngine::update_light_matrices() {
    glm::vec3 lightDirection = glm::normalize(glm::vec3(sceneData.sunlightDirection));
    glm::vec3 sceneCenter{ 0.f, 0.f, 0.f };
    glm::vec3 up = std::abs(lightDirection.y) > 0.98f ? glm::vec3(0.f, 0.f, 1.f) : glm::vec3(0.f, 1.f, 0.f);
    glm::mat4 lightView = glm::lookAt(sceneCenter + lightDirection * shadowArea * 2.f, sceneCenter, up);
    glm::mat4 lightProjection = glm::ortho(-shadowArea, shadowArea, -shadowArea, shadowArea,
        shadowArea * 4.f, 0.1f);
    lightProjection[1][1] *= -1.f;
    _lightViewProjection = lightProjection * lightView;
    sceneData.lightViewproj = _lightViewProjection;
    _shadowMatrices[0] = _lightViewProjection;

    // 4 盏 spot 的阴影矩阵（透视投影，reversed-Z：near/far 互换）
    for (int i = 0; i < 4; ++i) {
        glm::vec3 position = glm::vec3(_spotLights[i].positionType);
        glm::vec3 direction = glm::normalize(glm::vec3(_spotLights[i].directionRange));
        float range = _spotLights[i].directionRange.w;
        float outerAngle = glm::acos(glm::clamp(_spotLights[i].spotParams.y, -1.f, 1.f));
        glm::vec3 spotUp = glm::abs(direction.z) > 0.98f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
        glm::mat4 view = glm::lookAt(position, position + direction, spotUp);
        glm::mat4 projection = glm::perspective(outerAngle * 2.f, 1.f, range, 0.3f);
        projection[1][1] *= -1.f;
        _shadowMatrices[1 + i] = projection * view;
        lightsInfo.spotMatrices[i] = _shadowMatrices[1 + i];
    }

    // point cube 阴影：6 个面的 view 矩阵 + 90 度透视投影
    glm::vec3 pointPosition = glm::vec3(_shadowPointLight.positionType);
    float pointFar = _shadowPointLight.directionRange.w;
    glm::mat4 pointProjection = glm::perspective(glm::radians(90.f), 1.f, pointFar, 0.1f);
    pointProjection[1][1] *= -1.f;
    const glm::vec3 faceDirections[6] = {
        { 1.f, 0.f, 0.f }, { -1.f, 0.f, 0.f }, { 0.f, 1.f, 0.f },
        { 0.f, -1.f, 0.f }, { 0.f, 0.f, 1.f }, { 0.f, 0.f, -1.f }
    };
    const glm::vec3 faceUps[6] = {
        { 0.f, -1.f, 0.f }, { 0.f, -1.f, 0.f }, { 0.f, 0.f, 1.f },
        { 0.f, 0.f, -1.f }, { 0.f, -1.f, 0.f }, { 0.f, -1.f, 0.f }
    };
    for (int face = 0; face < 6; ++face) {
        glm::mat4 view = glm::lookAt(pointPosition, pointPosition + faceDirections[face], faceUps[face]);
        _shadowMatrices[5 + face] = pointProjection * view;
        lightsInfo.pointMatrices[face] = _shadowMatrices[5 + face];
    }
    lightsInfo.pointShadowParams = glm::vec4(pointPosition, pointFar);
}

void VulkanEngine::init_lights() {
    // 4 盏固定摆放的带阴影聚光灯，从 sponza 中庭上层向下打
    auto makeSpot = [](glm::vec3 position, glm::vec3 direction, glm::vec3 color,
        float intensity, float range, float innerDegrees, float outerDegrees, int shadowIndex) {
        GPULight light{};
        light.positionType = glm::vec4(position, 2.f);
        light.directionRange = glm::vec4(glm::normalize(direction), range);
        light.colorIntensity = glm::vec4(color, intensity);
        light.spotParams = glm::vec4(glm::cos(glm::radians(innerDegrees)),
            glm::cos(glm::radians(outerDegrees)), static_cast<float>(shadowIndex), 0.f);
        return light;
    };
    _spotLights[0] = makeSpot({ -8.f, 9.f, 0.f }, { 0.3f, -1.f, 0.15f }, { 1.f, 0.85f, 0.6f }, 60.f, 30.f, 20.f, 32.f, 0);
    _spotLights[1] = makeSpot({ 8.f, 9.f, 0.f }, { -0.3f, -1.f, -0.15f }, { 0.6f, 0.75f, 1.f }, 60.f, 30.f, 20.f, 32.f, 1);
    _spotLights[2] = makeSpot({ 0.f, 9.f, -4.5f }, { 0.f, -1.f, 0.3f }, { 1.f, 0.7f, 0.5f }, 50.f, 30.f, 18.f, 28.f, 2);
    _spotLights[3] = makeSpot({ 0.f, 9.f, 4.5f }, { 0.f, -1.f, -0.3f }, { 0.7f, 0.9f, 1.f }, 50.f, 30.f, 18.f, 28.f, 3);

    // 1 盏带 cube 阴影的点光，放在中庭中央
    _shadowPointLight.positionType = glm::vec4(0.f, 4.f, 0.f, 1.f);
    _shadowPointLight.directionRange = glm::vec4(0.f, -1.f, 0.f, 25.f);
    _shadowPointLight.colorIntensity = glm::vec4(1.f, 0.8f, 0.55f, 40.f);
    _shadowPointLight.spotParams = glm::vec4(0.f, 0.f, 0.f, 0.f); // 阴影索引 0 = 使用 cube 阴影

    // 程序化点光：中庭 XZ 网格 x 8 层高度，HSV 轮换颜色，共 1024 个
    _proceduralLights.reserve(1024);
    constexpr int gridX = 16, gridZ = 8, gridY = 8;
    for (int ix = 0; ix < gridX; ++ix) {
        for (int iz = 0; iz < gridZ; ++iz) {
            for (int iy = 0; iy < gridY; ++iy) {
                int index = (ix * gridZ + iz) * gridY + iy;
                float hue = static_cast<float>(index) / 1024.f;
                glm::vec3 color = glm::rgbColor(glm::vec3(hue * 360.f, 0.85f, 1.f));

                GPULight light{};
                light.positionType = glm::vec4(
                    -15.f + 30.f * static_cast<float>(ix) / (gridX - 1),
                    1.2f + 1.4f * static_cast<float>(iy),
                    -6.f + 12.f * static_cast<float>(iz) / (gridZ - 1),
                    1.f);
                light.directionRange = glm::vec4(0.f, -1.f, 0.f, 6.f);
                light.colorIntensity = glm::vec4(color, 6.f);
                light.spotParams = glm::vec4(0.f, 0.f, -1.f, 0.f); // 无阴影
                _proceduralLights.push_back(light);
            }
        }
    }
}

void VulkanEngine::update_lights() {
    // 每帧组装灯光数组：太阳 -> 4 盏 spot -> 1 盏阴影点光 -> 程序化点光
    _frameLights.clear();

    GPULight sun{};
    sun.positionType = glm::vec4(0.f, 0.f, 0.f, 0.f);
    sun.directionRange = glm::vec4(glm::normalize(glm::vec3(sceneData.sunlightDirection)), 0.f);
    sun.colorIntensity = sceneData.sunlightColor;
    sun.spotParams = glm::vec4(0.f, 0.f, -1.f, 0.f);
    _frameLights.push_back(sun);

    if (spotLightsEnabled) {
        for (int i = 0; i < 4; ++i) {
            _frameLights.push_back(_spotLights[i]);
        }
    }
    if (pointShadowLightEnabled) {
        _frameLights.push_back(_shadowPointLight);
    }

    int pointCount = glm::clamp(activePointLightCount, 0, static_cast<int>(_proceduralLights.size()));
    for (int i = 0; i < pointCount; ++i) {
        _frameLights.push_back(_proceduralLights[i]);
    }

    lightsInfo.counts = glm::uvec4(static_cast<uint32_t>(_frameLights.size()),
        spotLightsEnabled ? 4u : 0u, pointShadowLightEnabled ? 1u : 0u, ssaoEnabled ? 1u : 0u);
}

void VulkanEngine::draw_shadow_map(VkCommandBuffer cmd) {
    // 全部阴影 pass 共用一个 ShadowSceneData UBO，通过 push constant 的 matrixIndex 选择矩阵
    ShadowSceneData shadowData{};
    for (int i = 0; i < 11; ++i) {
        shadowData.lightViewProjections[i] = _shadowMatrices[i];
    }
    AllocatedBuffer sceneBuffer = create_buffer(sizeof(ShadowSceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<ShadowSceneData*>(sceneBuffer.allocation->GetMappedData()) = shadowData;
    get_current_frame()._deletionQueue.push_function([=, this]() { destroy_buffer(sceneBuffer); });

    VkDescriptorSet sceneDescriptor = get_current_frame()._frameDescriptors.allocate(_device, _shadowSceneDescriptorLayout);
    DescriptorWriter sceneWriter;
    sceneWriter.write_buffer(0, sceneBuffer.buffer, sizeof(ShadowSceneData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    sceneWriter.update_set(_device, sceneDescriptor);

    // 渲染一次深度：绑定阴影管线并绘制所有不透明物体
    auto renderDepth = [&](VkImageView depthView, VkExtent2D extent, uint32_t matrixIndex) {
        VkRenderingAttachmentInfo depthAttachment = vkinit::depth_attachment_info(
            depthView, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        VkRenderingInfo renderInfo = vkinit::rendering_info(extent, nullptr, &depthAttachment);
        vkCmdBeginRendering(cmd, &renderInfo);

        VkViewport viewport{ 0.f, 0.f, static_cast<float>(extent.width),
            static_cast<float>(extent.height), 0.f, 1.f };
        VkRect2D scissor{ { 0, 0 }, extent };
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, _shadowPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, _shadowPipelineLayout,
            0, 1, &sceneDescriptor, 0, nullptr);

        for (const RenderObject& renderObject : mainDrawContext.OpaqueSurfaces) {
            vkCmdBindIndexBuffer(cmd, renderObject.indexBuffer, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, _shadowPipelineLayout,
                1, 1, &renderObject.material->materialSet, 0, nullptr);

            GPUShadowPushConstants pushConstants;
            pushConstants.vertexBuffer = renderObject.vertexBufferAddress;
            pushConstants.worldMatrix = renderObject.transform;
            pushConstants.matrixIndex = matrixIndex;
            vkCmdPushConstants(cmd, _shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                sizeof(GPUShadowPushConstants), &pushConstants);
            vkCmdDrawIndexed(cmd, renderObject.indexCount, 1, renderObject.firstIndex, 0, 0);
        }

        vkCmdEndRendering(cmd);
    };

    // 太阳阴影
    vkutil::transition_image(cmd, _shadowDepthImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT);
    renderDepth(_shadowDepthImage.imageView, _shadowExtent, 0);
    vkutil::transition_image(cmd, _shadowDepthImage.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);

    // 4 盏 spot 阴影，逐层渲染进 2D array
    if (spotLightsEnabled) {
        vkutil::transition_image(cmd, _spotShadowArray.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
        for (uint32_t i = 0; i < 4; ++i) {
            renderDepth(_spotShadowLayerViews[i], _shadowExtent, 1 + i);
        }
        vkutil::transition_image(cmd, _spotShadowArray.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    } else {
        vkutil::transition_image(cmd, _spotShadowArray.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    // 1 盏 point 阴影，逐面渲染进 cube
    if (pointShadowLightEnabled) {
        vkutil::transition_image(cmd, _pointShadowCube.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
        for (uint32_t face = 0; face < 6; ++face) {
            renderDepth(_pointShadowFaceViews[face], _pointShadowExtent, 5 + face);
        }
        vkutil::transition_image(cmd, _pointShadowCube.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    } else {
        vkutil::transition_image(cmd, _pointShadowCube.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    }
}

VkImage VulkanEngine::draw_post_process(VkCommandBuffer cmd) {
    vkutil::transition_image(cmd, _drawImage.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    vkutil::transition_image(cmd, _finalImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    ToneMapData toneData{};
    toneData.renderSize = glm::vec4(_drawExtent.width, _drawExtent.height, 0.f, 0.f);
    toneData.settings = glm::vec4(exposure, bloomThreshold, bloomStrength, bloomRadius);
    toneData.outputSettings = glm::vec4(_swapchainUsesSrgbFormat ? 0.f : 1.f, 0.f, 0.f, 0.f);
    AllocatedBuffer toneBuffer = create_buffer(sizeof(ToneMapData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<ToneMapData*>(toneBuffer.allocation->GetMappedData()) = toneData;
    get_current_frame()._deletionQueue.push_function([=, this]() { destroy_buffer(toneBuffer); });

    VkDescriptorSet toneSet = get_current_frame()._frameDescriptors.allocate(_device, _toneMapDescriptorLayout);
    DescriptorWriter toneWriter;
    toneWriter.write_image(0, _drawImage.imageView, _defaultSamplerLinear, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    toneWriter.write_image(1, _finalImage.imageView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    toneWriter.write_buffer(2, toneBuffer.buffer, sizeof(ToneMapData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    toneWriter.update_set(_device, toneSet);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _toneMapPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _toneMapPipelineLayout,
        0, 1, &toneSet, 0, nullptr);
    vkCmdDispatch(cmd, static_cast<uint32_t>(std::ceil(_drawExtent.width / 8.0)),
        static_cast<uint32_t>(std::ceil(_drawExtent.height / 8.0)), 1);
    vkutil::transition_image(cmd, _finalImage.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    return _finalImage.image;
}

static float halfToFloat(uint16_t h) {
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    float f;
    if (exp == 0) {
        f = std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        f = mant ? NAN : INFINITY;
    } else {
        f = std::ldexp(static_cast<float>(mant | 0x400), exp - 25);
    }
    return (h & 0x8000) ? -f : f;
}

// 把 _finalImage（R16G16B16A16_SFLOAT，已是 LDR sRGB）读回并写成 PPM
void VulkanEngine::capture_frame_ppm(const char* path) {
    uint32_t w = _drawExtent.width;
    uint32_t h = _drawExtent.height;
    AllocatedBuffer staging = create_buffer(static_cast<VkDeviceSize>(w) * h * 8,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);

    immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent = { w, h, 1 };
        vkCmdCopyImageToBuffer(cmd, _finalImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            staging.buffer, 1, &copy);
    });

    void* mapped = nullptr;
    vmaMapMemory(_allocator, staging.allocation, &mapped);
    const uint16_t* pixels = static_cast<const uint16_t*>(mapped);

    FILE* f = fopen(path, "wb");
    if (f) {
        fprintf(f, "P6\n%u %u\n255\n", w, h);
        for (uint32_t i = 0; i < w * h; ++i) {
            uint8_t rgb[3];
            for (int c = 0; c < 3; ++c) {
                float v = halfToFloat(pixels[i * 4 + c]);
                rgb[c] = static_cast<uint8_t>(glm::clamp(v, 0.f, 1.f) * 255.f + 0.5f);
            }
            fwrite(rgb, 1, 3, f);
        }
        fclose(f);
        fmt::println("captured frame to {} (frame={})", path, _frameNumber);
    }
    vmaUnmapMemory(_allocator, staging.allocation);
    destroy_buffer(staging);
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

            ImGui::SliderFloat("Render scale", &renderScale, 0.3f, 1.f);
            ImGui::SliderFloat("Move speed", &mainCamera.moveSpeed, 0.5f, 10.f, "%.1f");

            ImGui::Separator();
            const char* debugViews[] = {
                "Final", "Albedo", "Normal", "Metallic", "Roughness", "Direct", "IBL", "Shadow", "Emissive",
                "Diffuse IBL", "Specular IBL", "Depth", "SSAO raw", "SSAO blurred", "Spot shadow", "Point shadow"
            };
            ImGui::Combo("Debug view", &debugView, debugViews, IM_ARRAYSIZE(debugViews));
            ImGui::SliderFloat("Sun intensity", &sunIntensity, 0.f, 20.f);
            ImGui::SliderFloat("IBL strength", &iblStrength, 0.f, 2.f);
            ImGui::SliderFloat("Normal strength", &normalStrength, 0.f, 2.f);
            ImGui::SliderFloat("Emissive strength", &emissiveStrength, 0.f, 10.f);
            ImGui::SliderFloat("Shadow bias", &shadowBias, 0.0001f, 0.01f, "%.4f");
            ImGui::SliderFloat("Shadow area", &shadowArea, 10.f, 250.f);

            ImGui::Separator();
            ImGui::SliderInt("Point lights", &activePointLightCount, 0, 1024);
            ImGui::Checkbox("Spot lights", &spotLightsEnabled);
            ImGui::Checkbox("Point shadow light", &pointShadowLightEnabled);
            ImGui::Checkbox("SSAO", &ssaoEnabled);
            if (ssaoEnabled) {
                ImGui::SliderFloat("SSAO radius", &ssaoRadius, 0.05f, 3.f);
                ImGui::SliderFloat("SSAO bias", &ssaoBias, 0.001f, 0.2f, "%.3f");
                ImGui::SliderFloat("SSAO strength", &ssaoStrength, 0.f, 4.f);
            }

            ImGui::Separator();
            ImGui::SliderFloat("Exposure", &exposure, 0.1f, 5.f);
            ImGui::SliderFloat("Bloom threshold", &bloomThreshold, 0.f, 5.f);
            ImGui::SliderFloat("Bloom strength", &bloomStrength, 0.f, 2.f);
            ImGui::SliderFloat("Bloom radius", &bloomRadius, 1.f, 24.f);
            ImGui::PopItemWidth();
        }
        ImGui::End();

        ImGui::Render();


        draw();

        if (maxFrames >= 0 && ++_framesRendered >= maxFrames) {
            if (!capturePath.empty()) {
                capture_frame_ppm(capturePath.c_str());
            }
            bQuit = true;
        }
    }
}

// 创建 instance、开启 validation layer、创建 surface、选择 GPU、创建逻辑设备
void VulkanEngine::init_vulkan() {
    // --- 创建 instance
    // 传入链接好的 vkGetInstanceProcAddr，避免 vkbootstrap 在 macOS 上 dlopen 找不到 libvulkan
    vkb::InstanceBuilder builder{ vkGetInstanceProcAddr };
    // 封装了 instance 创建的过程，总之设置 api version 等、设置 validation layer 以及消息回调
    auto inst_ret = builder.set_app_name("Example Vulkan Application")
        .request_validation_layers(bUseValidationLayers)
        .use_default_debug_messenger()
        .require_api_version(1, 3, 0)
        .build();
    if (!inst_ret) {
        fmt::println("Failed to create Vulkan instance: {} (VkResult={})",
            inst_ret.error().message(), (int)inst_ret.full_error().vk_result);
        abort();
    }
    // 包含了 instance、debug messenger 等
    vkb::Instance vkb_inst = inst_ret.value();
    _instance = vkb_inst.instance;
    _debugMessenger = vkb_inst.debug_messenger;
    // --- 结束创建 instance

    // ---
    if (!SDL_Vulkan_CreateSurface(_window, _instance, &_surface)) {
        fmt::println("Failed to create Vulkan surface: {}", SDL_GetError());
        abort();
    }
    VkPhysicalDeviceVulkan13Features features{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    features.dynamicRendering = true;
    features.synchronization2 = true;

    VkPhysicalDeviceVulkan12Features features12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    features12.bufferDeviceAddress = true;
    features12.descriptorIndexing = true;

    // 花括号进行初始化：uniform initialization，禁止 narrowing conversions、初始化更加明确（避免使用括号被当成函数）
    // 使用 vbs 挑选合适的 gpu
    vkb::PhysicalDeviceSelector selector{ vkb_inst };
    auto phys_ret = selector
        .set_minimum_version(1, 3)
        .set_required_features_13(features)
        .set_required_features_12(features12)
        .set_surface(_surface)
        .select();

    bool useExtensionFeatures = false;
    if (!phys_ret) {
        // 回退路径：旧版 MoltenVK 只报告 Vulkan 1.2，但通过 KHR 扩展提供所需特性
        vkb::PhysicalDeviceSelector fallbackSelector{ vkb_inst };
        phys_ret = fallbackSelector
            .set_minimum_version(1, 2)
            .add_required_extension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)
            .add_required_extension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)
            .add_required_extension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)
            .add_required_extension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME)
            .set_surface(_surface)
            .select();
        useExtensionFeatures = true;
    }
    if (!phys_ret) {
        fmt::println("Failed to select Vulkan physical device: {}", phys_ret.error().message());
        abort();
    }
    vkb::PhysicalDevice physicalDevice = phys_ret.value();

    vkb::DeviceBuilder deviceBuilder{ physicalDevice };
    // 回退路径需要手动链入各扩展特性结构体
    VkPhysicalDeviceDynamicRenderingFeatures dynamicRenderingFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, .dynamicRendering = VK_TRUE };
    VkPhysicalDeviceSynchronization2Features synchronization2Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceBufferDeviceAddressFeatures bufferDeviceAddressFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, .bufferDeviceAddress = VK_TRUE };
    VkPhysicalDeviceDescriptorIndexingFeatures descriptorIndexingFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES };
    descriptorIndexingFeatures.descriptorBindingPartiallyBound = VK_TRUE;
    descriptorIndexingFeatures.runtimeDescriptorArray = VK_TRUE;
    if (useExtensionFeatures) {
        deviceBuilder.add_pNext(&descriptorIndexingFeatures);
        deviceBuilder.add_pNext(&bufferDeviceAddressFeatures);
        deviceBuilder.add_pNext(&synchronization2Features);
        deviceBuilder.add_pNext(&dynamicRenderingFeatures);
    }
    auto dev_ret = deviceBuilder.build();
    if (!dev_ret) {
        fmt::println("Failed to create Vulkan device: {}", dev_ret.error().message());
        abort();
    }
    vkb::Device vkbDevice = dev_ret.value();

    _device = vkbDevice.device;
    _chosenGPU = physicalDevice.physical_device;

    // queue
    _graphicsQueue = vkbDevice.get_queue(vkb::QueueType::graphics).value();
    _graphicsQueueFamily = vkbDevice.get_queue_index(vkb::QueueType::graphics).value();

    // init vma
    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.device = _device;
    allocatorInfo.physicalDevice = _chosenGPU;
    allocatorInfo.instance = _instance;
    allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    vmaCreateAllocator(&allocatorInfo, &_allocator);

    _mainDeletionQueue.push_function([&]() {
        vmaDestroyAllocator(_allocator);
    });
}
void VulkanEngine::init_swapchain() {
    // 创建交换链
    create_swapchain(_windowExtent.width, _windowExtent.height);

    // 实际先绘制在更高精度的 drawImage 上面，分配这块 VkImage（以及实际的 device mem）、ImageView 等
    VkExtent3D drawImageExtent = {
        _windowExtent.width,
        _windowExtent.height,
        1
    };

    _drawImage.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    _drawImage.imageExtent = drawImageExtent;

    VkImageUsageFlags drawImageUsages{};
    drawImageUsages |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    drawImageUsages |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    drawImageUsages |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    drawImageUsages |= VK_IMAGE_USAGE_STORAGE_BIT;
    drawImageUsages |= VK_IMAGE_USAGE_SAMPLED_BIT;

    // 图像本身的属性
    VkImageCreateInfo rimg_info = vkinit::image_create_info(_drawImage.imageFormat, drawImageUsages, drawImageExtent);

    // allocate from gpu local memory
    // 用于存储 VkImage 的 VkDeviceMemory 的内存的属性
    VmaAllocationCreateInfo rimg_allocinfo = {};
    rimg_allocinfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    rimg_allocinfo.flags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // allocate and create image
    vmaCreateImage(_allocator, &rimg_info, &rimg_allocinfo, &_drawImage.image, &_drawImage.allocation, nullptr);

    // build image-view
    VkImageViewCreateInfo rview_info = vkinit::imageview_create_info(_drawImage.imageFormat, _drawImage.image, VK_IMAGE_ASPECT_COLOR_BIT);
    VK_CHECK(vkCreateImageView(_device, &rview_info, nullptr, &_drawImage.imageView));

    // depth
    _depthImage.imageFormat = VK_FORMAT_D32_SFLOAT;
    _depthImage.imageExtent = drawImageExtent;
    VkImageUsageFlags depthImageUsages{};
    depthImageUsages |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    depthImageUsages |= VK_IMAGE_USAGE_SAMPLED_BIT;

    VkImageCreateInfo dimg_info = vkinit::image_create_info(_depthImage.imageFormat, depthImageUsages, drawImageExtent);

    //allocate and create the image
    vmaCreateImage(_allocator, &dimg_info, &rimg_allocinfo, &_depthImage.image, &_depthImage.allocation, nullptr);

    //build a image-view for the draw image to use for rendering
    VkImageViewCreateInfo dview_info = vkinit::imageview_create_info(_depthImage.imageFormat, _depthImage.image, VK_IMAGE_ASPECT_DEPTH_BIT);

    VK_CHECK(vkCreateImageView(_device, &dview_info, nullptr, &_depthImage.imageView));

    _finalImage = create_image(drawImageExtent, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    VkExtent3D shadowImageExtent{ _shadowExtent.width, _shadowExtent.height, 1 };
    _shadowDepthImage = create_image(shadowImageExtent, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    // G-buffer 4 张 MRT + SSAO raw/blur
    _gBufferAlbedo = create_image(drawImageExtent, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _gBufferNormal = create_image(drawImageExtent, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _gBufferPBR = create_image(drawImageExtent, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _gBufferEmissive = create_image(drawImageExtent, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _ssaoImage = create_image(drawImageExtent, VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    _ssaoBlurImage = create_image(drawImageExtent, VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    // spot 阴影：2048^2 x 4 层 2D array（整体视图用于采样，单层视图用于渲染）
    {
        VkImageCreateInfo spotInfo = vkinit::image_create_info(VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, shadowImageExtent);
        spotInfo.arrayLayers = 4;
        _spotShadowArray.imageFormat = VK_FORMAT_D32_SFLOAT;
        _spotShadowArray.imageExtent = shadowImageExtent;
        VK_CHECK(vmaCreateImage(_allocator, &spotInfo, &rimg_allocinfo, &_spotShadowArray.image,
            &_spotShadowArray.allocation, nullptr));

        VkImageViewCreateInfo arrayViewInfo = vkinit::imageview_create_info(VK_FORMAT_D32_SFLOAT,
            _spotShadowArray.image, VK_IMAGE_ASPECT_DEPTH_BIT);
        arrayViewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        arrayViewInfo.subresourceRange.layerCount = 4;
        VK_CHECK(vkCreateImageView(_device, &arrayViewInfo, nullptr, &_spotShadowArray.imageView));

        for (uint32_t i = 0; i < 4; ++i) {
            VkImageViewCreateInfo layerViewInfo = vkinit::imageview_create_info(VK_FORMAT_D32_SFLOAT,
                _spotShadowArray.image, VK_IMAGE_ASPECT_DEPTH_BIT);
            layerViewInfo.subresourceRange.baseArrayLayer = i;
            VK_CHECK(vkCreateImageView(_device, &layerViewInfo, nullptr, &_spotShadowLayerViews[i]));
        }
    }

    // point 阴影：1024^2 cube（cube 视图用于采样，逐面 2D 视图用于渲染）
    {
        VkExtent3D pointShadowExtent{ _pointShadowExtent.width, _pointShadowExtent.height, 1 };
        VkImageCreateInfo cubeInfo = vkinit::image_create_info(VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, pointShadowExtent);
        cubeInfo.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        cubeInfo.arrayLayers = 6;
        _pointShadowCube.imageFormat = VK_FORMAT_D32_SFLOAT;
        _pointShadowCube.imageExtent = pointShadowExtent;
        VK_CHECK(vmaCreateImage(_allocator, &cubeInfo, &rimg_allocinfo, &_pointShadowCube.image,
            &_pointShadowCube.allocation, nullptr));

        VkImageViewCreateInfo cubeViewInfo = vkinit::imageview_create_info(VK_FORMAT_D32_SFLOAT,
            _pointShadowCube.image, VK_IMAGE_ASPECT_DEPTH_BIT);
        cubeViewInfo.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
        cubeViewInfo.subresourceRange.layerCount = 6;
        VK_CHECK(vkCreateImageView(_device, &cubeViewInfo, nullptr, &_pointShadowCube.imageView));

        for (uint32_t face = 0; face < 6; ++face) {
            VkImageViewCreateInfo faceViewInfo = vkinit::imageview_create_info(VK_FORMAT_D32_SFLOAT,
                _pointShadowCube.image, VK_IMAGE_ASPECT_DEPTH_BIT);
            faceViewInfo.subresourceRange.baseArrayLayer = face;
            VK_CHECK(vkCreateImageView(_device, &faceViewInfo, nullptr, &_pointShadowFaceViews[face]));
        }
    }

    _mainDeletionQueue.push_function([=]() {
        vkDestroyImageView(_device, _drawImage.imageView, nullptr);
        vmaDestroyImage(_allocator, _drawImage.image, _drawImage.allocation);

        vkDestroyImageView(_device, _depthImage.imageView, nullptr);
        vmaDestroyImage(_allocator, _depthImage.image, _depthImage.allocation);

        destroy_image(_finalImage);
        destroy_image(_shadowDepthImage);

        destroy_image(_gBufferAlbedo);
        destroy_image(_gBufferNormal);
        destroy_image(_gBufferPBR);
        destroy_image(_gBufferEmissive);
        destroy_image(_ssaoImage);
        destroy_image(_ssaoBlurImage);

        for (VkImageView view : _spotShadowLayerViews) {
            vkDestroyImageView(_device, view, nullptr);
        }
        destroy_image(_spotShadowArray);
        for (VkImageView view : _pointShadowFaceViews) {
            vkDestroyImageView(_device, view, nullptr);
        }
        destroy_image(_pointShadowCube);
    });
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

    _mainDeletionQueue.push_function([=]() {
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
    _mainDeletionQueue.push_function([=]() {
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

    VK_CHECK(vkQueueSubmit2(_graphicsQueue, 1, &submit, _immFence));
    VK_CHECK(vkWaitForFences(_device, 1, &_immFence, true, 9999999999));
}

void VulkanEngine::create_swapchain(uint32_t width, uint32_t height) {
    // 设置设备、surface、精度、present mode、分辨率、usage 等
    vkb::SwapchainBuilder swapchain_builder{ _chosenGPU, _device, _surface };
    _swapchainImageFormat = VK_FORMAT_B8G8R8A8_UNORM;
    vkb::Swapchain vkbSwapchain = swapchain_builder
        .set_desired_format(VkSurfaceFormatKHR{ .format = _swapchainImageFormat, .colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
        .set_desired_extent(width, height)
        .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        .build()
        .value();

    _swapchainExtent = vkbSwapchain.extent;
    _swapchainImageFormat = vkbSwapchain.image_format;
    _swapchainUsesSrgbFormat = _swapchainImageFormat == VK_FORMAT_B8G8R8A8_SRGB
        || _swapchainImageFormat == VK_FORMAT_R8G8B8A8_SRGB;
    _swapchain = vkbSwapchain.swapchain;
    _swapchainImages = vkbSwapchain.get_images().value();
    _swapchainImageViews = vkbSwapchain.get_image_views().value();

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
	_mainDeletionQueue.push_function([=]() {
		ImGui_ImplVulkan_Shutdown();
		vkDestroyDescriptorPool(_device, imguiPool, nullptr);
	});
}

void VulkanEngine::draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView) {
    VkRenderingAttachmentInfo colorAttachment = vkinit::attachment_info(targetImageView, nullptr, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingInfo renderInfo = vkinit::rendering_info(_swapchainExtent, &colorAttachment, nullptr);

    vkCmdBeginRendering(cmd, &renderInfo);

    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);

    vkCmdEndRendering(cmd);
}

// 每帧创建 scene UBO / lights SSBO / lightsInfo UBO 并写出全局 set 0，
// G-buffer pass 与透明前向 pass 共用这套描述符
VkDescriptorSet VulkanEngine::prepare_global_descriptors() {
    // 注意：deletion lambda 必须按值捕获本帧的 buffer，不能通过 this 读成员
    // （成员随后会被下一帧覆盖，导致误删在用的 buffer）
    _sceneDataBuffer = create_buffer(sizeof(GPUSceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    AllocatedBuffer sceneDataBuffer = _sceneDataBuffer;
    get_current_frame()._deletionQueue.push_function([=, this]() {
        destroy_buffer(sceneDataBuffer);
        });
    *static_cast<GPUSceneData*>(_sceneDataBuffer.allocation->GetMappedData()) = sceneData;

    size_t lightsSize = sizeof(GPULight) * glm::max(_frameLights.size(), size_t(1));
    _lightsBuffer = create_buffer(lightsSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    AllocatedBuffer lightsBuffer = _lightsBuffer;
    get_current_frame()._deletionQueue.push_function([=, this]() {
        destroy_buffer(lightsBuffer);
        });
    if (!_frameLights.empty()) {
        memcpy(_lightsBuffer.allocation->GetMappedData(), _frameLights.data(), lightsSize);
    }

    _lightsInfoBuffer = create_buffer(sizeof(GPULightsInfo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    AllocatedBuffer lightsInfoBuffer = _lightsInfoBuffer;
    get_current_frame()._deletionQueue.push_function([=, this]() {
        destroy_buffer(lightsInfoBuffer);
        });
    *static_cast<GPULightsInfo*>(_lightsInfoBuffer.allocation->GetMappedData()) = lightsInfo;

    // 分配描述符集
    VkDescriptorSet globalDescriptor = get_current_frame()._frameDescriptors.allocate(_device, _gpuSceneDataDescriptorLayout);
    // 绑定描述符和数据
    DescriptorWriter writer;
    writer.write_buffer(0, _sceneDataBuffer.buffer, sizeof(GPUSceneData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(1, _prefilteredEnvironmentImage.imageView, _environmentSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(2, _irradianceImage.imageView, _environmentSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(3, _shadowDepthImage.imageView, _shadowSampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(4, _brdfLutImage.imageView, _defaultSamplerLinear,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_buffer(5, _lightsBuffer.buffer, lightsSize, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    writer.write_buffer(6, _lightsInfoBuffer.buffer, sizeof(GPULightsInfo), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(7, _spotShadowArray.imageView, _shadowSampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(8, _pointShadowCube.imageView, _shadowSampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.update_set(_device, globalDescriptor);
    return globalDescriptor;
}

// G-buffer pass：不透明物体写入 4 个 MRT + 深度，不做光照
void VulkanEngine::draw_gbuffer(VkCommandBuffer cmd) {
    VkClearValue clearValue{};
    clearValue.color = { { 0.f, 0.f, 0.f, 0.f } };
    VkRenderingAttachmentInfo colorAttachments[4] = {
        vkinit::attachment_info(_gBufferAlbedo.imageView, &clearValue, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        vkinit::attachment_info(_gBufferNormal.imageView, &clearValue, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        vkinit::attachment_info(_gBufferPBR.imageView, &clearValue, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
        vkinit::attachment_info(_gBufferEmissive.imageView, &clearValue, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
    };
    VkRenderingAttachmentInfo depthAttachment = vkinit::depth_attachment_info(
        _depthImage.imageView, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);

    VkRenderingInfo renderInfo = vkinit::rendering_info(_drawExtent, nullptr, &depthAttachment);
    renderInfo.colorAttachmentCount = 4;
    renderInfo.pColorAttachments = colorAttachments;
    vkCmdBeginRendering(cmd, &renderInfo);

    VkViewport viewport = {};
    viewport.width = static_cast<float>(_drawExtent.width);
    viewport.height = static_cast<float>(_drawExtent.height);
    viewport.maxDepth = 1.f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor = {};
    scissor.extent = _drawExtent;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, _gBufferPipeline);
    VkPipelineLayout layout = metalRoughMaterial.opaquePipeline.layout;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &_globalDescriptorSet, 0, nullptr);

    for (auto& r : mainDrawContext.OpaqueSurfaces) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &r.material->materialSet, 0, nullptr);
        vkCmdBindIndexBuffer(cmd, r.indexBuffer, 0, VK_INDEX_TYPE_UINT32);

        GPUDrawPushConstants pushConstants;
        pushConstants.vertexBuffer = r.vertexBufferAddress;
        pushConstants.worldMatrix = r.transform;
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GPUDrawPushConstants), &pushConstants);

        vkCmdDrawIndexed(cmd, r.indexCount, 1, r.firstIndex, 0, 0);
    }

    vkCmdEndRendering(cmd);
}

// SSAO：读深度 + 法线，先 raw 后 blur
void VulkanEngine::draw_ssao(VkCommandBuffer cmd) {
    vkutil::transition_image(cmd, _gBufferNormal.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(cmd, _depthImage.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);
    vkutil::transition_image(cmd, _ssaoImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    SsaoData ssaoData{};
    ssaoData.projection = _projectionMatrix;
    ssaoData.inverseProjection = glm::inverse(_projectionMatrix);
    ssaoData.view = _viewMatrix;
    ssaoData.params = glm::vec4(ssaoRadius, ssaoBias, ssaoStrength, ssaoEnabled ? 1.f : 0.f);
    // w = 0：TAA 已移除，SSAO 噪声保持静态（逐帧变化没有累积器会闪烁）
    ssaoData.renderSize = glm::vec4(_drawExtent.width, _drawExtent.height,
        static_cast<float>(_frameNumber % 8), 0.f);
    for (int i = 0; i < 64; ++i) {
        ssaoData.kernel[i] = _ssaoKernel[i];
    }
    AllocatedBuffer ssaoBuffer = create_buffer(sizeof(SsaoData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<SsaoData*>(ssaoBuffer.allocation->GetMappedData()) = ssaoData;
    get_current_frame()._deletionQueue.push_function([=, this]() { destroy_buffer(ssaoBuffer); });

    VkDescriptorSet ssaoSet = get_current_frame()._frameDescriptors.allocate(_device, _ssaoDescriptorLayout);
    DescriptorWriter ssaoWriter;
    ssaoWriter.write_image(0, _depthImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    ssaoWriter.write_image(1, _gBufferNormal.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    ssaoWriter.write_image(2, _ssaoNoiseImage.imageView, _ssaoNoiseSampler,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    ssaoWriter.write_buffer(3, ssaoBuffer.buffer, sizeof(SsaoData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    ssaoWriter.write_image(4, _ssaoImage.imageView, VK_NULL_HANDLE,
        VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    ssaoWriter.update_set(_device, ssaoSet);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _ssaoPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _ssaoPipelineLayout,
        0, 1, &ssaoSet, 0, nullptr);
    vkCmdDispatch(cmd, static_cast<uint32_t>(std::ceil(_drawExtent.width / 8.0)),
        static_cast<uint32_t>(std::ceil(_drawExtent.height / 8.0)), 1);

    // 深度感知双边模糊
    vkutil::transition_image(cmd, _ssaoImage.image, VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(cmd, _ssaoBlurImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    // 投影矩阵的 [2][2]/[3][2] 用于把深度还原为视空间距离
    glm::vec4 blurParams{ _projectionMatrix[2][2], _projectionMatrix[3][2], 8.f, 0.f };
    AllocatedBuffer blurBuffer = create_buffer(sizeof(glm::vec4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VMA_MEMORY_USAGE_CPU_TO_GPU);
    *static_cast<glm::vec4*>(blurBuffer.allocation->GetMappedData()) = blurParams;
    get_current_frame()._deletionQueue.push_function([=, this]() { destroy_buffer(blurBuffer); });

    VkDescriptorSet blurSet = get_current_frame()._frameDescriptors.allocate(_device, _ssaoBlurDescriptorLayout);
    DescriptorWriter blurWriter;
    blurWriter.write_image(0, _ssaoImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    blurWriter.write_image(1, _ssaoBlurImage.imageView, VK_NULL_HANDLE,
        VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    blurWriter.write_image(2, _depthImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    blurWriter.write_buffer(3, blurBuffer.buffer, sizeof(glm::vec4), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    blurWriter.update_set(_device, blurSet);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _ssaoBlurPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _ssaoBlurPipelineLayout,
        0, 1, &blurSet, 0, nullptr);
    vkCmdDispatch(cmd, static_cast<uint32_t>(std::ceil(_drawExtent.width / 8.0)),
        static_cast<uint32_t>(std::ceil(_drawExtent.height / 8.0)), 1);

    vkutil::transition_image(cmd, _ssaoBlurImage.image, VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// 延迟光照：读 G-buffer + 阴影 + IBL + lights SSBO，全屏写入 _drawImage
void VulkanEngine::draw_deferred_lighting(VkCommandBuffer cmd) {
    vkutil::transition_image(cmd, _gBufferAlbedo.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(cmd, _gBufferPBR.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(cmd, _gBufferEmissive.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    vkutil::transition_image(cmd, _drawImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

    VkDescriptorSet deferredSet = get_current_frame()._frameDescriptors.allocate(_device, _deferredDescriptorLayout);
    DescriptorWriter writer;
    writer.write_buffer(0, _sceneDataBuffer.buffer, sizeof(GPUSceneData), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_buffer(1, _lightsBuffer.buffer,
        sizeof(GPULight) * glm::max(_frameLights.size(), size_t(1)), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    writer.write_buffer(2, _lightsInfoBuffer.buffer, sizeof(GPULightsInfo), 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(3, _gBufferAlbedo.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(4, _gBufferNormal.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(5, _gBufferPBR.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(6, _gBufferEmissive.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(7, _depthImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(8, _shadowDepthImage.imageView, _shadowSampler,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(9, _spotShadowArray.imageView, _shadowSampler,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(10, _pointShadowCube.imageView, _shadowSampler,
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(11, _prefilteredEnvironmentImage.imageView, _environmentSampler,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(12, _irradianceImage.imageView, _environmentSampler,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(13, _brdfLutImage.imageView, _defaultSamplerLinear,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(14, _ssaoBlurImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(15, _drawImage.imageView, VK_NULL_HANDLE,
        VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    writer.write_image(16, _ssaoImage.imageView, _defaultSamplerNearest,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.update_set(_device, deferredSet);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _deferredPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _deferredPipelineLayout,
        0, 1, &deferredSet, 0, nullptr);
    vkCmdDispatch(cmd, static_cast<uint32_t>(std::ceil(_drawExtent.width / 8.0)),
        static_cast<uint32_t>(std::ceil(_drawExtent.height / 8.0)), 1);

    // 转回颜色附件布局，供透明前向 pass 叠加
    vkutil::transition_image(cmd, _drawImage.image, VK_IMAGE_LAYOUT_GENERAL,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
}

// 透明物体前向 pass：LOAD 已有结果与深度，深度只测不写，共享多光源光照代码
void VulkanEngine::draw_transparent(VkCommandBuffer cmd) {
    vkutil::transition_image(cmd, _depthImage.image, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT);

    VkRenderingAttachmentInfo colorAttachment = vkinit::attachment_info(
        _drawImage.imageView, nullptr, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo depthAttachment = vkinit::depth_attachment_info(
        _depthImage.imageView, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    // 保留 G-buffer pass 写入的深度
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

    VkRenderingInfo renderInfo = vkinit::rendering_info(_drawExtent, &colorAttachment, &depthAttachment);
    vkCmdBeginRendering(cmd, &renderInfo);

    VkViewport viewport = {};
    viewport.width = static_cast<float>(_drawExtent.width);
    viewport.height = static_cast<float>(_drawExtent.height);
    viewport.maxDepth = 1.f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor = {};
    scissor.extent = _drawExtent;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    for (auto& r : mainDrawContext.TransparentSurfaces) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.material->pipeline->pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.material->pipeline->layout,
            0, 1, &_globalDescriptorSet, 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.material->pipeline->layout,
            1, 1, &r.material->materialSet, 0, nullptr);
        vkCmdBindIndexBuffer(cmd, r.indexBuffer, 0, VK_INDEX_TYPE_UINT32);

        GPUDrawPushConstants pushConstants;
        pushConstants.vertexBuffer = r.vertexBufferAddress;
        pushConstants.worldMatrix = r.transform;
        vkCmdPushConstants(cmd, r.material->pipeline->layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
            sizeof(GPUDrawPushConstants), &pushConstants);

        vkCmdDrawIndexed(cmd, r.indexCount, 1, r.firstIndex, 0, 0);
    }

    vkCmdEndRendering(cmd);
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
    vmaallocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    AllocatedBuffer newBuffer;

    // allocate the buffer
    VK_CHECK(vmaCreateBuffer(_allocator, &bufferInfo, &vmaallocInfo, &newBuffer.buffer, &newBuffer.allocation,
        &newBuffer.info));

    return newBuffer;
}

void VulkanEngine::destroy_buffer(const AllocatedBuffer& buffer)
{
    vmaDestroyBuffer(_allocator, buffer.buffer, buffer.allocation);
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

void VulkanEngine::create_environment_maps() {
    int width = 0;
    int height = 0;
    int channels = 0;
    float* hdrPixels = stbi_loadf("../../assets/studio_small_09_1k.hdr", &width, &height, &channels, 4);
    if (!hdrPixels) {
        fmt::println("Unable to load HDR environment: {}", stbi_failure_reason());
        abort();
    }

    std::vector<uint32_t> halfPixels(static_cast<size_t>(width) * height * 2);
    for (size_t pixel = 0; pixel < static_cast<size_t>(width) * height; ++pixel) {
        glm::vec4 color{
            hdrPixels[pixel * 4], hdrPixels[pixel * 4 + 1],
            hdrPixels[pixel * 4 + 2], hdrPixels[pixel * 4 + 3]
        };
        color = glm::clamp(color, 0.f, 65000.f);
        halfPixels[pixel * 2] = glm::packHalf2x16(glm::vec2(color.r, color.g));
        halfPixels[pixel * 2 + 1] = glm::packHalf2x16(glm::vec2(color.b, 1.f));
    }
    stbi_image_free(hdrPixels);

    _environmentImage = create_image(halfPixels.data(), halfPixels.size() * sizeof(uint32_t),
        VkExtent3D{ static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1 },
        VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT, true);

    constexpr VkFormat iblFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    constexpr VkImageUsageFlags iblUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    _irradianceImage = create_image(VkExtent3D{ 64, 32, 1 }, iblFormat, iblUsage);
    _prefilteredEnvironmentImage = create_image(VkExtent3D{ 256, 128, 1 }, iblFormat, iblUsage, true);
    _brdfLutImage = create_image(VkExtent3D{ 256, 256, 1 }, iblFormat, iblUsage);

    uint32_t prefilterMipCount = static_cast<uint32_t>(
        std::floor(std::log2(std::max(_prefilteredEnvironmentImage.imageExtent.width,
            _prefilteredEnvironmentImage.imageExtent.height)))) + 1;
    std::vector<VkImageView> prefilterMipViews(prefilterMipCount);
    std::vector<VkDescriptorSet> prefilterSets(prefilterMipCount);

    auto createMipView = [&](uint32_t mipLevel) {
        VkImageViewCreateInfo viewInfo = vkinit::imageview_create_info(iblFormat,
            _prefilteredEnvironmentImage.image, VK_IMAGE_ASPECT_COLOR_BIT);
        viewInfo.subresourceRange.baseMipLevel = mipLevel;
        viewInfo.subresourceRange.levelCount = 1;
        VkImageView view;
        VK_CHECK(vkCreateImageView(_device, &viewInfo, nullptr, &view));
        return view;
    };
    auto createFilterSet = [&](VkImageView outputView) {
        VkDescriptorSet set = globalDescriptorAllocator.allocate(_device, _iblDescriptorLayout);
        DescriptorWriter writer;
        writer.write_image(0, _environmentImage.imageView, _environmentSampler,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        writer.write_image(1, outputView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        writer.update_set(_device, set);
        return set;
    };

    for (uint32_t mip = 0; mip < prefilterMipCount; ++mip) {
        prefilterMipViews[mip] = createMipView(mip);
        prefilterSets[mip] = createFilterSet(prefilterMipViews[mip]);
    }
    VkDescriptorSet irradianceSet = createFilterSet(_irradianceImage.imageView);
    VkDescriptorSet brdfSet = createFilterSet(_brdfLutImage.imageView);

    immediate_submit([&](VkCommandBuffer cmd) {
        vkutil::transition_image(cmd, _irradianceImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL);
        vkutil::transition_image(cmd, _prefilteredEnvironmentImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL);
        vkutil::transition_image(cmd, _brdfLutImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL);

        auto dispatch = [&](VkPipeline pipeline, VkDescriptorSet set, const IblPushConstants& params) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _iblPipelineLayout,
                0, 1, &set, 0, nullptr);
            vkCmdPushConstants(cmd, _iblPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(IblPushConstants), &params);
            vkCmdDispatch(cmd, (params.width + 7) / 8, (params.height + 7) / 8, 1);
        };

        dispatch(_irradiancePipeline, irradianceSet, IblPushConstants{ 64, 32, 512, 0.f });
        for (uint32_t mip = 0; mip < prefilterMipCount; ++mip) {
            uint32_t mipWidth = std::max(256u >> mip, 1u);
            uint32_t mipHeight = std::max(128u >> mip, 1u);
            float roughness = static_cast<float>(mip) / static_cast<float>(prefilterMipCount - 1);
            dispatch(_prefilterEnvironmentPipeline, prefilterSets[mip],
                IblPushConstants{ mipWidth, mipHeight, 512, roughness });
        }
        dispatch(_brdfLutPipeline, brdfSet, IblPushConstants{ 256, 256, 512, 0.f });

        vkutil::transition_image(cmd, _irradianceImage.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkutil::transition_image(cmd, _prefilteredEnvironmentImage.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkutil::transition_image(cmd, _brdfLutImage.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });

    for (VkImageView view : prefilterMipViews) {
        vkDestroyImageView(_device, view, nullptr);
    }
}

void VulkanEngine::init_default_data() {
    // Default white texture used by materials with missing inputs.
    uint32_t white = glm::packUnorm4x8(glm::vec4(1, 1, 1, 1));
    _whiteImage = create_image((void*)&white, VkExtent3D{ 1, 1, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT);

    uint32_t black = glm::packUnorm4x8(glm::vec4(0, 0, 0, 0));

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

    vkCreateSampler(_device, &sampl, nullptr, &_defaultSamplerNearest);

    sampl.magFilter = VK_FILTER_LINEAR;
    sampl.minFilter = VK_FILTER_LINEAR;
    vkCreateSampler(_device, &sampl, nullptr, &_defaultSamplerLinear);

    sampl.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampl.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampl.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampl.minLod = 0.f;
    sampl.maxLod = VK_LOD_CLAMP_NONE;
    vkCreateSampler(_device, &sampl, nullptr, &_environmentSampler);

    VkSamplerCreateInfo shadowSamplerInfo{ .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    shadowSamplerInfo.magFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.minFilter = VK_FILTER_NEAREST;
    shadowSamplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    shadowSamplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    vkCreateSampler(_device, &shadowSamplerInfo, nullptr, &_shadowSampler);

    // SSAO：64 个切线空间半球 kernel sample（靠近原点处更密集）+ 4x4 随机旋转噪声纹理
    {
        std::uniform_real_distribution<float> randomFloats(0.f, 1.f);
        std::default_random_engine generator{ 42 };
        for (int i = 0; i < 64; ++i) {
            glm::vec3 sample{ randomFloats(generator) * 2.f - 1.f,
                randomFloats(generator) * 2.f - 1.f, randomFloats(generator) };
            sample = glm::normalize(sample) * randomFloats(generator);
            float scale = glm::mix(0.1f, 1.f, glm::pow(static_cast<float>(i) / 64.f, 2.f));
            _ssaoKernel[i] = glm::vec4(sample * scale, 0.f);
        }

        std::vector<uint32_t> noisePixels(16 * 2);
        for (int i = 0; i < 16; ++i) {
            glm::vec3 noise{ randomFloats(generator) * 2.f - 1.f,
                randomFloats(generator) * 2.f - 1.f, 0.f };
            noisePixels[i * 2] = glm::packHalf2x16(glm::vec2(noise.x, noise.y));
            noisePixels[i * 2 + 1] = glm::packHalf2x16(glm::vec2(noise.z, 0.f));
        }
        _ssaoNoiseImage = create_image(noisePixels.data(), noisePixels.size() * sizeof(uint32_t),
            VkExtent3D{ 4, 4, 1 }, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT);

        VkSamplerCreateInfo noiseSamplerInfo{ .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        noiseSamplerInfo.magFilter = VK_FILTER_NEAREST;
        noiseSamplerInfo.minFilter = VK_FILTER_NEAREST;
        noiseSamplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        noiseSamplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        noiseSamplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        vkCreateSampler(_device, &noiseSamplerInfo, nullptr, &_ssaoNoiseSampler);
    }

    // 程序化点光 + 固定 spot/point 灯光
    init_lights();

    create_environment_maps();

    _mainDeletionQueue.push_function([&](){
        vkDestroySampler(_device, _defaultSamplerNearest,nullptr);
        vkDestroySampler(_device, _defaultSamplerLinear,nullptr);
        vkDestroySampler(_device, _environmentSampler, nullptr);
        vkDestroySampler(_device, _shadowSampler, nullptr);
        vkDestroySampler(_device, _ssaoNoiseSampler, nullptr);

        destroy_image(_whiteImage);
        destroy_image(_errorCheckerboardImage);
        destroy_image(_flatNormalImage);
        destroy_image(_environmentImage);
        destroy_image(_irradianceImage);
        destroy_image(_prefilteredEnvironmentImage);
        destroy_image(_brdfLutImage);
        destroy_image(_ssaoNoiseImage);
    });

}

void VulkanEngine::resize_swapchain()
{
    vkDeviceWaitIdle(_device);

    destroy_swapchain();

    int w, h;
    SDL_GetWindowSize(_window, &w, &h);
    _windowExtent.width = w;
    _windowExtent.height = h;

    create_swapchain(_windowExtent.width, _windowExtent.height);

    resize_requested = false;
}

AllocatedImage VulkanEngine::create_image(VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped) {
    AllocatedImage newImage;
    newImage.imageFormat = format;
    newImage.imageExtent = size;

    VkImageCreateInfo img_info = vkinit::image_create_info(format, usage, size);
    if (mipmapped) {
        img_info.mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(size.width, size.height)))) + 1;
    }

    VmaAllocationCreateInfo allocInfo = {};
    allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    allocInfo.requiredFlags = VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vmaCreateImage(_allocator, &img_info, &allocInfo, &newImage.image, &newImage.allocation, nullptr));

    VkImageAspectFlags aspectFlag = VK_IMAGE_ASPECT_COLOR_BIT;
    if (format == VK_FORMAT_D32_SFLOAT) {
        aspectFlag = VK_IMAGE_ASPECT_DEPTH_BIT;
    }

    VkImageViewCreateInfo view_info = vkinit::imageview_create_info(format, newImage.image, aspectFlag);
    view_info.subresourceRange.levelCount = img_info.mipLevels;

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
            vkCmdPipelineBarrier2(cmd, &dependency);
        };

        int32_t mipWidth = static_cast<int32_t>(size.width);
        int32_t mipHeight = static_cast<int32_t>(size.height);
        for (uint32_t mip = 1; mip < mipLevels; ++mip) {
            transitionMipRange(mip - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            int32_t nextWidth = std::max(mipWidth / 2, 1);
            int32_t nextHeight = std::max(mipHeight / 2, 1);
            VkImageBlit2 blit{ .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2 };
            blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 1 };
            blit.srcOffsets[1] = { mipWidth, mipHeight, 1 };
            blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 };
            blit.dstOffsets[1] = { nextWidth, nextHeight, 1 };

            VkBlitImageInfo2 blitInfo{ .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2 };
            blitInfo.srcImage = new_image.image;
            blitInfo.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            blitInfo.dstImage = new_image.image;
            blitInfo.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            blitInfo.regionCount = 1;
            blitInfo.pRegions = &blit;
            blitInfo.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(cmd, &blitInfo);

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
    vkDestroyImageView(_device, img.imageView, nullptr);
    vmaDestroyImage(_allocator, img.image, img.allocation);
}

void GLTFMetallic_Roughness::build_pipelines(VulkanEngine* engine) {
	VkShaderModule meshFragShader;
	if (!vkutil::load_shader_module("../../shaders/mesh.frag.spv", engine->_device, &meshFragShader)) {
		fmt::println("Error when building the triangle fragment shader module");
	}

	VkShaderModule meshVertexShader;
	if (!vkutil::load_shader_module("../../shaders/mesh.vert.spv", engine->_device, &meshVertexShader)) {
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

	// build the stage-create-info for both vertex and fragment stages. This lets
	// the pipeline know the shader modules per stage
	PipelineBuilder pipelineBuilder;
	pipelineBuilder.set_shaders(meshVertexShader, meshFragShader);
	pipelineBuilder.set_input_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
	pipelineBuilder.set_polygon_mode(VK_POLYGON_MODE_FILL);
	pipelineBuilder.set_cull_mode(VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE);
	pipelineBuilder.set_multisampling_none();
	pipelineBuilder.disable_blending();
	pipelineBuilder.enable_depthtest(true, VK_COMPARE_OP_GREATER_OR_EQUAL);

	//render format
	pipelineBuilder.set_color_attachment_format(engine->_drawImage.imageFormat);
	pipelineBuilder.set_depth_format(engine->_depthImage.imageFormat);

	// use the triangle layout we created
	pipelineBuilder._pipelineLayout = newLayout;

	// finally build the pipeline
    opaquePipeline.pipeline = pipelineBuilder.build_pipeline(engine->_device);

	// create the transparent variant
    pipelineBuilder.enable_blending_alphablend();

	pipelineBuilder.enable_depthtest(false, VK_COMPARE_OP_GREATER_OR_EQUAL);

	transparentPipeline.pipeline = pipelineBuilder.build_pipeline(engine->_device);

	vkDestroyShaderModule(engine->_device, meshFragShader, nullptr);
	vkDestroyShaderModule(engine->_device, meshVertexShader, nullptr);
}

void GLTFMetallic_Roughness::clear_resources(VkDevice device) {
    vkDestroyDescriptorSetLayout(device,materialLayout,nullptr);
    vkDestroyPipelineLayout(device,transparentPipeline.layout,nullptr);

    vkDestroyPipeline(device, transparentPipeline.pipeline, nullptr);
    vkDestroyPipeline(device, opaquePipeline.pipeline, nullptr);
}

MaterialInstance GLTFMetallic_Roughness::write_material(VkDevice device, MaterialPass pass, const MaterialResources& resources, DescriptorAllocatorGrowable& descriptorAllocator) {
    MaterialInstance matData;
    matData.passType = pass;
    if (pass == MaterialPass::Transparent) {
        matData.pipeline = &transparentPipeline;
    }
    else {
        matData.pipeline = &opaquePipeline;
    }

    matData.materialSet = descriptorAllocator.allocate(device, materialLayout);

    writer.clear();
    writer.write_buffer(0, resources.dataBuffer, sizeof(MaterialConstants), resources.dataBufferOffset, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    writer.write_image(1, resources.colorImage.imageView, resources.colorSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(2, resources.metalRoughImage.imageView, resources.metalRoughSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(3, resources.normalImage.imageView, resources.normalSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    writer.write_image(4, resources.emissiveImage.imageView, resources.emissiveSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

    writer.update_set(device, matData.materialSet);

    return matData;
}

void VulkanEngine::update_scene() {
    mainCamera.update(ImGui::GetIO().DeltaTime);

    glm::mat4 view = mainCamera.getViewMatrix();
    float renderWidth = glm::max(
        static_cast<float>(std::min(_swapchainExtent.width, _drawImage.imageExtent.width)) * renderScale, 1.f);
    float renderHeight = glm::max(
        static_cast<float>(std::min(_swapchainExtent.height, _drawImage.imageExtent.height)) * renderScale, 1.f);
    glm::mat4 projection = glm::perspective(glm::radians(70.f), renderWidth / renderHeight, 500.f, 0.1f);
    projection[1][1] *= -1;

    sceneData.viewproj = projection * view;
    _viewMatrix = view;
    _projectionMatrix = projection;

    mainDrawContext.OpaqueSurfaces.clear();
    mainDrawContext.TransparentSurfaces.clear();

    loadedScenes["sponza"]->Draw(glm::mat4{1.f}, mainDrawContext);

    //some default lighting parameters
    sceneData.cameraPosition = glm::vec4(mainCamera.position, 1.f);
    sceneData.sunlightColor = glm::vec4(1.f, 0.96f, 0.9f, sunIntensity);
    sceneData.sunlightDirection = glm::vec4(0,1,0.5,1.f);
    sceneData.renderParams = glm::vec4(iblStrength, shadowBias, normalStrength, static_cast<float>(debugView));
    sceneData.materialParams = glm::vec4(emissiveStrength, 0.f, 0.f, 0.f);

    // 组装本帧灯光数组（太阳 + spot + 阴影点光 + 程序化点光）
    update_lights();

}

void MeshNode::Draw(const glm::mat4& topMatrix, DrawContext& ctx) {
    glm::mat4 nodeMatrix = topMatrix * worldTransform;

    for (auto& s : mesh->surfaces) {
        RenderObject def;
        def.indexCount = s.count;
        def.firstIndex = s.startIndex;
        def.indexBuffer = mesh->meshBuffers.indexBuffer.buffer;
        def.material = &s.material->data;

        def.transform = nodeMatrix;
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
