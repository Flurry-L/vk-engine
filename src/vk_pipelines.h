#pragma once
#include <vk_types.h>

#include <filesystem>

namespace vkutil {
    bool load_shader_module(const std::filesystem::path& filePath, VkDevice device,
                            VkShaderModule* outShaderModule);
};

class PipelineBuilder {
public:
    std::vector<VkPipelineShaderStageCreateInfo> _shaderStages;
    VkPipelineInputAssemblyStateCreateInfo _inputAssembly;
    VkPipelineRasterizationStateCreateInfo _rasterizer;
    std::vector<VkPipelineColorBlendAttachmentState> _colorBlendAttachments;
    VkPipelineMultisampleStateCreateInfo _multisampling;
    VkPipelineLayout _pipelineLayout;
    VkPipelineDepthStencilStateCreateInfo _depthStencil;
    VkPipelineRenderingCreateInfo _renderInfo;
    std::vector<VkFormat> _colorAttachmentFormats;
    bool _colorAttachmentEnabled{ true };

    PipelineBuilder() {
        clear();
    }
    // 将所有内容设置为默认
    void clear();
    VkPipeline build_pipeline(VkDevice device);

    void set_shaders(VkShaderModule vertexShader, VkShaderModule fragmentShader);
    void set_vertex_shader(VkShaderModule vertexShader);

    void set_input_topology(VkPrimitiveTopology topology);

    void set_polygon_mode(VkPolygonMode mode);

    void set_cull_mode(VkCullModeFlags cullMode, VkFrontFace frontFace);

    void set_multisampling(VkSampleCountFlagBits samples);
    void set_multisampling_none();

    void disable_blending();

    void set_color_attachment_format(VkFormat format);
    void set_color_attachment_formats(std::span<const VkFormat> formats);
    void disable_color_attachment();

    void set_depth_format(VkFormat format);

    void disable_depthtest();

    void enable_depthtest(bool depthWriteEnable, VkCompareOp op);

    void enable_blending_additive();
    void enable_blending_alphablend();
    void disable_color_attachment_write(uint32_t attachmentIndex);
};
