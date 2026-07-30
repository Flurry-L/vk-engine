#include "vk_dispatch.h"

#include <stdexcept>
#include <string>

namespace {
PFN_vkCmdBeginRenderingKHR beginRendering = nullptr;
PFN_vkCmdEndRenderingKHR endRendering = nullptr;
PFN_vkCmdPipelineBarrier2KHR pipelineBarrier2 = nullptr;
PFN_vkQueueSubmit2KHR submit2 = nullptr;

template <typename Function>
Function load_function(VkDevice device, const char* coreName, const char* extensionName)
{
    auto function = reinterpret_cast<Function>(vkGetDeviceProcAddr(device, coreName));
    if (!function) {
        function = reinterpret_cast<Function>(vkGetDeviceProcAddr(device, extensionName));
    }
    if (!function) {
        throw std::runtime_error(std::string("Missing Vulkan device function: ") + extensionName);
    }
    return function;
}
}

void vkapi::load_device_functions(VkDevice device)
{
    beginRendering = load_function<PFN_vkCmdBeginRenderingKHR>(
        device, "vkCmdBeginRendering", "vkCmdBeginRenderingKHR");
    endRendering = load_function<PFN_vkCmdEndRenderingKHR>(
        device, "vkCmdEndRendering", "vkCmdEndRenderingKHR");
    pipelineBarrier2 = load_function<PFN_vkCmdPipelineBarrier2KHR>(
        device, "vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR");
    submit2 = load_function<PFN_vkQueueSubmit2KHR>(
        device, "vkQueueSubmit2", "vkQueueSubmit2KHR");
}

void vkapi::cmd_begin_rendering(VkCommandBuffer commandBuffer, const VkRenderingInfo* renderingInfo)
{
    beginRendering(commandBuffer, renderingInfo);
}

void vkapi::cmd_end_rendering(VkCommandBuffer commandBuffer)
{
    endRendering(commandBuffer);
}

void vkapi::cmd_pipeline_barrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo* dependencyInfo)
{
    pipelineBarrier2(commandBuffer, dependencyInfo);
}

VkResult vkapi::queue_submit2(VkQueue queue, uint32_t submitCount,
                              const VkSubmitInfo2* submits, VkFence fence)
{
    return submit2(queue, submitCount, submits, fence);
}
