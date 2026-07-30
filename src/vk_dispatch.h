#pragma once

#include <vulkan/vulkan.h>

// Vulkan 1.2 devices expose dynamic rendering and synchronization2 through
// KHR entry points, while Vulkan 1.3 devices may expose the promoted names.
// The renderer calls this small dispatch layer so the rest of the code does
// not need version checks.
namespace vkapi {
void load_device_functions(VkDevice device);

void cmd_begin_rendering(VkCommandBuffer commandBuffer, const VkRenderingInfo* renderingInfo);
void cmd_end_rendering(VkCommandBuffer commandBuffer);
void cmd_pipeline_barrier2(VkCommandBuffer commandBuffer, const VkDependencyInfo* dependencyInfo);
VkResult queue_submit2(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* submits, VkFence fence);
}
