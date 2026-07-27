// vulkan_guide.h : Include file for standard system include files,
// or project specific include files.

#pragma once

#include <vk_types.h>
#include <vk_descriptors.h>
#include <vk_loader.h>
#include <camera.h>

#include <unordered_map>

// 创建新的 vulkan 对象时，只需要加入队列中
struct DeletionQueue {
	std::deque<std::function<void()>> deletors;

	void push_function(std::function<void()>&& func) {
		deletors.emplace_back(std::move(func));
	}

	void flush() {
		for (auto it = deletors.rbegin(); it != deletors.rend(); it++) {
			(*it)();
		}
		deletors.clear();
	}
};

struct FrameData {
	VkCommandPool _commandPool;
	VkCommandBuffer _mainCommandBuffer;
	VkSemaphore _swapchainSemaphore;
	VkFence _renderFence;

	// 单帧对象
	DeletionQueue _deletionQueue;

	DescriptorAllocatorGrowable _frameDescriptors;
};

// CPU 端一般设置 2 buffer，不管 GPU 交换链设置的几缓冲。2 张就已经能很好实现乒乓机制利用并行了，更多张可能会引入延迟
constexpr unsigned int FRAME_OVERLAP = 2;

struct GPUSceneData {
	glm::mat4 viewproj;
	glm::mat4 lightViewproj;
	glm::vec4 cameraPosition;
	glm::vec4 sunlightDirection; // xyz stores the direction toward the light
	glm::vec4 sunlightColor;
	glm::vec4 renderParams; // IBL strength, shadow bias, normal strength, debug view
	glm::vec4 materialParams; // emissive strength, unused, unused, unused
};

struct ShadowSceneData {
	glm::mat4 lightViewProjection;
};

struct TaaData {
	glm::mat4 inverseViewProjection;
	glm::mat4 previousViewProjection;
	glm::vec4 renderSize;
	glm::vec4 settings; // history feedback, history validity, unused, unused
};

struct ToneMapData {
	glm::vec4 renderSize;
	glm::vec4 settings; // exposure, bloom threshold, bloom strength, bloom radius
	glm::vec4 outputSettings; // encode sRGB manually for UNORM swapchains, unused, unused, unused
};

struct IblPushConstants {
	uint32_t width;
	uint32_t height;
	uint32_t sampleCount;
	float roughness;
};

struct GLTFMetallic_Roughness {
	MaterialPipeline opaquePipeline;
	MaterialPipeline transparentPipeline;

	VkDescriptorSetLayout materialLayout;

	struct MaterialConstants {
		glm::vec4 colorFactors;
		glm::vec4 metal_rough_factors;
		glm::vec4 emissiveFactors;
		glm::vec4 materialSettings; // alpha cutoff, alpha mode, unused, unused
		//padding, we need it anyway for uniform buffers
		glm::vec4 extra[12];
	};
	static_assert(sizeof(MaterialConstants) == 256);

	struct MaterialResources {
		AllocatedImage colorImage;
		VkSampler colorSampler;
		AllocatedImage metalRoughImage;
		VkSampler metalRoughSampler;
		AllocatedImage normalImage;
		VkSampler normalSampler;
		AllocatedImage emissiveImage;
		VkSampler emissiveSampler;
		VkBuffer dataBuffer;
		uint32_t dataBufferOffset;
	};

	DescriptorWriter writer;

	void build_pipelines(VulkanEngine* engine);
	void clear_resources(VkDevice device);

	MaterialInstance write_material(VkDevice device, MaterialPass pass, const MaterialResources& resources, DescriptorAllocatorGrowable& descriptorAllocator);
};

struct MeshNode : public Node {

	std::shared_ptr<MeshAsset> mesh;

	virtual void Draw(const glm::mat4& topMatrix, DrawContext& ctx) override;
};

struct RenderObject {
	uint32_t indexCount;
	uint32_t firstIndex;
	VkBuffer indexBuffer;

	MaterialInstance* material;

	glm::mat4 transform;
	VkDeviceAddress vertexBufferAddress;
};

// 并不会在 Node 上直接调用 vk 函数，而是在 ctx 中取出每帧构建的 RenderObject 数组，并为每个对象执行 vk draw
struct DrawContext {
	std::vector<RenderObject> OpaqueSurfaces;
	std::vector<RenderObject> TransparentSurfaces;
};


class VulkanEngine {
public:
	Camera mainCamera;
	bool _isInitialized{ false };
	int _frameNumber {0};
	bool stop_rendering{ false };
	VkExtent2D _windowExtent{ 1700 , 900 };

	struct SDL_Window* _window{ nullptr };

	static VulkanEngine& Get();

	//initializes everything in the engine
	void init();

	//shuts down the engine
	void cleanup();

	//draw loop
	void draw();

	//run main loop
	void run();

	void immediate_submit(std::function<void(VkCommandBuffer cmd)>&& function);

public:
	VkInstance _instance;
	VkDebugUtilsMessengerEXT _debugMessenger;
	VkPhysicalDevice _chosenGPU;
	VkDevice _device;
	VkSurfaceKHR _surface; // windows surface

	VkSwapchainKHR _swapchain;
	VkFormat _swapchainImageFormat;
	bool _swapchainUsesSrgbFormat{ false };
	std::vector<VkImage> _swapchainImages;
	std::vector<VkImageView> _swapchainImageViews;
	std::vector<VkSemaphore> _renderSemaphores;
	VkExtent2D _swapchainExtent;

	FrameData _frames[FRAME_OVERLAP];
	VkQueue _graphicsQueue;
	uint32_t _graphicsQueueFamily;

	// 全局对象
	DeletionQueue _mainDeletionQueue;

	VmaAllocator _allocator;

	// draw resources
	AllocatedImage _drawImage;
	AllocatedImage _depthImage;
	AllocatedImage _shadowDepthImage;
	AllocatedImage _taaHistoryImages[2];
	AllocatedImage _finalImage;
	VkExtent2D _drawExtent;
	VkExtent2D _shadowExtent{ 2048, 2048 };
	float renderScale = 1.f;

	// descriptor
	DescriptorAllocatorGrowable globalDescriptorAllocator;

	// immediate submit
	VkFence _immFence;
	VkCommandBuffer _immCommandBuffer;
	VkCommandPool _immCommandPool;

	bool resize_requested = false;

	GPUSceneData sceneData;
	VkDescriptorSetLayout _gpuSceneDataDescriptorLayout;

	AllocatedImage _whiteImage;
	AllocatedImage _errorCheckerboardImage;
	AllocatedImage _flatNormalImage;
	AllocatedImage _environmentImage;
	AllocatedImage _irradianceImage;
	AllocatedImage _prefilteredEnvironmentImage;
	AllocatedImage _brdfLutImage;

	VkSampler _defaultSamplerLinear;
	VkSampler _defaultSamplerNearest;
	VkSampler _environmentSampler;
	VkSampler _shadowSampler;

	VkDescriptorSetLayout _shadowSceneDescriptorLayout;
	VkDescriptorSetLayout _taaDescriptorLayout;
	VkDescriptorSetLayout _toneMapDescriptorLayout;
	VkDescriptorSetLayout _iblDescriptorLayout;
	VkPipelineLayout _shadowPipelineLayout;
	VkPipelineLayout _taaPipelineLayout;
	VkPipelineLayout _toneMapPipelineLayout;
	VkPipelineLayout _iblPipelineLayout;
	VkPipeline _shadowPipeline;
	VkPipeline _taaPipeline;
	VkPipeline _toneMapPipeline;
	VkPipeline _irradiancePipeline;
	VkPipeline _prefilterEnvironmentPipeline;
	VkPipeline _brdfLutPipeline;

	bool taaEnabled = false;
	bool _taaHistoryValid = false;
	bool _taaImageInitialized[2]{ false, false };
	float taaFeedback = 0.9f;
	float exposure = 1.f;
	float bloomThreshold = 1.f;
	float bloomStrength = 0.15f;
	float bloomRadius = 6.f;
	float iblStrength = 0.4f;
	float shadowBias = 0.0015f;
	float shadowArea = 20.f;
	float normalStrength = 1.f;
	float emissiveStrength = 2.5f;
	float sunIntensity = 3.f;
	int debugView = 0;
	glm::mat4 _lightViewProjection{ 1.f };
	glm::mat4 _previousViewProjection{ 1.f };

	GLTFMetallic_Roughness metalRoughMaterial;

	DrawContext mainDrawContext;
	std::unordered_map<std::string, std::shared_ptr<LoadedGLTF>> loadedScenes;


public:
	AllocatedImage create_image(VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);
	AllocatedImage create_image(void* data, VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);
	AllocatedImage create_image(const void* data, size_t dataSize, VkExtent3D size, VkFormat format,
		VkImageUsageFlags usage, bool mipmapped = false);
	void destroy_image(const AllocatedImage& image);
	void destroy_buffer(const AllocatedBuffer &buffer);
	FrameData& get_current_frame() { return _frames[_frameNumber % FRAME_OVERLAP]; }
	GPUMeshBuffers uploadMesh(std::span<uint32_t> indices, std::span<Vertex> vertices);
	AllocatedBuffer create_buffer(size_t allocSize, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage);
private:
	void init_vulkan();
	void init_swapchain();
	void init_commands();
	void init_sync_structures();

	void create_swapchain(uint32_t width, uint32_t height);
	void resize_swapchain();
	void destroy_swapchain();

	void init_descriptors();

	void init_pipelines();
	void init_shadow_pipeline();
	void init_post_process_pipelines();
	void init_ibl_pipelines();

	void init_imgui();
	void draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView);

	void draw_geometry(VkCommandBuffer cmd);
	void draw_shadow_map(VkCommandBuffer cmd);
	VkImage draw_post_process(VkCommandBuffer cmd);
	void update_light_matrices();
	void create_environment_maps();




	void init_default_data();

	void update_scene();
};
