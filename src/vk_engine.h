// vulkan_guide.h : Include file for standard system include files,
// or project specific include files.

#pragma once

#include <vk_types.h>
#include <vk_descriptors.h>
#include <vk_loader.h>
#include <camera.h>
#include <renderer_settings.h>
#include <resource_paths.h>
#include <cascade_shadows.h>
#include <lpv.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <unordered_map>
#include <glm/vec2.hpp>
#include <glm/vec4.hpp>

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
	glm::mat4 view;
	std::array<glm::mat4, vkrenderer::shadows::kCascadeCount> lightViewproj;
	glm::vec4 cameraPosition;
	glm::vec4 sunlightDirection; // xyz stores the direction toward the light
	glm::vec4 sunlightColor;
	glm::vec4 renderParams; // shadow normal bias, normal strength, debug view, unused
	glm::vec4 materialParams; // emissive strength, unused, unused, unused
	glm::vec4 cascadeSplits;
	glm::vec4 cascadeTransitionStarts;
	glm::vec4 cascadeWorldUnitsPerTexel;
	glm::vec4 lpvMinimumCellSize;
	glm::vec4 lpvGridIntensity;
};
static_assert(sizeof(GPUSceneData) == 480);

struct alignas(16) RsmLpvFrameData {
	glm::mat4 lightViewProjection;
	glm::mat4 inverseLightViewProjection;
	glm::vec4 volumeMinimumCellSize;
	glm::uvec4 gridDimensionsRsmResolution;
	glm::vec4 lightDirectionIntensity;
	glm::vec4 lightColorPropagation;
	glm::vec4 injectionParameters;
};
static_assert(sizeof(RsmLpvFrameData) == 208);
static_assert(offsetof(RsmLpvFrameData, lightViewProjection) == 0);
static_assert(offsetof(RsmLpvFrameData, inverseLightViewProjection) == 64);
static_assert(offsetof(RsmLpvFrameData, volumeMinimumCellSize) == 128);
static_assert(offsetof(RsmLpvFrameData, gridDimensionsRsmResolution) == 144);
static_assert(offsetof(RsmLpvFrameData, lightDirectionIntensity) == 160);
static_assert(offsetof(RsmLpvFrameData, lightColorPropagation) == 176);
static_assert(offsetof(RsmLpvFrameData, injectionParameters) == 192);

struct alignas(16) AtomicLpvVoxel {
	glm::ivec4 red;
	glm::ivec4 green;
	glm::ivec4 blue;
	glm::ivec4 geometry;
	// x counts radiance samples. Geometry remains an area-weighted sum.
	glm::ivec4 metadata;
};
static_assert(sizeof(AtomicLpvVoxel) == 80);

struct LpvPropagationPushConstants {
	uint32_t applyGeometryOcclusion;
};
static_assert(sizeof(LpvPropagationPushConstants) == 4);

inline constexpr uint32_t kLpvGridDimension = 32;
inline constexpr uint32_t kRsmResolution = 512;

struct ShadowSceneData {
	glm::mat4 lightViewProjection;
};

struct ToneMapData {
	glm::vec4 renderSize;
	glm::vec4 settings; // exposure, bloom strength, raw debug output, unused
};
static_assert(sizeof(ToneMapData) == 32);

struct BloomPushConstants {
	glm::ivec2 sourceSize;
	glm::ivec2 outputSize;
	glm::ivec2 direction; // (0,0) downsample, (1,0)/(0,1) Gaussian blur
	float threshold;
	float radius;
};
static_assert(sizeof(BloomPushConstants) == 32);

struct FxaaPushConstants {
	glm::ivec2 renderSize;
	int32_t enabled;
	int32_t encodeSrgb;
};

struct EngineConfig {
	std::filesystem::path executablePath;
	std::filesystem::path resourceRoot;
	std::filesystem::path scene = "sponza.glb";
	std::optional<uint32_t> frameLimit;
	bool lpvStats{ false };
};

struct GLTFMetallic_Roughness {
		MaterialPipeline opaquePipeline{};
		MaterialPipeline transparentPipeline{};
		MaterialPipeline opaqueMsaaPipeline{};
		MaterialPipeline transparentMsaaPipeline{};
		MaterialPipeline doubleSidedOpaquePipeline{};
		MaterialPipeline doubleSidedTransparentPipeline{};
		MaterialPipeline doubleSidedOpaqueMsaaPipeline{};
		MaterialPipeline doubleSidedTransparentMsaaPipeline{};

	VkDescriptorSetLayout materialLayout;

	struct MaterialConstants {
			glm::vec4 colorFactors;
			glm::vec4 metal_rough_factors;
			glm::vec4 emissiveFactors;
			// alpha cutoff, alpha mode, normalTexture.scale, double-sided flag
			glm::vec4 materialSettings;
		//padding, we need it anyway for uniform buffers
		glm::vec4 extra[12];
	};
	static_assert(sizeof(MaterialConstants) == 256);

		struct MaterialResources {
			VkImageView colorImageView;
			VkSampler colorSampler;
			VkImageView metalRoughImageView;
			VkSampler metalRoughSampler;
			VkImageView normalImageView;
			VkSampler normalSampler;
			VkImageView emissiveImageView;
			VkSampler emissiveSampler;
			VkBuffer dataBuffer;
			uint32_t dataBufferOffset;
	};

	DescriptorWriter writer;

	void build_pipelines(VulkanEngine* engine);
	void clear_resources(VkDevice device);

		MaterialInstance write_material(VkDevice device, MaterialPass pass,
			bool doubleSided, const MaterialResources& resources,
			DescriptorAllocatorGrowable& descriptorAllocator);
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
	Bounds bounds;
	VkDeviceAddress vertexBufferAddress;
};

// 并不会在 Node 上直接调用 vk 函数，而是在 ctx 中取出每帧构建的 RenderObject 数组，并为每个对象执行 vk draw
struct DrawContext {
	std::vector<RenderObject> OpaqueSurfaces;
	std::vector<RenderObject> TransparentSurfaces;
};

struct RenderStats {
	uint32_t totalObjects{ 0 };
	uint32_t frustumCulled{ 0 };
	uint32_t visibleObjects{ 0 };
	uint32_t mainDraws{ 0 };
	uint32_t shadowDraws{ 0 };
	uint32_t rsmDraws{ 0 };
};


class VulkanEngine {
public:
	~VulkanEngine() { cleanup(); }

	Camera mainCamera;
	bool _isInitialized{ false };
	int _frameNumber {0};
	bool stop_rendering{ false };
	VkExtent2D _windowExtent{ 1700 , 900 };

	struct SDL_Window* _window{ nullptr };

	static VulkanEngine& Get();

	//initializes everything in the engine
	void init(const EngineConfig& config = {});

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
	AllocatedImage _msaaColorImage{};
	AllocatedImage _msaaDepthImage{};
	AllocatedImage _shadowDepthImage;
	std::array<VkImageView, vkrenderer::shadows::kCascadeCount>
		_shadowLayerViews{};
	AllocatedImage _bloomImages[2];
	AllocatedImage _toneMappedImage;
	AllocatedImage _finalImage;
	AllocatedImage _rsmDepthImage;
	AllocatedImage _rsmNormalImage;
	AllocatedImage _rsmFluxImage;
		AllocatedBuffer _lpvAtomicInjection;
		std::array<AllocatedBuffer, 2> _lpvPropagation;
			AllocatedBuffer _lpvAccumulation;
			AllocatedBuffer _lpvGeometry;
			AllocatedBuffer _lpvStatsReadback;
			bool _lpvStatsCaptured{ false };
			bool _lpvStatsReported{ false };
			int _lpvStatsIterationCount{ 0 };
			VkExtent2D _drawExtent;
	VkExtent2D _shadowExtent{ 2048, 2048 };
	VkFormat _depthFormat{ VK_FORMAT_UNDEFINED };
	VkSampleCountFlagBits _msaaSamples{ VK_SAMPLE_COUNT_1_BIT };
	RendererSettings rendererSettings;

	// immediate submit
	VkFence _immFence;
	VkCommandBuffer _immCommandBuffer;
	VkCommandPool _immCommandPool;

	bool resize_requested = false;

	GPUSceneData sceneData;
	VkDescriptorSetLayout _gpuSceneDataDescriptorLayout;

	AllocatedImage _whiteImage;
	AllocatedImage _blackImage;
	AllocatedImage _errorCheckerboardImage;
	AllocatedImage _flatNormalImage;

	VkSampler _defaultSamplerLinear;
	VkSampler _defaultSamplerNearest;
	VkSampler _shadowSampler;

	VkDescriptorSetLayout _shadowSceneDescriptorLayout;
	VkDescriptorSetLayout _rsmDescriptorLayout;
	VkDescriptorSetLayout _lpvInjectDescriptorLayout;
	VkDescriptorSetLayout _lpvPrepareDescriptorLayout;
	VkDescriptorSetLayout _lpvPropagationDescriptorLayout;
	VkDescriptorSetLayout _bloomDescriptorLayout;
	VkDescriptorSetLayout _toneMapDescriptorLayout;
	VkDescriptorSetLayout _fxaaDescriptorLayout;
	VkPipelineLayout _shadowPipelineLayout;
	VkPipelineLayout _rsmPipelineLayout;
	VkPipelineLayout _lpvInjectPipelineLayout;
	VkPipelineLayout _lpvPreparePipelineLayout;
	VkPipelineLayout _lpvPropagationPipelineLayout;
	VkPipelineLayout _bloomPipelineLayout;
	VkPipelineLayout _toneMapPipelineLayout;
	VkPipelineLayout _fxaaPipelineLayout;
	VkPipeline _shadowPipeline;
	VkPipeline _shadowDoubleSidedPipeline;
	VkPipeline _rsmPipeline;
	VkPipeline _rsmDoubleSidedPipeline;
	VkPipeline _lpvInjectPipeline;
	VkPipeline _lpvPreparePipeline;
	VkPipeline _lpvPropagationPipeline;
	VkPipeline _bloomPipeline;
	VkPipeline _toneMapPipeline;
	VkPipeline _fxaaPipeline;

	glm::mat4 _cameraProjection{ 1.f };
	vkrenderer::shadows::CascadeShadowSet _cascadeShadows{};
	vkrenderer::gi::LpvGrid _lpvGrid{};
	vkrenderer::gi::DirectionalRsmCamera _rsmCamera{};
	RsmLpvFrameData _rsmLpvFrameData{};

	GLTFMetallic_Roughness metalRoughMaterial;

	DrawContext mainDrawContext;
	DrawContext visibleDrawContext;
	RenderStats renderStats;
	std::unordered_map<std::string, std::shared_ptr<LoadedGLTF>> loadedScenes;
	ResourcePaths _resources;
	EngineConfig _config;


public:
	AllocatedImage create_image(VkExtent3D size, VkFormat format, VkImageUsageFlags usage,
		bool mipmapped = false,
		VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
		uint32_t arrayLayers = 1,
		VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D);
	AllocatedImage create_image(void* data, VkExtent3D size, VkFormat format,
			VkImageUsageFlags usage, bool mipmapped = false);
	AllocatedImage create_image(const void* data, size_t dataSize, VkExtent3D size, VkFormat format,
			VkImageUsageFlags usage, bool mipmapped = false);
	void destroy_image(const AllocatedImage& image);
	void destroy_buffer(const AllocatedBuffer &buffer);
	FrameData& get_current_frame() { return _frames[_frameNumber % FRAME_OVERLAP]; }
	GPUMeshBuffers uploadMesh(std::span<uint32_t> indices, std::span<Vertex> vertices);
	AllocatedBuffer create_buffer(size_t allocSize, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage);
	void flush_buffer(const AllocatedBuffer& buffer, VkDeviceSize offset = 0,
		VkDeviceSize size = VK_WHOLE_SIZE);
private:
	void init_vulkan();
	void init_swapchain();
	void init_commands();
	void init_sync_structures();
	void init_gi_resources();

		void create_swapchain(uint32_t width, uint32_t height);
		void create_render_targets();
		void destroy_render_targets();
		void resize_swapchain();
	void destroy_swapchain();

	void init_descriptors();

	void init_pipelines();
	void init_shadow_pipeline();
	void init_gi_pipelines();
	void init_post_process_pipelines();

	void init_imgui();
	void draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView);

			void draw_geometry(VkCommandBuffer cmd);
			void draw_shadow_map(VkCommandBuffer cmd);
				void draw_rsm(VkCommandBuffer cmd, const AllocatedBuffer& frameData);
				void run_lpv(VkCommandBuffer cmd, const AllocatedBuffer& frameData);
				void report_lpv_stats();
				AllocatedBuffer upload_lpv_frame_data();
			VkImageView run_bloom(VkCommandBuffer cmd);
		VkImage draw_post_process(VkCommandBuffer cmd);
		void update_light_matrices();




	void init_default_data();

	void update_scene();
};
