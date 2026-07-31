# VkRenderer

这是一个用 C++20 和 Vulkan 编写的实时 PBR 渲染器。我从 [Vulkan Guide](https://vkguide.dev/) 的工程骨架出发，实现了混合延迟渲染管线，并加入多光源阴影、SSAO、IBL、glTF 材质和后处理。

程序默认加载 Sponza 场景和一张 HDR 环境图。项目使用 SDL2、GLM、VMA、fastgltf、ImGui 和 CMake，Shader 使用 GLSL 450 并编译为 SPIR-V。

## 已实现功能

- 不透明物体使用 Deferred Rendering，透明物体使用 Forward Rendering。
- 支持 glTF Metallic-Roughness、Base Color、Normal、Emissive、Alpha Mask 和 Alpha Blend。
- 使用 Cook-Torrance BRDF，支持 Directional、Point 和 Spot Light。
- 支持方向光阴影、4 层 Spot Shadow Array 和 Point Cube Shadow，并使用 PCF 过滤。
- 使用 Compute Shader 完成 SSAO、双边模糊、延迟光照、IBL 预计算和 Tone Mapping。
- 支持 HDR、Split-Sum IBL、Exposure、Bloom 和 ACES Tone Mapping。
- 使用 Dynamic Rendering、Synchronization2、Buffer Device Address 和双帧 Frame Overlap。
- 提供 ImGui 参数面板和 16 种中间结果视图。

## 渲染流程

```mermaid
flowchart LR
    A["更新场景和灯光"] --> B["Shadow Pass"]
    B --> C["G-buffer"]
    C --> D["SSAO + 双边模糊"]
    D --> E["Deferred Lighting"]
    E --> F["透明物体 Forward Pass"]
    F --> G["Bloom + ACES"]
    G --> H["ImGui + Present"]
```

每帧的命令在 [`VulkanEngine::draw()`](src/vk_engine.cpp) 中录制到一个 Command Buffer，并提交到 Graphics Queue。

G-buffer 使用以下 Attachment：

| Attachment | 格式 | 内容 |
|---|---|---|
| Albedo | `R8G8B8A8_UNORM` | Base Color 和 Alpha |
| Normal | `R16G16B16A16_SFLOAT` | 世界空间法线 |
| PBR | `R8G8B8A8_UNORM` | Metallic 和 Roughness |
| Emissive | `R16G16B16A16_SFLOAT` | 自发光 |
| Depth | `D32_SFLOAT` | reversed-Z 深度 |

Deferred Lighting 从深度重建世界坐标，因此 G-buffer 不需要额外保存 Position。

## 主要设计

### 混合延迟渲染

不透明物体先写入 G-buffer，再统一计算光照，可以避免为被遮挡的 Fragment 执行 PBR。透明物体需要保留多层颜色贡献，因此继续走 Forward Pass，并复用相同的灯光、阴影和 IBL 代码。

### PBR 和 IBL

直接光使用 GGX 法线分布、Smith Geometry 和 Schlick Fresnel。灯光通过 SSBO 传入，ImGui 可以启用 0 到 1024 个程序化 Point Light。

程序启动时从 HDR 环境图生成 Irradiance Map、Prefiltered Environment Map 和 BRDF LUT。运行时根据 Roughness 选择环境图 mip，从而把环境积分放到初始化阶段。

Base Color 与 Emissive Texture 使用 sRGB 格式，Metallic-Roughness 与 Normal Texture 使用 UNORM。光照在线性空间计算，最后通过 ACES 映射到显示范围。

### 阴影

| 光源 | 资源 | 每帧最多绘制次数 |
|---|---|---:|
| 太阳光 | 2048 × 2048 2D Depth Image | 1 |
| 4 个 Spot Light | 4 层 2048 × 2048 Depth Array | 4 |
| 1 个 Point Light | 6 面 1024 × 1024 Depth Cube | 6 |

三类阴影共用一条 Pipeline，通过 Push Constant 选择灯光矩阵。Alpha Mask 材质会在阴影 Fragment Shader 中执行裁剪。

### reversed-Z

深度图清为 0，Pipeline 使用 `GREATER_OR_EQUAL` 比较。主相机、Shadow Map、SSAO 和坐标重建使用同一套 reversed-Z 约定，减少远处物体的 Z-Fighting。

### SSAO 和双边模糊

[`ssao.comp`](shaders/ssao.comp) 从深度重建视空间位置，每个像素使用 64 个半球样本估计环境遮蔽。

Raw SSAO 会留下颗粒。[`ssao_blur.comp`](shaders/ssao_blur.comp) 在模糊时比较邻居与中心像素的深度。深度差越大，邻居权重越低，因此 AO 不容易越过物体轮廓。

### Vulkan 资源管理

- Graphics Pass 使用 Dynamic Rendering，不创建 `VkRenderPass` 和 `VkFramebuffer`。
- 顶点缓冲通过 Buffer Device Address 传给 Vertex Shader，不使用传统 Vertex Input Binding。
- Descriptor Pool 支持自动扩容，每帧临时 Descriptor 在复用帧槽时统一重置。
- VMA 负责 Buffer 和 Image 分配，Deletion Queue 按依赖顺序释放资源。
- `VkImageMemoryBarrier2` 负责 Attachment、Sampled、Storage、Transfer 和 Present 布局之间的转换。

## 项目结构

```text
src/vk_engine.*       Vulkan 初始化、帧循环和各个渲染阶段
src/vk_loader.*       glTF 场景、网格、材质和纹理加载
src/vk_descriptors.*  Descriptor Layout、Pool 和写入封装
src/vk_pipelines.*    Graphics Pipeline Builder
src/vk_images.*       Image Barrier 和 Blit
shaders/              Graphics 与 Compute Shader
assets/               Sponza、测试模型和 HDR 环境图
```

## 构建和运行

需要 CMake 3.20、C++20 编译器、Vulkan SDK 和 `glslangValidator`。macOS 可以使用 MoltenVK。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# 当前资源路径相对于 build/src 解析
cd build/src
../../bin/engine
```

程序会在构建时自动把 GLSL 编译为 SPIR-V。默认窗口尺寸为 1700 × 900。

| 输入 | 操作 |
|---|---|
| `W`、`A`、`S`、`D` | 移动相机 |
| 按住鼠标右键并移动 | 旋转相机 |
| ImGui 面板 | 调整灯光、阴影、SSAO 和后处理参数 |

命令行还支持：

```bash
../../bin/engine --frames 120
../../bin/engine --frames 1 --capture ../../frame.ppm
../../bin/engine --no-ssao
```

## 当前限制

- Deferred Lighting 逐像素遍历全部灯光，还没有 Tiled 或 Clustered Lighting。
- 场景提交没有 Frustum Culling、Indirect Draw 和透明物体排序。
- 当前没有 TAA、FXAA 或 MSAA，Bloom 也没有使用多级 mip chain。
- Compute 和 Graphics 共用一个队列，Image Barrier 的 Stage Mask 仍然偏宽。

## 许可证

代码使用 [MIT License](LICENSE.txt)。Sponza 和 HDR 环境图的许可证分别位于 [assets/sponza_LICENSE.md](assets/sponza_LICENSE.md) 和 [assets/IBL_LICENSE.md](assets/IBL_LICENSE.md)。
