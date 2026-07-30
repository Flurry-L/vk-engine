# VkRenderer

VkRenderer 是一个用于学习、演示和面试讨论的小型桌面 Vulkan Forward Renderer。它以
Vulkan 1.2 为基线，通过 `VK_KHR_dynamic_rendering` 和
`VK_KHR_synchronization2` 使用现代 Vulkan 接口，并把平台差异限制在 SDL、Vulkan
loader 和少量函数分发代码中。

项目的目标不是堆叠尽可能多的效果，而是保留一条能够读懂、验证并解释清楚的渲染路径：
glTF metallic-roughness 直接光 PBR、稳定的三级方向光级联阴影、CPU AABB 视锥剔除、
RSM 注入的 LPV 动态漫反射 GI、硬件 MSAA，以及一组紧凑的 HDR 后处理。

渲染原理、公式、数据流和实现边界见
[docs/rendering.md](docs/rendering.md)。

## 当前功能

- Vulkan 1.2，显式要求 `VK_KHR_dynamic_rendering`、
  `VK_KHR_synchronization2` 和 buffer device address。
- Windows、Linux 和 macOS/MoltenVK 共用同一条渲染路径；窗口和 surface 由 SDL2
  创建。
- glTF metallic-roughness Forward PBR：
  - Cook-Torrance BRDF、GGX NDF、Smith visibility、Schlick Fresnel；
  - base color、metallic-roughness、normal、emissive、`COLOR_0` 和 glTF
    tangent handedness；
  - 正确区分 sRGB 颜色贴图与线性数据贴图；
  - `OPAQUE`、`MASK`、`BLEND` 和 `doubleSided` 材质分支。
- 稳定的三级 Cascaded Shadow Maps：
  - practical split；
  - 固定光空间基底、包围球方形范围、范围量化和 texel snapping；
  - 级联重叠与边界 cross-fade；
  - 3×3 PCF 和按每级 world-units-per-texel 缩放的 receiver offset。
- 动态一次漫反射 GI：
  - 512×512 Reflective Shadow Map 输出 depth、normal 和 diffuse flux；
  - 把 RSM surfel 注入 32³ RGB L1 SH Light Propagation Volume，同时生成
    Geometry Volume；
  - 方向光 RSM 的 diffuse source 保留 `(1 - metallic)`，不额外乘 `NdotL`；注入
    使用 `flux * CosineLobe(N) / pi`；
  - 用整数定点 atomic sum + sample count 对同一体素求确定性平均；radiance 不按
    RSM texel area 加权，Geometry Volume 则独立累加 projected area/cell area；
  - 以成熟的 face/side stencil ping-pong 传播；Forward 对八个相邻体素做三线性
    采样，用 `CosineLobe(-N)` 把 incident-radiance SH 积分为 irradiance，再通过接收
    材质的 `albedo / pi` 加入 diffuse lobe。
- CPU 端 primitive AABB 剔除：
  - 主相机 Vulkan 视锥；
  - 每个 shadow cascade 的光源视锥。
- Vulkan fixed-function MSAA：
  - 自动选择设备共同支持的 4× 或 2×；
  - 多采样 HDR color/depth attachment；
  - Dynamic Rendering 的 `VK_RESOLVE_MODE_AVERAGE_BIT` attachment resolve。
- 可选 FXAA，以及 RGBA16F HDR、曝光、Narkowicz ACES-style rational
  approximation 和半分辨率 separable Gaussian bloom。
- ImGui 参数面板、剔除统计、draw 统计和材质/直接光/间接光/阴影级联调试视图。
- Reversed-Z、HiDPI、窗口 resize、render scale，以及可安装的资源目录布局。

## 算法取舍

这组功能按“能形成一条完整帧、能独立验证、面试时能解释职责边界”选择：

| 保留项 | 保留原因 |
|---|---|
| Forward metallic-roughness PBR | 覆盖材质、颜色空间和 microfacet BRDF |
| 稳定三级 CSM + PCF | 覆盖多 pass、深度、级联稳定化和阴影采样 |
| RSM + LPV + Geometry Volume | 不依赖预烘焙素材，覆盖动态 diffuse GI、SH、GPU atomic 与 compute ping-pong |
| CPU primitive AABB 视锥剔除 | 实现短、结果保守，并能讲清 CPU 粗剔除与 GPU triangle clipping 的分工 |
| Fixed-function MSAA + 可选 FXAA | 无跨帧历史，容易对比并验证 Vulkan attachment resolve |
| HDR + Bloom + tone mapping | 形成正确的线性 HDR 到显示输出链路 |

TAA、FSR/TSR、时空复用和遮挡剔除不在当前范围。它们需要额外的 motion vector、
history validity、disocclusion、场景数据结构或 GPU-driven visibility；在这个项目里
继续堆叠会让验证成本超过简历价值。

## 管线概览

```mermaid
flowchart LR
    Scene["glTF 场景与相机"] --> Cull["CPU 主相机 AABB 剔除"]
    Scene --> CSM["3 个 shadow cascade<br/>逐级 AABB 剔除与深度绘制"]
    Scene --> RSM["可选 512×512 RSM<br/>depth / normal / diffuse flux"]
    RSM --> Inject["定点整数 atomic 注入<br/>32³ LPV + Geometry Volume"]
    Inject --> Propagate["face/side compute 传播<br/>累积第 1..N 轮"]
    Cull --> AA{"硬件 MSAA 可用且开启？"}
    CSM --> Forward1["1× Forward PBR"]
    CSM --> ForwardN["2×/4× Forward PBR"]
    Propagate --> Forward1
    Propagate --> ForwardN
    AA -->|"否"| Forward1
    AA -->|"是"| ForwardN
    Forward1 --> HDRColor["单采样 RGBA16F HDR"]
    ForwardN --> Resolve["Fixed-function<br/>attachment resolve"]
    Resolve --> HDRColor

    HDRColor --> Bloom["Bright-pass + 1/2 分辨率<br/>水平/垂直 Gaussian"]
    HDRColor --> Tone["Bloom 合成 + 曝光 + ACES"]
    Bloom --> Tone
    Tone --> FXAA["可选 FXAA / 输出编码"]
    FXAA --> Scale["Blit 到 swapchain 尺寸"]
    Scale --> UI["ImGui"]
    UI --> Present["Present"]
```

每帧按“更新场景 → 阴影 → 可选 RSM/LPV → Forward → 后处理 → ImGui → Present”的
顺序录入同一个 graphics command buffer。

## 能力边界

这部分是项目可信度的重要组成，而不是待隐藏的缺点：

- **光源仍只有一个方向光。** Forward 主 pass 计算其直接光，RSM/LPV 从被它直接照亮
  的表面生成动态一次漫反射间接光；项目没有 sky/environment light、point light 或
  spot light。
- **LPV 不是完整路径追踪。** 传播轮数控制同一批一次反射能量在体素中的传播距离，
  不代表发生了多次材质表面反弹；当前没有间接镜面。32³ 低频体积和近似 Geometry
  Volume 会使薄墙、细小遮挡附近出现漏光。默认 Sponza 的单个 scene-fitted LPV cell
  约为 0.992 m；默认传播 16 轮，最大传播距离约为 15.9 m。
- **封闭室内仍可能偏暗。** 当前只有一个 scene-fitted LPV、一个方向光和一次 diffuse
  bounce，没有 sky/environment 或 local light。如果 RSM 中缺少能把能量带入室内的
  直接受光表面，深处偏暗是输入光源和一次反弹的能力边界，不等于传播过程丢失能量。
- **glTF 支持是面向示例场景的子集。** 当前不是完整 glTF 2.0 renderer；没有 skin、
  morph target、动画、occlusion texture、texture transform、完整扩展覆盖或任意
  primitive topology。normal-mapped primitive 必须提供资产自己的 `TANGENT`。
- **剔除粒度是 CPU primitive AABB。** 与视锥相交的盒子会被保守保留；三角形跨越
  clip plane 时由 Vulkan 固定功能 clipper 正确裁剪，不需要 CPU 手工切三角形。
- **MSAA 只改善几何 coverage 边缘。** 它不解决纹理、高光或阴影采样造成的所有
  aliasing；FXAA 是独立的最终图像空间滤波，可单独或同时开启。
- **阴影只覆盖一个方向光。** 没有点光/聚光灯 shadow atlas，也没有任意数量动态光源
  的 clustered/forward+ 路径。
- **透明仍是传统排序与 alpha blending。** 相交透明表面和复杂透明层次不保证得到
  顺序无关的结果。
- 当前目标是 Windows、Linux 和 macOS 桌面端，不包含 Android、iOS 或浏览器后端。

## 平台状态

| 平台 | Vulkan 实现 | 当前状态 |
|---|---|---|
| macOS | MoltenVK | Apple Silicon 已实机运行和 Validation 验证 |
| Windows 10/11 | GPU 驱动提供的 Vulkan | 构建与 SDL/Vulkan 路径已配置，本仓库当前版本尚未在 Windows 实机复验 |
| Linux X11/Wayland | Mesa 或厂商驱动 | 构建与 SDL/Vulkan 路径已配置，本仓库当前版本尚未在 Linux 实机复验 |

“跨平台”在这里表示代码和构建系统按三个桌面平台设计；不能把上表后两项写成已经完成
实机兼容性认证。

## 构建要求

通用要求：

- CMake 3.20+
- 支持 C++20 的编译器
- Vulkan 1.2 headers 和 loader
- `glslangValidator`，由构建系统把 GLSL 编译为 SPIR-V
- 支持 Vulkan 1.2、buffer device address、dynamic rendering 和
  synchronization2 的 GPU/驱动

渲染目标还要求：

- `VK_FORMAT_R16G16B16A16_SFLOAT` 支持 color attachment、storage image、
  linear-filtered sampled image 和 blit source；
- 至少一个同时支持 depth attachment 与 sampled image 的深度格式；
- swapchain format 支持 blit destination。

SDL2、glm、VMA、vk-bootstrap、ImGui、fastgltf、fmt 和 stb_image 已包含在
`third_party/`。系统 `simdjson` 是可选项；找不到时 fastgltf 可能在配置阶段下载兼容
依赖。

### macOS

可以使用 LunarG Vulkan SDK，也可以安装 Homebrew 依赖：

```bash
brew install cmake ninja glslang molten-vk simdjson \
  vulkan-headers vulkan-loader vulkan-validationlayers

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DVKRENDERER_VALIDATION=AUTO
cmake --build build -j
./build/bin/engine
```

Debug 构建默认请求 Validation Layer。配置阶段会查找 Homebrew 或 Vulkan SDK 中的
layer，并在构建目录生成引用本地 dylib 绝对路径的 manifest，因此通常不需要手工设置
`VK_LAYER_PATH` 或 `DYLD_LIBRARY_PATH`。

### Linux

Ubuntu/Debian 示例：

```bash
sudo apt install build-essential cmake ninja-build glslang-tools \
  libvulkan-dev vulkan-tools vulkan-validationlayers \
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev \
  libxfixes-dev libwayland-dev libxkbcommon-dev wayland-protocols

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DVKRENDERER_VALIDATION=AUTO
cmake --build build -j
./build/bin/engine
```

还需要安装与 GPU 对应的 Vulkan 驱动，例如 Mesa RADV/ANV 或 NVIDIA 驱动。

### Windows

安装 Visual Studio 2022 的 Desktop development with C++ workload 和 LunarG Vulkan
SDK，然后在 Developer PowerShell 中运行：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DVKRENDERER_VALIDATION=AUTO
cmake --build build --config Debug
.\build\bin\Debug\engine.exe
```

## Validation 与测试

`VKRENDERER_VALIDATION` 支持：

- `AUTO`：默认值；Debug 配置请求 Validation Layer，其他配置关闭。
- `ON`：所有配置都请求 Validation Layer。
- `OFF`：所有配置都关闭。

这里使用的是“请求”而不是“强制”：本地找不到 layer 时程序仍可运行，但不会得到
Validation 输出。

构建和运行 CPU 数学测试：

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

当前测试覆盖 Vulkan `[0, 1]` clip-space AABB 视锥测试，CSM split、reversed-Z
映射、clip containment、transition overlap 和 texel-snapping 稳定性，以及 glTF
supported-subset 的正常/拒绝资产：non-indexed triangle、缺失 normal、mirrored
transform、非法 topology 和 normal-map tangent 要求。LPV CPU reference tests 还覆盖
体积坐标/半开边界、`[L0,Lx,Ly,Lz]` SH、face/side 传播、逐方向 Geometry Volume
遮挡、`CosineLobe(-N)` irradiance 卷积、传播轮累积和 RSM 相机拟合。

如果 Vulkan SDK 提供 `spirv-val`，还可以验证全部生成的 shader：

```bash
find build/share/vkrenderer/shaders -name '*.spv' \
  -exec spirv-val --target-env vulkan1.2 {} \;
```

## 运行

不带参数时加载仓库中的 Sponza：

```bash
./build/bin/engine
```

完整参数：

```text
VkRenderer [--scene file.gltf|file.glb]
           [--resource-root directory]
           [--frames count]
```

- 绝对 scene 路径会直接使用。
- 相对 scene 路径从资源根目录下的 `assets/` 解析。
- `--resource-root` 应指向同时包含 `assets/` 与 `shaders/` 的目录。
- `--frames` 在渲染指定帧数后正常退出，主要用于 Validation smoke test。
- 也可以用 `VKRENDERER_RESOURCE_ROOT` 指定资源根目录。
- 开发构建会自动找到源码资产和构建目录中的 SPIR-V，所以可以从任意工作目录启动。

安装后的布局也能直接运行：

```bash
cmake --install build --prefix install
./install/bin/engine
```

## 操作与调试

- `W/A/S/D`：移动相机。
- 按住鼠标右键并移动：旋转相机。
- `Render scale`：以 0.3–1.0 倍 swapchain 分辨率渲染，再线性放大。
- `Frustum culling`：同时控制主相机和各 shadow cascade 的 CPU AABB 剔除。
- `Anti-aliasing`：在 `Off` 与设备可用的 `MSAA 2x/4x` 之间切换。
- `FXAA`：切换最终图像空间抗锯齿。
- 阴影面板：调整距离、split lambda、级联 transition 和 normal bias。
- LPV 面板：开关 GI，并调整 intensity、传播轮数/系数、Geometry Volume 遮挡和
  injection bias；传播轮数范围为 1–16，默认 16。
- 后处理面板：调整 exposure、bloom threshold、strength 和 radius。
- Debug view：查看 Albedo、Normal、Metallic、Roughness、Direct、Shadow、
  Emissive、Shadow cascades、Indirect diffuse、Direct + GI 和材质响应前的
  LPV irradiance。

材质/光照调试视图会绕过 Bloom、曝光和 ACES，并关闭 FXAA，以免后处理改变数据颜色。

## 代码入口

```text
src/
  vk_engine.*             初始化、资源生命周期和完整帧流程
  vk_loader.*             glTF 场景、材质、纹理、bounds 与 GPU 上传
  gltf_support.*          glTF 子集 preflight 与场景图约束
  renderer_settings.h     运行时渲染参数
  cascade_shadows.*       CSM split、frustum slice、稳定投影与 texel snapping
  lpv.*                   LPV 网格、SH、CPU 传播规范与 RSM 相机拟合
  culling.*               AABB 变换与 Vulkan clip-space 视锥测试
  vk_dispatch.*           Vulkan 1.2 KHR / Vulkan 1.3 core 函数分发
  vk_images.*             image layout transition 与 blit

shaders/
  mesh.*                  Forward PBR、CSM/LPV sampling 和调试输出
  shadow.*                alpha-mask-aware 级联深度绘制
  rsm.*                   方向光 RSM 的 normal 与 diffuse flux
  lpv_*.comp              定点注入、准备、Geometry Volume 与 face/side 传播
  lpv_common.glsl         CPU/GLSL 共用的 SH 约定在 shader 侧的定义
  bloom.comp              bright-pass、下采样与 separable Gaussian
  tonemap.comp            Bloom 合成、曝光和 ACES-style 近似
  fxaa.comp               可选 FXAA 与最终输出编码
```

建议阅读顺序是 [docs/rendering.md](docs/rendering.md)、
`src/renderer_settings.h`、`src/lpv.cpp`、`src/culling.cpp`、
`src/cascade_shadows.cpp`，最后沿 `VulkanEngine::draw()` 阅读一帧。

## 简历表述

可以使用一条不夸大能力的描述：

> Built a desktop-portable Vulkan 1.2 forward renderer with glTF
> metallic-roughness direct-light PBR, stable three-cascade directional shadows,
> RSM-injected LPV one-bounce diffuse GI, CPU AABB frustum culling, hardware
> MSAA and HDR post-processing; validated the macOS/MoltenVK path on Apple
> Silicon.

面试时最值得展开的是：1.2/1.3 函数分发、Vulkan clip space 与 reversed-Z、PBR
颜色空间、稳定 CSM、CPU 粗粒度剔除与 GPU triangle clipping 的职责边界、
RSM/SH/Geometry Volume 的 LPV 数据流、fixed-function MSAA resolve，以及线性 HDR
到显示输出的颜色处理。
