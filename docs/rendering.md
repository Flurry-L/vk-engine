# VkRenderer 渲染实现说明

这份文档只描述当前代码中真实存在的路径，并解释每项算法解决什么问题、如何验证，以及
它没有解决什么问题。项目定位是“范围可控、实现可讲、结果可验证”的小型 Forward
Renderer，而不是功能列表很长的通用引擎。

## 1. 设计范围

当前主线由以下部分组成：

| 模块 | 当前实现 | 主要边界 |
|---|---|---|
| Vulkan 基线 | Vulkan 1.2 + dynamic rendering + synchronization2 + buffer device address | 只面向桌面 Vulkan/MoltenVK |
| 场景与材质 | glTF metallic-roughness 子集 | 不是完整 glTF 2.0 实现 |
| 直接光 | 一个方向光的 Forward PBR | 没有 point/spot/sky light |
| 间接光 | RSM 注入的 32³ LPV + Geometry Volume | 动态一次漫反射，没有间接镜面 |
| 阴影 | 稳定三级 CSM、3×3 PCF | 没有点光/聚光灯阴影 |
| 可见性 | CPU primitive AABB 相机/级联视锥剔除 | 没有遮挡测试或 GPU-driven indirect draw |
| 抗锯齿 | Vulkan fixed-function MSAA + 可选 FXAA | 没有跨帧历史或时域重建 |
| 后处理 | HDR、曝光、ACES-style 近似、半分辨率 separable bloom | 没有自动曝光或复杂 lens effects |
| 调试 | ImGui 参数、统计和材质/光照分解视图 | 不是完整帧调试器 |

这里的“Windows/Linux/macOS 跨平台”表示三者共用源码和构建路径。当前版本只在 Apple
Silicon + MoltenVK 上完成了实机和 Validation 检查；其他平台仍需要独立验证，不能把
“设计支持”写成“全部平台认证通过”。

### 1.1 为什么保持单一主线

当前范围故意形成一条能够逐段验证的完整帧，而不是算法目录：

- Forward PBR 负责材质与方向光直接光；
- CSM 负责一个方向光的动态直接光阴影；
- RSM/LPV 负责把方向光照亮表面的 diffuse flux 传播成动态一次漫反射间接光；
- CPU AABB 剔除负责保守减少 draw，GPU fixed-function clipper 负责三角形裁剪；
- MSAA/FXAA 负责无历史的空间抗锯齿；
- HDR/Bloom/tone mapping 负责显示输出。

屏幕空间光照需要可靠的 depth/normal reconstruction、采样半径、遮挡和漏光处理；
TAA、TSR/FSR 需要 motion vector、history validity、disocclusion 和 reactive mask。
只实现这些名字的一部分会产生比“没有该功能”更难解释的错误结果，所以当前代码明确
不包含它们。遮挡剔除也留到拥有 HZB、indirect draw 和 GPU-driven object data 后再
作为独立里程碑。

## 2. 初始化和每帧数据流

初始化完成后，每帧沿同一条 Forward 主线运行；LPV GI 关闭时跳过图中的 RSM 与传播
分支：

```mermaid
flowchart TD
    subgraph Frame["每帧"]
        Update["更新相机与场景树<br/>生成 RenderObject"]
        Update --> MainCull["CPU 主相机 AABB 剔除"]
        Update --> Cascades["计算 3 个稳定 cascade"]
        Cascades --> ShadowCull["每级 CPU 光源视锥剔除"]
        ShadowCull --> Shadow["3 个 depth-only shadow pass<br/>写 2D array 的三个 layer"]
        Shadow --> GI{"LPV GI 开启？"}
        GI -->|"是"| RSM["512×512 RSM<br/>depth / normal / diffuse flux"]
        RSM --> Inject["RSM surfel 定点 atomic 注入<br/>32³ LPV + Geometry Volume"]
        Inject --> Prepare["定点转 float<br/>清空 accumulation"]
        Prepare --> Propagate["face/side compute ping-pong<br/>第 1 轮无 GV，累积第 1..N 轮"]
        MainCull --> Mode{"MSAA 是否开启且受支持？"}
        GI -->|"否"| Mode
        Propagate --> Mode
        Mode -->|"否"| Forward1
        Mode -->|"是"| ForwardN
        Forward1["1× Forward PBR<br/>直接光 + LPV diffuse GI"]
        ForwardN["2×/4× Forward PBR<br/>直接光 + LPV diffuse GI"]
        Forward1 --> HDR1["单采样 RGBA16F HDR"]
        ForwardN --> HDRN["多采样 RGBA16F color + depth"]
        HDRN --> Resolve["Dynamic Rendering attachment resolve<br/>AVERAGE → 单采样 RGBA16F"]
        Resolve --> Post{"Final 视图？"}
        HDR1 --> Post
        Post -->|"是"| Bloom["2×2 bright downsample<br/>1/2 分辨率 H/V Gaussian"]
        Bloom --> Tone["HDR + bloom → exposure → ACES"]
        Post -->|"调试视图"| Raw["直接 clamp 调试数据"]
        Tone --> Output["可选 FXAA + 必要的 sRGB 编码"]
        Raw --> Output
        Output --> Blit["线性 blit 到 swapchain 尺寸"]
        Blit --> UI["ImGui Dynamic Rendering"]
        UI --> Present["Present"]
    end
```

渲染使用两个 CPU frame slot。每个 slot 拥有 command pool、command buffer、acquire
semaphore、fence、临时 deletion queue 和可增长 descriptor allocator。CPU 在重用一个
slot 前等待它的 fence，回收该 slot 的临时 uniform buffer 和 descriptor pool，然后
录制下一帧。这是资源复用同步，不是画面历史缓存。

`VulkanEngine::draw()` 中的实际顺序是：

1. 根据 swapchain 尺寸和 render scale 确定有效绘制区域。
2. 更新相机、主视锥剔除结果和透明列表顺序。
3. 等待并重置当前 frame slot。
4. 更新三级 CSM 矩阵并绘制三个 shadow layer。
5. 若 LPV GI 开启，绘制 RSM，执行注入、准备和 1–16 轮 compute 传播。
6. 绘制 1× 或多采样 Forward PBR；多采样路径在结束 Dynamic Rendering 时 resolve。
7. 运行 Bloom、tone mapping 和最终 FXAA/output compute。
8. 把有效区域 blit 到 swapchain，随后绘制 ImGui 并 present。

窗口 resize 会重建 swapchain、HDR/depth、MSAA、Bloom、tone-mapped、final 和 shadow
资源。RSM 与 LPV 是固定的 512²/32³ 资源，不随窗口变化。Render scale 只改变主颜色
附件中的有效区域；附件本身仍按 drawable size 分配。

## 3. Vulkan 1.2 兼容层

项目创建 Vulkan 1.2 instance/device，并显式要求：

- `VK_KHR_dynamic_rendering`
- `VK_KHR_synchronization2`
- `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress`

前两个扩展在 Vulkan 1.3 中成为 core。驱动因此可能导出
`vkCmdBeginRenderingKHR`/`vkQueueSubmit2KHR`，也可能导出不带 `KHR` 的 core 名字。
`vk_dispatch.cpp` 先查 core 名，再查扩展名，并向渲染代码提供统一入口：

```text
cmd_begin_rendering
cmd_end_rendering
cmd_pipeline_barrier2
queue_submit2
```

这样既不要求 Vulkan 1.3，也不会在各个 pass 中散落版本判断。

图像同步使用 `VkImageMemoryBarrier2`，提交使用 `VkSubmitInfo2`。当前 barrier helper
为了简单，采用保守的 all-commands/read-write stage/access mask；它容易验证，但不是
追求最小依赖范围的性能版同步系统。

macOS 上 vk-bootstrap 自动启用可用的 portability enumeration/subset，SDL 创建
`VkSurfaceKHR`，Vulkan loader 再把调用交给 MoltenVK。渲染 pass 本身没有 Metal
特化路径。

### 3.1 设备格式约束

初始化会主动检查：

- RGBA16F 是否支持 color attachment、storage、linear sampling 和 blit source；
- `D32_SFLOAT`、`D16_UNORM` 中是否至少有一个同时支持 depth attachment 与
  sampled image；只选择 depth-only format，避免在未启用
  `separateDepthStencilLayouts` 时错误地只转换组合 depth/stencil image 的 depth
  aspect；
- swapchain format 是否支持 blit destination。

LPV 使用 storage buffer 中的 core 32-bit signed integer atomic add，不要求浮点 atomic
扩展；初始化还会确认 `maxStorageBufferRange` 足以寻址一个完整 LPV buffer。

MSAA sample count 取 RGBA16F、所选 depth format 和设备 framebuffer limits 的交集，
优先 4×，其次 2×；都不可用时 UI 只提供 Off。

## 4. 坐标、Reversed-Z 与 GPU clipping

相机投影使用 `glm::perspectiveRH_ZO`，并把物理 far/near 以交换后的顺序传入，从而得到
reversed-Z：

```text
near plane → depth 1
far plane  → depth 0
clear depth = 0
compare op  = GREATER_OR_EQUAL
Vulkan NDC Z = [0, 1]
```

浮点深度在 0 附近分布更密，把远平面映射到 0 能改善大视距下的精度。阴影正交投影也
显式使用 `glm::orthoRH_ZO(far, near)` 保持同样约定。

### 4.1 CPU 视锥平面

对 column-major view-projection 矩阵取行后，Vulkan clip volume 是：

```text
-w <= x <= w
-w <= y <= w
 0 <= z <= w
```

因此六个平面为：

```text
left   = row3 + row0
right  = row3 - row0
bottom = row3 + row1
top    = row3 - row1
z0     = row2
z1     = row3 - row2
```

这组几何半空间同时适用于 conventional-Z 和 reversed-Z；两张 Z 平面的 near/far
语义会交换，但 AABB intersection 结果不变。

### 4.2 跨越视锥边界的三角形由谁处理

CPU 剔除只在整个 primitive AABB 位于某个平面外时跳过 draw。只要 AABB 与视锥相交，
这个 primitive 就提交给 GPU。

顶点着色器输出齐次 clip position 后，Vulkan 固定功能 primitive clipping 会针对上述
六个 clip plane 裁剪三角形。一个三角形即使只有一部分在视锥内，也会保留内部多边形并
供后续光栅化；完全在外部的 primitive 被拒绝。透视除法和 viewport transform 在
clipping 之后进行，所以不需要在 vertex shader 或 CPU 中手写“切三角形再除以 W”。

这是两个不同粒度的优化：

- CPU AABB 测试减少整个 draw/primitive 的提交；
- GPU clipper 保证单个跨边界三角形的几何正确性。

## 5. 场景展开与 CPU AABB 剔除

glTF 加载时为每个 mesh primitive 记录局部 bounds：

```text
center  = (minimum + maximum) / 2
extents = max((maximum - minimum) / 2, 0)
```

场景树遍历把 primitive 展开为临时 `RenderObject`，其中包含 index range、index
buffer、vertex buffer address、材质、世界矩阵和世界 AABB。

仿射变换后的 world AABB 无需显式变换八个角点：

```text
worldCenter  = M * localCenter
worldExtents = abs(mat3(M)) * localExtents
```

对归一化平面 `dot(n, x) + d = 0`：

```text
projectedRadius = dot(abs(n), extents)
signedDistance  = dot(n, center) + d
```

只有 `signedDistance + projectedRadius < 0` 时，盒子才完全在平面外并可安全剔除。
相交盒子一定保留，因此这是保守测试：AABB 偏大只会少剔除，不会把可见 primitive
错误删掉。

同一算法用于：

- 相机 view-projection，对 opaque/mask/blend primitive 做主视锥剔除；
- 每个 cascade 的 light view-projection，对 shadow caster 再做一次剔除。

一个 ImGui checkbox 同时控制两处剔除。UI 显示总对象、主视锥可见/剔除数量，以及主
pass 和三个 shadow pass 的 draw 总数。

## 6. glTF metallic-roughness Forward PBR

### 6.1 当前读取的数据

当前 loader 面向 indexed 或 non-indexed triangle-list glTF/glb 子集，读取：

- 必需的 `POSITION`、`NORMAL`，以及可选的 `TEXCOORD_0`、`COLOR_0`、`TANGENT`；
- node matrix 或 TRS，以及父子层级；
- base-color factor/texture；
- metallic factor 与 metallic-roughness texture 的 B/G 通道；
- normal texture 和 `normalTexture.scale`；
- emissive factor/texture 和 `KHR_materials_emissive_strength`；
- `OPAQUE`、`MASK`、`BLEND`、alpha cutoff 和 `doubleSided`。

`COLOR_0` 的 VEC3 输入补 alpha=1，VEC4 则保留原 alpha。Base-color 与 emissive
纹理以 sRGB 格式上传；normal 与 metallic-roughness 以 UNORM 线性数据上传。如果同一
glTF image 同时被颜色槽和数据槽引用，会为两个颜色空间分别上传并生成 mip chain，
避免共享一个错误的过滤语义。

纹理只支持未变换的 `TEXCOORD_0`。当前明确拒绝缺失 normal、normal map 缺失 tangent、
skin、morph target、occlusion texture、`KHR_texture_transform`、mirrored/singular
mesh transform 和非 triangle-list topology。它仍不是完整 glTF 2.0 支持；简历上应写
“glTF metallic-roughness PBR subset”，不应写“完整 glTF 2.0 renderer”。

### 6.2 顶点读取

项目通过 `VK_KHR_buffer_device_address` 获取 vertex buffer 的 GPU 地址，把地址和世界
矩阵放入 push constants。`mesh.vert` 使用 `GL_EXT_buffer_reference` 和
`gl_VertexIndex` 直接读取结构化 vertex：

```text
Push constants
  ├─ mat4 world matrix
  └─ VkDeviceAddress vertex buffer
```

这省去了固定 vertex input binding/attribute 描述，适合小型 renderer。它不是 mesh
shader，也不是 GPU-driven draw。

### 6.3 法线贴图

世界法线使用 `transpose(inverse(mat3(world)))` 变换，tangent.xyz 使用 world matrix
变换后再与法线做 Gram-Schmidt 正交化。glTF `TANGENT.w` 保存 bitangent handedness：

```text
T = normalize(Tworld - N * dot(N, Tworld))
B = normalize(cross(N, T)) * tangent.w
Nmapped = normalize(mat3(T, B, N) * normalTexture.xyz)
```

因此默认 Sponza 使用资产烘焙时提供的 tangent basis，不再用屏幕导数替换它。若一个
material 使用 normal texture，而 primitive 没有 `TANGENT`，loader 会明确拒绝；项目
没有声称实现 MikkTSpace tangent generation。无 normal map 的 primitive 可以省略
tangent，此时默认 flat-normal texture 仍产生几何法线。

双面材质关闭 back-face culling，并在背面翻转完整 shading normal；单面材质使用
back-face culling。

### 6.4 直接光 BRDF

一个方向光使用 Cook-Torrance microfacet BRDF：

```text
f = kd * albedo / pi
    + D_GGX(N,H,roughness)
      * G_Smith(N,V,L,roughness)
      * F_Schlick(V,H,F0)
      / max(4 * dot(N,V) * dot(N,L), epsilon)
```

其中：

- dielectric `F0 = 0.04`；
- metallic `F0` 从 albedo 插值得到；
- `kd = (1 - F) * (1 - metallic)`，金属不产生 diffuse lobe；
- roughness 下限是 0.045，避免接近零时的数值奇异。

最终方向光贡献还会乘 `dot(N,L)`、光颜色/强度与 CSM visibility。

### 6.5 Alpha 路径

Alpha mask 在主 pass 和 shadow pass 中都使用：

```text
baseColorTexture.a * baseColorFactor.a * COLOR_0.a
```

低于 cutoff 的 fragment 被 discard，因此裁切树叶等材质会投出匹配轮廓的阴影。

Alpha blend primitive 在 opaque/mask 之后按 world-AABB center 到相机的距离进行
back-to-front 排序并使用传统 source-alpha blending。透明 pipeline 保留 depth test、
关闭 depth write，以免透明表面破坏后续层次。它不是 order-independent transparency；
相交表面或同一 bounds center 不能得到严格排序。

## 7. 稳定三级 Cascaded Shadow Maps

方向光 shadow image 是一张具有三个 layer 的 sampled depth image：

```text
2D array sampled view
  ├─ layer 0 attachment view
  ├─ layer 1 attachment view
  └─ layer 2 attachment view
```

每层是 2048×2048、single-sample。每个 cascade 单独开始一次 depth-only Dynamic
Rendering；opaque 和 alpha-mask caster 参与，alpha-blend 不投射阴影。

### 7.1 Practical split

三个正 view-depth split 使用 uniform 与 logarithmic 的插值：

```text
p_i = i / cascadeCount
uniform_i = near + (far - near) * p_i
log_i     = near * pow(far / near, p_i)
split_i   = (1 - lambda) * uniform_i + lambda * log_i
```

`lambda=0` 是 uniform，`lambda=1` 是 logarithmic，默认 0.7。最后一个 split 等于可调
shadow distance，而不是相机的 10000-unit far plane，避免把有限阴影分辨率浪费在过远
区域。

### 7.2 从相机 slice 构造光源投影

对每个正 view-depth slice：

1. 用相机 projection 把指定 near/far depth 映射回其实际 NDC Z，因此普通 Z 与
   reversed-Z 都可用。
2. 用 inverse view-projection 还原八个 world-space 角点。
3. 求角点中心与包围球半径。
4. 使用方形正交范围，使 XY extent 对相机旋转稳定。
5. 将 extent 向上量化到 1/16 world unit，防止浮点微扰反复改变投影大小。
6. 在固定、world-anchored light basis 中把中心取整到 shadow texel。
7. 用完整场景 opaque bounds 的对角线作为保守 caster depth padding。

第 4–6 步用于减少 camera translation/rotation 时的 shadow swimming。每级记录：

```text
worldUnitsPerTexel = 2 * halfExtent / shadowResolution
```

它既用于 texel snapping，也用于在 fragment shader 中把 receiver offset 解释成每级
一致的“shadow texel 数”，而不是难以迁移的固定 world-space 常数。

### 7.3 级联重叠与 cross-fade

每级末端默认取其 depth span 的 8% 作为 transition。下一级 fitted slice 从这个
transition start 开始，而不是从逻辑 split 才开始，因此两个 cascade 在 blend 区域都
真实覆盖接收点。

fragment shader 根据正 view depth 选择 cascade，并在 transition 中混合当前层与下一
层的 visibility。只在 shader 中混合、却没有扩大下一级 coverage，会在边界采到其
投影范围之外；当前实现显式避免了这个错误。

### 7.4 3×3 PCF 与 receiver offset

接收点先按几何法线和光方向偏移：

```text
offsetScale = worldUnitsPerTexel * userNormalBias
slope       = 1 - max(dot(geometryNormal, lightDirection), 0)
biasedPos   = worldPos
              + geometryNormal * offsetScale * (0.5 + 1.5*slope)
              + lightDirection * offsetScale * 0.25
```

然后在选定 array layer 的 3×3 texel 邻域比较 reversed-Z depth 并平均 visibility。
这是固定核 PCF：实现短且稳定，但不会产生随光源尺寸变化的物理 penumbra。

### 7.5 CSM 已验证的数学不变量

`cascade_shadow_tests` 覆盖：

- practical split 的端点和单调性；
- reversed-Z orthographic near→1、far→0；
- reconstructed slice corners 的正 view depth；
- 八个角点都位于 Vulkan clip volume；
- 矩阵和 world-units-per-texel 有限；
- light-space center 位于整数 texel；
- 小于一个 texel cell 的相机平移保持 cascade 0 矩阵稳定；
- 下一 cascade 完整覆盖前一级 transition interval。

运行时还应使用 `Shadow cascades` debug view 检查红/绿/蓝区域是否连续、交界是否有
空洞，并在静止和亚 texel 平移相机时观察阴影是否游动。

## 8. RSM 注入的 LPV 动态漫反射 GI

当前 GI 不依赖 HDR 环境贴图或离线 lightmap。它每帧从唯一的方向光生成 Reflective
Shadow Map，再把直接受光表面的 diffuse flux 注入一个随场景 AABB 拟合的 Light
Propagation Volume。这是一套动态**一次漫反射** GI：场景或太阳变化后可以重新生成，
但不包含间接镜面，也没有 sky/environment 或 local light。

固定资源为：

```text
RSM: 512 × 512
  ├─ reversed-Z depth
  ├─ world-space normal
  └─ diffuse reflected flux

LPV: 32 × 32 × 32
  ├─ 两个 RGB L1 SH propagation buffer，compute ping-pong
  ├─ 一个 RGB L1 SH accumulation buffer
  ├─ 一个 L1 SH Geometry Volume
  └─ 一个注入阶段使用的定点整数 atomic buffer
```

LPV 用等长 cell 包围当前 opaque/mask 场景 AABB，并在六个边界各保留一个 cell。RSM
使用独立的稳定方形方向光相机覆盖整个 LPV；其中心同样按 RSM texel snapping，以减少
场景边界出现细小浮点变化时的注入抖动。它与用于相机可见阴影的三级 CSM 是两套不同
投影，不能把 CSM depth 直接当作完整 RSM。

网格大小是固定的，但 cell 的世界尺寸由场景 bounds 决定。默认 Sponza 中一个 cell
约为 `0.992 m`；传播每轮最多前进一个 cell，因此默认 16 轮的最大传播距离约为
`15.9 m`。ImGui 仍允许在 1–16 轮之间调整，改变的是传播范围，不是表面反弹次数。

### 8.1 RSM flux、注入与 Geometry Volume

RSM fragment shader 输出宏观几何法线和 diffuse source flux：

```text
flux = baseColor * (1 - metallic)
       * sunRadiance
```

这里保留 source material 的 `(1 - metallic)`，因为当前 LPV 只传播 diffuse radiance；
纯金属不产生这条 diffuse source。`flux` 不额外乘 `NdotL`，是因为这里严格采用
Castor3D directional LPV 的 representative-radiance 契约：RSM 直接保存上式中的 source
amplitude，表面方向由后续的 cosine lobe 编码。这不是 area-integral RSM 的推导；若改用
后一种定义，flux、voxel 聚合和接收端必须作为一整套公式一起调整，不能只补一个
`NdotL`。

RSM 保存并注入 `Ngeometry`，因此法线贴图不会把墙体的辐射方向和体素遮挡方向一起
扭曲。Alpha mask 和 double-sided normal 与主材质路径保持一致；alpha-blend primitive
不参与 RSM。注入 compute 用 RSM depth 和逆光源 view-projection 重建世界位置，并沿
几何法线做可调偏移，减少能量落回表面所在的阻塞 cell。radiance 注入公式是：

```text
injectedSH = flux * CosineLobe(Ngeometry) / pi
```

许多 RSM texel 可能映射到同一个 LPV cell。为避免要求
`VK_EXT_shader_atomic_float`，当前实现先把 RGB SH 乘固定比例 4096，用 Vulkan core
的 signed integer `atomicAdd` 累加，并为每个 voxel 单独累加 sample count。prepare
pass 转回 float 后除以 sample count，得到确定性的 representative radiance：

```text
radianceSH(voxel) = fixedPointSum / (4096 * sampleCount)
```

这个平均不按 RSM texel area 给 radiance 加权；方向光正交 RSM 的 texel projected area
相同。prepare 同时把结果写入传播起始 buffer，并把 accumulation 清零。

Geometry Volume 不是精确体素化实体。它保存 RSM 可见表面的低阶 SH blocking
potential，并与 radiance 使用独立的聚合契约：

```text
geometryWeight = projectedRsmTexelArea / lpvCellArea
geometrySH(voxel) += geometryWeight * CosineLobe(Ngeometry)
```

Geometry SH 同样通过定点 `atomicAdd` 求和，但不除以 radiance sample count，也不额外
乘 `NdotL`。每个 direct/side contribution 都在
`sourceCell + 0.5 * evaluationDirection` 处手动三线性采样 Geometry Volume，并在
`-evaluationDirection` 上求值，再得到该方向自己的近似 visibility。direct face 的
采样退化为相邻两 cell 的中点插值；四个 side face 不能复用 direct face 的结果。
因此它能抑制一部分穿墙，但不能恢复低分辨率体素中已经丢失的薄墙。

### 8.2 L1 SH 约定

CPU 与 GLSL 明确使用同一个实球谐顺序：

```text
[L0, Lx, Ly, Lz]

Y(direction) =
    [0.282094792,
     0.488602512 * x,
     0.488602512 * y,
     0.488602512 * z]

CosineLobe(direction) =
    [0.886226925,
     1.02332671 * x,
     1.02332671 * y,
     1.02332671 * z]
```

每个 voxel 用三个 `vec4` 分别保存 R/G/B 的 L1 系数。方向系数允许为负；只有从 SH
求某个方向 radiance 时才 clamp 到非负，不能逐系数 clamp。
L1 只能表达低频方向分布，这正是 LPV 能低成本传播 diffuse light、但无法表达清晰
间接阴影或镜面反射的原因。

### 8.3 Face/side 传播与累积

每轮 compute 对目标 cell 读取六个相邻 source cell。每条 link 不是简单六邻域平均，
而是使用成熟 LPV face/side stencil：

- 一个沿 link 主方向的 direct face，solid-angle weight 为
  `0.4006696846 / pi`；
- 四个与 link 正交的 side face，在 `normalize(2 * link + side)` 方向求 source
  radiance，再向 `side` 方向重投影，单个 weight 为 `0.4234413544 / pi`；
- 每次方向求值先执行 `max(dot(SH, Y(direction)), 0)`，然后用 clamped-cosine lobe
  重投影；
- source/destination buffer 每轮交换，并由 compute barrier 保证写后读顺序。

第一轮传播故意不应用 Geometry Volume。注入 surfel 与其 geometry 来自同一个 RSM
样本，如果首轮立即遮挡，能量可能在离开表面前被自己消除。第二轮起才启用
Geometry Volume link visibility。

若把注入结果记作 `V0`，传播轮记作 `V1...VN`，Forward 读取的是：

```text
accumulation = V1 + V2 + ... + VN
```

`V0` 不直接加入 accumulation。这里的 `V0/V1` 是传播轮编号，与 SH 向量中的
`L0/Lx/Ly/Lz` 不是同一个概念。传播轮数只决定这批一次反射能量能跨过多少 cell；
传播过程没有在新表面重新读取 albedo/normal 并再次执行 BRDF，所以不能把 8 或 16
轮传播描述成 8 或 16 次表面反弹。

### 8.4 Forward 中的八点采样

Forward fragment shader 把接收位置转换到 LPV 网格，再在相邻八个 voxel 上手动做
三线性插值。LPV 系数记录的是 incident-radiance distribution；Lambert 接收面必须把
整个入射半球与 `max(N·wi, 0)` 做卷积，因此使用朝向 `-Nshading` 的 clamped-cosine
lobe：

```text
indirectIrradiance =
    max(dot(interpolatedSH, CosineLobe(-Nshading)), 0)

indirectDiffuse =
    indirectDiffuseWeight * albedo / pi
    * indirectIrradiance * giIntensity

indirectDiffuseWeight =
    (1 - FresnelSchlickRoughness(NdotV, F0, roughness))
    * (1 - metallic)
```

注入时的 cosine lobe 表示 surfel 向哪些方向发光，传播时的 cosine lobe 表示能量如何
穿过 cell face；接收端的 cosine lobe 则执行渲染方程中的半球积分。这三者职责不同，
前两处不能替代接收端卷积。对常量 radiance `L`，该卷积得到
`irradiance = pi * L`，随后 `albedo / pi` 才得到正确的 Lambert response；若误用
`SHBasis(-N)`，结果会系统性少一个 `pi`。

间接光不能复用方向光的 `H=normalize(V+Lsun)` Fresnel；LPV 表示来自整个半球的低频
入射光，因此这里使用只依赖接收面 `NdotV` 的 roughness-aware 环境 Fresnel。
金属材质的 diffuse weight 为零，因此既不会向 RSM 注入 diffuse VPL，也不会接收这条
diffuse GI。当前没有从 LPV 构造 roughness-dependent reflection，也没有其他间接镜面
路径。

### 8.5 正确性测试与能力边界

`lpv_tests` 是 compute shader 的可读 CPU 数学规范，覆盖：

- 场景 AABB 拟合、半开 volume 边界、cell center 和非立方线性索引；
- `[L0,Lx,Ly,Lz]` basis、clamped-cosine projection、负 back-lobe 和 RGB 隔离；
- face/side 权重、传播方向性、边界不回卷、缩放线性和 ping-pong 遍历无关性；
- Geometry Volume 的逐 direct/side 三线性方向采样、首轮不遮挡和后续轮遮挡；
- accumulation 只包含 `V1...VN`，以及 `CosineLobe(-N)` 的 irradiance 接收卷积；
- RSM 相机的 reversed-Z、LPV corner containment、逆矩阵和 texel-snapping 稳定性。

这些 CPU tests 验证公式和约定，但不能代替 GPU shader readback、Validation 或实机
截图对比。当前最重要的视觉边界是：

- 32³ 体素和 L1 SH 都是低频近似，薄墙、细柱和相邻房间可能漏光；
- RSM 只看到方向光视角可见且被直接照亮的表面，缺失的 surfel 不会被 LPV 补出；
- 当前只有一个 scene-fitted volume、一个方向光和一次 diffuse bounce，没有
  sky/environment 或 point/spot light；深处偏暗不等于传播过程丢失能量；
- 提高 GI intensity 只是显示缩放，提高传播轮数只是扩大传播距离，都不会创造缺失
  的物理光源或变成多次表面反弹；
- 当前只有 diffuse indirect，没有 indirect specular、caustics 或高频间接阴影。

## 9. 抗锯齿

### 9.1 Fixed-function MSAA

MSAA 开启时，Forward pass 使用同 sample count 的 RGBA16F color 和 depth attachment。
Dynamic Rendering 的 color attachment 同时指定：

```text
resolveMode        = VK_RESOLVE_MODE_AVERAGE_BIT
resolveImageView   = single-sample HDR image
resolveImageLayout = COLOR_ATTACHMENT_OPTIMAL
```

所有 opaque/mask/blend draw 结束后，Vulkan 在结束 rendering 时把多采样 color resolve
到单采样 HDR。多采样附件是 attachment-only，resolve 后的其余 pass 均为 1×。

这是 Vulkan 自带的固定功能，不需要编写 resolve shader。当前没有开启 sample shading
或 alpha-to-coverage。

MSAA 的能力边界：

- 能改善 polygon coverage edge；
- 不会自动解决 normal map、specular highlight、shadow map 或纹理 minification
  aliasing；
- 多采样 color/depth 增加带宽和显存；
- 透明边缘没有 alpha-to-coverage 的额外处理。

### 9.2 FXAA

`fxaa.comp` 在 tone-mapped 线性图像上运行：

1. 用近似 perceptual luma 做低对比度 early-out。
2. 判断主边缘方向。
3. 沿边缘双向搜索端点。
4. 组合 edge offset 与 subpixel offset。
5. 在需要时执行最终线性到 sRGB 编码。

FXAA 不需要多采样资源，能处理最终图像中的高对比 shader/texture edge，但因为它只看
最终颜色，也可能软化细节。MSAA 与 FXAA 是两个独立开关，可以并用；前者处理几何
coverage，后者处理最终 contrast edge。

调试视图强制关闭 FXAA，避免材质数据边缘被过滤。

## 10. HDR、Bloom 与 ACES

Forward 输出是 `VK_FORMAT_R16G16B16A16_SFLOAT` 线性 HDR。

### 10.1 半分辨率 separable Bloom

`bloom.comp` 由三次 dispatch 复用：

1. 根据 RGB 最大值做 threshold bright-pass，同时用 2×2 box filter 下采样到一半
   分辨率。
2. 对第一张 half-resolution image 做水平 Gaussian，写入第二张。
3. 对第二张做垂直 Gaussian，写回第一张。

水平和垂直 pass 使用 ping-pong image，中间插入 layout transition/barrier，避免同一
dispatch 读写同一 texel。UI radius 以 full-resolution pixel 表示，进入 half-resolution
filter 前乘 0.5；shader 的最大 half-resolution support radius 为 12。

当 debug view 非 Final，或 bloom strength 为 0 时，这三个 dispatch 会跳过。

### 10.2 Tone mapping 与输出

Final view 的顺序是：

```text
scene = (HDR + bloom * bloomStrength) * exposure
LDR_linear = Narkowicz_ACES_style_approximation(scene)
LDR_output = optional_FXAA(LDR_linear)
```

这里使用 Krzysztof Narkowicz 的 ACES-style rational approximation，不是完整 ACES
RRT/ODT 或 color-management pipeline。若 swapchain 本身是 sRGB format，硬件写入时
完成编码；若是 UNORM，最终 compute shader 显式 linear-to-sRGB，避免重复或遗漏编码。

Final image 随后以 `vkCmdBlitImage` 从当前 draw extent 线性缩放到 swapchain extent，
最后在 swapchain 上用 Dynamic Rendering 叠加 ImGui。

材质/光照 debug view 不代表摄影曝光结果，因此直接 clamp 到 `[0,1]`，并绕过 Bloom、
exposure、ACES 和 FXAA。

## 11. 调试视图应怎样使用

ImGui 提供：

- `Albedo`：检查 base-color 颜色空间、factor 和 vertex color；
- `Normal`：检查 normal map、TBN、double-sided normal；
- `Metallic` / `Roughness`：检查 glTF B/G 通道与 factor；
- `Direct`：只看方向光 BRDF 与 CSM；
- `Shadow`：直接看 PCF visibility；
- `Emissive`：检查 emissive factor、texture 和 strength；
- `Shadow cascades`：用红/绿/蓝显示当前 cascade，并用 brightness 表示 visibility；
- `Indirect diffuse`：查看已经过接收材质 Fresnel、metallic、albedo/π 与 GI intensity
  的最终 LPV diffuse；
- `LPV irradiance`：查看材质响应前、cosine 卷积后的间接 irradiance，适合判断能量是否到达、
  传播范围和漏光；
- `Direct + GI`：去掉 emissive 后对比直接光与 LPV 合成，避免自发光干扰。

LPV 面板提供 `LPV GI`、`GI intensity`、`Propagation iterations`、
`Propagation factor`、`Geometry occlusion` 和 `Injection bias`。draw 统计还单独显示
RSM draw 数量；关闭 LPV GI 后 RSM 与全部传播 dispatch 都会跳过。传播轮数 UI 范围
保持 1–16，默认 16。默认
`Propagation factor=1.0` 使用归一化 face/side stencil 的单位传播，不再每跨一个
cell 人为损失 15% 能量；`Geometry occlusion=0.0` 默认关闭近似 blocking，仍可在 UI
中提高，以做漏光/过遮挡对比。

推荐验证顺序：

1. 先关闭 FXAA、Bloom，使用材质分解视图确认输入。
2. 用 `Shadow cascades` 检查 split 和 transition。
3. 在固定相机下先看 `LPV irradiance`，再切换 `Indirect diffuse` 和 `Direct + GI`，
   区分传播能量与接收材质响应；金属不应出现 LPV diffuse。
4. 调整传播轮数时观察能量传播距离，调整 Geometry occlusion 时检查薄墙漏光；不要
   把强度滑块当成缺失光源的替代品。
5. 开关 Frustum culling，确认画面不变而 draw 统计改变。
6. 在高对比几何边缘对比 Off、MSAA、FXAA 和两者并用。
7. 回到 Final，再调整 exposure、bloom threshold/strength/radius。

## 12. 正确性边界与下一步

为了让项目适合简历和面试，下一步应优先强化已有路径，而不是继续增加未经充分验证的
算法：

1. 在 Windows/NVIDIA 或 AMD、Linux/Mesa 各做一次 Debug Validation、resize、
   LPV On/Off、传播轮数、MSAA On/Off、FXAA、Bloom 和 cascade transition 实机检查。
2. 增加直接光 PBR 数值测试、LPV SSBO readback 和固定相机截图回归，覆盖 GPU shader
   数学而不只依赖 CPU reference 与 Validation Layer。
3. 为 GPU timestamp、pipeline statistics 和 pass marker 增加可重复的性能证据。
4. 对透明路径增加更严格的 depth/sort 设计，再决定是否扩展到 weighted blended
   transparency。
5. 若扩展光源数量，再评估 tiled/clustered Forward；若扩展可见性，再评估 HZB 与
   indirect draw。两者都应作为独立、可测试的里程碑。

不建议仅为简历数量继续加入重型效果。当前最有价值的讲解链条已经完整：

```text
Vulkan 1.2 portability
→ scene/material data
→ CPU coarse culling + GPU clipping
→ Forward microfacet PBR
→ stable cascaded shadows
→ RSM injection + SH LPV propagation + geometry-aware leak reduction
→ hardware coverage sampling
→ linear HDR post-processing
→ debug views and validation
```

## 13. 面试可讲点

可以围绕下面的问题准备，而不是只背 API 名称：

1. 为什么选 Vulkan 1.2 + 两个 KHR 扩展，而不是强制 1.3？core/KHR 函数如何统一？
2. Vulkan `[0,1]` clip Z 如何影响 frustum extraction 和 reversed-Z？
3. CPU AABB 剔除为什么必须保守？跨 clip plane 的三角形为什么不需要手工拆分？
4. glTF 哪些贴图是 sRGB，哪些是线性？共享 image 为什么可能需要两套 mip chain？
5. Cook-Torrance 的 D/G/F 各自表达什么？metallic workflow 如何避免金属 diffuse？
6. CSM 为什么会 swimming？包围球、extent quantization、texel snapping 和 overlap
   分别解决什么问题？
7. RSM 怎样产生 diffuse flux？为什么 LPV 用 L1 SH、定点 atomic 和 face/side
   stencil？
8. 为什么第一轮传播不应用 Geometry Volume？为什么传播 16 轮不等于 16 次表面反弹？
9. Forward 为什么采八个 voxel，并用 `CosineLobe(-N)` 把 incident radiance
   卷积成 irradiance？
10. Fixed-function MSAA resolve 在 Dynamic Rendering 中如何配置？它与 FXAA 的输入和
   能力边界有什么不同？
11. 为什么 Bloom 在 tone mapping 前合成？sRGB 编码为什么只能发生一次？
12. 哪些结论由 unit test 保证，哪些必须依靠 Validation Layer、GPU capture 和跨平台
   实机验证？

## 14. 参考实现与资料

- [glTF 2.0 Specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)：
  材质、颜色空间、sampler、tangent handedness 和默认值。
- [Khronos glTF Sample Renderer](https://github.com/KhronosGroup/glTF-Sample-Renderer)：
  metallic-roughness PBR 的材质和直接光实现参考。
- [Real Shading in Unreal Engine 4](https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf)：
  GGX 与 Schlick-Smith microfacet shading。
- [Reflective Shadow Maps](https://doi.org/10.1145/1053427.1053460)：
  Dachsbacher 与 Stamminger 提出的 RSM、surfel/VPL 和一次反射采样基础。
- [Light Propagation Volumes in CryEngine 3](https://advances.realtimerendering.com/s2009/Light_Propagation_Volumes.pdf)：
  L1 SH 光照体积、RSM 注入、Geometry Volume 与邻域传播的工业方案来源。
- [Cascaded Light Propagation Volumes for Real-Time Indirect Illumination](https://doi.org/10.1145/1730804.1730821)：
  Kaplanyan 与 Dachsbacher 对 LPV 传播、遮挡和能力边界的正式论文；当前项目只实现
  单个 32³ scene-fitted volume，不声称实现 cascaded LPV。
- [Stable Cascaded Shadow Maps](https://learn.microsoft.com/en-us/windows/win32/dxtecharts/cascaded-shadow-maps)：
  cascade fitting、稳定性与级联选择的工程背景。
- [Vulkan Specification: Primitive Clipping](https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#vertexpostproc-clipping)：
  CPU 粗剔除之后由固定功能 clipper 处理跨 clip plane 三角形。

以上论文、演讲和参考 renderer 用于概念、公式与数值约定核对。当前仓库没有 vendoring
或逐段复制这些来源的 shader、源码和素材；引用不改变原作者版权，也不把参考项目的
许可自动转授给本项目。若以后引入第三方实现或资产，必须单独保留其许可证与署名。
