layout(set = 0, binding = 0) uniform  SceneData {
    mat4 viewproj;
    mat4 lightViewproj;
    vec4 cameraPosition;
    vec4 sunlightDirection;
    vec4 sunlightColor;
    vec4 renderParams;
    vec4 materialParams;
} sceneData;

layout(set = 0, binding = 1) uniform sampler2D environmentTex;
layout(set = 0, binding = 2) uniform sampler2D irradianceTex;
layout(set = 0, binding = 3) uniform sampler2D shadowMap;
layout(set = 0, binding = 4) uniform sampler2D brdfLutTex;

// 多光源数据：SSBO + 阴影矩阵等信息，deferred.comp 中也有一份对应的声明
struct Light {
    vec4 positionType;   // xyz = 位置, w = 类型 (0=方向光 1=点光 2=聚光)
    vec4 directionRange; // xyz = 方向, w = 范围
    vec4 colorIntensity; // rgb = 颜色, w = 强度
    vec4 spotParams;     // x = cosInner, y = cosOuter, z = 阴影索引(-1 表示无阴影), w = 未用
};

layout(set = 0, binding = 5) readonly buffer LightsBuffer {
    Light lights[];
} lightsBuffer;

layout(set = 0, binding = 6) uniform LightsInfo {
    uvec4 counts;           // x = 灯光总数, y = spot 阴影数量, z = point 阴影开关, w = ssao 开关
    vec4 shadowParams;      // 保留
    mat4 spotMatrices[4];
    mat4 pointMatrices[6];
    vec4 pointShadowParams; // xyz = 点光位置, w = 远平面距离
} lightsInfo;

layout(set = 0, binding = 7) uniform sampler2DArray spotShadowMap;
layout(set = 0, binding = 8) uniform samplerCube pointShadowCube;

layout(set = 1, binding = 0) uniform GLTFMaterialData {
    vec4 colorFactors;
    vec4 metal_rough_factors;
    vec4 emissiveFactors;
    vec4 materialSettings;
} materialData;

layout(set = 1, binding = 1) uniform sampler2D colorTex;
layout(set = 1, binding = 2) uniform sampler2D metalRoughTex;
layout(set = 1, binding = 3) uniform sampler2D normalTex;
layout(set = 1, binding = 4) uniform sampler2D emissiveTex;
