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
