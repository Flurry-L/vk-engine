layout(set = 0, binding = 0) uniform  SceneData {
    mat4 viewproj;
    mat4 view;
    mat4 lightViewproj[3];
    vec4 cameraPosition;
    vec4 sunlightDirection;
    vec4 sunlightColor;
    vec4 renderParams;
    vec4 materialParams;
    vec4 cascadeSplits;
    vec4 cascadeTransitionStarts;
    vec4 cascadeWorldUnitsPerTexel;
    vec4 lpvMinimumCellSize;
    // xyz is the grid dimension, w is zero when GI is disabled or its intensity.
    vec4 lpvGridIntensity;
} sceneData;

layout(set = 0, binding = 1) uniform sampler2DArray shadowMap;

struct LpvVoxel {
    vec4 red;
    vec4 green;
    vec4 blue;
};

layout(std430, set = 0, binding = 2) readonly buffer LpvAccumulation {
    LpvVoxel voxels[];
} lpvAccumulation;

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
