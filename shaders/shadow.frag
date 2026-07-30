#version 450

layout(location = 0) in vec2 inUV;
layout(location = 1) in float inVertexAlpha;

layout(set = 1, binding = 0) uniform GLTFMaterialData {
    vec4 colorFactors;
    vec4 metal_rough_factors;
    vec4 emissiveFactors;
    vec4 materialSettings;
} materialData;

layout(set = 1, binding = 1) uniform sampler2D colorTex;

void main() {
    float alpha = texture(colorTex, inUV).a
        * materialData.colorFactors.a * inVertexAlpha;
    if (materialData.materialSettings.y > 0.5 && materialData.materialSettings.y < 1.5
        && alpha < materialData.materialSettings.x) {
        discard;
    }
}
