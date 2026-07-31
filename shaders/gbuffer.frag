#version 450

// G-buffer 输出：不透明物体的材质数据写入 4 个 MRT，不做任何光照计算

#extension GL_GOOGLE_include_directive : require
#include "input_structures.glsl"

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inWorldPosition;

layout(location = 0) out vec4 outAlbedo;    // rgb = albedo（线性）, a = alpha
layout(location = 1) out vec4 outNormal;    // xyz = 世界空间法线
layout(location = 2) out vec4 outPBR;       // r = metallic, g = roughness
layout(location = 3) out vec4 outEmissive;  // rgb = 自发光（已乘强度）

vec3 normalFromMap() {
    vec3 geometryNormal = normalize(inNormal);
    vec3 tangentNormal = texture(normalTex, inUV).xyz * 2.0 - 1.0;
    tangentNormal.xy *= sceneData.renderParams.z;

    vec3 positionDx = dFdx(inWorldPosition);
    vec3 positionDy = dFdy(inWorldPosition);
    vec2 uvDx = dFdx(inUV);
    vec2 uvDy = dFdy(inUV);
    float determinant = uvDx.x * uvDy.y - uvDx.y * uvDy.x;
    if (abs(determinant) < 0.000001) {
        return geometryNormal;
    }

    vec3 tangent = normalize((positionDx * uvDy.y - positionDy * uvDx.y) / determinant);
    tangent = normalize(tangent - geometryNormal * dot(geometryNormal, tangent));
    vec3 bitangent = normalize(cross(geometryNormal, tangent)) * sign(determinant);
    return normalize(mat3(tangent, bitangent, geometryNormal) * tangentNormal);
}

void main() {
    vec4 baseSample = texture(colorTex, inUV);
    float alpha = baseSample.a * materialData.colorFactors.a;
    if (materialData.materialSettings.y > 0.5 && materialData.materialSettings.y < 1.5
        && alpha < materialData.materialSettings.x) {
        discard;
    }
    vec3 albedo = max(baseSample.rgb, vec3(0.0)) * inColor;
    vec4 metalRoughSample = texture(metalRoughTex, inUV);
    float metallic = clamp(metalRoughSample.b * materialData.metal_rough_factors.x, 0.0, 1.0);
    float roughness = clamp(metalRoughSample.g * materialData.metal_rough_factors.y, 0.045, 1.0);
    vec3 emissiveSample = max(texture(emissiveTex, inUV).rgb, vec3(0.0));
    vec3 emissive = emissiveSample * materialData.emissiveFactors.rgb * sceneData.materialParams.x;

    outAlbedo = vec4(albedo, alpha);
    outNormal = vec4(normalFromMap(), 1.0);
    outPBR = vec4(metallic, roughness, 0.0, 1.0);
    outEmissive = vec4(emissive, 1.0);
}
