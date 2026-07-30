#version 450

#extension GL_GOOGLE_include_directive : require

#include "lpv_common.glsl"

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inColor;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inWorldPosition;
layout(location = 4) in vec4 inTangent;

layout(location = 0) out vec4 outNormal;
layout(location = 1) out vec4 outFlux;

layout(set = 1, binding = 0) uniform GLTFMaterialData {
    vec4 colorFactors;
    vec4 metal_rough_factors;
    vec4 emissiveFactors;
    vec4 materialSettings;
} materialData;

layout(set = 1, binding = 1) uniform sampler2D colorTex;
layout(set = 1, binding = 2) uniform sampler2D metalRoughTex;
layout(set = 1, binding = 3) uniform sampler2D normalTex;

vec3 normalFromMap() {
    vec3 geometryNormal = normalize(inNormal);
    bool reverseForBackFace =
        materialData.materialSettings.w > 0.5 && !gl_FrontFacing;
    vec3 tangentNormal = texture(normalTex, inUV).xyz * 2.0 - 1.0;
    tangentNormal.xy *= materialData.materialSettings.z;

    vec3 tangent;
    vec3 bitangent;
    if (abs(inTangent.w) > 0.5) {
        tangent = normalize(
            inTangent.xyz
            - geometryNormal * dot(geometryNormal, inTangent.xyz));
        bitangent =
            normalize(cross(geometryNormal, tangent)) * sign(inTangent.w);
    } else {
        vec3 positionDx = dFdx(inWorldPosition);
        vec3 positionDy = dFdy(inWorldPosition);
        vec2 uvDx = dFdx(inUV);
        vec2 uvDy = dFdy(inUV);
        float determinant = uvDx.x * uvDy.y - uvDx.y * uvDy.x;
        if (abs(determinant) < 0.000001) {
            return reverseForBackFace ? -geometryNormal : geometryNormal;
        }
        tangent = normalize(
            (positionDx * uvDy.y - positionDy * uvDx.y) / determinant);
        tangent = normalize(
            tangent - geometryNormal * dot(geometryNormal, tangent));
        bitangent =
            normalize(cross(geometryNormal, tangent)) * sign(determinant);
    }

    vec3 mappedNormal =
        normalize(mat3(tangent, bitangent, geometryNormal) * tangentNormal);
    return reverseForBackFace ? -mappedNormal : mappedNormal;
}

void main() {
    vec4 baseColor =
        texture(colorTex, inUV) * materialData.colorFactors * inColor;
    if (materialData.materialSettings.y > 0.5
        && materialData.materialSettings.y < 1.5
        && baseColor.a < materialData.materialSettings.x) {
        discard;
    }

    float metallic = clamp(
        texture(metalRoughTex, inUV).b
            * materialData.metal_rough_factors.x,
        0.0, 1.0);
    vec3 geometryNormal = normalize(inNormal);
    if (materialData.materialSettings.w > 0.5 && !gl_FrontFacing) {
        geometryNormal = -geometryNormal;
    }
    vec3 lightDirection =
        normalize(lpvFrame.lightDirectionIntensity.xyz);
    vec3 lightRadiance =
        lpvFrame.lightColorPropagation.rgb
        * lpvFrame.lightDirectionIntensity.w;

    // Directional LPV injection follows Castor3D's representative-voxel
    // contract: flux amplitude is independent of NdotL and the cosine lobe
    // carries the macro-surface orientation.
    vec3 flux = max(baseColor.rgb, vec3(0.0))
        * (1.0 - metallic) * lightRadiance;
    // The LPV surfel and Geometry Volume use the macro surface orientation.
    // Normal maps may modulate reflected energy, but must not bend wall blockers.
    outNormal = vec4(geometryNormal, 1.0);
    outFlux = vec4(flux, 1.0);
}
