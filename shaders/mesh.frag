#version 450

#extension GL_GOOGLE_include_directive : require
#include "input_structures.glsl"
#include "ibl_common.glsl"
#include "pbr_common.glsl"

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inWorldPosition;

layout(location = 0) out vec4 outFragColor;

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

    vec3 normal = normalFromMap();
    vec3 viewDirection = normalize(sceneData.cameraPosition.xyz - inWorldPosition);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float normalView = max(dot(normal, viewDirection), 0.0);

    // 循环所有活跃光源（太阳 + spot + point），共享 deferred 的光照代码
    vec3 direct = vec3(0.0);
    uint lightCount = lightsInfo.counts.x;
    for (uint i = 0u; i < lightCount; ++i) {
        direct += evaluateDirectLight(lightsBuffer.lights[i], normal, viewDirection, albedo,
            metallic, roughness, inWorldPosition);
    }

    vec3 irradiance = texture(irradianceTex, directionToEquirectangularUv(normal)).rgb;
    vec3 reflection = reflect(-viewDirection, normal);
    vec3 environmentFresnel = fresnelSchlickRoughness(normalView, f0, roughness);
    vec3 diffuseEnvironmentWeight = (vec3(1.0) - environmentFresnel) * (1.0 - metallic);
    float maxReflectionLod = float(textureQueryLevels(environmentTex) - 1);
    vec3 prefilteredEnvironment = textureLod(environmentTex,
        directionToEquirectangularUv(reflection), roughness * maxReflectionLod).rgb;
    vec2 integratedBrdf = texture(brdfLutTex, vec2(normalView, roughness)).rg;
    vec3 specularIbl = prefilteredEnvironment
        * (environmentFresnel * integratedBrdf.x + integratedBrdf.y);
    vec3 diffuseIbl = diffuseEnvironmentWeight * irradiance * albedo * sceneData.renderParams.x;
    vec3 specularIblContribution = specularIbl * sceneData.renderParams.x;
    vec3 ibl = diffuseIbl + specularIblContribution;
    vec3 emissiveSample = max(texture(emissiveTex, inUV).rgb, vec3(0.0));
    vec3 emissive = emissiveSample * materialData.emissiveFactors.rgb * sceneData.materialParams.x;

    int debugView = int(sceneData.renderParams.w + 0.5);
    float visibility = 1.0;
    if (debugView == 7) {
        visibility = sunShadowVisibility(inWorldPosition, normal, normalize(sceneData.sunlightDirection.xyz));
    }

    vec3 color = direct + ibl + emissive;
    if (debugView == 1) color = albedo;
    if (debugView == 2) color = normal * 0.5 + 0.5;
    if (debugView == 3) color = vec3(metallic);
    if (debugView == 4) color = vec3(roughness);
    if (debugView == 5) color = direct;
    if (debugView == 6) color = ibl;
    if (debugView == 7) color = vec3(visibility);
    if (debugView == 8) color = emissive;
    if (debugView == 9) color = diffuseIbl;
    if (debugView == 10) color = specularIblContribution;

    outFragColor = vec4(color, alpha);
}
