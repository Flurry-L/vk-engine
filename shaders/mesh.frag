#version 450

#extension GL_GOOGLE_include_directive : require
#include "input_structures.glsl"
#include "ibl_common.glsl"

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

float distributionGgx(vec3 normal, vec3 halfway, float roughness) {
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float normalHalfway = max(dot(normal, halfway), 0.0);
    float denominator = normalHalfway * normalHalfway * (alphaSquared - 1.0) + 1.0;
    return alphaSquared / max(IBL_PI * denominator * denominator, 0.000001);
}

float geometrySchlickGgx(float normalDirection, float roughness) {
    float r = roughness + 1.0;
    float k = r * r / 8.0;
    return normalDirection / max(normalDirection * (1.0 - k) + k, 0.000001);
}

float geometrySmith(vec3 normal, vec3 viewDirection, vec3 lightDirection, float roughness) {
    return geometrySchlickGgx(max(dot(normal, viewDirection), 0.0), roughness)
        * geometrySchlickGgx(max(dot(normal, lightDirection), 0.0), roughness);
}

vec3 fresnelSchlick(float cosine, vec3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosine, vec3 f0, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0)
        * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

float shadowVisibility(vec3 normal, vec3 lightDirection) {
    vec4 lightClip = sceneData.lightViewproj * vec4(inWorldPosition, 1.0);
    vec3 projected = lightClip.xyz / lightClip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (lightClip.w <= 0.0 || projected.z < 0.0 || projected.z > 1.0
        || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
    float slopeBias = sceneData.renderParams.y * (1.0 + 2.0 * (1.0 - max(dot(normal, lightDirection), 0.0)));
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float blockerDepth = texture(shadowMap, uv + vec2(x, y) * texel).r;
            visibility += projected.z + slopeBias >= blockerDepth ? 1.0 : 0.0;
        }
    }
    return visibility / 9.0;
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
    vec3 lightDirection = normalize(sceneData.sunlightDirection.xyz);
    vec3 halfway = normalize(viewDirection + lightDirection);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);

    float normalLight = max(dot(normal, lightDirection), 0.0);
    float normalView = max(dot(normal, viewDirection), 0.0);
    vec3 fresnel = fresnelSchlick(max(dot(halfway, viewDirection), 0.0), f0);
    float distribution = distributionGgx(normal, halfway, roughness);
    float geometry = geometrySmith(normal, viewDirection, lightDirection, roughness);
    vec3 specular = distribution * geometry * fresnel / max(4.0 * normalView * normalLight, 0.0001);
    vec3 diffuseWeight = (vec3(1.0) - fresnel) * (1.0 - metallic);
    float visibility = shadowVisibility(normal, lightDirection);
    vec3 radiance = sceneData.sunlightColor.rgb * sceneData.sunlightColor.w;
    vec3 direct = (diffuseWeight * albedo / IBL_PI + specular) * radiance * normalLight * visibility;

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
