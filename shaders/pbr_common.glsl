#ifndef PBR_COMMON_GLSL
#define PBR_COMMON_GLSL

// 共享的 PBR 直接光计算与阴影采样，供 mesh.frag（透明前向）与 deferred.comp（延迟光照）共用。
// 包含本文件之前必须先声明：sceneData、shadowMap、spotShadowMap、pointShadowCube、
// lightsInfo、Light（图形管线来自 input_structures.glsl，deferred.comp 自行声明同名变量）。

#include "ibl_common.glsl"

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

// 太阳阴影可见性，3x3 PCF，手动深度比较（MoltenVK 不使用硬件比较采样器）
float sunShadowVisibility(vec3 worldPos, vec3 normal, vec3 lightDirection) {
    vec4 lightClip = sceneData.lightViewproj * vec4(worldPos, 1.0);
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

// spot 阴影可见性，采样 2D array 中的对应层
float spotShadowVisibility(int index, vec3 worldPos) {
    vec4 lightClip = lightsInfo.spotMatrices[index] * vec4(worldPos, 1.0);
    vec3 projected = lightClip.xyz / lightClip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (lightClip.w <= 0.0 || projected.z < 0.0 || projected.z > 1.0
        || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }

    float bias = sceneData.renderParams.y * 2.0;
    vec2 texel = 1.0 / vec2(textureSize(spotShadowMap, 0).xy);
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float blockerDepth = texture(spotShadowMap, vec3(uv + vec2(x, y) * texel, float(index))).r;
            visibility += projected.z + bias >= blockerDepth ? 1.0 : 0.0;
        }
    }
    return visibility / 9.0;
}

// point cube 阴影可见性：按方向主轴选择面，手动深度比较 + 简单 PCF
float pointShadowVisibility(vec3 worldPos) {
    vec3 dir = worldPos - lightsInfo.pointShadowParams.xyz;
    vec3 absDir = abs(dir);
    int face;
    if (absDir.x >= absDir.y && absDir.x >= absDir.z) {
        face = dir.x > 0.0 ? 0 : 1;
    } else if (absDir.y >= absDir.z) {
        face = dir.y > 0.0 ? 2 : 3;
    } else {
        face = dir.z > 0.0 ? 4 : 5;
    }

    vec4 lightClip = lightsInfo.pointMatrices[face] * vec4(worldPos, 1.0);
    if (lightClip.w <= 0.0) {
        return 1.0;
    }
    float current = lightClip.z / lightClip.w;
    float bias = sceneData.renderParams.y * 4.0;

    vec3 sampleDir = normalize(dir);
    vec3 up = abs(sampleDir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, sampleDir));
    vec3 bitangent = cross(sampleDir, tangent);
    vec2 offsets[5] = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, 0.0),
        vec2(0.0, 1.0), vec2(0.0, -1.0));
    float visibility = 0.0;
    for (int i = 0; i < 5; ++i) {
        vec3 d = normalize(sampleDir + (tangent * offsets[i].x + bitangent * offsets[i].y) * 0.02);
        float blockerDepth = texture(pointShadowCube, d).r;
        visibility += current + bias >= blockerDepth ? 1.0 : 0.0;
    }
    return visibility / 5.0;
}

// 单光源直接光计算（方向光/点光/聚光），含衰减、聚光锥角与阴影
vec3 evaluateDirectLight(Light light, vec3 normal, vec3 viewDirection, vec3 albedo,
    float metallic, float roughness, vec3 worldPos) {
    int type = int(light.positionType.w + 0.5);
    vec3 lightDirection;
    float attenuation = 1.0;
    if (type == 0) {
        lightDirection = normalize(light.directionRange.xyz);
    } else {
        vec3 toLight = light.positionType.xyz - worldPos;
        float distance = max(length(toLight), 0.0001);
        lightDirection = toLight / distance;
        // 带范围截断的平方反比衰减
        float range = max(light.directionRange.w, 0.001);
        float scaled = clamp(1.0 - pow(distance / range, 4.0), 0.0, 1.0);
        attenuation = scaled * scaled / (distance * distance);
        if (type == 2) {
            float cosTheta = dot(-lightDirection, normalize(light.directionRange.xyz));
            float cone = clamp((cosTheta - light.spotParams.y)
                / max(light.spotParams.x - light.spotParams.y, 0.0001), 0.0, 1.0);
            attenuation *= cone;
        }
    }
    if (attenuation <= 0.0) {
        return vec3(0.0);
    }

    float visibility = 1.0;
    if (type == 0) {
        visibility = sunShadowVisibility(worldPos, normal, lightDirection);
    } else {
        int shadowIndex = int(light.spotParams.z + 0.5);
        if (type == 2 && shadowIndex >= 0 && shadowIndex < int(lightsInfo.counts.y)) {
            visibility = spotShadowVisibility(shadowIndex, worldPos);
        } else if (type == 1 && shadowIndex >= 0 && lightsInfo.counts.z > 0u) {
            visibility = pointShadowVisibility(worldPos);
        }
    }

    vec3 halfway = normalize(viewDirection + lightDirection);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float normalLight = max(dot(normal, lightDirection), 0.0);
    float normalView = max(dot(normal, viewDirection), 0.0);
    vec3 fresnel = fresnelSchlick(max(dot(halfway, viewDirection), 0.0), f0);
    float distribution = distributionGgx(normal, halfway, roughness);
    float geometry = geometrySmith(normal, viewDirection, lightDirection, roughness);
    vec3 specular = distribution * geometry * fresnel / max(4.0 * normalView * normalLight, 0.0001);
    vec3 diffuseWeight = (vec3(1.0) - fresnel) * (1.0 - metallic);
    vec3 radiance = light.colorIntensity.rgb * light.colorIntensity.w;
    return (diffuseWeight * albedo / IBL_PI + specular) * radiance * normalLight * attenuation * visibility;
}

#endif
