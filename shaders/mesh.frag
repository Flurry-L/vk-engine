#version 450

#extension GL_GOOGLE_include_directive : require
#include "input_structures.glsl"

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec4 inColor;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inWorldPosition;
layout(location = 4) in vec4 inTangent;

layout(location = 0) out vec4 outFragColor;

const int CASCADE_COUNT = 3;
const float PI = 3.14159265359;
const float SH_COSINE_L0 = 0.886226925;
const float SH_COSINE_L1 = 1.02332671;

vec3 orientedGeometryNormal() {
    vec3 normal = normalize(inNormal);
    bool reverseForBackFace =
        materialData.materialSettings.w > 0.5 && !gl_FrontFacing;
    return reverseForBackFace ? -normal : normal;
}

vec3 normalFromMap() {
    vec3 geometryNormal = normalize(inNormal);
    bool reverseForBackFace =
        materialData.materialSettings.w > 0.5 && !gl_FrontFacing;
    vec3 tangentNormal = texture(normalTex, inUV).xyz * 2.0 - 1.0;
    tangentNormal.xy *=
        materialData.materialSettings.z * sceneData.renderParams.y;

    vec3 tangent;
    vec3 bitangent;
    if (abs(inTangent.w) > 0.5) {
        tangent = normalize(
            inTangent.xyz
            - geometryNormal * dot(geometryNormal, inTangent.xyz));
        bitangent =
            normalize(cross(geometryNormal, tangent)) * sign(inTangent.w);
    } else {
        // This path is only used by primitives without a normal texture. The
        // loader rejects normal-mapped primitives that omit glTF TANGENT.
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
    // glTF double-sided lighting reverses the complete shading normal on the
    // back face, after normal mapping.
    return reverseForBackFace ? -mappedNormal : mappedNormal;
}

float distributionGgx(vec3 normal, vec3 halfway, float roughness) {
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float normalHalfway = max(dot(normal, halfway), 0.0);
    float denominator = normalHalfway * normalHalfway * (alphaSquared - 1.0) + 1.0;
    return alphaSquared / max(PI * denominator * denominator, 0.000001);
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
    return f0
        + (max(vec3(1.0 - roughness), f0) - f0)
            * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

int selectCascade(float viewDepth) {
    for (int cascade = 0; cascade < CASCADE_COUNT; ++cascade) {
        if (viewDepth <= sceneData.cascadeSplits[cascade]) {
            return cascade;
        }
    }
    return -1;
}

float sampleShadowCascade(
        int cascade, vec3 worldPosition, vec3 geometryNormal,
        vec3 lightDirection) {
    float worldUnitsPerTexel =
        sceneData.cascadeWorldUnitsPerTexel[cascade];
    float normalLight =
        max(dot(geometryNormal, lightDirection), 0.0);
    float slope = 1.0 - normalLight;
    float receiverOffset =
        worldUnitsPerTexel * sceneData.renderParams.x;

    // Bias is expressed in world-space shadow texels, so the same setting has
    // comparable meaning in all cascades. A small light-direction component
    // also helps grazing receivers where a pure normal offset has little
    // effect on shadow depth.
    vec3 biasedPosition =
        worldPosition
        + geometryNormal * receiverOffset * (0.5 + 1.5 * slope)
        + lightDirection * receiverOffset * 0.25;

    vec4 lightClip =
        sceneData.lightViewproj[cascade] * vec4(biasedPosition, 1.0);
    vec3 projected = lightClip.xyz / lightClip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (lightClip.w <= 0.0 || projected.z < 0.0 || projected.z > 1.0
        || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0).xy);
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float blockerDepth = texture(
                shadowMap,
                vec3(uv + vec2(x, y) * texel, float(cascade))).r;
            visibility += projected.z >= blockerDepth ? 1.0 : 0.0;
        }
    }
    return visibility / 9.0;
}

struct ShadowResult {
    float visibility;
    int cascade;
};

ShadowResult shadowVisibility(
        vec3 geometryNormal, vec3 lightDirection) {
    float viewDepth =
        -(sceneData.view * vec4(inWorldPosition, 1.0)).z;
    int cascade = selectCascade(viewDepth);
    if (cascade < 0 || viewDepth <= 0.0) {
        return ShadowResult(1.0, -1);
    }

    float visibility = sampleShadowCascade(
        cascade, inWorldPosition, geometryNormal, lightDirection);
    if (cascade + 1 < CASCADE_COUNT) {
        float transitionStart =
            sceneData.cascadeTransitionStarts[cascade];
        float transitionEnd = sceneData.cascadeSplits[cascade];
        float blend = clamp(
            (viewDepth - transitionStart)
                / max(transitionEnd - transitionStart, 0.0001),
            0.0, 1.0);
        if (blend > 0.0) {
            float nextVisibility = sampleShadowCascade(
                cascade + 1, inWorldPosition,
                geometryNormal, lightDirection);
            visibility = mix(visibility, nextVisibility, blend);
        }
    }
    return ShadowResult(visibility, cascade);
}

int lpvLinearIndex(ivec3 cell, ivec3 dimensions) {
    return cell.x
        + dimensions.x * (cell.y + dimensions.y * cell.z);
}

LpvVoxel loadLpvVoxel(ivec3 cell, ivec3 dimensions) {
    return lpvAccumulation.voxels[
        lpvLinearIndex(cell, dimensions)];
}

LpvVoxel mixLpvVoxels(LpvVoxel left, LpvVoxel right, float amount) {
    LpvVoxel result;
    result.red = mix(left.red, right.red, amount);
    result.green = mix(left.green, right.green, amount);
    result.blue = mix(left.blue, right.blue, amount);
    return result;
}

vec3 sampleLpvIrradiance(
        vec3 worldPosition,
        vec3 shadingNormal) {
    if (sceneData.lpvGridIntensity.w <= 0.0) {
        return vec3(0.0);
    }

    ivec3 dimensions = ivec3(sceneData.lpvGridIntensity.xyz + 0.5);
    if (any(lessThan(dimensions, ivec3(2)))) {
        return vec3(0.0);
    }

    vec3 gridPosition =
        (worldPosition - sceneData.lpvMinimumCellSize.xyz)
            / sceneData.lpvMinimumCellSize.w
        - vec3(0.5);
    if (any(lessThan(gridPosition, vec3(0.0)))
        || any(greaterThan(
            gridPosition, vec3(dimensions - ivec3(1))))) {
        return vec3(0.0);
    }

    ivec3 baseCell = clamp(
        ivec3(floor(gridPosition)),
        ivec3(0), dimensions - ivec3(2));
    vec3 fraction = clamp(
        gridPosition - vec3(baseCell), vec3(0.0), vec3(1.0));

    LpvVoxel z0y0 = mixLpvVoxels(
        loadLpvVoxel(baseCell, dimensions),
        loadLpvVoxel(baseCell + ivec3(1, 0, 0), dimensions),
        fraction.x);
    LpvVoxel z0y1 = mixLpvVoxels(
        loadLpvVoxel(baseCell + ivec3(0, 1, 0), dimensions),
        loadLpvVoxel(baseCell + ivec3(1, 1, 0), dimensions),
        fraction.x);
    LpvVoxel z1y0 = mixLpvVoxels(
        loadLpvVoxel(baseCell + ivec3(0, 0, 1), dimensions),
        loadLpvVoxel(baseCell + ivec3(1, 0, 1), dimensions),
        fraction.x);
    LpvVoxel z1y1 = mixLpvVoxels(
        loadLpvVoxel(baseCell + ivec3(0, 1, 1), dimensions),
        loadLpvVoxel(baseCell + ivec3(1, 1, 1), dimensions),
        fraction.x);
    LpvVoxel z0 = mixLpvVoxels(z0y0, z0y1, fraction.y);
    LpvVoxel z1 = mixLpvVoxels(z1y0, z1y1, fraction.y);
    LpvVoxel voxel = mixLpvVoxels(z0, z1, fraction.z);

    // LPV stores incident-radiance SH. A Lambert receiver integrates that
    // distribution over its hemisphere with max(dot(N, wi), 0).
    vec4 cosineLobe = vec4(
        SH_COSINE_L0,
        -SH_COSINE_L1 * shadingNormal.x,
        -SH_COSINE_L1 * shadingNormal.y,
        -SH_COSINE_L1 * shadingNormal.z);
    return max(vec3(
        dot(voxel.red, cosineLobe),
        dot(voxel.green, cosineLobe),
        dot(voxel.blue, cosineLobe)), vec3(0.0));
}

void main() {
    // glTF defines baseColor as texture * factor * COLOR_0, including alpha.
    // The sRGB image view decodes only the texture RGB; factors and vertex
    // colors are already linear values.
    vec4 baseColor =
        texture(colorTex, inUV) * materialData.colorFactors * inColor;
    float alpha = baseColor.a;
    if (materialData.materialSettings.y > 0.5 && materialData.materialSettings.y < 1.5
        && alpha < materialData.materialSettings.x) {
        discard;
    }
    vec3 albedo = max(baseColor.rgb, vec3(0.0));
    vec4 metalRoughSample = texture(metalRoughTex, inUV);
    float metallic = clamp(metalRoughSample.b * materialData.metal_rough_factors.x, 0.0, 1.0);
    float roughness = clamp(metalRoughSample.g * materialData.metal_rough_factors.y, 0.045, 1.0);

    vec3 geometryNormal = orientedGeometryNormal();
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
    ShadowResult shadow =
        shadowVisibility(geometryNormal, lightDirection);
    float visibility = shadow.visibility;
    vec3 radiance = sceneData.sunlightColor.rgb * sceneData.sunlightColor.w;
    vec3 direct =
        (diffuseWeight * albedo / PI + specular)
        * radiance * normalLight * visibility;
    vec3 emissiveSample = max(texture(emissiveTex, inUV).rgb, vec3(0.0));
    vec3 emissive = emissiveSample * materialData.emissiveFactors.rgb * sceneData.materialParams.x;
    float giIntensity = sceneData.lpvGridIntensity.w;
    vec3 indirectIrradiance = sampleLpvIrradiance(
        inWorldPosition, normal);
    vec3 indirectFresnel =
        fresnelSchlickRoughness(normalView, f0, roughness);
    vec3 indirectDiffuseWeight =
        (vec3(1.0) - indirectFresnel) * (1.0 - metallic);
    vec3 indirect =
        indirectDiffuseWeight * albedo / PI
        * indirectIrradiance * giIntensity;

    int debugView = int(sceneData.renderParams.z + 0.5);
    vec3 color = direct + indirect + emissive;
    if (debugView == 1) color = albedo;
    if (debugView == 2) color = normal * 0.5 + 0.5;
    if (debugView == 3) color = vec3(metallic);
    if (debugView == 4) color = vec3(roughness);
    if (debugView == 5) color = direct;
    if (debugView == 6) color = vec3(visibility);
    if (debugView == 7) color = emissive;
    if (debugView == 8) {
        const vec3 cascadeColors[3] = vec3[3](
            vec3(0.95, 0.25, 0.2),
            vec3(0.2, 0.85, 0.35),
            vec3(0.2, 0.45, 1.0));
        color = shadow.cascade < 0
            ? vec3(0.15)
            : cascadeColors[shadow.cascade]
                * mix(0.35, 1.0, visibility);
    }
    if (debugView == 9) color = indirect;
    if (debugView == 10) color = direct + indirect;
    if (debugView == 11) color = indirectIrradiance;

    outFragColor = vec4(color, alpha);
}
