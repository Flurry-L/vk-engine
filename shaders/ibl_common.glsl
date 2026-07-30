#ifndef IBL_COMMON_GLSL
#define IBL_COMMON_GLSL

const float IBL_PI = 3.14159265359;

vec2 directionToEquirectangularUv(vec3 direction) {
    direction = normalize(direction);
    float u = atan(direction.z, direction.x) / (2.0 * IBL_PI) + 0.5;
    float v = 0.5 - asin(clamp(direction.y, -1.0, 1.0)) / IBL_PI;
    return vec2(u, v);
}

vec3 equirectangularUvToDirection(vec2 uv) {
    float longitude = (uv.x - 0.5) * 2.0 * IBL_PI;
    float latitude = (0.5 - uv.y) * IBL_PI;
    float cosLatitude = cos(latitude);
    return vec3(cosLatitude * cos(longitude), sin(latitude), cosLatitude * sin(longitude));
}

float radicalInverseVanDerCorput(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

vec2 hammersley(uint index, uint count) {
    return vec2(float(index) / float(count), radicalInverseVanDerCorput(index));
}

mat3 tangentBasis(vec3 normal) {
    vec3 up = abs(normal.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, normal));
    vec3 bitangent = cross(normal, tangent);
    return mat3(tangent, bitangent, normal);
}

vec3 importanceSampleGgx(vec2 xi, vec3 normal, float roughness) {
    float alpha = roughness * roughness;
    float phi = 2.0 * IBL_PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    vec3 halfway = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    return normalize(tangentBasis(normal) * halfway);
}

float distributionGgxIbl(float normalHalfway, float roughness) {
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float denominator = normalHalfway * normalHalfway * (alphaSquared - 1.0) + 1.0;
    return alphaSquared / max(IBL_PI * denominator * denominator, 0.000001);
}

float geometrySchlickGgxIbl(float normalDirection, float roughness) {
    float k = roughness * roughness * 0.5;
    return normalDirection / max(normalDirection * (1.0 - k) + k, 0.000001);
}

float geometrySmithIbl(float normalView, float normalLight, float roughness) {
    return geometrySchlickGgxIbl(normalView, roughness)
        * geometrySchlickGgxIbl(normalLight, roughness);
}

#endif
