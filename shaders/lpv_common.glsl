#ifndef VKRENDERER_LPV_COMMON_GLSL
#define VKRENDERER_LPV_COMMON_GLSL

// LPV coefficients always use [L0, Lx, Ly, Lz]. Keeping this order explicit
// avoids the sign and axis changes used by some of the original OpenGL samples.
const float SH_L0 = 0.282094792;
const float SH_L1 = 0.488602512;
const float SH_COSINE_L0 = 0.886226925;
const float SH_COSINE_L1 = 1.02332671;

struct LpvVoxel {
    vec4 red;
    vec4 green;
    vec4 blue;
};

layout(std140, set = 0, binding = 0) uniform LpvFrameData {
    mat4 lightViewProjection;
    mat4 inverseLightViewProjection;
    vec4 volumeMinimumCellSize;
    uvec4 gridDimensionsRsmResolution;
    vec4 lightDirectionIntensity;
    vec4 lightColorPropagation;
    // fixed-point scale, geometry occlusion, injection-bias scale,
    // projected RSM texel area / LPV cell area
    vec4 injectionParameters;
} lpvFrame;

vec4 shBasisL1(vec3 direction) {
    vec3 unitDirection = normalize(direction);
    return vec4(
        SH_L0,
        SH_L1 * unitDirection.x,
        SH_L1 * unitDirection.y,
        SH_L1 * unitDirection.z);
}

vec4 shClampedCosineLobe(vec3 direction) {
    vec3 unitDirection = normalize(direction);
    return vec4(
        SH_COSINE_L0,
        SH_COSINE_L1 * unitDirection.x,
        SH_COSINE_L1 * unitDirection.y,
        SH_COSINE_L1 * unitDirection.z);
}

ivec3 lpvDimensions() {
    return ivec3(lpvFrame.gridDimensionsRsmResolution.xyz);
}

bool lpvCellInBounds(ivec3 cell) {
    return all(greaterThanEqual(cell, ivec3(0)))
        && all(lessThan(cell, lpvDimensions()));
}

int lpvLinearIndex(ivec3 cell) {
    ivec3 dimensions = lpvDimensions();
    return cell.x + dimensions.x * (cell.y + dimensions.y * cell.z);
}

vec3 evaluateLpvRadiance(LpvVoxel voxel, vec3 direction) {
    vec4 basis = shBasisL1(direction);
    return max(vec3(
        dot(voxel.red, basis),
        dot(voxel.green, basis),
        dot(voxel.blue, basis)), vec3(0.0));
}

#endif
