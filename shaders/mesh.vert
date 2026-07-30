#version 450

#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference : require

#include "input_structures.glsl"

layout (location = 0) out vec3 outNormal;
layout (location = 1) out vec4 outColor;
layout (location = 2) out vec2 outUV;
layout (location = 3) out vec3 outWorldPosition;
layout (location = 4) out vec4 outTangent;

struct Vertex {

    vec3 position;
    float uv_x;
    vec3 normal;
    float uv_y;
    vec4 color;
    vec4 tangent;
};

layout(buffer_reference, std430) readonly buffer VertexBuffer{
    Vertex vertices[];
};

//push constants block
layout( push_constant ) uniform constants
{
    mat4 render_matrix;
    VertexBuffer vertexBuffer;
} PushConstants;

void main()
{
    Vertex v = PushConstants.vertexBuffer.vertices[gl_VertexIndex];

    vec4 position = vec4(v.position, 1.0f);

    vec4 worldPosition = PushConstants.render_matrix * position;
    gl_Position = sceneData.viewproj * worldPosition;

    mat3 normalMatrix = transpose(inverse(mat3(PushConstants.render_matrix)));
    outNormal = normalize(normalMatrix * v.normal);
    outColor = v.color;
    outUV.x = v.uv_x;
    outUV.y = v.uv_y;
    outWorldPosition = worldPosition.xyz;
    outTangent = vec4(
        mat3(PushConstants.render_matrix) * v.tangent.xyz,
        v.tangent.w);
}
