#version 450

#extension GL_EXT_buffer_reference : require

// 阴影矩阵数组：0 = 太阳, 1..4 = spot, 5..10 = point cube 六个面
layout(set = 0, binding = 0) uniform ShadowSceneData {
    mat4 lightViewProjections[11];
} shadowData;

layout(location = 0) out vec2 outUV;

struct Vertex {
    vec3 position;
    float uv_x;
    vec3 normal;
    float uv_y;
    vec4 color;
};

layout(buffer_reference, std430) readonly buffer VertexBuffer {
    Vertex vertices[];
};

layout(push_constant) uniform constants {
    mat4 render_matrix;
    VertexBuffer vertexBuffer;
    uint matrixIndex;
} PushConstants;

void main() {
    Vertex vertex = PushConstants.vertexBuffer.vertices[gl_VertexIndex];
    gl_Position = shadowData.lightViewProjections[PushConstants.matrixIndex]
        * PushConstants.render_matrix * vec4(vertex.position, 1.0);
    outUV = vec2(vertex.uv_x, vertex.uv_y);
}
