#version 450
layout(location=0) in vec3 in_position;
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 directional_light_direction;
    vec4 directional_light_color;
    vec4 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    vec2 padding;
    mat4 light_view_projection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    float alpha;
} model_data;

void main() { gl_Position = scene.light_view_projection * model_data.model * vec4(in_position,1); }
