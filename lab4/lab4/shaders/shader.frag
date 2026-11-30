#version 450 core

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_world_pos;

layout(location = 0) out vec4 out_color;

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

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    float angle_inner;
    float angle_outer;
    float padding0;
    float padding1;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    float alpha;
} model_data;

layout(push_constant) uniform Effect { float time; uint enabled; } effect;

vec3 evaluate_light(vec3 N, vec3 V, vec3 L, vec3 albedo, vec3 radiance) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);

    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float alpha = max(model_data.alpha, 1.0);

    vec3 diffuse = albedo * NdotL;
    vec3 specular = model_data.specular.rgb * pow(NdotH, alpha);

    return (diffuse + specular) * NdotL * radiance;
}

layout(set=1, binding=1) uniform sampler2D tile;

layout(set=0, binding=3) uniform sampler2DShadow sun_shadow;
float sunVisibility() {
    vec4 light = scene.light_view_projection * vec4(in_world_pos, 1);
    vec3 p = light.xyz / light.w;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (p.z <= 0 || p.z >= 1 || any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1)))) return 1;
    vec2 texel = 1.0 / vec2(textureSize(sun_shadow, 0));
    float visibility = 0;
    for (int y=-1; y<=1; ++y)
        for (int x=-1; x<=1; ++x)
            visibility += texture(sun_shadow, vec3(uv + vec2(x,y)*texel, p.z));
    return visibility / 9.0;
}

void main() {
    vec3 N = normalize(in_normal);
    vec3 V = normalize(scene.camera_position.xyz - in_world_pos);
    vec2 uv = in_uv;
    float wave = sin(6.28318 * in_uv.y - effect.time);
    if (effect.enabled != 0u) uv.x += 0.08 * wave;
    vec3 base = texture(tile, uv).rgb;
    if (effect.enabled != 0u) {
        vec2 secondUV = vec2(uv.y, -uv.x) * 1.7 + vec2(0.03 * effect.time, 0);
        base = mix(base, texture(tile, secondUV).rgb, 0.32);
        base *= mix(vec3(0.65, 0.88, 1.0), vec3(1.0, 0.78, 0.68), 0.5 + 0.5 * wave);
    }
    vec3 albedo = base * model_data.albedo.xyz;

    vec3 result = albedo * scene.ambient_light.xyz;

    vec3 L_dir = normalize(-scene.directional_light_direction.xyz);
    result += sunVisibility() * evaluate_light(N, V, L_dir, albedo, scene.directional_light_color.xyz);

    for (uint i = 0u; i < scene.point_light_count; ++i) {
        vec3 delta = point_lights[i].position.xyz - in_world_pos;
        float dist = length(delta);
        vec3 L = delta / max(dist, 0.0001);
        vec3 radiance = point_lights[i].color.rgb / (dist * dist);
        result += evaluate_light(N, V, L, albedo, radiance);
    }

    for (uint i = 0u; i < scene.spot_light_count; ++i) {
        vec3 to_light = spot_lights[i].position.xyz - in_world_pos;
        float dist = length(to_light);
        vec3 L = to_light / max(dist, 0.0001);
        
        float theta = dot(normalize(-spot_lights[i].direction.xyz), L);
        float inner = spot_lights[i].angle_inner;
        float outer = spot_lights[i].angle_outer;
        float cone = smoothstep(outer, inner, theta);
        
        vec3 radiance = spot_lights[i].color.rgb * cone / (dist * dist);
        result += evaluate_light(N, V, L, albedo, radiance);
    }

    out_color = vec4(result, 1.0);
}