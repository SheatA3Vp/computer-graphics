#version 450

layout(location = 0) in vec3 frag_position;
layout(location = 1) in vec3 frag_normal;
layout(location = 2) in vec2 frag_uv;

layout(set = 0, binding = 0) uniform SceneData {
	mat4 view;
	mat4 projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	ivec4 light_counts;
} scene;

struct PointLight {
	vec4 position;
	vec4 color;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight lights[];
} point_lights;

struct SpotLight {
	vec4 position;
	vec4 direction;
	vec4 color;
	vec4 cone;
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight lights[];
} spot_lights;

layout(set = 1, binding = 0) uniform ModelData {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
	vec4 emissive_settings;
} obj;

layout(set = 1, binding = 1) uniform sampler2D albedo_map;
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;
layout(push_constant) uniform Sampling { uint effect; float time; } sampling;
layout(location = 0) out vec4 out_color;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 specular_map_color) {
	vec3 H = normalize(L + V);

	float diff = max(dot(N, L), 0.0);
	vec3 diffuse = diff * radiance * albedo;

	float spec = 0.0;
	if (diff > 0.0) {
		spec = pow(max(dot(N, H), 0.0), obj.specular.w);
	}
	vec3 specular = spec * radiance * obj.specular.rgb * specular_map_color;

	return diffuse + specular;
}

void main() {
	vec2 uv = frag_uv;
	vec3 albedo = texture(albedo_map, uv).rgb;
	if (sampling.effect == 1) {
		float separation = 0.04 + 0.025 * sin(sampling.time);
		vec2 offset = vec2(separation, 0.0);
		vec3 red_sample = texture(albedo_map, uv - offset).rgb;
		vec3 cyan_sample = texture(albedo_map, uv + offset).rgb;
		const vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
		float red = dot(red_sample, luminance);
		float cyan = dot(cyan_sample, luminance);
		albedo = vec3(red, cyan, cyan);
	} else if (sampling.effect == 2) {
		vec2 from_center = uv - vec2(0.5);
		float radius = length(from_center);
		float influence = 1.0 - smoothstep(0.05, 0.7, radius);
		float angle = influence * (2.0 + sampling.time * 0.35);
		float s = sin(angle);
		float c = cos(angle);
		vec2 rotated = mat2(c, s, -s, c) * from_center;

		float phase = fract(sampling.time * 0.2);
		float other_phase = fract(phase + 0.5);
		float blend = 1.0 - abs(2.0 * phase - 1.0);
		vec2 uv_a = vec2(0.5) + rotated * mix(1.0, exp(1.2 * phase), influence);
		vec2 uv_b = vec2(0.5) + rotated * mix(1.0, exp(1.2 * other_phase), influence);
		albedo = mix(texture(albedo_map, uv_b).rgb, texture(albedo_map, uv_a).rgb, blend);
	}
	albedo *= obj.albedo.rgb;
	vec3 specular_color = texture(specular_map, uv).rgb;
	vec3 emissive = texture(emissive_map, uv).rgb * obj.emissive_settings.x;
	vec3 N = normalize(frag_normal);
	vec3 V = normalize(scene.camera_position.xyz - frag_position);

	vec3 result = scene.ambient.rgb * albedo;

	vec3 L = normalize(-scene.light_direction.xyz);
	result += blinnPhong(N, V, L, scene.light_color.rgb * scene.light_color.w, albedo, specular_color);

	for (int i = 0; i < scene.light_counts.x; ++i) {
		PointLight light = point_lights.lights[i];

		vec3 to_light = light.position.xyz - frag_position;
		float dist2 = max(dot(to_light, to_light), 0.0001);
		vec3 Lp = to_light * inversesqrt(dist2);

		float attenuation = 1.0 / dist2;
		vec3 radiance = light.color.rgb * light.color.w * attenuation;

		result += blinnPhong(N, V, Lp, radiance, albedo, specular_color);
	}

	for (int i = 0; i < scene.light_counts.y; ++i) {
		SpotLight light = spot_lights.lights[i];

		vec3 to_light = light.position.xyz - frag_position;
		float dist2 = max(dot(to_light, to_light), 0.0001);
		vec3 Ls = to_light * inversesqrt(dist2);

		float cos_theta = dot(-Ls, light.direction.xyz);

		float cos_inner = light.cone.x;
		float cos_outer = light.cone.y;
		float spot = clamp((cos_theta - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);

		float attenuation = 1.0 / dist2;
		vec3 radiance = light.color.rgb * light.color.w * spot;

		result += blinnPhong(N, V, Ls, radiance, albedo, specular_color);
	}

	out_color = vec4(result + emissive, 1.0);
}
