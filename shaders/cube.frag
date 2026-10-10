#version 450

layout(location = 0) in vec3 frag_position;
layout(location = 1) in vec3 frag_normal;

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
} obj;

layout(location = 0) out vec4 out_color;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance) {
	vec3 H = normalize(L + V);

	float diff = max(dot(N, L), 0.0);
	vec3 diffuse = diff * radiance * obj.albedo.rgb;

	float spec = 0.0;
	if (diff > 0.0) {
		spec = pow(max(dot(N, H), 0.0), obj.specular.w);
	}
	vec3 specular = spec * radiance * obj.specular.rgb;

	return diffuse + specular;
}

void main() {
	vec3 N = normalize(frag_normal);
	vec3 V = normalize(scene.camera_position.xyz - frag_position);

	vec3 result = scene.ambient.rgb * obj.albedo.rgb;

	vec3 L = normalize(-scene.light_direction.xyz);
	result += blinnPhong(N, V, L, scene.light_color.rgb * scene.light_color.w);

	for (int i = 0; i < scene.light_counts.x; ++i) {
		PointLight light = point_lights.lights[i];

		vec3 to_light = light.position.xyz - frag_position;
		float dist2 = max(dot(to_light, to_light), 0.0001);
		vec3 Lp = to_light * inversesqrt(dist2);

		float attenuation = 1.0 / dist2;
		vec3 radiance = light.color.rgb * light.color.w * attenuation;

		result += blinnPhong(N, V, Lp, radiance);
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
		vec3 radiance = light.color.rgb * light.color.w * attenuation * spot;

		result += blinnPhong(N, V, Ls, radiance);
	}

	out_color = vec4(result, 1.0);
}
