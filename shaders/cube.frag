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
	mat4 sun_view_projection;
	ivec4 local_shadow_layout;
} scene;

layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow_map;
layout(set = 0, binding = 4) uniform sampler2DShadow local_shadow_map;

struct PointLight {
	vec4 position;
	vec4 color;
	ivec4 shadow;
	mat4 shadow_views[6];
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight lights[];
} point_lights;

struct SpotLight {
	vec4 position;
	vec4 direction;
	vec4 color;
	vec4 cone;
	ivec4 shadow;
	mat4 shadow_view_projection;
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

float shadowVisibility(sampler2DShadow shadow_map, mat4 view_projection, int tile) {
	vec4 clip_position = view_projection * vec4(frag_position, 1.0);
	if (clip_position.w <= 0.0) {
		return 1.0;
	}

	vec3 ndc = clip_position.xyz / clip_position.w;
	if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z >= 1.0) {
		return 1.0;
	}

	vec2 uv = ndc.xy * 0.5 + 0.5;
	if (tile >= 0) {
		int columns = scene.local_shadow_layout.y;
		float tile_size = float(scene.local_shadow_layout.x);
		vec2 tile_origin = vec2(tile % columns, tile / columns) * tile_size;
		vec2 texel = clamp(uv * tile_size, vec2(0.5), vec2(tile_size - 0.5));
		uv = (tile_origin + texel) / vec2(textureSize(shadow_map, 0));
	}
	return textureLod(shadow_map, vec3(uv, ndc.z), 0.0);
}

int pointShadowFace(vec3 direction) {
	vec3 axis = abs(direction);
	if (axis.x >= axis.y && axis.x >= axis.z) {
		return direction.x >= 0.0 ? 0 : 1;
	}
	if (axis.y >= axis.z) {
		return direction.y >= 0.0 ? 2 : 3;
	}
	return direction.z >= 0.0 ? 4 : 5;
}

float fadeShadow(float visibility, float distance_to_light) {
	float fade = smoothstep(4.0, 30.0, distance_to_light);
	return mix(visibility, 1.0, fade);
}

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
	float sun_visibility = shadowVisibility(sun_shadow_map, scene.sun_view_projection, -1);
	result += sun_visibility * blinnPhong(N, V, L, scene.light_color.rgb * scene.light_color.w, albedo, specular_color);

	for (int i = 0; i < scene.light_counts.x; ++i) {
		vec3 to_light = point_lights.lights[i].position.xyz - frag_position;
		float dist2 = max(dot(to_light, to_light), 0.0001);
		vec3 Lp = to_light * inversesqrt(dist2);

		int shadow_tile = point_lights.lights[i].shadow.x;
		float visibility = 1.0;
		if (shadow_tile >= 0 && dot(N, Lp) > 0.0) {
			int face = pointShadowFace(-to_light);
			visibility = shadowVisibility(local_shadow_map, point_lights.lights[i].shadow_views[face],
			                              shadow_tile + face);
			visibility = fadeShadow(visibility, sqrt(dist2));
		}
		float attenuation = 1.0 / dist2;
		vec4 color = point_lights.lights[i].color;
		vec3 radiance = visibility * color.rgb * color.w * attenuation;

		result += blinnPhong(N, V, Lp, radiance, albedo, specular_color);
	}

	for (int i = 0; i < scene.light_counts.y; ++i) {
		vec3 to_light = spot_lights.lights[i].position.xyz - frag_position;
		float dist2 = max(dot(to_light, to_light), 0.0001);
		vec3 Ls = to_light * inversesqrt(dist2);

		float cos_theta = dot(-Ls, spot_lights.lights[i].direction.xyz);

		float cos_inner = spot_lights.lights[i].cone.x;
		float cos_outer = spot_lights.lights[i].cone.y;
		float spot = clamp((cos_theta - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
		int shadow_tile = spot_lights.lights[i].shadow.x;
		if (shadow_tile >= 0 && spot > 0.0 && dot(N, Ls) > 0.0) {
			float visibility = shadowVisibility(local_shadow_map, spot_lights.lights[i].shadow_view_projection, shadow_tile);
			spot *= fadeShadow(visibility, sqrt(dist2));
		}

		float attenuation = 1.0 / dist2;
		vec4 color = spot_lights.lights[i].color;
		vec3 radiance = color.rgb * color.w * spot;

		result += blinnPhong(N, V, Ls, radiance, albedo, specular_color);
	}

	out_color = vec4(result + emissive, 1.0);
}
