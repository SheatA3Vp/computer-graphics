#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(set = 0, binding = 0) uniform SceneData {
	mat4 view;
	mat4 projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	ivec4 light_counts;
} scene;

layout(set = 1, binding = 0) uniform ModelData {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
} obj;

layout(location = 0) out vec3 frag_position;
layout(location = 1) out vec3 frag_normal;

void main() {
	vec4 world_position = obj.model * vec4(in_position, 1.0);

	frag_position = world_position.xyz;
	frag_normal = mat3(obj.normal_matrix) * in_normal;

	gl_Position = scene.projection * scene.view * world_position;
}
