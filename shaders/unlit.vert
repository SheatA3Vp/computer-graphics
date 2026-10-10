#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

layout(set = 0, binding = 0) uniform SceneData {
	mat4 view;
	mat4 projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	ivec4 light_counts;
} scene;

layout(location = 0) out vec3 frag_color;

void main() {
	frag_color = in_color;
	gl_Position = scene.projection * scene.view * vec4(in_position, 1.0);
}
