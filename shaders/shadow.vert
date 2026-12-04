#version 450

layout(location = 0) in vec3 in_position;

layout(set = 0, binding = 0) uniform ModelData {
	mat4 model;
} obj;

layout(push_constant) uniform ShadowPass {
	mat4 view_projection;
} light;

void main() {
	gl_Position = light.view_projection * obj.model * vec4(in_position, 1.0);
}
