#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <span>

#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>

#include "graphics.hpp"
#include "materials.hpp"
#include <cstring>

namespace application {

namespace {

// вершина
struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

// параллелепипед с центром в (0, 0, 0) - единичный куб, потом растянем масштабом
Vertex box_vertices[24];
uint16_t box_indices[36];

void generateBox() {
	// нормали шести граней: +x, -x, +y, -y, +z, -z
	constexpr glm::vec3 normals[6] = {
		{ 1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f},
		{ 0.0f,  1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f},
		{ 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f, -1.0f},
	};
	// какой угол грани берём: сдвиг вдоль u и вдоль v (-1 или +1)
	constexpr float su[4] = {-1.0f,  1.0f, 1.0f, -1.0f};
	constexpr float sv[4] = {-1.0f, -1.0f, 1.0f,  1.0f};

	for (int f = 0; f < 6; ++f) {
		const glm::vec3 n = normals[f];

		// два вектора вдоль грани, перпендикулярные нормали и друг другу
		const glm::vec3 helper = (std::abs(n.y) > 0.5f) ? glm::vec3(0.0f, 0.0f, 1.0f)
			: glm::vec3(0.0f, 1.0f, 0.0f);
		const glm::vec3 u = glm::normalize(glm::cross(helper, n));
		const glm::vec3 v = glm::cross(n, u);

		for (int c = 0; c < 4; ++c) {
			const glm::vec3 p = n * 0.5f + u * (su[c] * 0.5f) + v * (sv[c] * 0.5f);
			Vertex& vertex = box_vertices[f * 4 + c];
			vertex.position[0] = p.x;
			vertex.position[1] = p.y;
			vertex.position[2] = p.z;
			vertex.normal[0] = n.x;
			vertex.normal[1] = n.y;
			vertex.normal[2] = n.z;
			vertex.uv[0] = (su[c] + 1.0f) * 0.5f;
			vertex.uv[1] = (1.0f - sv[c]) * 0.5f;
		}

		const uint16_t base = static_cast<uint16_t>(f * 4);
		constexpr uint16_t quad[6] = {0, 1, 2, 0, 2, 3};
		for (int i = 0; i < 6; ++i) {
			box_indices[f * 6 + i] = static_cast<uint16_t>(base + quad[i]);
		}
	}
}

graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;

// объекты конвейера
VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;

struct ShadowMap {
	graphics::Texture depth;
	VkExtent2D extent;
	VkExtent2D tile_extent;
	bool readable = false;
};

constexpr uint32_t max_point_lights = 32;
constexpr uint32_t max_spot_lights = 32;
constexpr uint32_t point_shadow_faces = 6;
constexpr uint32_t max_local_shadow_tiles = max_point_lights * point_shadow_faces + max_spot_lights;
constexpr uint32_t local_shadow_columns = 16;
constexpr uint32_t local_shadow_rows = (max_local_shadow_tiles + local_shadow_columns - 1) / local_shadow_columns;
constexpr uint32_t local_shadow_tile_size = 256;
constexpr VkExtent2D sun_shadow_extent{2048, 2048};
constexpr VkExtent2D local_shadow_extent{local_shadow_columns * local_shadow_tile_size,
                                         local_shadow_rows * local_shadow_tile_size};
ShadowMap sun_shadow{{}, sun_shadow_extent, sun_shadow_extent};
ShadowMap local_shadow{{}, local_shadow_extent, {local_shadow_tile_size, local_shadow_tile_size}};
constexpr VkImageSubresourceRange shadow_subresource{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
constexpr VkImageLayout shadow_attachment_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout shadow_read_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
constexpr VkImageUsageFlags shadow_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

VkFormat selectShadowFormat() {
	const VkPhysicalDevice physical_device = graphics::internal::context.physical_device;
	constexpr VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
	for (VkFormat format : candidates) {
		VkImageFormatProperties properties{};
		if (vkGetPhysicalDeviceImageFormatProperties(physical_device, format, VK_IMAGE_TYPE_2D,
		                                            VK_IMAGE_TILING_OPTIMAL, shadow_usage, 0,
		                                            &properties) == VK_SUCCESS &&
		    properties.maxExtent.width >= local_shadow_extent.width &&
		    properties.maxExtent.height >= local_shadow_extent.height) {
			return format;
		}
	}
	std::cerr << "No sampled depth attachment format for shadow maps\n";
	return VK_FORMAT_UNDEFINED;
}

bool createShadowSampler() {
	constexpr VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow comparison sampler\n";
		return false;
	}
	return true;
}

bool createPipeline(VkFormat shadow_format) {
	auto& context = graphics::internal::context;

	constexpr VkDescriptorSetLayoutBinding ubo_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};

	constexpr VkDescriptorSetLayoutBinding model_bindings[4] = {
		{.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1,
		 .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
		{.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
		{.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
		{.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
	};
	const VkDescriptorSetLayoutCreateInfo set_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4, .pBindings = model_bindings,
	};

	// binding 0 - uniform-буфер, binding 1 и 2 - storage-буферы с точечным и прожекторными источниками
	constexpr VkDescriptorSetLayoutBinding scene_bindings[] = {
		ubo_binding,
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		 .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .pImmutableSamplers = &shadow_sampler},
		{.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		 .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .pImmutableSamplers = &shadow_sampler},
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = static_cast<uint32_t>(std::size(scene_bindings)),
		.pBindings = scene_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
									&scene_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	if (vkCreateDescriptorSetLayout(context.device, &set_layout_info, nullptr,
	                                &model_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create model descriptor set layout\n";
		return false;
	}

	const VkDescriptorSetLayout set_layouts[2] = {scene_set_layout, model_set_layout};

	constexpr VkPushConstantRange push_range{.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = 8};
	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &push_range,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
							   &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	VkShaderModule vert = graphics::createShaderModule("shaders/cube.vert.spv");
	VkShaderModule frag = graphics::createShaderModule("shaders/cube.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vert, nullptr);
		vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	constexpr VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	constexpr VkVertexInputAttributeDescription vertex_attributes[3] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT, // три float
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, uv)},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	constexpr VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	constexpr VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	constexpr VkDynamicState dynamic_states[2] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	constexpr VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	constexpr VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	// пиксель рисуется, только если он ближе к камере, чем то, что уже нарисовано
	constexpr VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	constexpr VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &pipeline);

	// шейдерные модули после создания конвейера больше не нужны
	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}

	constexpr VkPushConstantRange shadow_push_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.size = sizeof(glm::mat4),
	};
	const VkPipelineLayoutCreateInfo shadow_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &model_set_layout,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &shadow_push_range,
	};
	if (vkCreatePipelineLayout(context.device, &shadow_layout_info, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		return false;
	}

	VkShaderModule shadow_vert = graphics::createShaderModule("shaders/shadow.vert.spv");
	if (shadow_vert == VK_NULL_HANDLE) {
		return false;
	}
	VkPipelineShaderStageCreateInfo shadow_stage = stages[0];
	shadow_stage.module = shadow_vert;

	VkPipelineVertexInputStateCreateInfo shadow_vertex_input = vertex_input;
	shadow_vertex_input.vertexAttributeDescriptionCount = 1;
	VkPipelineRasterizationStateCreateInfo shadow_rasterization = rasterization;
	shadow_rasterization.depthBiasEnable = VK_TRUE;
	constexpr VkDynamicState shadow_dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo shadow_dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(std::size(shadow_dynamic_states)),
		.pDynamicStates = shadow_dynamic_states,
	};
	const VkPipelineRenderingCreateInfo shadow_rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	VkGraphicsPipelineCreateInfo shadow_info = pipeline_info;
	shadow_info.pNext = &shadow_rendering;
	shadow_info.stageCount = 1;
	shadow_info.pStages = &shadow_stage;
	shadow_info.pVertexInputState = &shadow_vertex_input;
	shadow_info.pRasterizationState = &shadow_rasterization;
	shadow_info.pColorBlendState = nullptr;
	shadow_info.pDynamicState = &shadow_dynamic_state;
	shadow_info.layout = shadow_pipeline_layout;
	shadow_info.renderPass = VK_NULL_HANDLE;

	const VkResult shadow_result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                        &shadow_info, nullptr, &shadow_pipeline);
	vkDestroyShaderModule(context.device, shadow_vert, nullptr);
	if (shadow_result != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline\n";
		return false;
	}

	return true;
}

// ОБЪЕКТЫ

// данные, которые видит вершинный шейдер
// данные, общие для всех объектов
struct SceneData {
	glm::mat4 view;
	glm::mat4 projection;
	glm::vec4 camera_position;
	glm::vec4 light_direction;
	glm::vec4 light_color;
	glm::vec4 ambient;
	glm::ivec4 light_counts;
	glm::mat4 sun_view_projection;
	glm::ivec4 local_shadow_layout;
};
static_assert(offsetof(SceneData, sun_view_projection) == 208);
static_assert(offsetof(SceneData, local_shadow_layout) == 272);
static_assert(sizeof(SceneData) == 288);

// данные, которые свои у каждого объекта
struct ModelData {
	glm::mat4 model;
	glm::mat4 normal_matrix;
	glm::vec4 albedo;
	glm::vec4 specular;
	glm::vec4 emissive_settings;
};

// точечный источник света
struct PointLight {
	glm::vec4 position;
	glm::vec4 color;
	bool casts_shadow = true;
};

struct PointLightData {
	glm::vec4 position;
	glm::vec4 color;
	glm::ivec4 shadow;
	std::array<glm::mat4, point_shadow_faces> shadow_views;
};
static_assert(offsetof(PointLightData, shadow_views) == 48);
static_assert(sizeof(PointLightData) == 432);

// прожекторный источник так, как его редактирует пользователь (углы в градусах)
struct SpotLight {
	glm::vec3 position{0.0f, 4.0f, 3.0f};
	glm::vec3 direction{0.0f, -1.0f, -0.75f};
	glm::vec3 color{1.0f, 1.0f, 1.0f};
	float intensity = 30.0f;
	float inner_angle = 15.0f;
	float outer_angle = 25.0f;
	bool casts_shadow = true;
};

// то же самое в виде, который читает шейдер

struct SpotLightData {
	glm::vec4 position;
	glm::vec4 direction;
	glm::vec4 color;
	glm::vec4 cone; // x - косинус внутреннего угла, y - косинус внешнего угла
	glm::ivec4 shadow;
	glm::mat4 shadow_view_projection;
};
static_assert(offsetof(SpotLightData, shadow_view_projection) == 80);
static_assert(sizeof(SpotLightData) == 144);

// один параллелепипед на сцене; данные моделей находятся в общем динамическом буфере
struct Object {
	glm::vec3 position{0.0f, 0.0f, 0.0f};
	glm::vec3 rotation{0.0f, 0.0f, 0.0f}; // углы поворота вокруг осей X, Y, Z в градусах
	glm::vec3 scale{1.5f, 1.0f, 1.0f}; // длина, высота, глубина
	glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f}; // основной цвет материала
	glm::vec3 specular_color{1.0f, 1.0f, 1.0f}; // цвет блика
	float shininess = 32.0f; // чем больше, тем меньше и резче блик
	float emissive_intensity = 1.0f;

	int slot = 0; // номер стартового места на сцене, чтобы объекты не накладывались

	// анимация: движение по траектории и вращение
	bool follow_path = true;
	float path_radius = 1.5f;
	float path_height = 0.7f;
	float path_speed = 1.0f; // радиан в секунду
	bool spin = true;
	glm::vec3 spin_speed{20.0f, 40.0f, 0.0f}; // градусов в секунду по осям X, Y, Z

	// добавки от анимации к position и rotation (считаются в update)
	glm::vec3 anim_position{0.0f, 0.0f, 0.0f};
	glm::vec3 anim_rotation{0.0f, 0.0f, 0.0f};

	int material = 0;
	int texture_effect = 0;
};

constexpr uint32_t max_objects = 8;

VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

graphics::Buffer model_buffer;
VkDeviceSize model_stride = 0;
graphics::Buffer scene_buffer;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

std::vector<PointLight> point_lights;
graphics::Buffer point_light_buffer;

std::vector<SpotLight> spot_lights;
graphics::Buffer spot_light_buffer;
std::vector<Object> objects;

// камера и проекция
glm::mat4 view_matrix(1.0f);
glm::mat4 projection_matrix(1.0f);

// настройки камеры и проекции
int projection_mode = 0; // 0 - перспективная, 1 - ортографическая
float fov_degrees = 45.0f; // угол обзора для перспективной проекции
float ortho_height = 8.0f; // высота видимой области для ортографической проекции

// позиция и поворот камеры
constexpr glm::vec3 initial_camera_position{0.0f, 3.2f, 10.0f};
constexpr float initial_camera_pitch = -24.0f;
glm::vec3 camera_position = initial_camera_position;
float camera_yaw = 0.0f; // поворот влево-вправо, 0 - смотрим вдоль оси -Z
float camera_pitch = initial_camera_pitch; // наклон вверх-вниз
float camera_speed = 3.0f; // скорость перемещения

// освещение
glm::vec3 light_direction{-0.4f, -1.0f, -0.6f};
glm::vec3 light_color{1.0f, 1.0f, 1.0f};
float light_intensity = 1.0f;
glm::vec3 ambient_color{0.15f, 0.15f, 0.18f};
float shadow_area_size = 24.0f;
float shadow_depth_bias = 4.0f;
float shadow_slope_bias = 2.0f;

// визуализация источников света
bool show_light_markers = true; // кубики на месте точечных и прожекторных источников
bool show_spot_cones = true; // конусы прожекторов (белые линии)
float marker_size = 0.2f; // размер кубика
float cone_length = 3.0f; // длина нарисованного конуса

// общее время анимации и её управление
double animation_time = 0.0;
bool animation_playing = true;
float animation_speed = 1.0f;

glm::mat4 modelMatrix(const Object& object) {
	const glm::vec3 position = object.position + object.anim_position;
	const glm::vec3 rotation = object.rotation + object.anim_rotation;

	glm::mat4 m(1.0f);
	m = glm::translate(m, position);
	m = glm::rotate(m, glm::radians(rotation.x), glm::vec3(1, 0, 0));
	m = glm::rotate(m, glm::radians(rotation.y), glm::vec3(0, 1, 0));
	m = glm::rotate(m, glm::radians(rotation.z), glm::vec3(0, 0, 1));
	m = glm::scale(m, object.scale);
	return m;
}

// визуализация источников освещения
struct UnlitVertex {
	float position[3];
	float color[3];
};

// у кубика 36 вершин; у конуса - внешний и внутренний круги со спицами и ось
constexpr uint32_t max_marker_vertices = (max_point_lights + max_spot_lights) * 36;
constexpr uint32_t max_line_vertices = max_spot_lights * 128;

// вершины пересоздаются на процессоре каждый кадр, потому что источники двигаются
std::vector<UnlitVertex> marker_vertices;
std::vector<UnlitVertex> line_vertices;
graphics::Buffer marker_buffer;
graphics::Buffer line_buffer;

VkPipelineLayout unlit_pipeline_layout = VK_NULL_HANDLE;
VkPipeline marker_pipeline = VK_NULL_HANDLE;
VkPipeline line_pipeline = VK_NULL_HANDLE;

glm::vec3 safeNormalize(const glm::vec3& v) {
	if (glm::length(v) > 1e-4f) {
		return glm::normalize(v);
	}
	return glm::vec3(0.0f, -1.0f, 0.0f);
}

void addMarker(const glm::vec3& center, float size, const glm::vec3& color) {
	for (const uint16_t index : box_indices) {
		const Vertex& v = box_vertices[index];
		marker_vertices.push_back({
			{center.x + v.position[0] * size, center.y + v.position[1] * size,
			 center.z + v.position[2] * size},
			{color.x, color.y, color.z},
		});
	}
}

void addLine(const glm::vec3& a, const glm::vec3& b, const glm::vec3& color) {
	line_vertices.push_back({{a.x, a.y, a.z}, {color.x, color.y, color.z}});
	line_vertices.push_back({{b.x, b.y, b.z}, {color.x, color.y, color.z}});
}

void addCone(const glm::vec3& apex, const glm::vec3& direction, float length, float angle_deg,
			 const glm::vec3& color) {
	const glm::vec3 helper = (std::abs(direction.y) > 0.9f) ? glm::vec3(1.0f, 0.0f, 0.0f)
															: glm::vec3(0.0f, 1.0f, 0.0f);
	const glm::vec3 u = glm::normalize(glm::cross(direction, helper));
	const glm::vec3 v = glm::cross(direction, u);

	const float radius = length * std::tan(glm::radians(glm::min(angle_deg, 80.0f)));
	const glm::vec3 center = apex + direction * length;

	constexpr int segments = 24;
	constexpr float two_pi = 6.28318530718f;

	glm::vec3 previous = center + u * radius;
	for (int i = 1; i <= segments; ++i) {
		const float a = two_pi * static_cast<float>(i) / static_cast<float>(segments);
		const glm::vec3 point = center + (u * std::cos(a) + v * std::sin(a)) * radius;

		addLine(previous, point, color); // дуга круга
		if (i % 6 == 0) {
			addLine(apex, point, color); // спица от вершины (четыре штуки)
		}
		previous = point;
	}
}

// конвейеры и буферы для фигур визуализации
bool createVisualization() {
	auto& context = graphics::internal::context;

	if (!graphics::createBuffer(sizeof(UnlitVertex) * max_marker_vertices,
								VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, marker_buffer)) {
		return false;
	}
	if (!graphics::createBuffer(sizeof(UnlitVertex) * max_line_vertices,
								VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, line_buffer)) {
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &scene_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
							   &unlit_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create visualization pipeline layout\n";
		return false;
	}

	VkShaderModule vert = graphics::createShaderModule("shaders/unlit.vert.spv");
	VkShaderModule frag = graphics::createShaderModule("shaders/unlit.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vert, nullptr);
		vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	constexpr VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(UnlitVertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	constexpr VkVertexInputAttributeDescription vertex_attributes[2] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(UnlitVertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(UnlitVertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	// топологию меняем между созданием двух конвейеров
	VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	constexpr VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	constexpr VkDynamicState dynamic_states[2] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	constexpr VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	constexpr VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	constexpr VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	constexpr VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = unlit_pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
												&pipeline_info, nullptr, &marker_pipeline);

	input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
	if (result == VK_SUCCESS) {
		result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
										   &pipeline_info, nullptr, &line_pipeline);
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create visualization pipelines\n";
		return false;
	}

	return true;
}

// пол и стены
constexpr uint32_t plane_count = 8;

struct Plane {
	ModelData data;
	VkDescriptorSet material = VK_NULL_HANDLE;
};

std::vector<Plane> planes;
graphics::Buffer quad_vertex_buffer;
graphics::Buffer quad_index_buffer;
bool show_room = true;

bool createUniformSet(VkDescriptorSetLayout layout, VkDeviceSize size,
					  graphics::Buffer& buffer, VkDescriptorSet& set) {
	auto& context = graphics::internal::context;

	if (!graphics::createBuffer(size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, buffer)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &layout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info, &set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set\n";
		graphics::destroyBuffer(buffer);
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = buffer.buffer,
		.offset = 0,
		.range = size,
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	return true;
}

bool createObject(const Object& initial) {
	if (objects.size() >= max_objects) {
		return false;
	}

	objects.push_back(initial);
	return true;
}

// добавляет ещё один параллелепипед
bool addNewObject() {
	// палитра, чтобы новые объекты отличались цветом
	static const glm::vec4 palette[max_objects] = {
		{1.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 0.5f, 0.5f, 1.0f}, {0.5f, 1.0f, 0.5f, 1.0f},
		{0.5f, 0.5f, 1.0f, 1.0f}, {1.0f, 1.0f, 0.4f, 1.0f}, {1.0f, 0.5f, 1.0f, 1.0f},
		{0.4f, 1.0f, 1.0f, 1.0f}, {1.0f, 0.7f, 0.3f, 1.0f},
	};

	// стартовые места объектов
	static const glm::vec3 slots[max_objects] = {
		{ 0.0f,  0.0f,  0.0f}, // первый в центре
		{-4.0f,  0.0f, -2.0f},
		{ 4.0f,  0.0f, -2.0f},
		{-3.0f,  2.5f, -5.0f},
		{ 3.0f,  2.5f, -5.0f},
		{-3.0f, -2.5f, -5.0f},
		{ 3.0f, -2.5f, -5.0f},
		{ 0.0f,  3.0f, -8.0f},
	};

	// берём первое свободное место (объекты можно удалять, поэтому ищем)
	int slot = -1;
	for (int s = 0; s < static_cast<int>(max_objects) && slot < 0; ++s) {
		bool taken = false;
		for (const auto& other : objects) {
			if (other.slot == s) {
				taken = true;
			}
		}
		if (!taken) {
			slot = s;
		}
	}
	if (slot < 0) {
		return false;
	}

	Object object;
	object.slot = slot;
	object.position = slots[slot];
	object.scale = glm::vec3(1.0f, 1.0f, 1.0f);
	object.albedo = palette[slot];
	object.follow_path = false;

	return createObject(object);
}

void removeObject(size_t index) {
	objects.erase(objects.begin() + static_cast<std::ptrdiff_t>(index));
}

bool createScene() {
	auto& context = graphics::internal::context;

	constexpr uint32_t max_materials = 128;
	constexpr VkDescriptorPoolSize pool_sizes[4] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, max_materials},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_materials * 3 + 2},
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = max_materials + 1, .poolSizeCount = 4, .pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_stride = (sizeof(ModelData) + alignment - 1) / alignment * alignment;
	if (!graphics::createBuffer(model_stride * (max_objects + plane_count), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_buffer)) return false;
	if (!materials::initialize(descriptor_pool, model_set_layout, model_buffer, sizeof(ModelData))) return false;

	// набор дескрипторов сцены
	if (!createUniformSet(scene_set_layout, sizeof(SceneData), scene_buffer, scene_descriptor_set)) {
		return false;
	}

	if (!graphics::createBuffer(sizeof(PointLightData) * max_point_lights,
								VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_light_buffer)) {
		return false;
	}

	const VkDescriptorBufferInfo point_light_info = {
		.buffer = point_light_buffer.buffer,
		.offset = 0,
		.range = VK_WHOLE_SIZE,
	};

	const VkWriteDescriptorSet point_light_write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_descriptor_set,
		.dstBinding = 1,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &point_light_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &point_light_write, 0, nullptr);

	if (!graphics::createBuffer(sizeof(SpotLightData) * max_spot_lights,
								VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_light_buffer)) {
		return false;
	}

	const VkDescriptorBufferInfo spot_light_info = {
		.buffer = spot_light_buffer.buffer,
		.offset = 0,
		.range = VK_WHOLE_SIZE,
	};

	const VkWriteDescriptorSet spot_light_write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_descriptor_set,
		.dstBinding = 2,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &spot_light_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &spot_light_write, 0, nullptr);

	return createObject(Object{});
}

bool createShadowMap(VkFormat format, ShadowMap& map) {
	const auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {map.extent.width, map.extent.height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = shadow_usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	constexpr VmaAllocationCreateInfo allocation = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &allocation, &map.depth.image,
	                   &map.depth.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.depth.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = shadow_subresource,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &map.depth.view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		return false;
	}
	return true;
}

bool createShadowResources(VkFormat format) {
	const auto& context = graphics::internal::context;
	if (!createShadowMap(format, sun_shadow) || !createShadowMap(format, local_shadow)) {
		return false;
	}

	const VkDescriptorImageInfo images[] = {
		{VK_NULL_HANDLE, sun_shadow.depth.view, shadow_read_layout},
		{VK_NULL_HANDLE, local_shadow.depth.view, shadow_read_layout},
	};
	VkWriteDescriptorSet writes[std::size(images)]{};
	for (uint32_t i = 0; i < std::size(images); ++i) {
		writes[i] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 3 + i,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &images[i],
		};
	}
	vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(std::size(writes)), writes, 0, nullptr);
	return true;
}

// создаёт прямоугольники для пола и стен
bool createRoom() {
	constexpr Vertex quad_vertices[4] = {
		{{-0.5f, -0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}},
		{{ 0.5f, -0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
		{{ 0.5f,  0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}},
		{{-0.5f,  0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}},
	};
	constexpr uint16_t quad_indices[6] = {0, 1, 2, 0, 2, 3};

	if (!graphics::createDeviceBuffer(quad_vertices, sizeof(quad_vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
								quad_vertex_buffer)) {
		return false;
	}

	if (!graphics::createDeviceBuffer(quad_indices, sizeof(quad_indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
								quad_index_buffer)) {
		return false;
	}

	struct PlaneInfo {
		glm::vec3 position;
		glm::vec3 rotation;
		glm::vec2 size;
		const char* material;
	};
	const PlaneInfo infos[plane_count] = {
		// пол: поворот вокруг X, нормаль смотрит вверх (+Y)
		{{0.0f, -3.5f, -4.0f}, {-90.0f, 0.0f, 0.0f}, {20.0f, 20.0f}, "poliigon_grass_patchy_ground"},
		{{0.0f, -3.7f, -4.0f}, {90.0f, 0.0f, 0.0f}, {20.0f, 20.0f}, "poliigon_grass_patchy_ground"},
		{{0.0f, -3.6f, 6.0f}, {0.0f, 0.0f, 0.0f}, {20.0f, 0.2f}, "poliigon_grass_patchy_ground"},
		{{0.0f, -3.6f, -14.0f}, {0.0f, 180.0f, 0.0f}, {20.0f, 0.2f}, "poliigon_grass_patchy_ground"},
		{{-10.0f, -3.6f, -4.0f}, {0.0f, -90.0f, 0.0f}, {20.0f, 0.2f}, "poliigon_grass_patchy_ground"},
		{{10.0f, -3.6f, -4.0f}, {0.0f, 90.0f, 0.0f}, {20.0f, 0.2f}, "poliigon_grass_patchy_ground"},
		// задняя стена: без поворота, нормаль смотрит к камере (+Z)
		{{0.0f, 1.5f, -10.0f}, {0.0f, 0.0f, 0.0f}, {20.0f, 10.0f}, "poliigon_building_facade"},
		// левая стена: поворот вокруг Y, нормаль смотрит вправо (+X)
		{{-10.0f, 1.5f, -4.0f}, {0.0f, 90.0f, 0.0f}, {20.0f, 10.0f}, "poliigon_building_facade"},
	};

	for (const PlaneInfo& info : infos) {
		Plane plane;
		for (const auto& material : materials::all) {
			if (material.name == info.material) {
				plane.material = material.descriptor_set;
				break;
			}
		}
		if (plane.material == VK_NULL_HANDLE) {
			std::cerr << "Missing room material: " << info.material << '\n';
			return false;
		}

		// пол и стены неподвижны, поэтому данные записываем один раз
		glm::mat4 model(1.0f);
		model = glm::translate(model, info.position);
		model = glm::rotate(model, glm::radians(info.rotation.x), glm::vec3(1.0f, 0.0f, 0.0f));
		model = glm::rotate(model, glm::radians(info.rotation.y), glm::vec3(0.0f, 1.0f, 0.0f));
		model = glm::rotate(model, glm::radians(info.rotation.z), glm::vec3(0.0f, 0.0f, 1.0f));
		model = glm::scale(model, glm::vec3(info.size.x, info.size.y, 1.0f));

		plane.data = {
			.model = model,
			.normal_matrix = glm::mat4(glm::transpose(glm::inverse(glm::mat3(model)))),
			.albedo = glm::vec4(1.0f),
			.specular = glm::vec4(0.2f, 0.2f, 0.2f, 16.0f),
			.emissive_settings = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
		};

		planes.push_back(plane);
	}

	return true;
}

} // namespace

bool initialize() {
	const VkFormat shadow_format = selectShadowFormat();
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		return false;
	}
	generateBox();

	if (!graphics::createDeviceBuffer(box_vertices, sizeof(box_vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                            vertex_buffer)) {
		shutdown();
		return false;
	}

	if (!graphics::createDeviceBuffer(box_indices, sizeof(box_indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                            index_buffer)) {
		shutdown();
		return false;
	}

	if (!createShadowSampler() || !createPipeline(shadow_format)) {
		shutdown();
		return false;
	}

	if (!createScene()) {
		shutdown();
		return false;
	}

	if (!createShadowResources(shadow_format)) {
		shutdown();
		return false;
	}

	if (!createRoom()) {
		shutdown();
		return false;
	}

	if (!createVisualization()) {
		shutdown();
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	objects.clear();
	planes.clear();
	materials::shutdown();
	graphics::destroyBuffer(model_buffer);
	graphics::destroyBuffer(quad_index_buffer);
	graphics::destroyBuffer(quad_vertex_buffer);
	graphics::destroyBuffer(spot_light_buffer);
	graphics::destroyBuffer(point_light_buffer);
	graphics::destroyBuffer(scene_buffer);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);

	graphics::destroyTexture(local_shadow.depth);
	graphics::destroyTexture(sun_shadow.depth);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);

	vkDestroyPipeline(context.device, line_pipeline, nullptr);
	vkDestroyPipeline(context.device, marker_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, unlit_pipeline_layout, nullptr);
	graphics::destroyBuffer(line_buffer);
	graphics::destroyBuffer(marker_buffer);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
	vkDestroySampler(context.device, shadow_sampler, nullptr);

	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	auto& context = graphics::internal::context;

	// ИНТЕРФЕЙС

	static int selected = 0; // какой объект сейчас редактируем
	static bool show_demo = false;

	ImGui::Begin("Controls");

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::RadioButton("Perspective", &projection_mode, 0);
		ImGui::SameLine();
		ImGui::RadioButton("Orthographic", &projection_mode, 1);

		if (projection_mode == 0) {
			ImGui::SliderFloat("FOV (deg)", &fov_degrees, 20.0f, 120.0f);
		} else {
			ImGui::SliderFloat("View height", &ortho_height, 1.0f, 20.0f);
		}

		ImGui::DragFloat3("Camera position", &camera_position.x, 0.05f);
		ImGui::SliderFloat("Yaw (deg)", &camera_yaw, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg)", &camera_pitch, -89.0f, 89.0f);
		ImGui::SliderFloat("Move speed", &camera_speed, 0.5f, 10.0f);
		ImGui::TextUnformatted("WASD - move, Q/E - down/up, hold right mouse - look");

		if (ImGui::Button("Reset camera")) {
			camera_position = initial_camera_position;
			camera_yaw = 0.0f;
			camera_pitch = initial_camera_pitch;
			fov_degrees = 45.0f;
		}
	}

	if (ImGui::CollapsingHeader("Light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Direction (where it goes)", &light_direction.x, 0.01f, -1.0f, 1.0f);
		ImGui::ColorEdit3("Light color", &light_color.x);
		ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
		ImGui::ColorEdit3("Ambient color", &ambient_color.x);
	}

	if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Sun coverage", &shadow_area_size, 2.0f, 50.0f);
		ImGui::SliderFloat("Depth bias", &shadow_depth_bias, 0.0f, 64.0f);
		ImGui::SliderFloat("Slope bias", &shadow_slope_bias, 0.0f, 8.0f);
	}

	if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Count: %d / %u", static_cast<int>(point_lights.size()), max_point_lights);

		ImGui::BeginDisabled(point_lights.size() >= max_point_lights);
		if (ImGui::Button("Add point light")) {
			point_lights.push_back({
				.position = glm::vec4(0.0f, 4.0f, 2.0f, 1.0f),
				.color = glm::vec4(1.0f, 1.0f, 1.0f, 24.0f),
			});
		}
		ImGui::EndDisabled();

		int remove_index = -1;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			PointLight& light = point_lights[i];

			ImGui::PushID(static_cast<int>(i));
			ImGui::Separator();
			ImGui::Text("Light %d", static_cast<int>(i));
			ImGui::SameLine();
			if (ImGui::Button("Remove")) {
				remove_index = static_cast<int>(i);
			}
			ImGui::DragFloat3("Position", &light.position.x, 0.05f);
			ImGui::ColorEdit3("Color", &light.color.x);
			ImGui::SliderFloat("Intensity", &light.color.w, 0.0f, 100.0f);
			ImGui::Checkbox("Cast shadow", &light.casts_shadow);
			ImGui::PopID();
		}

		// удаляем после цикла, чтобы не менять список во время обхода
		if (remove_index >= 0) {
			point_lights.erase(point_lights.begin() + remove_index);
		}
	}

	if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Count: %d / %u", static_cast<int>(spot_lights.size()), max_spot_lights);

		ImGui::BeginDisabled(spot_lights.size() >= max_spot_lights);
		if (ImGui::Button("Add spot light")) {
			spot_lights.push_back(SpotLight{});
		}
		ImGui::EndDisabled();

		ImGui::PushID("spot");

		int remove_index = -1;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			SpotLight& light = spot_lights[i];

			ImGui::PushID(static_cast<int>(i));
			ImGui::Separator();
			ImGui::Text("Spot %d", static_cast<int>(i));
			ImGui::SameLine();
			if (ImGui::Button("Remove")) {
				remove_index = static_cast<int>(i);
			}
			ImGui::DragFloat3("Position", &light.position.x, 0.05f);
			ImGui::DragFloat3("Direction", &light.direction.x, 0.01f);
			ImGui::ColorEdit3("Color", &light.color.x);
			ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 200.0f);
			ImGui::SliderFloat("Inner angle (deg)", &light.inner_angle, 0.0f, 89.0f);
			ImGui::SliderFloat("Outer angle (deg)", &light.outer_angle, 0.0f, 89.0f);
			ImGui::Checkbox("Cast shadow", &light.casts_shadow);
			ImGui::PopID();
		}

		ImGui::PopID();

		if (remove_index >= 0) {
			spot_lights.erase(spot_lights.begin() + remove_index);
		}
	}

	if (ImGui::CollapsingHeader("Light visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Show light markers", &show_light_markers);
		ImGui::Checkbox("Show spot cones", &show_spot_cones);
		ImGui::SliderFloat("Marker size", &marker_size, 0.05f, 1.0f);
		ImGui::SliderFloat("Cone length", &cone_length, 0.5f, 10.0f);
	}

	ImGui::Checkbox("Show floor and walls", &show_room);

	if (ImGui::CollapsingHeader("Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button(animation_playing ? "Pause" : "Play")) {
			animation_playing = !animation_playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Reset")) {
			animation_time = 0.0;
		}
		ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 5.0f);
	}

	// добавление и удаление объектов
	ImGui::Text("Objects: %d / %u", static_cast<int>(objects.size()), max_objects);

	ImGui::BeginDisabled(objects.size() >= max_objects);
	if (ImGui::Button("Add object")) {
		if (addNewObject()) {
			selected = static_cast<int>(objects.size()) - 1;
		}
	}
	ImGui::EndDisabled();

	ImGui::SameLine();

	ImGui::BeginDisabled(objects.size() <= 1);
	if (ImGui::Button("Remove selected")) {
		removeObject(static_cast<size_t>(selected));
		if (selected >= static_cast<int>(objects.size())) {
			selected = static_cast<int>(objects.size()) - 1;
		}
	}
	ImGui::EndDisabled();

	if (objects.size() > 1) {
		ImGui::SliderInt("Object", &selected, 0, static_cast<int>(objects.size()) - 1);
	}
	Object& object = objects[selected];

	if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", &object.position.x, 0.05f);
		ImGui::DragFloat3("Rotation (deg)", &object.rotation.x, 1.0f);
		ImGui::DragFloat3("Scale", &object.scale.x, 0.02f, 0.1f, 5.0f);
	}

	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::BeginCombo("Texture", materials::all[object.material].name.c_str())) {
			for (int i = 0; i < static_cast<int>(materials::all.size()); ++i) {
				if (ImGui::Selectable(materials::all[i].name.c_str(), object.material == i)) object.material = i;
				if (object.material == i) ImGui::SetItemDefaultFocus();
			}
			ImGui::EndCombo();
		}
		const char* texture_effects[] = {"None", "Red-cyan", "Black hole"};
		ImGui::Combo("Texture effect", &object.texture_effect, texture_effects, IM_ARRAYSIZE(texture_effects));
		ImGui::ColorEdit3("Albedo tint", &object.albedo.x);
		ImGui::ColorEdit3("Specular color", &object.specular_color.x);
		ImGui::SliderFloat("Emissive intensity", &object.emissive_intensity, 0.0f, 10.0f);
		ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 256.0f, "%.1f",
						   ImGuiSliderFlags_Logarithmic);
	}

	if (ImGui::CollapsingHeader("Trajectory", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Move along path", &object.follow_path);
		ImGui::SliderFloat("Path radius", &object.path_radius, 0.0f, 3.0f);
		ImGui::SliderFloat("Path height", &object.path_height, 0.0f, 3.0f);
		ImGui::SliderFloat("Path speed", &object.path_speed, 0.0f, 5.0f);
		ImGui::Checkbox("Spin", &object.spin);
		ImGui::DragFloat3("Spin speed (deg/s)", &object.spin_speed.x, 1.0f);
	}

	ImGui::Checkbox("Show ImGui demo", &show_demo);
	ImGui::End();

	if (show_demo) {
		ImGui::ShowDemoWindow(&show_demo);
	}

	// АНИМАЦИЯ

	static double last_time = time;
	const double dt = time - last_time;
	last_time = time;

	if (animation_playing) {
		animation_time += dt * static_cast<double>(animation_speed);
	}

	for (auto& o : objects) {
		// траектория - смесь окружности в плоскости XZ и колебаний по высоте Y с удвоенной частотой
		o.anim_position = glm::vec3(0.0f);
		if (o.follow_path) {
			const float t = static_cast<float>(animation_time) * o.path_speed;
			o.anim_position = glm::vec3(o.path_radius * std::cos(t),
			                            o.path_height * std::sin(2.0f * t),
			                            o.path_radius * std::sin(t));
		}

		o.anim_rotation = o.spin ? o.spin_speed * static_cast<float>(animation_time) : glm::vec3(0.0f);
	}

	// КАМЕРА И ПРОЕКЦИЯ

	// управление камерой мышью и клавиатурой (только если интерфейс не занят вводом)
	ImGuiIO& io = ImGui::GetIO();

	if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
		camera_yaw += io.MouseDelta.x * 0.15f;
		camera_pitch -= io.MouseDelta.y * 0.15f;
	}
	camera_pitch = glm::clamp(camera_pitch, -89.0f, 89.0f);
	if (camera_yaw > 180.0f) {
		camera_yaw -= 360.0f;
	} else if (camera_yaw < -180.0f) {
		camera_yaw += 360.0f;
	}

	// направление взгляда из углов поворота
	const float yaw = glm::radians(camera_yaw);
	const float pitch = glm::radians(camera_pitch);
	const glm::vec3 forward(std::sin(yaw) * std::cos(pitch),
							std::sin(pitch),
							-std::cos(yaw) * std::cos(pitch));
	const glm::vec3 up(0.0f, 1.0f, 0.0f);
	const glm::vec3 right = glm::normalize(glm::cross(forward, up));

	if (!io.WantCaptureKeyboard) {
		const float step = camera_speed * static_cast<float>(dt);
		if (ImGui::IsKeyDown(ImGuiKey_W)) camera_position += forward * step;
		if (ImGui::IsKeyDown(ImGuiKey_S)) camera_position -= forward * step;
		if (ImGui::IsKeyDown(ImGuiKey_D)) camera_position += right * step;
		if (ImGui::IsKeyDown(ImGuiKey_A)) camera_position -= right * step;
		if (ImGui::IsKeyDown(ImGuiKey_E)) camera_position += up * step;
		if (ImGui::IsKeyDown(ImGuiKey_Q)) camera_position -= up * step;
	}

	// камера стоит в camera_position и смотрит вдоль forward
	view_matrix = glm::lookAt(camera_position, camera_position + forward, up);

	const float aspect = static_cast<float>(context.swapchain_extent.width) /
	                     static_cast<float>(context.swapchain_extent.height);

	if (projection_mode == 0) {
		// вид в перспективе: угол обзора, отношение сторон окна, ближняя и дальняя границы.
		projection_matrix = glm::perspective(glm::radians(fov_degrees), aspect, 0.1f, 100.0f);
	} else {
		// ортографический вид
		const float h = ortho_height * 0.5f;
		const float w = h * aspect;
		projection_matrix = glm::ortho(-w, w, -h, h, 0.1f, 100.0f);
	}

	// в Vulkan ось Y экрана направлена вниз (в OpenGL - вверх), а GLM считает по-OpenGL-овски, поэтому
	// переворачиваем Y, чтобы фигура не оказалась вверх ногами (хотя для параллелепипеда
	//  это не играет особого значения :) )
	projection_matrix[1][1] *= -1.0f;
}

namespace {

glm::mat4 lightView(const glm::vec3& position, const glm::vec3& direction) {
	const glm::vec3 up = std::abs(direction.y) > 0.99f
		? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
	return glm::lookAt(position, position + direction, up);
}

glm::mat4 perspectiveShadow(float fov) {
	glm::mat4 projection = glm::perspective(fov, 1.0f, 0.1f, 65.0f);
	projection[1][1] *= -1.0f;
	return projection;
}

void setViewportAndScissor(VkCommandBuffer command_buffer, VkRect2D area) {
	const VkViewport viewport = {
		.x = static_cast<float>(area.offset.x),
		.y = static_cast<float>(area.offset.y),
		.width = static_cast<float>(area.extent.width),
		.height = static_cast<float>(area.extent.height),
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &area);
}

void drawScene(VkCommandBuffer command_buffer, VkPipelineLayout layout, bool shadow_pass) {
	constexpr VkDeviceSize offset = 0;
	const uint32_t model_set_index = shadow_pass ? 0u : 1u;
	struct PushData { uint32_t effect; float time; };

	vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	for (size_t i = 0; i < objects.size(); ++i) {
		const Object& object = objects[i];
		const auto dynamic_offset = static_cast<uint32_t>(i * model_stride);
		const VkDescriptorSet set = materials::all[object.material].descriptor_set;
		vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        layout, model_set_index, 1, &set, 1, &dynamic_offset);
		if (!shadow_pass) {
			const PushData push{static_cast<uint32_t>(object.texture_effect), static_cast<float>(animation_time)};
			vkCmdPushConstants(command_buffer, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		}
		vkCmdDrawIndexed(command_buffer, static_cast<uint32_t>(std::size(box_indices)), 1, 0, 0, 0);
	}

	if (show_room) {
		vkCmdBindVertexBuffers(command_buffer, 0, 1, &quad_vertex_buffer.buffer, &offset);
		vkCmdBindIndexBuffer(command_buffer, quad_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
		if (!shadow_pass) {
			const PushData push{0, 0.0f};
			vkCmdPushConstants(command_buffer, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		}
		for (size_t i = 0; i < planes.size(); ++i) {
			const auto dynamic_offset = static_cast<uint32_t>((max_objects + i) * model_stride);
			const VkDescriptorSet set = planes[i].material;
			vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
			                        layout, model_set_index, 1, &set, 1, &dynamic_offset);
			vkCmdDrawIndexed(command_buffer, 6, 1, 0, 0, 0);
		}
	}
}

void renderShadowPass(VkCommandBuffer command_buffer, ShadowMap& map,
                      std::span<const glm::mat4> view_projections) {
	constexpr VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	if (view_projections.empty() && map.readable) {
		return;
	}

	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = map.readable ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = map.readable ? shadow_read_layout : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = shadow_attachment_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.depth.image,
		.subresourceRange = shadow_subresource,
	};
	vkCmdPipelineBarrier(command_buffer,
	                     map.readable ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = map.depth.view,
		.imageLayout = shadow_attachment_layout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const uint32_t columns = map.extent.width / map.tile_extent.width;
	const uint32_t tile_count = std::max(1u, static_cast<uint32_t>(view_projections.size()));
	const uint32_t used_rows = (tile_count + columns - 1) / columns;
	const VkRenderingInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {std::min(tile_count, columns) * map.tile_extent.width,
		                          used_rows * map.tile_extent.height}},
		.layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};
	vkCmdBeginRendering(command_buffer, &rendering);
	if (!view_projections.empty()) {
		vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
		vkCmdSetDepthBias(command_buffer, shadow_depth_bias, 0.0f, shadow_slope_bias);
	}
	for (uint32_t tile = 0; tile < view_projections.size(); ++tile) {
		const VkRect2D tile_area = {
			.offset = {static_cast<int32_t>((tile % columns) * map.tile_extent.width),
			           static_cast<int32_t>((tile / columns) * map.tile_extent.height)},
			.extent = map.tile_extent,
		};
		setViewportAndScissor(command_buffer, tile_area);
		vkCmdPushConstants(command_buffer, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
		                   0, sizeof(glm::mat4), &view_projections[tile]);
		drawScene(command_buffer, shadow_pipeline_layout, true);
	}
	vkCmdEndRendering(command_buffer);

	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = shadow_attachment_layout;
	barrier.newLayout = shadow_read_layout;
	vkCmdPipelineBarrier(command_buffer, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	map.readable = true;
}

} // namespace

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	// направление света нормализуем (если вектор нулевой, свет идёт вниз)
	const glm::vec3 light_dir = safeNormalize(light_direction);

	constexpr glm::vec3 shadow_center(0.0f, 0.0f, -4.0f);
	const float half_size = shadow_area_size * 0.5f;
	glm::mat4 sun_projection = glm::ortho(-half_size, half_size, -half_size, half_size, 0.1f, 65.0f);
	sun_projection[1][1] *= -1.0f;
	const glm::mat4 sun_view_projection = sun_projection * lightView(shadow_center - light_dir * 30.0f, light_dir);

	// данные сцены (общие для всех объектов)
	const SceneData scene_data = {
		.view = view_matrix,
		.projection = projection_matrix,
		.camera_position = glm::vec4(camera_position, 1.0f),
		.light_direction = glm::vec4(light_dir, 0.0f),
		.light_color = glm::vec4(light_color, light_intensity),
		.ambient = glm::vec4(ambient_color, 1.0f),
		.light_counts = glm::ivec4(static_cast<int>(point_lights.size()),
		                           static_cast<int>(spot_lights.size()), 0, 0),
		.sun_view_projection = sun_view_projection,
		.local_shadow_layout = glm::ivec4(local_shadow_tile_size, local_shadow_columns, 0, 0),
	};
	graphics::uploadBuffer(scene_buffer, &scene_data, sizeof(scene_data));

	std::vector<glm::mat4> local_shadow_views;
	local_shadow_views.reserve(point_lights.size() * point_shadow_faces + spot_lights.size());

	constexpr std::array<glm::vec3, point_shadow_faces> point_face_directions = {{
		{1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
		{0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
		{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f},
	}};
	const glm::mat4 point_projection = perspectiveShadow(glm::radians(92.0f));
	std::vector<PointLightData> point_data;
	point_data.reserve(point_lights.size());
	for (const PointLight& light : point_lights) {
		PointLightData data{
			.position = light.position,
			.color = light.color,
			.shadow = glm::ivec4(-1),
		};
		if (light.casts_shadow && light.color.w > 0.0f) {
			data.shadow.x = static_cast<int>(local_shadow_views.size());
			for (size_t face = 0; face < point_face_directions.size(); ++face) {
				data.shadow_views[face] = point_projection * lightView(glm::vec3(light.position), point_face_directions[face]);
				local_shadow_views.push_back(data.shadow_views[face]);
			}
		}
		point_data.push_back(data);
	}
	if (!point_data.empty()) {
		graphics::uploadBuffer(point_light_buffer, point_data.data(), sizeof(PointLightData) * point_data.size());
	}

	// переводим прожекторы в вид для шейдера (единичное направление, косинусы углов)
	std::vector<SpotLightData> spot_data;
	spot_data.reserve(spot_lights.size());
	for (const SpotLight& light : spot_lights) {
		const glm::vec3 direction = safeNormalize(light.direction);
		SpotLightData data{
			.position = glm::vec4(light.position, 1.0f),
			.direction = glm::vec4(direction, 0.0f),
			.color = glm::vec4(light.color, light.intensity),
			.cone = glm::vec4(std::cos(glm::radians(light.inner_angle)),
							  std::cos(glm::radians(light.outer_angle)), 0.0f, 0.0f),
			.shadow = glm::ivec4(-1),
		};
		if (light.casts_shadow && light.intensity > 0.0f && light.outer_angle > 0.0f) {
			const float fov = glm::radians(2.0f * glm::max(light.outer_angle, 0.1f));
			data.shadow.x = static_cast<int>(local_shadow_views.size());
			data.shadow_view_projection = perspectiveShadow(fov) * lightView(light.position, direction);
			local_shadow_views.push_back(data.shadow_view_projection);
		}
		spot_data.push_back(data);
	}
	if (!spot_data.empty()) {
		graphics::uploadBuffer(spot_light_buffer, spot_data.data(),
							   sizeof(SpotLightData) * spot_data.size());
	}

	// данные каждой модели
	for (size_t i = 0; i < objects.size(); ++i) {
		const auto& object = objects[i];
		const glm::mat4 model = modelMatrix(object);
		const ModelData data = {
			.model = model,
			.normal_matrix = glm::mat4(glm::transpose(glm::inverse(glm::mat3(model)))),
			.albedo = object.albedo,
			.specular = glm::vec4(object.specular_color, object.shininess),
			.emissive_settings = glm::vec4(object.emissive_intensity, 0.0f, 0.0f, 0.0f),
		};
		std::memcpy(static_cast<char*>(model_buffer.mapped) + i * model_stride, &data, sizeof(data));
	}

	for (size_t i = 0; i < planes.size(); ++i) {
		std::memcpy(static_cast<char*>(model_buffer.mapped) + (max_objects + i) * model_stride, &planes[i].data, sizeof(ModelData));
	}
	vmaFlushAllocation(context.allocator, model_buffer.allocation, 0, VK_WHOLE_SIZE);

	constexpr VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkResetCommandBuffer(fd.command_buffer, 0);
	vkBeginCommandBuffer(fd.command_buffer, &begin);

	renderShadowPass(fd.command_buffer, sun_shadow, std::span(&sun_view_projection, 1));
	renderShadowPass(fd.command_buffer, local_shadow, local_shadow_views);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{0.1f, 0.1f, 0.12f, 1.0f}};
	clear_values[1].depthStencil = {1.0f, 0};

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	setViewportAndScissor(fd.command_buffer, {.extent = context.swapchain_extent});
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);
	drawScene(fd.command_buffer, pipeline_layout, false);

	constexpr VkDeviceSize offset = 0;
	marker_vertices.clear();
	line_vertices.clear();

	if (show_light_markers) {
		for (const PointLight& light : point_lights) {
			addMarker(glm::vec3(light.position), marker_size, glm::vec3(light.color));
		}
		for (const SpotLight& light : spot_lights) {
			addMarker(light.position, marker_size, light.color);
		}
	}

	if (show_spot_cones) {
		for (const SpotLight& light : spot_lights) {
			const glm::vec3 direction = safeNormalize(light.direction);
			addCone(light.position, direction, cone_length, light.outer_angle, glm::vec3(1.0f));
			addCone(light.position, direction, cone_length, light.inner_angle, glm::vec3(0.5f));
			addLine(light.position, light.position + direction * cone_length, glm::vec3(1.0f));
		}
	}

	if (!marker_vertices.empty()) {
		graphics::uploadBuffer(marker_buffer, marker_vertices.data(),
							   sizeof(UnlitVertex) * marker_vertices.size());

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
								unlit_pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &marker_buffer.buffer, &offset);
		vkCmdDraw(fd.command_buffer, static_cast<uint32_t>(marker_vertices.size()), 1, 0, 0);
	}

	if (!line_vertices.empty()) {
		graphics::uploadBuffer(line_buffer, line_vertices.data(),
							   sizeof(UnlitVertex) * line_vertices.size());

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
								unlit_pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &line_buffer.buffer, &offset);
		vkCmdDraw(fd.command_buffer, static_cast<uint32_t>(line_vertices.size()), 1, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
