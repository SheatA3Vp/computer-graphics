#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>

#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>

#include "graphics.hpp"

namespace application {

namespace {

// вершина
struct Vertex {
	float position[3];
	float color[3];
};

// параллелепипед с центром в (0, 0, 0) (сначала задаем единичный куб, потом его растянем)
constexpr Vertex box_vertices[8] = {
	{{-0.5f, -0.5f, -0.5f}, {0.0f, 0.0f, 0.0f}},
	{{ 0.5f, -0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}},
	{{ 0.5f,  0.5f, -0.5f}, {1.0f, 1.0f, 0.0f}},
	{{-0.5f,  0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}},
	{{-0.5f, -0.5f,  0.5f}, {0.0f, 0.0f, 1.0f}},
	{{ 0.5f, -0.5f,  0.5f}, {1.0f, 0.0f, 1.0f}},
	{{ 0.5f,  0.5f,  0.5f}, {1.0f, 1.0f, 1.0f}},
	{{-0.5f,  0.5f,  0.5f}, {0.0f, 1.0f, 1.0f}},
};

// грань = 2 треугольника = 6 номеров вершин
constexpr uint16_t box_indices[36] = {
	4, 5, 6,  4, 6, 7, // передняя (+z)
	1, 0, 3,  1, 3, 2, // задняя (-z)
	5, 1, 2,  5, 2, 6, // правая (+x)
	0, 4, 7,  0, 7, 3, // левая (-x)
	7, 6, 2,  7, 2, 3, // верхняя (+y)
	0, 1, 5,  0, 5, 4, // нижняя (-y)
};

graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;

// объекты конвейера
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

bool createPipeline() {
	auto& context = graphics::internal::context;

	const VkDescriptorSetLayoutBinding ubo_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo descriptor_set_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &ubo_binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &descriptor_set_layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout\n";
		return false;
	}

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	VkShaderModule vert = graphics::createShaderModule("shaders/cube.vert.spv");
	VkShaderModule frag = graphics::createShaderModule("shaders/cube.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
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

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription vertex_attributes[2] = {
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
			.offset = offsetof(Vertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkDynamicState dynamic_states[2] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	// пиксель рисуется, только если он ближе к камере, чем то, что уже нарисовано
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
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

	return true;
}

// ------------------------------------------------------------------------------------------------------------
// ОБЪЕКТЫ

// данные, которые видит вершинный шейдер
struct UniformData {
	glm::mat4 model;
	glm::mat4 view;
	glm::mat4 projection;
	glm::vec4 tint;
};

// один параллелепипед на сцене, у каждого объекта свой буфер и свой дескрипторный набор
struct Object {
	glm::vec3 position{0.0f, 0.0f, 0.0f};
	glm::vec3 rotation{0.0f, 0.0f, 0.0f}; // углы поворота вокруг осей X, Y, Z в градусах
	glm::vec3 scale{1.5f, 1.0f, 1.0f}; // длина, высота, глубина
	glm::vec4 tint{1.0f, 1.0f, 1.0f, 1.0f};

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

	graphics::Buffer uniform_buffer;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

constexpr uint32_t max_objects = 8;

VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
std::vector<Object> objects;

// камера и проекция
glm::mat4 view_matrix(1.0f);
glm::mat4 projection_matrix(1.0f);

// настройки камеры и проекции
int projection_mode = 0; // 0 - перспективная, 1 - ортографическая
float fov_degrees = 45.0f; // угол обзора для перспективной проекции
float ortho_height = 8.0f; // высота видимой области для ортографической проекции
float camera_distance = 6.0f; // расстояние от камеры до центра сцены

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

bool createObject(const Object& initial) {
	auto& context = graphics::internal::context;

	if (objects.size() >= max_objects) {
		return false;
	}

	Object object = initial;

	if (!graphics::createBuffer(sizeof(UniformData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                            object.uniform_buffer)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info,
	                             &object.descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set\n";
		graphics::destroyBuffer(object.uniform_buffer);
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = object.uniform_buffer.buffer,
		.offset = 0,
		.range = sizeof(UniformData),
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = object.descriptor_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);

	objects.push_back(object);
	return true;
}

// добавляет ещё один параллелепипед (со своим буфером и своим дескрипторным набором)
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
	for (int s = 0; s < int(max_objects) && slot < 0; ++s) {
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
	object.tint = palette[slot];
	object.follow_path = false;

	return createObject(object);
}

void removeObject(size_t index) {
	auto& context = graphics::internal::context;

	// дожидаемся, пока видеокарта закончит работу
	vkQueueWaitIdle(context.graphics_queue);

	Object& object = objects[index];
	vkFreeDescriptorSets(context.device, descriptor_pool, 1, &object.descriptor_set);
	graphics::destroyBuffer(object.uniform_buffer);

	objects.erase(objects.begin() + std::ptrdiff_t(index));
}

bool createScene() {
	auto& context = graphics::internal::context;

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = max_objects,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
		.maxSets = max_objects,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	return createObject(Object{});
}

} // namespace

bool initialize() {
	if (!graphics::createBuffer(sizeof(box_vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                            vertex_buffer)) {
		return false;
	}
	graphics::uploadBuffer(vertex_buffer, box_vertices, sizeof(box_vertices));

	if (!graphics::createBuffer(sizeof(box_indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                            index_buffer)) {
		return false;
	}
	graphics::uploadBuffer(index_buffer, box_indices, sizeof(box_indices));

	if (!createPipeline()) {
		return false;
	}

	if (!createScene()) {
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	for (auto& object : objects) {
		graphics::destroyBuffer(object.uniform_buffer);
	}
	objects.clear();
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	auto& context = graphics::internal::context;

	// ---------------------------------------------------------------------------------------------------
	// ИНТЕРФЕЙС

	static int selected = 0; // какой объект сейчас редактируем
	static bool show_demo = false;

	ImGui::Begin("Controls");

	if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::RadioButton("Perspective", &projection_mode, 0);
		ImGui::SameLine();
		ImGui::RadioButton("Orthographic", &projection_mode, 1);

		if (projection_mode == 0) {
			ImGui::SliderFloat("FOV (deg)", &fov_degrees, 20.0f, 120.0f);
			ImGui::SliderFloat("Camera distance", &camera_distance, 3.0f, 20.0f);
		} else {
			// В ортографической проекции расстояние до камеры не влияет на размер, поэтому слайдера нет
			ImGui::SliderFloat("View height", &ortho_height, 1.0f, 20.0f);
		}
	}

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
	ImGui::Text("Objects: %d / %u", int(objects.size()), max_objects);

	ImGui::BeginDisabled(objects.size() >= max_objects);
	if (ImGui::Button("Add object")) {
		if (addNewObject()) {
			selected = int(objects.size()) - 1;
		}
	}
	ImGui::EndDisabled();

	ImGui::SameLine();

	ImGui::BeginDisabled(objects.size() <= 1);
	if (ImGui::Button("Remove selected")) {
		removeObject(size_t(selected));
		if (selected >= int(objects.size())) {
			selected = int(objects.size()) - 1;
		}
	}
	ImGui::EndDisabled();

	if (objects.size() > 1) {
		ImGui::SliderInt("Object", &selected, 0, int(objects.size()) - 1);
	}
	Object& object = objects[selected];

	if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", &object.position.x, 0.05f);
		ImGui::DragFloat3("Rotation (deg)", &object.rotation.x, 1.0f);
		ImGui::DragFloat3("Scale", &object.scale.x, 0.02f, 0.1f, 5.0f);
	}

	if (ImGui::CollapsingHeader("Color", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit4("Tint", &object.tint.x);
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

	// ---------------------------------------------------------------------------------------------------
	// АНИМАЦИЯ

	static double last_time = time;
	const double dt = time - last_time;
	last_time = time;

	if (animation_playing) {
		animation_time += dt * double(animation_speed);
	}

	for (auto& o : objects) {
		// траектория - смесь окружности в плоскости XZ и колебаний по высоте Y с удвоенной частотой
		o.anim_position = glm::vec3(0.0f);
		if (o.follow_path) {
			const float t = float(animation_time) * o.path_speed;
			o.anim_position = glm::vec3(o.path_radius * std::cos(t),
			                            o.path_height * std::sin(2.0f * t),
			                            o.path_radius * std::sin(t));
		}

		o.anim_rotation = o.spin ? o.spin_speed * float(animation_time) : glm::vec3(0.0f);
	}

	// ----------------------------------------------------------------------------------------------
	// КАМЕРА И ПРОЕКЦИЯ

	// камера стоит на оси Z на расстоянии camera_distance и смотрит в центр сцены
	view_matrix = glm::lookAt(glm::vec3(0.0f, 0.0f, camera_distance),
	                          glm::vec3(0.0f, 0.0f, 0.0f),
	                          glm::vec3(0.0f, 1.0f, 0.0f));

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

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

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	for (auto& object : objects) {
		const UniformData data = {
			.model = modelMatrix(object),
			.view = view_matrix,
			.projection = projection_matrix,
			.tint = object.tint,
		};
		graphics::uploadBuffer(object.uniform_buffer, &data, sizeof(data));
	}

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkResetCommandBuffer(fd.command_buffer, 0);
	vkBeginCommandBuffer(fd.command_buffer, &begin);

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

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	const VkRect2D scissor = { .offset = {0, 0}, .extent = context.swapchain_extent };
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);

	for (const auto& object : objects) {
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 1, &object.descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(fd.command_buffer, uint32_t(sizeof(box_indices) / sizeof(box_indices[0])),
		                 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application