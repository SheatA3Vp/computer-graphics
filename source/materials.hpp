#pragma once
#include "graphics.hpp"
#include <string>
#include <vector>

namespace materials {
struct Material {
	std::string name;
	graphics::Texture albedo, specular, emissive;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};
extern std::vector<Material> all;
bool initialize(VkDescriptorPool pool, VkDescriptorSetLayout layout, const graphics::Buffer& models, VkDeviceSize model_size);
void shutdown();
}
