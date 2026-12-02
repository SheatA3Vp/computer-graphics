#include "materials.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace materials {
std::vector<Material> all;
namespace {
VkSampler sampler = VK_NULL_HANDLE;
graphics::Texture black;
namespace fs = std::filesystem;

bool load(const fs::path& path, VkFormat format, graphics::Texture& texture) {
	int width = 0, height = 0, channels = 0;
	unsigned char* pixels = stbi_load(path.string().c_str(), &width, &height, &channels, STBI_rgb_alpha);
	if (!pixels) {
		std::cerr << "Failed to load texture " << path << ": " << stbi_failure_reason() << '\n';
		return false;
	}
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	const bool valid = width > 0 && height > 0 && static_cast<uint32_t>(width) <= properties.limits.maxImageDimension2D && static_cast<uint32_t>(height) <= properties.limits.maxImageDimension2D;
	const bool ok = valid && graphics::createTexture(pixels, static_cast<uint32_t>(width), static_cast<uint32_t>(height), format, texture);
	stbi_image_free(pixels);
	if (!valid) std::cerr << "Texture dimensions exceed device limits: " << path << '\n';
	return ok;
}
}

bool initialize(VkDescriptorPool pool, VkDescriptorSetLayout layout, const graphics::Buffer& models, VkDeviceSize model_size) {
	auto& c = graphics::internal::context;
	const unsigned char pixel[4] = {0, 0, 0, 255};
	if (!graphics::createTexture(pixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, black)) return false;
	const VkSamplerCreateInfo sampler_info{.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT, .maxLod = 0.0f};
	if (vkCreateSampler(c.device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) return false;
	std::vector<fs::path> files;
	std::error_code ec;
	for (fs::directory_iterator it("textures", ec), end; !ec && it != end; it.increment(ec)) {
		const auto& entry = *it;
		if (entry.is_regular_file() && entry.path().filename().string().ends_with("_albedo.png")) files.push_back(entry.path());
	}
	if (ec) { std::cerr << "Cannot read textures directory: " << ec.message() << '\n'; return false; }
	std::sort(files.begin(), files.end());
	if (files.empty()) { std::cerr << "No textures/*_albedo.png found (working directory must be project root)\n"; return false; }
	for (const auto& path : files) {
		all.emplace_back();
		Material& material = all.back();
		std::string name = path.filename().string();
		name.resize(name.size() - std::string("_albedo.png").size());
		material.name = name;
		if (!load(path, VK_FORMAT_R8G8B8A8_SRGB, material.albedo)) return false;
		const auto specular = path.parent_path() / (name + "_specular.png");
		const auto emissive = path.parent_path() / (name + "_emissive.png");
		if (fs::exists(specular) && !load(specular, VK_FORMAT_R8G8B8A8_UNORM, material.specular)) return false;
		if (fs::exists(emissive) && !load(emissive, VK_FORMAT_R8G8B8A8_SRGB, material.emissive)) return false;
		const VkDescriptorSetAllocateInfo alloc{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout};
		if (vkAllocateDescriptorSets(c.device, &alloc, &material.descriptor_set) != VK_SUCCESS) { std::cerr << "Too many materials or descriptor allocation failed\n"; return false; }
		const VkDescriptorBufferInfo buffer{.buffer = models.buffer, .offset = 0, .range = model_size};
		const VkDescriptorImageInfo images[3] = {
			{sampler, material.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{sampler, material.specular.view ? material.specular.view : black.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{sampler, material.emissive.view ? material.emissive.view : black.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
		VkWriteDescriptorSet writes[4] = {};
		for (uint32_t i = 0; i < 4; ++i) {
			writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[i].dstSet = material.descriptor_set;
			writes[i].dstBinding = i;
			writes[i].descriptorCount = 1;
			writes[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			if (i == 0) writes[i].pBufferInfo = &buffer; else writes[i].pImageInfo = &images[i - 1];
		}
		vkUpdateDescriptorSets(c.device, 4, writes, 0, nullptr);
	}
	return true;
}
void shutdown() {
	for (auto& material : all) {
		graphics::destroyTexture(material.albedo);
		graphics::destroyTexture(material.specular);
		graphics::destroyTexture(material.emissive);
	}
	all.clear();
	graphics::destroyTexture(black);
	vkDestroySampler(graphics::internal::context.device, sampler, nullptr);
	sampler = VK_NULL_HANDLE;
}
}
