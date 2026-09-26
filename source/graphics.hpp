#pragma once

#include <cstddef>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

#include "graphics_internal.hpp"

namespace graphics {

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkDeviceSize size = 0;
	void* mapped = nullptr;
};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);

void uploadBuffer(const Buffer& buffer, const void* data, size_t size);

void destroyBuffer(Buffer& buffer);

// загружает скомпилированный шейдер (.spv файл) и делает из него объект Vulkan; путь относительный
// рабочая папка программы должна быть корнем проекта
VkShaderModule createShaderModule(const char* path);

} // namespace graphics
