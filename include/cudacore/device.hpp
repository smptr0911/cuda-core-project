#pragma once

#include <cstddef>
#include <string>

namespace cudacore {

struct DeviceInfo {
    std::string name;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    std::size_t total_memory_bytes = 0;
    int multiprocessor_count = 0;
};

bool cuda_compiled() noexcept;
int device_count(std::string* error_message = nullptr);
bool device_available(std::string* error_message = nullptr);
bool get_device_info(int index, DeviceInfo* info, std::string* error_message = nullptr);

}  // namespace cudacore
