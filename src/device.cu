#include "cudacore/device.hpp"

#include <cuda_runtime.h>

namespace cudacore {

bool cuda_compiled() noexcept {
    return true;
}

int device_count(std::string* error_message) {
    int count = 0;
    const cudaError_t result = cudaGetDeviceCount(&count);
    if (result != cudaSuccess) {
        if (error_message != nullptr) {
            *error_message = cudaGetErrorString(result);
        }
        return 0;
    }
    if (error_message != nullptr) {
        error_message->clear();
    }
    return count;
}

bool device_available(std::string* error_message) {
    return device_count(error_message) > 0;
}

bool get_device_info(int index, DeviceInfo* info, std::string* error_message) {
    if (info == nullptr) {
        if (error_message != nullptr) {
            *error_message = "Device information output pointer must not be null.";
        }
        return false;
    }

    const int count = device_count(error_message);
    if (index < 0 || index >= count) {
        if (error_message != nullptr && error_message->empty()) {
            *error_message = "CUDA device index is out of range.";
        }
        return false;
    }

    cudaDeviceProp properties{};
    const cudaError_t result = cudaGetDeviceProperties(&properties, index);
    if (result != cudaSuccess) {
        if (error_message != nullptr) {
            *error_message = cudaGetErrorString(result);
        }
        return false;
    }

    info->name = properties.name;
    info->compute_capability_major = properties.major;
    info->compute_capability_minor = properties.minor;
    info->total_memory_bytes = properties.totalGlobalMem;
    info->multiprocessor_count = properties.multiProcessorCount;
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

}  // namespace cudacore
