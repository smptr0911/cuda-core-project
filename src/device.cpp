#include "cudacore/device.hpp"

#ifndef CUDACORE_ENABLE_CUDA_IMPLEMENTATION

namespace cudacore {

bool cuda_compiled() noexcept {
    return false;
}

int device_count(std::string* error_message) {
    if (error_message != nullptr) {
        *error_message = "CudaCore was built without CUDA support.";
    }
    return 0;
}

bool device_available(std::string* error_message) {
    return device_count(error_message) > 0;
}

bool get_device_info(int, DeviceInfo*, std::string* error_message) {
    if (error_message != nullptr) {
        *error_message = "CudaCore was built without CUDA support.";
    }
    return false;
}

}  // namespace cudacore

#endif
