#include "cudacore/device.hpp"

#include <iostream>
#include <string>

int main() {
    std::string error_message;
    const int count = cudacore::device_count(&error_message);

#ifdef CUDACORE_TEST_CUDA_ENABLED
    if (!cudacore::cuda_compiled()) {
        std::cerr << "CUDA-enabled build reported that CUDA was not compiled.\n";
        return 1;
    }

    if (count < 0 || cudacore::device_available(&error_message) != (count > 0)) {
        std::cerr << "Device availability does not match the device count.\n";
        return 1;
    }

    if (count == 0) {
        std::cout << "SKIP: no usable CUDA device; hardware validation was not performed.\n";
    } else {
        cudacore::DeviceInfo info;
        if (!cudacore::get_device_info(0, &info, &error_message) || info.name.empty() ||
            info.total_memory_bytes == 0) {
            std::cerr << "Failed to query CUDA device information: " << error_message << '\n';
            return 1;
        }
    }
#else
    if (cudacore::cuda_compiled() || count != 0 || cudacore::device_available(&error_message)) {
        std::cerr << "CPU-only build reported CUDA support or an available device.\n";
        return 1;
    }
    if (error_message.empty()) {
        std::cerr << "CPU-only device query did not explain that CUDA is disabled.\n";
        return 1;
    }
    cudacore::DeviceInfo info;
    if (cudacore::get_device_info(0, &info, &error_message)) {
        std::cerr << "CPU-only build unexpectedly returned CUDA device information.\n";
        return 1;
    }
#endif

    return 0;
}
