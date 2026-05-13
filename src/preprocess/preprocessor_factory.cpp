#include "preprocess/preprocessor_factory.hpp"
#include "preprocess/cpu/cpu_preprocessor.hpp"

#ifdef USE_CUDA
    #include "preprocess/cuda/cuda_preprocessor.hpp"
#endif

#include <spdlog/spdlog.h>
#include <algorithm>
#include <cctype>

namespace edge::preprocess {
    namespace {
        std::string to_lower(std::string s) {
            std::transform(s.begin(),s.end(),s.begin(),
                [](unsigned char c){return std::tolower(c);});
            return  s;
        }
    }

    std::unique_ptr<IPreprocessor> PreprocessorFactory::create(const std::string& backend) {
        const std::string b = to_lower(backend);

        if (b=="cpu") {
            return std::make_unique<CpuPreprocessor>();
        }

#ifdef USE_CUDA
        if (b == "cuda"){
            return std::make_unique<CudaPreprocessor>();
        }
#else
        if (b=="cuda") {
            spdlog::error("PreprocessorFactory: 'cuda' backend requires USE_CUDA=ON build");
            return nullptr;
        }
#endif
        spdlog::error("PreprocessorFactory: unknown backend '{}'", backend);
        return nullptr;
    }
}

