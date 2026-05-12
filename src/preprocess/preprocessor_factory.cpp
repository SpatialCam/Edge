#include "preprocess/preprocessor_factory.hpp"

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
            // TODO: CpuPreprocessor 구현 후 활성화
            // return std::make_unique<CpuPreprocessor>();
            spdlog::warn("preprocessorFactory: 'cpu' backend not yet implemented");
            return nullptr;
        }

#ifdef USE_CUDA
        if (b == "cuda"){
            // TODO: CudaPreprocessor 구현 후 활성화
            // return std::make_unique<Cuda>preprocessor>();
            spdlog::warn("PreprocessorFactory: 'cuda' backend not yey implemented");
            return nullptr;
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

