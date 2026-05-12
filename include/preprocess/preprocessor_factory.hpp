#pragma once

#include "i_preprocessor.hpp"
#include <memory>
#include <string>

namespace edge::preprocess {
    /**
     * 환경 설정에 따라 적절한 전처리 백엔드를 생성.
     *
     * 사용 예:
     *   auto pp = PreprocessorFactory::create("cpu");
     *   if (!pp) { ... }
     *   pp->init(cfg);
     *   pp->process(frame, output);
     *
     * 빌드 시 USE_CUDA / USE_VIC 옵션으로 활성화된 백엔드만 생성 가능.
     * 미지원 백엔드 요청 시 nullptr 반환 + 로그.
     */

    class PreprocessorFactory {
    public:
        /**
       * @param backend "cpu" | "cuda" | "vic" (대소문자 무관)
       * @return 백엔드가 빌드에 포함되어 있고 이름이 유효하면 인스턴스,
       *         아니면 nullptr.
       */

        static std::unique_ptr<IPreprocessor> create(const std::string& backend);
    };
}