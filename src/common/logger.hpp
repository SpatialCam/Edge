#pragma once
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <memory>
#include <vector>
#include <cstdlib>
#include <string>

namespace edge::common {

inline void init_logger() {
    // 콘솔 sink (색상)
    auto console = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    
    // 파일 sink (5MB x 3개 로테이션)
    auto file = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
        "logs/edge.log", 5 * 1024 * 1024, 3);
    
    // 두 sink 합친 logger
    std::vector<spdlog::sink_ptr> sinks{console, file};
    auto logger = std::make_shared<spdlog::logger>("main", sinks.begin(), sinks.end());
    
    // 패턴: [시간] [레벨] [스레드] 메시지
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [t%t] %v");
    
    // 레벨 (환경변수로 제어 가능)
    const char* level_env = std::getenv("LOG_LEVEL");
    std::string level = level_env ? level_env : "info";
    if      (level == "trace") logger->set_level(spdlog::level::trace);
    else if (level == "debug") logger->set_level(spdlog::level::debug);
    else if (level == "info")  logger->set_level(spdlog::level::info);
    else if (level == "warn")  logger->set_level(spdlog::level::warn);
    else if (level == "error") logger->set_level(spdlog::level::err);
    
    logger->flush_on(spdlog::level::warn);   // warn 이상은 즉시 flush
    
    spdlog::set_default_logger(logger);
    spdlog::info("logger initialized (level={})", level);
}

} // namespace edge::common