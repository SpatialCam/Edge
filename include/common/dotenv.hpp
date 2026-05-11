#pragma once
#include <string>

namespace edge::common {

void load_dotenv(const std::string& path = "../.env");

} // namespace edge::common