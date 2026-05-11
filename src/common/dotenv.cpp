#include "common/dotenv.hpp"
#include <fstream>
#include <string>
#include <cstdlib>
#include <cctype>

namespace edge::common {

void load_dotenv(const std::string& path) {
    std::ifstream f(path);
    if (!f) return;
    std::string line;
    while (std::getline(f, line)) {
        auto h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;

        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        auto trim = [](std::string& s) {
            while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
            while (!s.empty() && std::isspace((unsigned char)s.back()))  s.pop_back();
        };
        trim(key); trim(val);
        if (key.empty()) continue;
        setenv(key.c_str(), val.c_str(), 0);
    }
}

} // namespace edge::common