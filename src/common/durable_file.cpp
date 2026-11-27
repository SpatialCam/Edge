#include "common/durable_file.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

namespace edge::common {
    namespace {
        std::string errnoText(const char* what, const std::string& path) {
            return std::string(what) + " " + path + ": " + std::strerror(errno);
        }

        std::string parentDir(const std::string& path) {
            const auto slash = path.find_last_of('/');
            if (slash == std::string::npos) return ".";
            if (slash == 0) return "/";
            return path.substr(0, slash);
        }

        bool fsyncPath(const std::string& path, int flags, std::string* error) {
            const int fd = ::open(path.c_str(), flags);
            if (fd < 0) {
                if (error) *error = errnoText("open", path);
                return false;
            }
            const bool ok = ::fsync(fd) == 0;
            if (!ok && error) *error = errnoText("fsync", path);
            ::close(fd);
            return ok;
        }

        bool renameAndSyncDir(const std::string& tmp, const std::string& path, std::string* error) {
            if (std::rename(tmp.c_str(), path.c_str()) != 0) {
                if (error) *error = errnoText("rename", tmp + " -> " + path);
                std::remove(tmp.c_str());
                return false;
            }
            // rename 은 이미 일어났다. 디렉터리 fsync 실패는 "전원 차단 시 이전 파일로 돌아갈 수 있음"이지
            // 데이터 손상이 아니다 → 실패로 보고만 하고 파일은 그대로 둔다.
            return fsyncPath(parentDir(path), O_RDONLY | O_DIRECTORY, error);
        }
    }

    bool writeFileDurably(const std::string& path, const std::string& content, std::string* error) {
        const std::string tmp = path + ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            if (error) *error = errnoText("open", tmp);
            return false;
        }
        const char* p = content.data();
        std::size_t left = content.size();
        while (left > 0) {
            const ssize_t n = ::write(fd, p, left);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (error) *error = errnoText("write", tmp);
                ::close(fd);
                std::remove(tmp.c_str());
                return false;
            }
            p += n;
            left -= static_cast<std::size_t>(n);
        }
        if (::fsync(fd) != 0) {
            if (error) *error = errnoText("fsync", tmp);
            ::close(fd);
            std::remove(tmp.c_str());
            return false;
        }
        if (::close(fd) != 0) {
            if (error) *error = errnoText("close", tmp);
            std::remove(tmp.c_str());
            return false;
        }
        return renameAndSyncDir(tmp, path, error);
    }

    bool commitTmpDurably(const std::string& tmp, const std::string& path, std::string* error) {
        if (!fsyncPath(tmp, O_RDONLY, error)) {
            std::remove(tmp.c_str());
            return false;
        }
        return renameAndSyncDir(tmp, path, error);
    }

}
