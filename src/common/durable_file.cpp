#include "common/durable_file.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>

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
            const int fd = ::open(path.c_str(), flags | O_CLOEXEC);
            if (fd < 0) {
                if (error) *error = errnoText("open", path);
                return false;
            }
            const bool ok = ::fsync(fd) == 0;
            if (!ok && error) *error = errnoText("fsync", path);
            ::close(fd);
            return ok;
        }

        DurableWrite renameAndSyncDir(const std::string& tmp, const std::string& path, std::string* error) {
            if (std::rename(tmp.c_str(), path.c_str()) != 0) {
                if (error) *error = errnoText("rename", tmp + " -> " + path);
                std::remove(tmp.c_str());
                return DurableWrite::Failed;
            }
            // rename 은 이미 일어났다 → 실패로 되돌릴 수 없다. 디렉터리 fsync 실패는 "전원 차단 시 이전 내용으로
            // 돌아갈 수 있음"이라 Durable 과 구분해 알린다 (내용 손상은 아님).
            std::string dir_err;
            if (!fsyncPath(parentDir(path), O_RDONLY | O_DIRECTORY, &dir_err)) {
                if (error) *error = "replaced but directory not synced (" + dir_err + ")";
                return DurableWrite::ReplacedNotSynced;
            }
            return DurableWrite::Durable;
        }
    }

    DurableWrite writeFileDurably(const std::string& path, const std::string& content, std::string* error) {
        const std::string tmp = path + ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            if (error) *error = errnoText("open", tmp);
            return DurableWrite::Failed;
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
                return DurableWrite::Failed;
            }
            p += n;
            left -= static_cast<std::size_t>(n);
        }
        if (::fsync(fd) != 0) {
            if (error) *error = errnoText("fsync", tmp);
            ::close(fd);
            std::remove(tmp.c_str());
            return DurableWrite::Failed;
        }
        if (::close(fd) != 0) {
            if (error) *error = errnoText("close", tmp);
            std::remove(tmp.c_str());
            return DurableWrite::Failed;
        }
        return renameAndSyncDir(tmp, path, error);
    }

    DurableWrite commitTmpDurably(const std::string& tmp, const std::string& path, std::string* error) {
        if (!fsyncPath(tmp, O_RDONLY, error)) {
            std::remove(tmp.c_str());
            return DurableWrite::Failed;
        }
        return renameAndSyncDir(tmp, path, error);
    }

    bool samePath(const std::string& a, const std::string& b) {
        namespace fs = std::filesystem;
        std::error_code ea, eb;
        const fs::path pa = fs::weakly_canonical(fs::absolute(a, ea), ea);
        const fs::path pb = fs::weakly_canonical(fs::absolute(b, eb), eb);
        if (ea || eb) return a == b;   // 정규화 실패 시 문자열 비교로 후퇴
        return pa == pb;
    }

}
