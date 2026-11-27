#include "identity/unknown_id_sequence.hpp"
#include "common/durable_file.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace edge::identity {
    namespace {
        constexpr const char* kHeader = "spatialcam-unknown-seq v1";
        constexpr std::size_t kMaxFileBytes = 4096;   // 정상 파일은 한 줄(수십 바이트)

        std::uint32_t crc32(const std::string& s) {
            std::uint32_t c = 0xFFFFFFFFu;
            for (const unsigned char b : s) {
                c ^= b;
                for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
            return ~c;
        }

        std::string body(int next) { return std::string(kHeader) + " next=" + std::to_string(next); }

        std::string errnoText(const char* what) { return std::string(what) + ": " + std::strerror(errno); }
    }

    FileUnknownIdSequence::FileUnknownIdSequence(Params params) : params_(std::move(params)) {
        params_.lease = std::clamp(params_.lease, 1, 1024);
        params_.corrupt_jump = std::clamp(params_.corrupt_jump, 1, kMaxSeq);   // next_ + jump 오버플로 방지
    }

    std::string FileUnknownIdSequence::format(int next) {
        char crc[16];
        std::snprintf(crc, sizeof(crc), "%08x", crc32(body(next)));
        return body(next) + " crc=" + crc + "\n";
    }

    bool FileUnknownIdSequence::parse(const std::string& text, int& next, std::string* error) {
        auto fail = [&](const std::string& why) {
            if (error) *error = why;
            return false;
        };
        std::string line = text.substr(0, text.find('\n'));
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string head = std::string(kHeader) + " next=";
        if (line.compare(0, head.size(), head) != 0) return fail("bad header");
        const auto crc_pos = line.find(" crc=");
        if (crc_pos == std::string::npos) return fail("missing crc");
        const std::string num = line.substr(head.size(), crc_pos - head.size());
        if (num.empty() || num.size() > 9 || num.find_first_not_of("0123456789") != std::string::npos)
            return fail("bad number '" + num + "'");
        const int value = std::stoi(num);
        if (value > kMaxSeq) return fail("number out of range");
        const std::string crc_txt = line.substr(crc_pos + 5);
        char want[16];
        std::snprintf(want, sizeof(want), "%08x", crc32(body(value)));
        if (crc_txt != want) return fail("crc mismatch");
        next = value;
        return true;
    }

    FileUnknownIdSequence::LoadResult FileUnknownIdSequence::load() {
        LoadResult r;
        loaded_ = true;
        // 저장 도중 죽어 남은 tmp: rename 전이라 확정되지 않은 값 → 버린다 (본 파일이 기준)
        const std::string tmp = params_.path + ".tmp";
        if (std::remove(tmp.c_str()) == 0) r.removed_tmp = true;

        auto corrupt = [&](const std::string& why) {
            corrupt_ = true;
            r.state = LoadState::Corrupt;
            r.error = why;
            return r;
        };

        // 없을 때(ENOENT)만 새 파일. 권한·입출력 오류나 디렉터리는 "값을 모름" = 깨진 파일과 같은 경로
        struct stat st{};
        if (::stat(params_.path.c_str(), &st) != 0) {
            if (errno == ENOENT) return r;   // NewFile
            return corrupt(errnoText("stat"));
        }
        if (!S_ISREG(st.st_mode)) return corrupt("not a regular file");
        const int fd = ::open(params_.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return corrupt(errnoText("open"));
        std::string text;
        char buf[512];
        for (;;) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                const std::string why = errnoText("read");
                ::close(fd);
                return corrupt(why);
            }
            if (n == 0) break;
            text.append(buf, static_cast<std::size_t>(n));
            if (text.size() > kMaxFileBytes) break;   // 쓰레기 파일 — 아래 parse 가 거부
        }
        ::close(fd);

        int value = 0;
        std::string err;
        if (!parse(text, value, &err)) return corrupt(err);
        r.state = LoadState::Loaded;
        r.next = value;
        // 파일의 H 미만은 이미 발급됐을 수 있다 → H 부터. reserved_ 도 H (아직 이번 세션 예약 없음)
        next_ = std::max(next_, value);
        reserved_ = next_;
        return r;
    }

    void FileUnknownIdSequence::raiseTo(int min_next) {
        next_ = std::max(next_, std::min(min_next, kMaxSeq));
        // reserved_ 는 그대로: next_ 가 넘어서면 다음 발급 전에 새 블록을 예약한다
    }

    bool FileUnknownIdSequence::start() {
        if (!loaded_) load();   // 기존 파일을 무시하고 0 부터 덮어쓰지 않게
        started_ = true;
        if (corrupt_) {
            const int from = next_;
            next_ = std::min(next_ + params_.corrupt_jump, kMaxSeq);
            spdlog::error("unknown seq: {} was corrupt/unreadable -> skipping ahead {} -> {} to avoid reusing ids",
                          params_.path, from, next_);
            corrupt_ = false;
        }
        return reserveBlock();   // 첫 블록 확정 (깨진 파일이었으면 이것이 즉시 재기록)
    }

    bool FileUnknownIdSequence::commit() {
        const WriteOutcome w = write(next_, "commit");
        // 파일이 next_ 로 바뀌었으면(내구성 여부와 무관) 예약도 내린다: 그대로 두면 [next_, reserved_) 를
        // 디스크 근거 없이 발급하게 된다. 실패(파일 그대로 = 더 큰 H)면 기존 예약이 유효하다.
        if (w != WriteOutcome::Failed) reserved_ = next_;
        return w == WriteOutcome::Durable;
    }

    int FileUnknownIdSequence::next() {
        if (!started_) start();                 // start() 를 부르지 않은 사용(테스트 등)도 안전하게
        if (next_ >= kMaxSeq) {
            if (!exhausted_logged_) {
                spdlog::error("unknown seq: reached the limit {} -> no new unknown ids (Unknown profiles "
                              "are not created); delete {} and the gallery to start over", kMaxSeq, params_.path);
                exhausted_logged_ = true;
            }
            return -1;
        }
        if (next_ >= reserved_) reserveBlock(); // 예약을 다 썼으면 먼저 확정
        return next_++;
    }

    bool FileUnknownIdSequence::reserveBlock() {
        const int target = std::min(next_ + params_.lease, kMaxSeq);
        const WriteOutcome w = write(target, "reserve");
        // 실패해도 발급 범위는 넓힌다: 프로세스 안 단조성은 유지하고, 경고는 블록마다 한 번 (계약 참고)
        reserved_ = std::max(reserved_, target);
        return w == WriteOutcome::Durable;
    }

    FileUnknownIdSequence::WriteOutcome FileUnknownIdSequence::write(int value, const char* why) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        const common::DurableWrite w = common::writeFileDurably(params_.path, format(value), &err);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        stats_.last_write_ms = ms;
        stats_.max_write_ms = std::max(stats_.max_write_ms, ms);
        stats_.total_write_ms += ms;
        switch (w) {
        case common::DurableWrite::Durable:
            ++stats_.writes;
            spdlog::info("unknown seq: {} next={} ({:.2f} ms, issuing from {})", why, value, ms, next_);
            return WriteOutcome::Durable;
        case common::DurableWrite::ReplacedNotSynced:
            ++stats_.write_failures;
            spdlog::warn("unknown seq: {} next={} written but not durable ({}) -> a power cut may restore the "
                         "previous value and ids may be REUSED", why, value, err);
            return WriteOutcome::NotDurable;
        case common::DurableWrite::Failed:
        default:
            ++stats_.write_failures;
            spdlog::warn("unknown seq: {} write failed ({}) -> ids keep increasing in this process, "
                         "but may be REUSED after a restart", why, err);
            return WriteOutcome::Failed;
        }
    }

}
