#include "clip/clip_spool.hpp"
#include "common/safe_parent.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace edge::clip {

    namespace {
        constexpr const char* kHdr = ".hdr";

        std::uint64_t nowMs() {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        }

        // ".ts" = 카메라 연속 녹화 조각(MPEG-TS). fMP4 조각은 ".mp4".
        bool validExt(const std::string& e) { return e == ".mp4" || e == ".h264" || e == ".ts"; }

        // 파일명에 쓸 수 있는 문자만 남긴다(event_id 는 보통 [A-Za-z0-9_-] 지만 방어적으로).
        std::string safe(const std::string& s) {
            std::string o;
            o.reserve(s.size());
            for (char c : s) o += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') ? c : '_';
            return o;
        }

        // <wall_ms 13자리>_<event_id> — 사전순 = 시간순 (13자리 = 2286년까지)
        std::string makeName(std::int64_t wall_ms, const std::string& event_id) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%013lld", static_cast<long long>(std::max<std::int64_t>(0, wall_ms)));
            return std::string(buf) + "_" + safe(event_id);
        }

        bool parseName(const std::string& name, std::int64_t& wall_ms, std::string& event_id) {
            if (name.size() < 15 || name[13] != '_') return false;
            for (int i = 0; i < 13; ++i) if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
            wall_ms = std::stoll(name.substr(0, 13));
            event_id = name.substr(14);
            return true;
        }

        // 쓰기 + (선택) fsync. 실패 시 errno 를 남기고 false.
        // 권한 0600: 클립·메타 = 가족 영상. open mode 는 umask 에 깎이고 이미 있던 파일(O_TRUNC)에는 안 먹으므로 fchmod 로 확정.
        bool writeAll(const std::string& path, const std::string& data, bool do_fsync) {
            const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
            if (fd < 0) return false;
            if (::fchmod(fd, 0600) != 0) { const int e = errno; ::close(fd); errno = e; return false; }
            // vfat/exfat 등은 mode 변경을 조용히 무시한다(마운트 옵션 fmask 가 정함) → 실제 권한을 다시 본다
            struct stat fst{};
            if (::fstat(fd, &fst) != 0 || (fst.st_mode & 077) != 0) { ::close(fd); errno = EPERM; return false; }
            const char* p = data.data();
            std::size_t left = data.size();
            while (left > 0) {
                const ssize_t n = ::write(fd, p, left);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    const int e = errno; ::close(fd); errno = e; return false;
                }
                p += n;
                left -= static_cast<std::size_t>(n);
            }
            if (do_fsync && ::fsync(fd) != 0) { const int e = errno; ::close(fd); errno = e; return false; }
            return ::close(fd) == 0;
        }

        // rename 결과(디렉터리 엔트리)를 디스크에 고정. 없으면 정전 시 rename 이 사라질 수 있다.
        bool fsyncDir(const std::string& dir) {
            const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (fd < 0) return false;
            const bool ok = ::fsync(fd) == 0;
            ::close(fd);
            return ok;
        }

        bool readAll(const std::string& path, std::string& out) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) return false;
            struct stat st {};
            if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
            out.resize(static_cast<std::size_t>(st.st_size));
            std::size_t got = 0;
            while (got < out.size()) {
                const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { ::close(fd); return false; }
                got += static_cast<std::size_t>(n);
            }
            ::close(fd);
            return true;
        }

        void unlinkQuiet(const std::string& p) { ::unlink(p.c_str()); }

        // 내 소유 디렉터리인지 보고 group/other 권한을 지운다(0700). follow = 심볼릭 링크를 따라감(root 만:
        // 사용자가 정한 경로라 외장 디스크 링크 등 허용, 대신 그 끝이 내 소유여야 함). 하위 디렉터리는 링크 거부 —
        // 남이 바꿔 둔 링크로 클립이 다른 곳에 쓰이지 않게. 남의 소유·링크·디렉터리 아님 → false(+errno).
        // quiet = 방금 만든 디렉터리(umask 로 0755 등이 된 것)라 좁혀도 경고하지 않음 — 이미 있던 열린 디렉터리만 warn.
        // 거부 사유는 why 에 담는다(로그는 호출자가 상태가 바뀔 때만 — 디스크 재시도마다 같은 error 를 찍지 않게).
        bool privateDir(const std::string& d, bool follow, bool quiet, std::string& why) {
            struct stat st{};
            if ((follow ? ::stat(d.c_str(), &st) : ::lstat(d.c_str(), &st)) != 0) return false;
            if (!S_ISDIR(st.st_mode)) {
                why = d + " is not a directory" + (follow ? "" : " (symlink?)");
                errno = ENOTDIR;
                return false;
            }
            if (st.st_uid != ::geteuid()) {
                why = d + " is owned by uid " + std::to_string(st.st_uid) + " (not " + std::to_string(::geteuid()) + ")";
                errno = EPERM;
                return false;
            }
            if ((st.st_mode & 077) != 0) {
                if (::chmod(d.c_str(), 0700) != 0) return false;
                // 다시 확인: vfat/exfat 같은 파일시스템은 chmod 를 성공으로 돌려주고 무시한다 → 남이 읽을 수 있는 채로 남음
                struct stat again{};
                if ((follow ? ::stat(d.c_str(), &again) : ::lstat(d.c_str(), &again)) != 0) return false;
                if ((again.st_mode & 077) != 0) {
                    char mode[8];
                    std::snprintf(mode, sizeof(mode), "%o", static_cast<unsigned>(again.st_mode & 0777));
                    why = d + " stays mode " + mode + " after chmod 0700 (filesystem ignores permissions, e.g. "
                          "vfat/exfat); mount it with uid=<this user>,dmask=077,fmask=177 or choose a Linux filesystem";
                    errno = EPERM;
                    return false;
                }
                if (!quiet) spdlog::warn("clip spool: {} was mode {:o} -> 0700 (clips are private video)", d, st.st_mode & 0777);
            }
            return true;
        }
    }

    ClipSpool::ClipSpool(Params p) : p_(std::move(p)) {
        if (!p_.root.empty()) {
            tmp_ = p_.root + "/tmp";
            pending_ = p_.root + "/pending";
            dead_ = p_.root + "/dead";
        }
        std::lock_guard<std::mutex> lk(m_);
        if (p_.root.empty()) {
            spdlog::warn("clip spool: no directory configured -> memory only ({} clips)", p_.memory_cap);
            return;
        }
        if (ensureDirs()) {
            disk_ok_ = true;
            recover();
            spdlog::info("clip spool: {} ready (recovered pending={} / {:.1f} MB, removed_partial={}, dead={}, "
                         "max={:.1f} GB, min_free={:.1f} GB)",
                         p_.root, pending_idx_.size(), st_.pending_bytes / 1e6, st_.removed_partial, st_.dead,
                         p_.max_bytes / 1073741824.0, p_.min_free_bytes / 1073741824.0);
        } else {
            disk_retry_at_ms_ = nowMs() + p_.retry_disk_ms;
            spdlog::warn("clip spool: cannot use {} ({}) -> memory until disk is usable", p_.root, std::strerror(errno));
        }
    }

    bool ClipSpool::ensureDirs() {
        std::string why;
        const bool ok = ensureDirsOnce(why);
        const int saved = errno;
        // 거부 사유(남의 소유·권한 무시 파일시스템 등)는 처음 생겼을 때·바뀌었을 때 1회만 error. 재시도마다(retry_disk_ms)
        // 같은 줄이 쌓이지 않게 하고, 다시 쓸 수 있게 되면 잊는다(다음에 같은 사유가 생기면 다시 알림).
        if (ok) { last_disk_why_.clear(); return true; }
        if (!why.empty() && why != last_disk_why_) spdlog::error("clip spool: {} -> disk not used", why);
        last_disk_why_ = why;
        errno = saved ? saved : EIO;
        return false;
    }

    bool ClipSpool::ensureDirsOnce(std::string& why) {
        std::error_code ec;
        // root 의 부모를 먼저 본다(mux 임시 디렉터리와 같은 규칙): root 를 확인한 뒤에도 하위는 경로로 다시 연다.
        // 부모가 남에게 sticky 없이 쓰기 가능하면 그 사이에 root 를 바꿔치기할 수 있다(TOCTOU). root 를 만들거나
        // chmod 하기 전에 본다 — 열린 부모에서 바꿔 둔 링크를 따라 다른 내 디렉터리를 좁히지 않게.
        // 부모가 없으면 만든다(기본 data/clip_spool 의 data/ — umask 대로 만들어지고 규칙이 그대로 적용된다).
        const fs::path parent = rootParent();
        fs::create_directories(parent, ec);
        if (ec) { errno = ec.value(); return false; }
        if (!trustedDirParent(parent, why)) return false;
        // root 먼저: 하위를 만들기 전에 root 소유·권한을 확인(0700) — 하위가 잠깐이라도 열린 부모 아래 생기지 않게
        for (const auto* d : {&p_.root, &tmp_, &pending_, &dead_}) {
            const bool created = fs::create_directories(*d, ec);
            if (ec) { errno = ec.value(); return false; }
            if (!privateDir(*d, d == &p_.root, created, why)) return false;
            // root 가 링크면(root 만 허용) 실제 대상의 부모도 같은 규칙으로 본다
            if (d == &p_.root) {
                std::error_code e1, e2;
                const fs::path real = fs::canonical(p_.root, e1);
                const fs::path lexical_parent = fs::canonical(parent, e2);
                if (!e1 && real.has_parent_path() && (e2 || real.parent_path() != lexical_parent) &&
                    !trustedDirParent(real.parent_path(), why))
                    return false;
            }
        }
        // 실제로 쓸 수 있는지(읽기 전용 마운트 등)는 작은 파일로 확인. 실패해도 파일은 생겼을 수 있다(fchmod/fstat
        // 거부·write 실패) → 성공·실패 모두 지운다(남기면 다음 recover 가 tmp 잔여로 세는 것 외에 이득이 없음).
        const std::string probe = tmp_ + "/.probe";
        const bool wrote = writeAll(probe, "", false);
        const int e = errno;
        unlinkQuiet(probe);
        if (!wrote) {   // EPERM = 0600 이 안 먹는 파일시스템(디렉터리 검사를 통과한 경우: fmask 만 열림)
            if (e == EPERM)
                why = "files under " + p_.root + " cannot be made 0600 (filesystem ignores permissions); mount with fmask=177";
            errno = e;
            return false;
        }
        return true;
    }

    fs::path ClipSpool::rootParent() const {
        // 절대 경로로 바꾼 뒤 끝의 '/' 를 떼고 부모를 구한다. 상대 경로는 실행 디렉터리 기준 — "." 이나 "spool" 도
        // 실제 부모 디렉터리가 나온다(lexical 처리라 ".." 는 링크와 다르게 접힐 수 있음 → 링크 대상 부모는 따로 본다).
        std::error_code ec;
        fs::path root = fs::absolute(p_.root, ec).lexically_normal();
        if (ec) root = fs::path(p_.root).lexically_normal();
        if (!root.has_filename() && root.has_parent_path() && root != root.root_path()) root = root.parent_path();
        fs::path parent = root.parent_path();
        if (parent.empty()) parent = ".";
        return parent;
    }

    bool ClipSpool::trustedDirParent(const fs::path& parent, std::string& why) const {
        struct stat ps{};
        if (::stat(parent.c_str(), &ps) != 0) {   // 링크는 따라감: 사용자가 고른 경로(외장 디스크 링크 등)
            const int e = errno;
            why = "cannot stat spool parent " + parent.string() + ": " + std::strerror(e);
            errno = e;
            return false;
        }
        if (!edge::common::trustedParent(ps, ::geteuid(), ::getegid())) {
            why = "spool parent " + parent.string() + " is not safe (want a directory owned by this user or root, "
                  "with the sticky bit or without other write / group write only for this user's group)";
            errno = EPERM;
            return false;
        }
        return true;
    }

    void ClipSpool::recover() {
        std::error_code ec;
        // 1) tmp/ = 쓰다 만 것 → 전부 삭제
        for (const auto& de : fs::directory_iterator(tmp_, ec)) {
            fs::remove(de.path(), ec);
            ++st_.removed_partial;
        }
        // 0600 이전 버전이 남긴 파일(0644)은 권한만 좁힌다 — 지우지 않음(아직 안 보낸 클립 보존)
        int narrowed = 0;
        for (const auto* d : {&pending_, &dead_})
            for (const auto& de : fs::directory_iterator(*d, ec)) {
                struct stat st{};
                if (::lstat(de.path().c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 077) != 0 &&
                    st.st_uid == ::geteuid() && ::chmod(de.path().c_str(), 0600) == 0)
                    ++narrowed;
            }
        if (narrowed) spdlog::info("clip spool: {} existing file(s) narrowed to 0600", narrowed);
        // 2) pending/: .hdr 있는 것만 완성. payload 만 있으면 반쪽 commit → 삭제
        std::map<std::string, std::string> payloads;   // stem → ext
        std::vector<std::string> hdrs;
        for (const auto& de : fs::directory_iterator(pending_, ec)) {
            const std::string fn = de.path().filename().string();
            const std::string ext = de.path().extension().string();
            const std::string stem = de.path().stem().string();
            if (ext == kHdr) hdrs.push_back(stem);
            else if (validExt(ext)) payloads[stem] = ext;
            else { fs::remove(de.path(), ec); ++st_.removed_partial; }
        }
        pending_idx_.clear();
        st_.pending_bytes = 0;
        for (const auto& stem : hdrs) {
            auto it = payloads.find(stem);
            Entry e;
            if (it == payloads.end() || !parseName(stem, e.wall_ms, e.event_id)) {
                unlinkQuiet(pending_ + "/" + stem + kHdr);   // payload 없는 hdr(비정상) 또는 이름 깨짐
                if (it != payloads.end()) { unlinkQuiet(pending_ + "/" + stem + it->second); payloads.erase(it); }
                ++st_.removed_partial;
                continue;
            }
            e.ext = it->second;
            e.bytes = fs::file_size(pending_ + "/" + stem + e.ext, ec) + fs::file_size(pending_ + "/" + stem + kHdr, ec);
            payloads.erase(it);
            st_.pending_bytes += e.bytes;
            pending_idx_[stem] = e;
            ++st_.recovered;
        }
        for (const auto& [stem, ext] : payloads) {      // .hdr 없는 payload
            unlinkQuiet(pending_ + "/" + stem + ext);
            ++st_.removed_partial;
        }
        // 이전 실행이 남긴 것은 fresh 가 아니라 backlog (오래된 순으로 나중에)
        fresh_.erase(std::remove_if(fresh_.begin(), fresh_.end(),
                                    [&](const std::string& n) { return !pending_idx_.count(n); }), fresh_.end());
        st_.dead = 0;
        for (const auto& de : fs::directory_iterator(dead_, ec))
            if (de.path().extension() == kHdr) ++st_.dead;
    }

    bool ClipSpool::diskUsable(std::uint64_t now) {
        if (p_.root.empty()) return false;
        if (disk_ok_) return true;
        if (now < disk_retry_at_ms_) return false;
        if (ensureDirs()) {
            disk_ok_ = true;
            recover();   // 디스크가 없던 사이의 상태를 디스크 기준으로 다시 맞춘다
            spdlog::info("clip spool: disk usable again ({} pending, {} in memory)", pending_idx_.size(), memory_.size());
            return true;
        }
        disk_retry_at_ms_ = now + p_.retry_disk_ms;
        return false;
    }

    std::uint64_t ClipSpool::freeBytes() const {
        if (p_.free_bytes) return p_.free_bytes(p_.root);
        struct statvfs v {};
        if (::statvfs(p_.root.c_str(), &v) != 0) return 0;
        return static_cast<std::uint64_t>(v.f_bavail) * v.f_frsize;
    }

    void ClipSpool::removePending(const std::string& name, const Entry& e) {
        // .hdr 먼저 지운다 = 먼저 "미완성" 으로 만든다. 순서는 정합성에 필수는 아니다 — 사이에서 죽어
        // 어느 쪽이 남든 재시작 복구가 짝 없는 파일을 지운다. hdr 먼저면 남는 게 "반쪽 commit" 과 같은
        // 형태(payload 만)라 복구 경로가 하나로 모인다.
        unlinkQuiet(pending_ + "/" + name + kHdr);
        unlinkQuiet(pending_ + "/" + name + e.ext);
        st_.pending_bytes -= std::min(st_.pending_bytes, e.bytes);
    }

    bool ClipSpool::makeRoom(std::uint64_t need) {
        if (need > p_.max_bytes) return false;
        for (;;) {
            const bool over_cap = st_.pending_bytes + need > p_.max_bytes;
            const std::uint64_t free = freeBytes();
            const bool low_disk = free < need + p_.min_free_bytes;
            if (!over_cap && !low_disk) return true;
            // 가장 오래된 것(전송 중 제외)부터
            auto victim = pending_idx_.end();
            for (auto it = pending_idx_.begin(); it != pending_idx_.end(); ++it)
                if (it->first != inflight_) { victim = it; break; }
            if (victim == pending_idx_.end()) return false;
            spdlog::warn("clip spool: {} -> evicting oldest {} ({:.1f} MB pending, {:.1f} GB free)",
                         over_cap ? "over max_bytes" : "low disk", victim->first,
                         st_.pending_bytes / 1e6, free / 1073741824.0);
            removePending(victim->first, victim->second);
            fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), victim->first), fresh_.end());
            pending_idx_.erase(victim);
            ++st_.evicted;
        }
    }

    bool ClipSpool::writeCommitted(const std::string& name, const std::string& ext,
                                   const std::string& meta, const std::string& payload) {
        const std::string tp = tmp_ + "/" + name + ext, th = tmp_ + "/" + name + kHdr;
        const std::string pp = pending_ + "/" + name + ext, ph = pending_ + "/" + name + kHdr;
        if (!writeAll(tp, payload, p_.fsync) || !writeAll(th, meta, p_.fsync)) {
            const int e = errno; unlinkQuiet(tp); unlinkQuiet(th); errno = e;
            return false;
        }
        // commit 순서: payload → hdr. hdr rename 이 성공해야 "완성".
        if (::rename(tp.c_str(), pp.c_str()) != 0) {
            const int e = errno; unlinkQuiet(tp); unlinkQuiet(th); errno = e;
            return false;
        }
        if (::rename(th.c_str(), ph.c_str()) != 0) {
            const int e = errno; unlinkQuiet(th); unlinkQuiet(pp); errno = e;
            return false;
        }
        if (p_.fsync) fsyncDir(pending_);
        return true;
    }

    ClipSpool::PutResult ClipSpool::put(const std::string& event_id, std::int64_t event_wall_ms,
                                        const std::string& ext, std::string meta, std::string payload) {
        std::lock_guard<std::mutex> lk(m_);
        const std::string name = makeName(event_wall_ms, event_id);
        const std::string e = validExt(ext) ? ext : ".mp4";
        const std::uint64_t need = meta.size() + payload.size();

        if (diskUsable(nowMs())) {
            if (makeRoom(need)) {
                // 같은 이름 재기록(같은 이벤트의 클립을 다시 넣음) = 덮어쓰기
                if (auto old = pending_idx_.find(name); old != pending_idx_.end()) {
                    st_.pending_bytes -= std::min(st_.pending_bytes, old->second.bytes);
                    if (old->second.ext != e) unlinkQuiet(pending_ + "/" + name + old->second.ext);
                    pending_idx_.erase(old);
                    fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), name), fresh_.end());
                }
                if (writeCommitted(name, e, meta, payload)) {
                    Entry en;
                    en.ext = e;
                    en.bytes = need;
                    en.wall_ms = event_wall_ms;
                    en.event_id = event_id;
                    pending_idx_[name] = en;
                    fresh_.push_back(name);
                    st_.pending_bytes += need;
                    ++st_.put_disk;
                    return PutResult::Disk;
                }
                disk_ok_ = false;
                disk_retry_at_ms_ = nowMs() + p_.retry_disk_ms;
                spdlog::warn("clip spool: write failed ({}) -> memory, retry disk in {} ms",
                             std::strerror(errno), p_.retry_disk_ms);
            } else {
                spdlog::warn("clip spool: no room for {} ({:.1f} MB) even after eviction -> memory",
                             name, need / 1e6);
            }
        }

        if (memory_.size() >= p_.memory_cap) {
            spdlog::warn("clip spool: memory full ({}) -> dropping oldest {}", p_.memory_cap, memory_.front().name);
            memory_.pop_front();
            ++st_.dropped;
        }
        Item it;
        it.name = name;
        it.event_id = event_id;
        it.wall_ms = event_wall_ms;
        it.ext = e;
        it.meta = std::move(meta);
        it.payload = std::move(payload);
        it.in_memory = true;
        memory_.push_back(std::move(it));
        ++st_.put_memory;
        return PutResult::Memory;
    }

    std::optional<ClipSpool::Item> ClipSpool::next() {
        std::lock_guard<std::mutex> lk(m_);
        for (;;) {
            std::string name;
            if (p_.fifo && !pending_idx_.empty()) {
                name = pending_idx_.begin()->first;   // FIFO: 언제나 가장 오래된 것(이름순 = 시간순)
            } else if (!p_.fifo && !fresh_.empty()) {
                name = fresh_.back();
            } else if (!memory_.empty()) {
                inflight_ = memory_.front().name;
                return memory_.front();   // 복사 — done 전까지 메모리에 남겨 둔다
            } else if (!pending_idx_.empty()) {
                name = pending_idx_.begin()->first;
            } else {
                return std::nullopt;
            }
            auto it = pending_idx_.find(name);
            if (it == pending_idx_.end()) {   // 퇴출 등으로 사라짐
                fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), name), fresh_.end());
                continue;
            }
            Item item;
            item.name = name;
            item.event_id = it->second.event_id;
            item.wall_ms = it->second.wall_ms;
            item.ext = it->second.ext;
            if (!readAll(pending_ + "/" + name + item.ext, item.payload) ||
                !readAll(pending_ + "/" + name + kHdr, item.meta)) {
                spdlog::warn("clip spool: cannot read {} ({}) -> discarding", name, std::strerror(errno));
                removePending(name, it->second);
                fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), name), fresh_.end());
                pending_idx_.erase(it);
                ++st_.read_failed;
                continue;
            }
            inflight_ = name;
            return item;
        }
    }

    void ClipSpool::done(const Item& item) {
        std::lock_guard<std::mutex> lk(m_);
        if (item.in_memory) {
            auto it = std::find_if(memory_.begin(), memory_.end(), [&](const Item& m) { return m.name == item.name; });
            if (it != memory_.end()) memory_.erase(it);
        } else if (auto it = pending_idx_.find(item.name); it != pending_idx_.end()) {
            removePending(item.name, it->second);
            pending_idx_.erase(it);
            fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), item.name), fresh_.end());
        }
        ++st_.done;
        inflight_.clear();
    }

    void ClipSpool::retry(const Item& item) {
        std::lock_guard<std::mutex> lk(m_);
        // 한 번 실패한 디스크 항목은 fresh 에서 빠져 backlog(오래된 순) 로 — 다음 새 클립이 먼저 나간다
        if (!item.in_memory)
            fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), item.name), fresh_.end());
        inflight_.clear();
    }

    void ClipSpool::trimDead() {
        std::error_code ec;
        std::vector<std::string> stems;
        for (const auto& de : fs::directory_iterator(dead_, ec))
            if (de.path().extension() == kHdr) stems.push_back(de.path().stem().string());
        std::sort(stems.begin(), stems.end());
        while (stems.size() > p_.max_dead) {
            const std::string& s = stems.front();
            unlinkQuiet(dead_ + "/" + s + kHdr);
            unlinkQuiet(dead_ + "/" + s + ".mp4");
            unlinkQuiet(dead_ + "/" + s + ".h264");
            unlinkQuiet(dead_ + "/" + s + ".ts");
            stems.erase(stems.begin());
        }
        st_.dead = stems.size();
    }

    void ClipSpool::dead(const Item& item) {
        std::lock_guard<std::mutex> lk(m_);
        inflight_.clear();
        ++st_.dead_lettered;
        if (item.in_memory) {
            auto it = std::find_if(memory_.begin(), memory_.end(), [&](const Item& m) { return m.name == item.name; });
            if (it != memory_.end()) memory_.erase(it);
            if (!diskUsable(nowMs())) {
                spdlog::warn("clip spool: dead-letter {} dropped (no disk)", item.name);
                return;
            }
            const std::string tp = tmp_ + "/" + item.name + item.ext, th = tmp_ + "/" + item.name + kHdr;
            if (writeAll(tp, item.payload, p_.fsync) && writeAll(th, item.meta, p_.fsync) &&
                ::rename(tp.c_str(), (dead_ + "/" + item.name + item.ext).c_str()) == 0 &&
                ::rename(th.c_str(), (dead_ + "/" + item.name + kHdr).c_str()) == 0) {
                trimDead();
            } else {
                unlinkQuiet(tp); unlinkQuiet(th);
            }
            return;
        }
        auto it = pending_idx_.find(item.name);
        if (it == pending_idx_.end()) return;
        // pending → dead: payload 먼저, hdr 나중(dead 쪽도 hdr = 완성 표시)
        const bool ok =
            ::rename((pending_ + "/" + item.name + it->second.ext).c_str(), (dead_ + "/" + item.name + it->second.ext).c_str()) == 0 &&
            ::rename((pending_ + "/" + item.name + kHdr).c_str(), (dead_ + "/" + item.name + kHdr).c_str()) == 0;
        if (!ok) removePending(item.name, it->second);   // 옮기지 못하면 지운다(재시도해도 같은 결과)
        else st_.pending_bytes -= std::min(st_.pending_bytes, it->second.bytes);
        fresh_.erase(std::remove(fresh_.begin(), fresh_.end(), item.name), fresh_.end());
        pending_idx_.erase(it);
        if (ok) trimDead();
    }

    std::size_t ClipSpool::persistMemory() {
        std::lock_guard<std::mutex> lk(m_);
        if (memory_.empty()) return 0;
        disk_retry_at_ms_ = 0;   // 종료 시엔 대기 없이 한 번 더 시도
        if (!diskUsable(nowMs())) {
            spdlog::warn("clip spool: {} clip(s) in memory lost at shutdown (no disk)", memory_.size());
            return 0;
        }
        std::size_t n = 0;
        while (!memory_.empty()) {
            Item& it = memory_.front();
            const std::uint64_t need = it.meta.size() + it.payload.size();
            if (!makeRoom(need) || !writeCommitted(it.name, it.ext, it.meta, it.payload)) break;
            Entry en;
            en.ext = it.ext;
            en.bytes = need;
            en.wall_ms = it.wall_ms;
            en.event_id = it.event_id;
            pending_idx_[it.name] = en;
            st_.pending_bytes += need;
            memory_.pop_front();
            ++n;
        }
        if (!memory_.empty())
            spdlog::warn("clip spool: {} clip(s) in memory lost at shutdown", memory_.size());
        return n;
    }

    ClipSpool::Stats ClipSpool::stats() const {
        std::lock_guard<std::mutex> lk(m_);
        Stats s = st_;
        s.pending = pending_idx_.size();
        s.fresh = fresh_.size();
        s.memory = memory_.size();
        s.disk_ok = disk_ok_;
        return s;
    }

}