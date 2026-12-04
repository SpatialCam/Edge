#include "identity/gallery_file.hpp"
#include "identity/in_memory_profile_gallery.hpp"
#include "identity/unknown_id.hpp"
#include "common/durable_file.hpp"

#include <opencv2/core/persistence.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <set>
#include <vector>

namespace edge::identity {
    namespace {
        constexpr const char* kFormat = "spatialcam-gallery";
        // v1: 프로필마다 sum 하나. v2: 프로필마다 subs: [ {observations, sum}, ... ] (멀티 프로토타입).
        // 저장은 하위 벡터가 2개 이상인 프로필이 있을 때만 v2 — 아니면 v1 그대로 써서 예전 엣지로 롤백해도 읽힌다.
        // (예전 엣지는 v2 를 "unsupported version" 으로 거부하고 빈 갤러리로 돌되 저장하지 않는다 → 파일은 안 덮어씀.)
        constexpr int kVersionSingle = 1;
        constexpr int kVersionMulti = 2;

        bool fileExists(const std::string& path) {
            if (FILE* f = std::fopen(path.c_str(), "rb")) {
                std::fclose(f);
                return true;
            }
            return false;
        }

        // 예전 형식 "unknown-12" -> 12, 아니면 -1 (새 무작위 id·이름 붙인 프로필은 -1).
        // 예전 카운터(next_unknown)를 보존하는 데만 쓴다 — 새 id 발급에는 쓰지 않음.
        // 형식 판별은 isLegacyUnknownId 한 곳(십진수 1~9자리)에 맡긴다 → 숫자로만 된 16자리 무작위 id 를
        // 옛 번호로 읽지 않는다. 9자리까지라 int 로 넘치지 않는다.
        // int64 를 문자열로 쓴 값 읽기(FileStorage 는 int64 가 없다). 없음·문자열 아님·깨진 값 = 0.
        std::int64_t readInt64(const cv::FileNode& n) {
            if (!n.isString()) return 0;
            const std::string str = static_cast<std::string>(n);
            char* end = nullptr;
            errno = 0;
            const long long v = std::strtoll(str.c_str(), &end, 10);
            return (errno == 0 && end != str.c_str() && *end == '\0') ? static_cast<std::int64_t>(v) : 0;
        }

        int unknownSeq(const std::string& id) {
            if (!isLegacyUnknownId(id)) return -1;
            int n = 0;
            for (std::size_t i = kUnknownIdPrefix.size(); i < id.size(); ++i) n = n * 10 + (id[i] - '0');
            return n;
        }
    }

    GalleryLoadResult loadGallery(const std::string& path, InMemoryProfileGallery& gallery) {
        GalleryLoadResult r;
        if (gallery.size() != 0) {
            r.error = "gallery not empty";
            return r;
        }
        if (!fileExists(path)) {   // 첫 실행: 새 갤러리로 시작
            r.ok = true;
            return r;
        }
        r.file_found = true;

        // 전부 검사한 뒤 한 번에 넣는다 (부분 로드 금지).
        std::vector<InMemoryProfileGallery::Profile> staged;
        int saved_next = 0;
        std::int64_t sync_version = 0;   // FileStorage 는 int64 가 없다 → 문자열로 쓴다(2^53 넘는 값·NaN 안전)
        std::string sync_camera;
        try {
            cv::FileStorage fs(path, cv::FileStorage::READ);
            if (!fs.isOpened()) {
                r.error = "cannot parse file";
                return r;
            }
            if (static_cast<std::string>(fs["format"]) != kFormat) {
                r.error = "not a spatialcam gallery file";
                return r;
            }
            const int version = static_cast<int>(fs["version"]);
            if (version != kVersionSingle && version != kVersionMulti) {
                r.error = "unsupported version " + std::to_string(version);
                return r;
            }
            const int dim = static_cast<int>(fs["dim"]);
            saved_next = static_cast<int>(fs["next_unknown"]);
            // 서버 동기화 상태(없으면 0 / 빈 값 = 처음부터 전체 요청). 예전 엣지는 이 키를 모르고 무시한다.
            // 깨진 값이면 0(처음부터 전체 요청 — 적용은 멱등이라 안전). 갤러리 자체는 그대로 읽는다.
            sync_version = std::max<std::int64_t>(0, readInt64(fs["sync_version"]));
            sync_camera = static_cast<std::string>(fs["sync_camera"]);

            const cv::FileNode list = fs["profiles"];
            if (!list.isSeq() && !list.empty()) {
                r.error = "profiles is not a list";
                return r;
            }
            std::set<std::string> ids;
            for (const auto& n : list) {
                InMemoryProfileGallery::Profile p;
                p.id = static_cast<std::string>(n["id"]);
                p.known = static_cast<int>(n["known"]) != 0;
                p.label = static_cast<std::string>(n["label"]);
                p.from_server = static_cast<std::string>(n["origin"]) == "server";
                // 없는 옛 파일 = 0. 음수(깨진 값 — 서버는 0 이상만 보낸다)도 0 → 다음 Upsert 가 맞춘다
                p.rebuild_version = std::max<std::int64_t>(0, readInt64(n["rebuild_version"]));
                if (version == kVersionSingle) {
                    InMemoryProfileGallery::Sub sub;
                    sub.observations = static_cast<int>(n["observations"]);
                    n["sum"] >> sub.sum;
                    p.subs.push_back(std::move(sub));
                } else {
                    const cv::FileNode subs = n["subs"];
                    if (!subs.isSeq() || subs.empty()) {
                        r.error = "profile '" + p.id + "' has no subs list";
                        return r;
                    }
                    for (const auto& sn : subs) {
                        InMemoryProfileGallery::Sub sub;
                        sub.observations = static_cast<int>(sn["observations"]);
                        sn["sum"] >> sub.sum;
                        p.subs.push_back(std::move(sub));
                    }
                }
                if (p.id.empty()) {
                    r.error = "profile with empty id";
                    return r;
                }
                if (!ids.insert(p.id).second) {
                    r.error = "duplicate id '" + p.id + "'";
                    return r;
                }
                if (p.subs.size() > gallery.params().max_subs) {
                    r.error = "profile '" + p.id + "' has " + std::to_string(p.subs.size()) + " subs, max " +
                              std::to_string(gallery.params().max_subs);
                    return r;
                }
                for (const auto& sub : p.subs)
                    if (dim <= 0 || static_cast<int>(sub.sum.size()) != dim) {
                        r.error = "profile '" + p.id + "' has " + std::to_string(sub.sum.size()) +
                                  " values, expected dim " + std::to_string(dim);
                        return r;
                    }
                staged.push_back(std::move(p));
            }
        } catch (const std::exception& e) {   // cv::Exception 포함 (깨진 YAML 등)
            r.error = std::string("parse error: ") + e.what();
            return r;
        }

        // 예전 unknown-N 카운터: 저장값과 실제 예전 id 중 큰 쪽 + 1 을 그대로 보존해 다시 저장한다.
        // 새 엣지는 무작위 id 를 쓰므로 발급에는 쓰지 않지만, 이 파일을 예전 엣지로 롤백하면 그 엣지가 이
        // 값부터 번호를 이어 가 옛 unknown-N 과 겹치지 않는다(v1 형식 유지 이유).
        int next = std::max(0, saved_next);
        for (const auto& p : staged) {
            const int seq = unknownSeq(p.id);
            if (seq >= 0) next = std::max(next, seq + 1);
            r.known += p.known ? 1 : 0;
        }
        for (auto& p : staged) {
            if (!gallery.restore(std::move(p))) {   // 위에서 검사했으므로 정상이면 오지 않음
                r.error = "restore rejected a profile";
                return r;
            }
        }
        gallery.setLegacyNextUnknown(next);
        gallery.setSync(sync_version, sync_camera);
        r.profiles = gallery.size();
        r.ok = true;
        return r;
    }

    bool saveGallery(const std::string& path, const InMemoryProfileGallery& gallery,
                     std::string* error) {
        const std::string tmp = path + ".tmp";
        try {
            // 확장자(.tmp)로 형식을 추정하지 않도록 YAML 을 명시
            cv::FileStorage fs(tmp, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML);
            if (!fs.isOpened()) {
                if (error) *error = "cannot open " + tmp + " for writing";
                return false;
            }
            const bool multi = std::any_of(gallery.profiles().begin(), gallery.profiles().end(),
                                           [](const auto& p) { return p.subs.size() > 1; });
            fs << "format" << kFormat;
            fs << "version" << (multi ? kVersionMulti : kVersionSingle);
            fs << "dim" << static_cast<int>(gallery.dim());
            fs << "next_unknown" << gallery.legacyNextUnknown();   // 예전 카운터 보존 (롤백 안전)
            if (gallery.syncVersion() > 0 || !gallery.syncCamera().empty()) {   // 동기화 전에는 안 씀(파일 그대로)
                fs << "sync_version" << std::to_string(gallery.syncVersion());
                fs << "sync_camera" << gallery.syncCamera();
            }
            fs << "profiles" << "[";
            for (const auto& p : gallery.profiles()) {
                fs << "{";
                fs << "id" << p.id;
                fs << "known" << (p.known ? 1 : 0);
                fs << "label" << p.label;
                if (p.from_server) fs << "origin" << "server";
                // 0 은 쓰지 않는다(다시 만든 적 없는 프로필은 파일이 예전과 같다). 예전 엣지는 이 키를 모르고 무시한다.
                if (p.rebuild_version != 0) fs << "rebuild_version" << std::to_string(p.rebuild_version);
                if (!multi) {
                    fs << "observations" << (p.subs.empty() ? 0 : p.subs.front().observations);
                    fs << "sum" << (p.subs.empty() ? std::vector<float>{} : p.subs.front().sum);
                } else {
                    fs << "subs" << "[";
                    for (const auto& sub : p.subs) {
                        fs << "{";
                        fs << "observations" << sub.observations;
                        fs << "sum" << sub.sum;
                        fs << "}";
                    }
                    fs << "]";
                }
                fs << "}";
            }
            fs << "]";
            fs.release();
        } catch (const std::exception& e) {
            if (error) *error = std::string("write error: ") + e.what();
            std::remove(tmp.c_str());
            return false;
        }
        // fsync(tmp) → rename → fsync(디렉터리). rename 만으로는 전원 차단 시 길이 0 파일이 남을 수 있다
        // (ext4 지연 할당: 데이터보다 rename 이 먼저 디스크에 닿음). 실패 시 tmp 는 지우고 기존 파일 유지.
        // 디렉터리 fsync 만 실패하면 파일은 이미 새 내용 → 저장 성공으로 보고, error 에 경고 사유를 남긴다.
        const common::DurableWrite w = common::commitTmpDurably(tmp, path, error);
        return w != common::DurableWrite::Failed;
    }
}