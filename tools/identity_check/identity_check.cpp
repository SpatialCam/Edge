// unknown-N 번호 영속화(FileUnknownIdSequence) + 갤러리 파일 자가 검증.
//
// 검증 항목:
//   0) 시퀀스 미주입 = 기존 동작 (갤러리 내부 카운터)
//   1) 새 파일: 첫 번호 unknown-0, 시작 시 블록 예약(H = lease)이 디스크에 기록됨
//   2) 저장 없는 종료 흉내: 발급 후 commit·갤러리 저장 없이 재시작 → 다음 번호 > 발급한 모든 번호
//   3) 실제 kill -9 (30회, 무작위 시점, lease 1/2/16): 자식이 발급한 번호를 파이프로 보내고 부모가 죽인 뒤
//      재시작 → 다음 번호 > 관측된 최대 번호. 쓰기 도중 죽어 남은 .tmp 도 처리
//   4) 남은 .tmp → 무시·삭제, 본 파일 기준
//   5) 깨진 번호 파일(쓰레기 / CRC 불일치) → 갤러리 기준 max + 1000, 즉시 재기록
//   6) 갤러리 파일만 삭제 → 번호 파일로 이어짐 (카메라 수명 단조)
//   7) 갤러리에 더 큰 unknown-N → max 규칙
//   8) 쓰기 실패(읽기 전용 디렉터리) → 크래시 없음, 프로세스 안 단조, 블록마다 실패 집계
//   9) 정상 종료(commit) → 재시작 시 공백 없음
//  10) 블록 경계: lease 개 발급까지 쓰기 1회, 다음 발급에서 1회 더
//  11) durable 쓰기: saveGallery 뒤 .tmp 없음, 쓰기 지연 측정(평균/최대 ms)
//
// 실행: ./identity_check   (실패 시 exit 1)

#include "common/durable_file.hpp"
#include "identity/gallery_file.hpp"
#include "identity/in_memory_profile_gallery.hpp"
#include "identity/unknown_id_sequence.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace edge;
using identity::FileUnknownIdSequence;
using identity::InMemoryProfileGallery;

namespace {

    int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (cond) { ++g_pass; }                                                 \
        else {                                                                  \
            ++g_fail;                                                           \
            std::printf("  FAIL %s:%d: %s — ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

    std::string g_dir;

    std::string path(const std::string& name) { return g_dir + "/" + name; }

    bool exists(const std::string& p) {
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0;
    }

    std::string readAll(const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }

    void writeRaw(const std::string& p, const std::string& s) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << s;
    }

    int fileValue(const std::string& p) {
        int v = -1;
        std::string err;
        if (!FileUnknownIdSequence::parse(readAll(p), v, &err)) return -1;
        return v;
    }

    std::vector<float> vec(int i) {   // 8-d one-hot: 서로 다른 사람
        std::vector<float> v(8, 0.0f);
        v[static_cast<std::size_t>(i % 8)] = 1.0f;
        return v;
    }

    int seqOf(const std::string& id) { return std::atoi(id.c_str() + 8); }   // "unknown-N"

    // 실제 main 과 같은 순서: 시퀀스 load → 갤러리에 주입 → 갤러리 load → start
    struct Edge {
        std::unique_ptr<FileUnknownIdSequence> seq;
        InMemoryProfileGallery gallery;
        FileUnknownIdSequence::LoadResult lr;
        Edge(const std::string& seq_path, const std::string& gallery_path, int lease = 16) {
            seq = std::make_unique<FileUnknownIdSequence>(FileUnknownIdSequence::Params{seq_path, lease, 1000});
            lr = seq->load();
            gallery.setIdSequence(seq.get());
            if (!gallery_path.empty()) identity::loadGallery(gallery_path, gallery);
            seq->start();
        }
        std::string add(int i) { return gallery.addUnknown(vec(i), 1); }
    };

    void t0_noSequence() {
        std::printf("[0] no sequence injected = legacy in-memory counter\n");
        InMemoryProfileGallery g;
        const auto a = g.addUnknown(vec(0), 1), b = g.addUnknown(vec(1), 2);
        CHECK(a == "unknown-0" && b == "unknown-1" && g.nextUnknownSeq() == 2, "%s %s next=%d",
              a.c_str(), b.c_str(), g.nextUnknownSeq());
    }

    void t1_fresh() {
        std::printf("[1] fresh file: first id unknown-0, first block reserved on disk\n");
        Edge e(path("t1.seq"), "");
        CHECK(e.lr.state == FileUnknownIdSequence::LoadState::NewFile, "state");
        CHECK(fileValue(path("t1.seq")) == 16 && e.seq->stats().writes == 1, "file=%d writes=%lld",
              fileValue(path("t1.seq")), e.seq->stats().writes);
        CHECK(e.add(0) == "unknown-0", "first id");
    }

    void t2_crashWithoutSave() {
        std::printf("[2] no commit / no gallery save (crash) -> restart never reuses\n");
        int max_issued = -1;
        {
            Edge e(path("t2.seq"), path("t2.yaml"));
            for (int i = 0; i < 3; ++i) max_issued = std::max(max_issued, seqOf(e.add(i)));
            // 일부러 saveGallery / commit 을 하지 않는다 = 크래시
        }
        Edge r(path("t2.seq"), path("t2.yaml"));
        const int n = seqOf(r.add(5));
        CHECK(n > max_issued, "after restart unknown-%d, max issued %d", n, max_issued);
        CHECK(!exists(path("t2.yaml")), "gallery file must not exist (never saved)");
    }

    void t3_kill9() {
        std::printf("[3] real kill -9 x30 at random points (lease 1/2/16)\n");
        const std::string sp = path("t3.seq");
        std::mt19937 rng(12345);
        int reuse = 0, tmp_left = 0, total_published = 0;
        for (int it = 0; it < 30; ++it) {
            const int lease = (it % 3 == 0) ? 1 : (it % 3 == 1 ? 2 : 16);
            int fds[2];
            if (::pipe(fds) != 0) { CHECK(false, "pipe"); return; }
            const pid_t pid = ::fork();
            if (pid == 0) {   // 자식: 발급한 번호를 즉시 파이프로 (= 프로세스 밖으로 나간 번호)
                ::close(fds[0]);
                spdlog::set_level(spdlog::level::off);
                FileUnknownIdSequence s({sp, lease, 1000});
                s.load();
                s.start();
                std::mt19937 crng(static_cast<unsigned>(::getpid()));
                for (;;) {
                    const int id = s.next();
                    if (::write(fds[1], &id, sizeof(id)) != sizeof(id)) ::_exit(3);
                    if (crng() % 4 == 0) ::usleep(crng() % 300);
                }
            }
            ::close(fds[1]);
            ::usleep(2000 + rng() % 28000);   // 2~30 ms 뒤 무작위 시점
            ::kill(pid, SIGKILL);
            ::waitpid(pid, nullptr, 0);
            int max_pub = -1, id = 0, count = 0;
            while (::read(fds[0], &id, sizeof(id)) == sizeof(id)) {
                max_pub = std::max(max_pub, id);
                ++count;
            }
            ::close(fds[0]);
            total_published += count;
            if (exists(sp + ".tmp")) ++tmp_left;
            FileUnknownIdSequence s2({sp, lease, 1000});
            s2.load();
            s2.start();
            const int n = s2.next();
            if (n <= max_pub) {
                ++reuse;
                std::printf("  iter %d: restart next=%d <= max published %d\n", it, n, max_pub);
            }
        }
        CHECK(reuse == 0, "reused after kill -9 in %d/30 runs", reuse);
        CHECK(!exists(sp + ".tmp"), "leftover tmp must be removed on load");
        std::printf("  published %d ids over 30 kills, %d kills left a .tmp (interrupted write)\n",
                    total_published, tmp_left);
    }

    void t4_leftoverTmp() {
        std::printf("[4] leftover truncated .tmp is ignored and removed\n");
        const std::string sp = path("t4.seq");
        writeRaw(sp, FileUnknownIdSequence::format(40));
        writeRaw(sp + ".tmp", "spatialcam-unknown-seq v1 next=9");   // 잘린 채 남은 tmp
        Edge e(sp, "");
        CHECK(e.lr.removed_tmp && e.lr.state == FileUnknownIdSequence::LoadState::Loaded && e.lr.next == 40,
              "removed_tmp=%d next=%d", e.lr.removed_tmp, e.lr.next);
        CHECK(e.add(0) == "unknown-40", "id after tmp");
        CHECK(!exists(sp + ".tmp"), "tmp gone");
    }

    void t5_corrupt() {
        std::printf("[5] corrupt seq file -> gallery max + 1000, rewritten at once\n");
        // 갤러리 파일에 unknown-5 가 있다
        {
            InMemoryProfileGallery g;
            InMemoryProfileGallery::Profile p;
            p.id = "unknown-5";
            p.sum = vec(0);
            g.restore(p);
            CHECK(identity::saveGallery(path("t5.yaml"), g), "save");
        }
        for (const std::string& bad : {std::string("\x01\x02garbage\xff"),
                                       std::string("spatialcam-unknown-seq v1 next=3 crc=00000000\n")}) {
            writeRaw(path("t5.seq"), bad);
            Edge e(path("t5.seq"), path("t5.yaml"));
            CHECK(e.lr.state == FileUnknownIdSequence::LoadState::Corrupt, "must detect corrupt (%s)",
                  e.lr.error.c_str());
            const auto id = e.add(1);
            CHECK(id == "unknown-1006", "id=%s want unknown-1006", id.c_str());
            CHECK(fileValue(path("t5.seq")) >= 1007, "rewritten value=%d", fileValue(path("t5.seq")));
        }
    }

    void t6_galleryDeleted() {
        std::printf("[6] gallery file deleted, seq file kept -> numbering continues\n");
        {
            Edge e(path("t6.seq"), path("t6.yaml"));
            for (int i = 0; i < 7; ++i) e.add(i);
            identity::saveGallery(path("t6.yaml"), e.gallery);
            e.seq->commit();   // 정상 종료: next=7
        }
        std::remove(path("t6.yaml").c_str());
        Edge r(path("t6.seq"), path("t6.yaml"));
        CHECK(r.gallery.size() == 0 && r.add(0) == "unknown-7", "size=%zu", r.gallery.size());
    }

    void t7_galleryHigher() {
        std::printf("[7] gallery holds a higher unknown-N than the seq file -> max rule\n");
        writeRaw(path("t7.seq"), FileUnknownIdSequence::format(3));
        {
            InMemoryProfileGallery g;
            InMemoryProfileGallery::Profile p;
            p.id = "unknown-50";
            p.sum = vec(2);
            g.restore(p);
            identity::saveGallery(path("t7.yaml"), g);
        }
        Edge e(path("t7.seq"), path("t7.yaml"));
        const auto id = e.add(3);
        CHECK(id == "unknown-51", "id=%s", id.c_str());
    }

    void t8_writeFailure() {
        std::printf("[8] write failure (read-only dir) -> no crash, monotonic, warns per block\n");
        if (::geteuid() == 0) {
            std::printf("  skipped: running as root (chmod does not block writes)\n");
            return;
        }
        const std::string ro = path("ro");
        ::mkdir(ro.c_str(), 0755);
        ::chmod(ro.c_str(), 0555);
        {
            Edge e(ro + "/x.seq", "", 16);
            std::set<std::string> ids;
            int prev = -1;
            bool mono = true;
            for (int i = 0; i < 20; ++i) {
                const auto id = e.add(i);
                const int n = seqOf(id);
                mono = mono && n > prev;
                prev = n;
                ids.insert(id);
            }
            CHECK(mono && ids.size() == 20, "monotonic=%d unique=%zu", mono, ids.size());
            // 시작 블록 + 17번째 발급 블록 = 실패 2회 (블록마다 1회 경고)
            CHECK(e.seq->stats().write_failures == 2 && e.seq->stats().writes == 0, "failures=%lld writes=%lld",
                  e.seq->stats().write_failures, e.seq->stats().writes);
        }
        ::chmod(ro.c_str(), 0755);
    }

    void t9_cleanShutdown() {
        std::printf("[9] clean shutdown (commit) -> no gap after restart\n");
        {
            Edge e(path("t9.seq"), "");
            for (int i = 0; i < 3; ++i) e.add(i);
            CHECK(e.seq->commit(), "commit");
        }
        CHECK(fileValue(path("t9.seq")) == 3, "file=%d", fileValue(path("t9.seq")));
        Edge r(path("t9.seq"), "");
        CHECK(r.add(0) == "unknown-3", "no gap");
    }

    void t10_blockBoundary() {
        std::printf("[10] block boundary: one write per lease ids\n");
        Edge e(path("t10.seq"), "", 16);
        CHECK(e.seq->stats().writes == 1, "start writes=%lld", e.seq->stats().writes);
        for (int i = 0; i < 16; ++i) e.add(i);
        CHECK(e.seq->stats().writes == 1, "after 16 ids writes=%lld", e.seq->stats().writes);
        e.add(16);
        CHECK(e.seq->stats().writes == 2 && fileValue(path("t10.seq")) == 32, "after 17th writes=%lld file=%d",
              e.seq->stats().writes, fileValue(path("t10.seq")));
        // 갤러리 로드처럼 다음 번호가 예약 범위를 넘어서면, 다음 발급 전에 새 블록을 예약한다
        e.seq->raiseTo(100);
        const auto id = e.add(0);
        CHECK(id == "unknown-100" && fileValue(path("t10.seq")) == 116, "id=%s file=%d", id.c_str(),
              fileValue(path("t10.seq")));
    }

    void t11_durable() {
        std::printf("[11] durable writes: no tmp left, latency\n");
        InMemoryProfileGallery g;
        for (int i = 0; i < 5; ++i) g.addUnknown(vec(i), 1);
        CHECK(identity::saveGallery(path("t11.yaml"), g) && !exists(path("t11.yaml.tmp")), "gallery save");
        std::string err;
        CHECK(!common::commitTmpDurably(path("missing.tmp"), path("missing"), &err), "missing tmp must fail");

        double sum = 0.0, mx = 0.0;
        const int n = 50;
        for (int i = 0; i < n; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            common::writeFileDurably(path("lat.seq"), FileUnknownIdSequence::format(i), &err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            sum += ms;
            mx = std::max(mx, ms);
        }
        CHECK(fileValue(path("lat.seq")) == n - 1, "last value");
        std::printf("  seq file durable write x%d: avg %.2f ms, max %.2f ms (dir %s)\n", n, sum / n, mx,
                    g_dir.c_str());
    }

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::err);   // 시퀀스 info/warn 로그 숨김 (테스트 출력만)
    std::string base = argc > 1 ? argv[1] : "/tmp";
    std::string tmpl = base + "/identity_check.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!::mkdtemp(buf.data())) {
        std::perror("mkdtemp");
        return 2;
    }
    g_dir = buf.data();
    std::printf("work dir: %s\n", g_dir.c_str());

    t0_noSequence();
    t1_fresh();
    t2_crashWithoutSave();
    t3_kill9();
    t4_leftoverTmp();
    t5_corrupt();
    t6_galleryDeleted();
    t7_galleryHigher();
    t8_writeFailure();
    t9_cleanShutdown();
    t10_blockBoundary();
    t11_durable();

    std::printf("\nidentity_check: %d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) std::system(("rm -rf '" + g_dir + "'").c_str());
    return g_fail == 0 ? 0 : 1;
}
