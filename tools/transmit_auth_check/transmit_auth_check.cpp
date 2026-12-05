// 전송 보안(TLS 설정 + 기기 비밀번호) 자가 검증. gRPC 서버·Redis·카메라·모델 불필요.
//
// 검증 항목:
//   1) metadata 값 규칙: 0x21–0x7E 만 (서버 발급 base64url 24자 통과, 공백/제어/비ASCII 거부)
//   2) 비밀번호 파일: 0600 + 끝 개행 제거, \r\n 제거, group/other 권한 → 거부(chmod 600 안내),
//      없음/빈 파일/공백/여러 줄/너무 김/디렉터리/BOM → 거부, 오류 문구에 비밀번호 값이 없음,
//      심볼릭 링크는 대상 기준, 소유자 = 실행 사용자 또는 root (합성 stat 으로 다른 uid 경로)
//   3) 문서화한 생성 방법: install -m 600 /dev/null <path> 후 쓰기 → 통과 / umask 022 에서 그냥 쓰기 → 거부
//   4) CA 묶음: OpenSSL(PEM_read_bio_X509) 실제 파싱 개수, 마커만 있는 깨진 블록 → 거부, 깨진 블록 섞임 → 경고, 시스템 묶음 전부 파싱
//   5) prepareTransmitSecurity 조합 규칙 (TLS 기본·평문 loopback 경고·평문 원격 alert·override 경고·
//      CAMERA_ID 필수 등), summary 에 비밀번호 없음
//  10) loopback 주소 판정 (평문 원격 alert 기준)
//  11) AuthGate (합성 시각): 간격 base→×2→max, 같은 회차 재거부는 간격 유지, 요약 주기, 구간 단위 복구 수,
//      base 하한(Params 직접 경로)
//  12) 이벤트 워커 ↔ 클립 업로더 인증 상태 공유: 한쪽 거부 = 양쪽 보류, 한쪽 수용 = 양쪽 해제
//   6) 시계 검사: 빌드 날짜보다 하루 넘게 이르면 unsynced
//   7) gRPC 상태 코드 분류표 (이벤트/클립, UNKNOWN/ABORTED/DATA_LOSS/범위 밖 포함), 인증 통과 신호 코드,
//      서버 메시지 다듬기(제어문자·길이)
//   8) EventForwarder + 가짜 sender (메모리 모드): Unauthorized 면 레코드 유지·dead/rejected 0·같은 레코드부터
//      재시도, 간격 base→×2→max, 성공 후 순서대로 배출, 로그(첫 거부 error 1회 / 복구 info) / Permanent 는 그 레코드만
//      버리고 진행 / Ok RPC 소요시간 분위수 / 장기 Transient 진단 로그(after 이후 1회, every 주기) /
//      Redis 모드(가짜 저장소) deadLetter 미호출 / Unauthorized↔Transient 교차 / Permanent 의 인증 해제 조건
//  18) EventForwarder dead-letter 필터: 저장소 dead-letter 에는 필터를 거친 bytes 가 들어가고(꺼내는 비교는 원본),
//      필터 없음·필터 예외·빈 반환이면 원본 그대로, 메모리 모드는 예전처럼 폐기
//  19) 큰 레코드 안전망: 1 MiB 넘는 같은 레코드가 RESOURCE_EXHAUSTED 5 번 → dead-letter(필터 적용) + 다음 레코드 진행 +
//      warn 에 크기, 작은 레코드는 몇 번이든 재시도, 4 번 뒤 Ok·중간에 다른 Transient 가 끼면 dead-letter 아님,
//      메모리 모드는 폐기, 0 = 끔
//  20) outbox 밀림 보호(SceneBacklogGuard): 대기 수 ≥ 기준이면 장면을 빼고(첫 건 warn 1회, 주기 요약, 내려오면 info 1회),
//      0 = 끔, 대기 수 모름(음수)은 싣는다 / EventForwarder + 가짜 저장소: 기준을 넘은 뒤 수용한 Unknown 만 장면 없음
//  21) SceneJpegMemo(EventForwarder + 가짜 sender, main 과 같은 인코더·훅 모양): 클립 대상 Unknown 은 장면 JPEG 과 같은
//      bytes 를 대표 이미지로 다시 씀, 버퍼가 다르면 직접 인코딩, 인코더 예외 뒤 남은 것이 다음 이벤트(같은 포인터)에
//      쓰이지 않음, 훅 뒤에는 비어 있음
//   9) ClipUploader + 가짜 sender (메모리 스풀): Unauthorized 면 보관, 보류 시각 전 step 은 전송 안 함, 간격 ×2,
//      성공 후 배출, dead 0 / 종료 중 도착한 Unauthorized = cancelled / 스레드 모드 + notify
//  13) ClipUploader Transient 로그: 한 클립만 계속 실패하고 다른 클립은 나가면 keeping/reachable 이 번갈아
//      찍히지 않음, 실패가 이어지면 주기 요약 warn(건수·마지막 사유) 1회, 진짜 단절은 warn 1회 + 복구 1회,
//      막힌 클립 뒤의 진짜 단절·인증 거부 뒤 재실패는 첫 warn 이 다시 나옴, 집계 창은 성공·주기 넘는 공백으로 닫힘
//  14) GrpcClipSender::Params 기본값 고정: stream_timeout 60 s (8162859 — 헤더만 씀, gRPC 링크 불필요),
//      전체 deadline = stream_timeout + payload ÷ min_rate(크기 비례), min_rate 0 = 고정, 큰 값에서 넘치지 않음
//  22) 녹화 조각 스풀(ClipSpool::Params::fifo): .ts 확장자로 저장·복구, 오래된 것부터 전송(재시도한 조각이 자리를 지킴),
//      상한을 넘으면 오래된 조각부터 버림, dead 상한에서 .ts 도 지움. 기본(이벤트 클립) 스풀은 새 것 먼저 그대로
//  23) 앞을 막는 조각(ClipUploader::Params::stuck_max_transient + 공유 AuthGate): 다른 RPC 가 통했다는 증거가 없으면
//      (조용한 구간·옛 성공·오래된 증거) 몇 번을 실패해도 보관, 증거 뒤의 실패가 N 번이면 dead-letter 하고 다음 조각 진행
//      (단절로 길어진 연속 + 복구 뒤 실패 한 번으로는 버리지 않음), 성공으로 끊긴 연속은 새로 셈(자기 성공은 증거가 아님),
//      Permanent 는 그대로, 0 = 끔, 한 번 버린 뒤에는 업로드 하나가 성공할 때까지 다시 버리지 않음(이벤트만 받는 서버),
//      Unauthorized 는 연속을 끊음
//  15) 클립 스풀 권한(가족 영상): umask 022 에서도 디렉터리 0700 · 파일 0600, 열린 기존 디렉터리·0644 파일은 좁혀서
//      그대로 복구, 하위 디렉터리가 심볼릭 링크면 디스크를 쓰지 않음
//
// 실행: ./transmit_auth_check   (실패 시 exit 1)

#include "clip/clip_spool.hpp"
#include "common/progress_watchdog.hpp"
#include "clip/clip_uploader.hpp"
#include "common/bounded_queue.hpp"
#include "graph/spatio_temporal_graph.hpp"
#include "transmit/auth_gate.hpp"
#include "transmit/event_forwarder.hpp"
#include "transmit/event_frames.hpp"
#include "transmit/grpc_clip_sender.hpp"   // Params 기본값만 ([14]) — 구현(.cpp)은 링크하지 않음
#include "transmit/grpc_status_policy.hpp"
#include "transmit/transmit_security.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/sinks/ostream_sink.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace edge;

namespace {

    int g_pass = 0, g_fail = 0, g_skip = 0;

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

    // mode 를 정확히 맞춰 쓴다(umask 영향 제거).
    void writeFile(const std::string& p, const std::string& s, mode_t mode) {
        ::unlink(p.c_str());
        {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out << s;
        }
        ::chmod(p.c_str(), mode);
    }

    bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

    // fn 을 자식 프로세스에서 돌린다: fn 이 true → 0, false → 1, limit 안에 안 끝나면 kill 후 -1.
    // "멈추지 않아야 하는" 동작(FIFO open, 암호 프롬프트)이 회귀하면 시험이 매달리지 않고 실패하게.
    template <class Fn>
    int runInChild(Fn fn, std::chrono::milliseconds limit) {
        std::fflush(stdout);
        const pid_t pid = ::fork();
        if (pid == 0) {
            // 자기 프로세스 그룹으로: 자식이 터미널을 읽으려다 받는 SIGTTIN/SIGTTOU 는 프로세스 그룹 전체를 세운다
            // — 같은 그룹이면 부모(이 시험)까지 멈춘다. 떼어 두면 자식만 멈추고 부모가 시간 초과로 실패를 보고한다.
            ::setpgid(0, 0);
            ::alarm(static_cast<unsigned>(limit.count() / 1000 + 5));   // 부모가 못 죽여도 끝나게
            ::_exit(fn() ? 0 : 1);
        }
        if (pid < 0) return -2;
        const auto end = std::chrono::steady_clock::now() + limit;
        int st = 0;
        while (std::chrono::steady_clock::now() < end) {
            const pid_t w = ::waitpid(pid, &st, WNOHANG);
            if (w == pid) return WIFEXITED(st) ? WEXITSTATUS(st) : -3;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &st, 0);
        return -1;
    }

    // runInChild 와 같지만 자식을 제어 터미널 없는 새 세션(setsid)에서 돌리고 stderr 를 err 로 모은다.
    // OpenSSL 기본 암호 콜백은 터미널이 없으면 "Enter PEM pass phrase:" 를 stderr 에 찍고 실패한다 → 그 문구가
    // 보이면 콜백이 불린 것(= 터미널이 있는 운영 환경이었다면 시작이 멈췄을 것)으로 판정할 수 있다.
    template <class Fn>
    int runInChildCaptureStderr(Fn fn, std::chrono::milliseconds limit, std::string& err) {
        int pfd[2];
        if (::pipe(pfd) != 0) return -2;
        std::fflush(stdout);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::close(pfd[0]);
            ::setsid();
            ::dup2(pfd[1], STDERR_FILENO);
            ::alarm(static_cast<unsigned>(limit.count() / 1000 + 5));
            ::_exit(fn() ? 0 : 1);
        }
        ::close(pfd[1]);
        if (pid < 0) { ::close(pfd[0]); return -2; }
        ::fcntl(pfd[0], F_SETFL, O_NONBLOCK);
        err.clear();
        char buf[256];
        const auto end = std::chrono::steady_clock::now() + limit;
        int st = 0, rc = -1;
        for (;;) {
            ssize_t n;
            while ((n = ::read(pfd[0], buf, sizeof(buf))) > 0) err.append(buf, static_cast<std::size_t>(n));
            const pid_t w = ::waitpid(pid, &st, WNOHANG);
            if (w == pid) { rc = WIFEXITED(st) ? WEXITSTATUS(st) : -3; break; }
            if (std::chrono::steady_clock::now() >= end) {
                ::kill(pid, SIGKILL);
                ::waitpid(pid, &st, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ssize_t n;
        while ((n = ::read(pfd[0], buf, sizeof(buf))) > 0) err.append(buf, static_cast<std::size_t>(n));
        ::close(pfd[0]);
        return rc;
    }

    // 실제로 파싱되는 자체 서명 인증서 2개 (EC P-256, 시험 전용 — 유효기간은 파싱과 무관)
    const std::string kPem1 =
        "-----BEGIN CERTIFICATE-----\n"
        "MIIBljCCATugAwIBAgIUUjK319LNAnf+H8JmiANS7Oc/lh0wCgYIKoZIzj0EAwIw\n"
        "HzEdMBsGA1UEAwwUdHJhbnNtaXQtYXV0aC1jaGVjay0wIBcNMjYxMjAxMDQzNTIw\n"
        "WhgPMjEyNjExMDcwNDM1MjBaMB8xHTAbBgNVBAMMFHRyYW5zbWl0LWF1dGgtY2hl\n"
        "Y2stMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE+WbSTTxm1H9GhqAMXrOcAGGr\n"
        "TecWY6fuvKrEJAD2r9O7T4MvWF8PafvOTP5Pzi676YIPJXmC868jjXK0MNYLxaNT\n"
        "MFEwHQYDVR0OBBYEFEOdGtIbAUV/z4S213BRgqbI+ZnzMB8GA1UdIwQYMBaAFEOd\n"
        "GtIbAUV/z4S213BRgqbI+ZnzMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0EAwID\n"
        "SQAwRgIhAK4V8p+eMdNViJeRhRThMsie/Y1duF5G7AYLBxXXWvoZAiEA1PL8R22h\n"
        "vpJpJhiKf8eo2omrSf7v4mH59RaRcRLBmSQ=\n"
        "-----END CERTIFICATE-----\n";
    const std::string kPem2 =
        "-----BEGIN CERTIFICATE-----\n"
        "MIIBljCCATugAwIBAgIUMlpeoRgQ7htxWrk3xlGGhwXXeTEwCgYIKoZIzj0EAwIw\n"
        "HzEdMBsGA1UEAwwUdHJhbnNtaXQtYXV0aC1jaGVjay0wIBcNMjYxMjAxMDQzNTIw\n"
        "WhgPMjEyNjExMDcwNDM1MjBaMB8xHTAbBgNVBAMMFHRyYW5zbWl0LWF1dGgtY2hl\n"
        "Y2stMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEtXbzPt4jfEriJ7dOUk4nrq1P\n"
        "PWowjGfZy7Fdaf3HoFRY3Wa+6zqOR39jIvAJDteTwmtT82SH6t+JZ6x64TahNqNT\n"
        "MFEwHQYDVR0OBBYEFLolatgHAI+fHEXJ0pyyoMTeKSR+MB8GA1UdIwQYMBaAFLol\n"
        "atgHAI+fHEXJ0pyyoMTeKSR+MA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0EAwID\n"
        "SQAwRgIhAPqDLGUI7CrMs3XhA1vFyLbE84CQuwub49v3v90U6bQiAiEAh0EC5b6g\n"
        "P7Tb+k7FrxlaABi8IaPee7/NomJ9ps329No=\n"
        "-----END CERTIFICATE-----\n";
    // 마커만 있고 내용이 깨진 블록 (예전 검사 = 마커 수만 셈 → 통과했던 형태)
    const std::string kPemBroken = "-----BEGIN CERTIFICATE-----\nMIIBfake1\n-----END CERTIFICATE-----\n";
    // 서버 CameraService 발급 형식 = base64url 24자
    const std::string kSecret = "Ab-_0123456789xyzXYZ_-aQ";

    // ------------------------------------------------------------------
    void testMetadataValue() {
        std::printf("[1] metadata value rule\n");
        CHECK(transmit::isValidMetadataValue(kSecret), "base64url 24 chars must pass");
        CHECK(transmit::isValidMetadataValue("cam-dev-1"), "camera id");
        CHECK(transmit::isValidMetadataValue("!~"), "0x21 and 0x7E are inside the range");
        CHECK(!transmit::isValidMetadataValue(""), "empty");
        CHECK(!transmit::isValidMetadataValue("a b"), "space");
        CHECK(!transmit::isValidMetadataValue("a\tb"), "tab");
        CHECK(!transmit::isValidMetadataValue("a\nb"), "newline");
        CHECK(!transmit::isValidMetadataValue("a\x7f"), "DEL");
        CHECK(!transmit::isValidMetadataValue("caf\xc3\xa9"), "non-ASCII (UTF-8)");
    }

    // ------------------------------------------------------------------
    void testSecretFile() {
        std::printf("[2] device secret file\n");
        const std::string p = path("secret");

        writeFile(p, kSecret + "\n", 0600);
        auto r = transmit::loadDeviceSecret(p);
        CHECK(r.ok && r.secret == kSecret, "0600 + trailing \\n -> ok, newline stripped (err=%s)", r.error.c_str());

        writeFile(p, kSecret + "\r\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(r.ok && r.secret == kSecret, "\\r\\n stripped (err=%s)", r.error.c_str());

        writeFile(p, kSecret, 0400);
        r = transmit::loadDeviceSecret(p);
        CHECK(r.ok && r.secret == kSecret, "0400 (read-only owner) and no newline -> ok (err=%s)", r.error.c_str());

        writeFile(p, kSecret + "\n", 0644);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "chmod 600") && contains(r.error, "0644"),
              "0644 -> refused with chmod hint (err=%s)", r.error.c_str());
        CHECK(!contains(r.error, kSecret), "error must not contain the secret");

        writeFile(p, kSecret + "\n", 0640);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "chmod 600"), "0640 (group read) -> refused (err=%s)", r.error.c_str());

        writeFile(p, kSecret + "\n", 0602);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok, "0602 (other write) -> refused");

        r = transmit::loadDeviceSecret(path("missing"));
        CHECK(!r.ok && contains(r.error, "No such file"), "missing file (err=%s)", r.error.c_str());

        writeFile(p, "", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "empty"), "empty file (err=%s)", r.error.c_str());

        writeFile(p, "\n\r\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "empty"), "only newlines -> empty (err=%s)", r.error.c_str());

        const std::string spaced = "pass word";
        writeFile(p, spaced + "\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "0x21-0x7E"), "inner space -> refused (err=%s)", r.error.c_str());
        CHECK(!contains(r.error, spaced), "error must not contain the secret");

        writeFile(p, " " + kSecret + "\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok, "leading space is not trimmed -> refused (copy mistake)");

        writeFile(p, kSecret + "\nsecond-line\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok, "two lines -> refused");

        writeFile(p, std::string(transmit::kMaxSecretBytes, 'a') + "\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(r.ok && r.secret.size() == transmit::kMaxSecretBytes, "exactly max length -> ok (err=%s)",
              r.error.c_str());

        writeFile(p, std::string(transmit::kMaxSecretBytes + 1, 'a'), 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "longer"), "max+1 -> refused (err=%s)", r.error.c_str());

        writeFile(p, std::string(4096, 'a'), 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "too large"), "4 KB file -> refused as wrong file (err=%s)", r.error.c_str());

        const std::string d = path("secret_dir");
        ::mkdir(d.c_str(), 0700);
        r = transmit::loadDeviceSecret(d);
        CHECK(!r.ok && contains(r.error, "regular"), "directory -> refused (err=%s)", r.error.c_str());
        ::rmdir(d.c_str());

        // UTF-8 BOM (Windows 메모장 저장) → 원인을 알려 주는 문구
        writeFile(p, "\xEF\xBB\xBF" + kSecret + "\r\n", 0600);
        r = transmit::loadDeviceSecret(p);
        CHECK(!r.ok && contains(r.error, "BOM"), "UTF-8 BOM -> refused with hint (err=%s)", r.error.c_str());

        // 심볼릭 링크 → 대상 파일 기준으로 검사·읽기 (open 이 따라감, fstat 은 대상)
        writeFile(p, kSecret + "\n", 0600);
        const std::string link = path("secret_link");
        ::unlink(link.c_str());
        CHECK(::symlink(p.c_str(), link.c_str()) == 0, "symlink created");
        r = transmit::loadDeviceSecret(link);
        CHECK(r.ok && r.secret == kSecret, "symlink to a 0600 file -> ok (err=%s)", r.error.c_str());
        ::chmod(p.c_str(), 0644);
        r = transmit::loadDeviceSecret(link);
        CHECK(!r.ok && contains(r.error, "chmod 600"), "symlink to a 0644 file -> refused by the target's mode");
        ::unlink(link.c_str());
        ::unlink(p.c_str());

        // FIFO 경로: 쓰는 쪽이 없어도 open 에서 멈추지 않고(O_NONBLOCK) 일반 파일 아님으로 거부
        const std::string fifo = path("secret_fifo");
        ::unlink(fifo.c_str());
        CHECK(::mkfifo(fifo.c_str(), 0600) == 0, "fifo created");
        const int frc = runInChild([&] {
            const auto fr = transmit::loadDeviceSecret(fifo);
            return !fr.ok && contains(fr.error, "regular");
        }, std::chrono::milliseconds(3000));
        CHECK(frc == 0, "FIFO secret path -> refused without blocking (child rc=%d, -1 = hung)", frc);
        ::unlink(fifo.c_str());

        // 소유자 규칙 (fstat 결과를 합성 — 다른 uid 파일은 root 없이 만들 수 없으므로)
        struct stat st {};
        st.st_mode = S_IFREG | 0600;
        const uid_t me = ::geteuid();
        st.st_uid = me;
        CHECK(transmit::checkSecretFileStat(st, me, "f").empty(), "owned by the running user -> ok");
        st.st_uid = 0;
        CHECK(transmit::checkSecretFileStat(st, me, "f").empty(), "owned by root -> ok");
        st.st_uid = me == 4242 ? 4243 : 4242;
        const std::string ow = transmit::checkSecretFileStat(st, me, "f");
        CHECK(contains(ow, "owned by uid") && contains(ow, "chown"), "owned by another user -> refused (%s)", ow.c_str());
        st.st_uid = me;
        st.st_mode = S_IFDIR | 0700;
        CHECK(contains(transmit::checkSecretFileStat(st, me, "f"), "regular"), "directory -> refused");
        st.st_mode = S_IFREG | 0660;
        CHECK(contains(transmit::checkSecretFileStat(st, me, "f"), "group/other"), "group rw -> refused");
    }

    // ------------------------------------------------------------------
    // .env.example 에 적은 생성 방법이 실제로 통과하는지, 흔한 실수(echo > file)가 거부되는지.
    void testDocumentedRecipe() {
        std::printf("[3] documented secret file recipe\n");
        const mode_t old = ::umask(022);
        const std::string good = path("recipe_good");
        const std::string bad = path("recipe_bad");
        ::unlink(good.c_str());
        ::unlink(bad.c_str());

        const std::string cmd = "install -m 600 /dev/null '" + good + "' && printf '%s\\n' '" + kSecret + "' > '" +
                                good + "'";
        const int rc = std::system(cmd.c_str());
        auto r = transmit::loadDeviceSecret(good);
        CHECK(rc == 0 && r.ok && r.secret == kSecret, "install -m 600 then write -> ok (rc=%d err=%s)", rc,
              r.error.c_str());

        const std::string cmd2 = "printf '%s\\n' '" + kSecret + "' > '" + bad + "'";
        const int rc2 = std::system(cmd2.c_str());
        r = transmit::loadDeviceSecret(bad);
        CHECK(rc2 == 0 && !r.ok && contains(r.error, "chmod 600"),
              "plain redirect under umask 022 -> 0644 -> refused (rc=%d err=%s)", rc2, r.error.c_str());

        ::umask(old);
        ::unlink(good.c_str());
        ::unlink(bad.c_str());
    }

    // ------------------------------------------------------------------
    void testCaBundle() {
        std::printf("[4] CA bundle\n");
        const std::string p = path("ca.pem");
        writeFile(p, kPem1 + kPem2, 0644);
        auto r = transmit::loadCaBundle(p);
        CHECK(r.ok && r.certs == 2 && r.markers == 2 && r.warning.empty() && r.pem == kPem1 + kPem2,
              "two parsable certificates (certs=%d err=%s)", r.certs, r.error.c_str());

        writeFile(p, "not a certificate\n", 0644);
        r = transmit::loadCaBundle(p);
        CHECK(!r.ok && contains(r.error, "no parsable PEM"), "no PEM -> refused (err=%s)", r.error.c_str());

        // 마커만 있는 깨진 블록: 예전(마커 개수) 검사는 통과했지만 이제 실제 파싱 → 거부
        writeFile(p, kPemBroken, 0644);
        r = transmit::loadCaBundle(p);
        CHECK(!r.ok && r.markers == 1 && r.certs == 0 && contains(r.error, "no parsable"),
              "markers only -> refused (err=%s)", r.error.c_str());

        // 깨진 블록이 앞에 섞임: 뒤의 정상 인증서는 계속 파싱되고 경고
        writeFile(p, kPemBroken + kPem1, 0644);
        r = transmit::loadCaBundle(p);
        CHECK(r.ok && r.markers == 2 && r.certs == 1 && contains(r.warning, "1 of 2"),
              "broken + valid -> ok with warning (warn=%s)", r.warning.c_str());
        // gRPC 1.30 은 깨진 블록이 섞이면 묶음 전체를 거부한다(S10 실측) → 좋은 블록만 넘긴다
        CHECK(r.pem == kPem1, "only the parsable block is handed to gRPC");

        // 암호화 표시가 붙은 블록: 암호 콜백이 막혀 있어 터미널 프롬프트 없이 파싱 실패 → 거부 (자식 + 시간 제한)
        {
            const std::string body = kPem1.substr(28, kPem1.size() - 28 - 26);   // BEGIN/END 줄 사이
            const std::string enc = "-----BEGIN CERTIFICATE-----\nProc-Type: 4,ENCRYPTED\n"
                                    "DEK-Info: AES-128-CBC,00112233445566778899AABBCCDDEEFF\n\n" +
                                    body + "-----END CERTIFICATE-----\n";
            writeFile(p, enc, 0644);
            std::string err;
            const int erc = runInChildCaptureStderr([&] {
                const auto er = transmit::loadCaBundle(p);
                return !er.ok && er.markers == 1 && er.certs == 0;
            }, std::chrono::milliseconds(3000), err);
            CHECK(erc == 0 && !contains(err, "pass phrase"),
                  "encrypted PEM block -> not parsed, password callback never asks (rc=%d stderr='%s')", erc, err.c_str());
            writeFile(p, enc + kPem2, 0644);
            const int erc2 = runInChildCaptureStderr([&] {
                const auto er = transmit::loadCaBundle(p);
                return er.ok && er.certs == 1 && er.pem == kPem2;
            }, std::chrono::milliseconds(3000), err);
            CHECK(erc2 == 0 && !contains(err, "pass phrase"),
                  "encrypted block skipped, the next one kept (rc=%d stderr='%s')", erc2, err.c_str());
        }

        // 깨진 블록이 뒤에 섞임
        writeFile(p, kPem1 + kPemBroken + kPem2, 0644);
        r = transmit::loadCaBundle(p);
        CHECK(r.ok && r.markers == 3 && r.certs == 2 && r.pem == kPem1 + kPem2,
              "valid + broken + valid -> 2 parsed, broken one left out (certs=%d)", r.certs);

        r = transmit::loadCaBundle(path("missing.pem"));
        CHECK(!r.ok, "missing -> refused");

        struct stat st {};
        if (::stat(transmit::kDefaultCaBundle, &st) == 0) {
            r = transmit::loadCaBundle(transmit::kDefaultCaBundle);
            CHECK(r.ok && r.certs > 50 && r.certs == r.markers, "system bundle parses fully (certs=%d markers=%d err=%s)",
                  r.certs, r.markers, r.error.c_str());
            std::printf("  info: %s has %d certificates (all parsed by OpenSSL)\n", transmit::kDefaultCaBundle,
                        r.certs);
        } else {
            ++g_skip;
            std::printf("  SKIP system bundle: %s not present\n", transmit::kDefaultCaBundle);
        }
        ::unlink(p.c_str());
    }

    // ------------------------------------------------------------------
    void testPrepare() {
        std::printf("[5] prepareTransmitSecurity rules\n");
        const std::string ca = path("ca.pem");
        const std::string sec = path("secret");
        writeFile(ca, kPem1, 0644);
        writeFile(sec, kSecret + "\n", 0600);

        transmit::SecurityInput in;
        in.tls = true;
        in.ca_file = ca;
        in.secret_file = sec;
        in.camera_id = "cam-dev-1";

        // a) 운영 형태
        auto s = transmit::prepareTransmitSecurity(in);
        CHECK(s.ok, "tls + CA + secret + camera -> ok (err=%s)", s.error.c_str());
        CHECK(s.channel.tls && s.channel.root_certs_pem == kPem1 && s.ca_certs == 1, "channel carries the CA PEM");
        CHECK(s.credential.enabled() && s.credential.secret == kSecret && s.credential.camera_id == "cam-dev-1",
              "credential loaded");
        CHECK(s.warnings.empty(), "no warnings");
        CHECK(!contains(s.summary, kSecret) && contains(s.summary, "device auth=on"),
              "summary has no secret (summary=%s)", s.summary.c_str());

        // b) TLS 인데 비밀번호 파일 없음
        auto in2 = in;
        in2.secret_file.clear();
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(!s.ok && contains(s.error, "DEVICE_SECRET_FILE"), "tls without secret -> refused (err=%s)",
              s.error.c_str());

        // c) CA 못 읽음
        in2 = in;
        in2.ca_file = path("missing.pem");
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(!s.ok && contains(s.error, "GRPC_TLS_CA_FILE"), "bad CA -> refused (err=%s)", s.error.c_str());

        // d) 인증 켜짐 + CAMERA_ID 없음
        in2 = in;
        in2.camera_id.clear();
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(!s.ok && contains(s.error, "CAMERA_ID"), "empty camera id -> refused (err=%s)", s.error.c_str());

        // e) CAMERA_ID 형식 위반
        in2 = in;
        in2.camera_id = "cam 1";
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(!s.ok && contains(s.error, "CAMERA_ID"), "camera id with space -> refused");

        // f) 평문 + 비밀번호 + loopback → 경고 (error 아님)
        in2 = in;
        in2.tls = false;
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.credential.enabled() && !s.channel.tls, "plaintext + secret -> ok (err=%s)", s.error.c_str());
        CHECK(s.warnings.size() == 1 && contains(s.warnings[0], "PLAINTEXT") && s.alerts.empty(),
              "plaintext loopback -> warning only");
        CHECK(s.channel.root_certs_pem.empty(), "no CA read in plaintext mode");

        // f2) 평문 + 원격 주소 → alert(error 급), 비밀번호 유무 모두
        in2.server_address = "192.168.0.10:50051";
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.alerts.size() == 1 && contains(s.alerts[0], "device secret and event data") &&
              contains(s.alerts[0], "dev only") && s.warnings.empty(),
              "plaintext remote + secret -> alert (alerts=%zu)", s.alerts.size());
        in2.secret_file.clear();
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.alerts.size() == 1 && contains(s.alerts[0], "event data are sent in PLAINTEXT") &&
              !contains(s.alerts[0], "device secret"),
              "plaintext remote without secret -> alert too");
        in2.server_address = "localhost:50051";
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.alerts.empty() && s.warnings.empty(), "plaintext loopback without secret -> quiet");

        // g) 평문 + 인증 없음 (예전 목 서버) → 경고 없음, CA 파일이 없어도 됨
        in2 = in;
        in2.tls = false;
        in2.secret_file.clear();
        in2.ca_file = path("missing.pem");
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && !s.credential.enabled() && s.warnings.empty() && contains(s.summary, "device auth=off"),
              "plaintext without auth -> ok, quiet (err=%s)", s.error.c_str());

        // h) 평문 + server name override → 무시 경고
        in2.server_name_override = "localhost";
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.warnings.size() == 1 && contains(s.warnings[0], "GRPC_TLS_SERVER_NAME"),
              "override ignored warning");

        // i) 비밀번호 파일 권한이 열려 있음
        writeFile(sec, kSecret + "\n", 0644);
        s = transmit::prepareTransmitSecurity(in);
        CHECK(!s.ok && contains(s.error, "chmod 600"), "0644 secret -> refused (err=%s)", s.error.c_str());
        writeFile(sec, kSecret + "\n", 0600);

        // j) TLS + override 전달
        in2 = in;
        in2.server_name_override = "localhost";
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.channel.server_name_override == "localhost" && contains(s.summary, "server_name_override"),
              "override passed to channel");
        CHECK(s.warnings.size() == 1 && contains(s.warnings[0], "development only"), "override warns in TLS mode");

        // k) CA 묶음에 깨진 블록 섞임 → 시작은 하되 경고
        writeFile(ca, kPemBroken + kPem1, 0644);
        s = transmit::prepareTransmitSecurity(in);
        CHECK(s.ok && s.ca_certs == 1 && s.warnings.size() == 1 && contains(s.warnings[0], "do not parse") &&
                  s.channel.root_certs_pem == kPem1,
              "partly broken CA bundle -> warning, channel gets only the good block");
        // l) 마커만 있는 CA → 거부
        writeFile(ca, kPemBroken, 0644);
        s = transmit::prepareTransmitSecurity(in);
        CHECK(!s.ok && contains(s.error, "no parsable"), "markers-only CA bundle -> refused (err=%s)", s.error.c_str());

        ::unlink(ca.c_str());
        ::unlink(sec.c_str());
    }

    // ------------------------------------------------------------------
    void testClock() {
        std::printf("[6] clock sanity\n");
        const std::time_t b = transmit::buildDateUtc();
        CHECK(b > 1767225600, "build date parsed and after 2026-01-01 (got %lld)", static_cast<long long>(b));
        CHECK(transmit::clockLooksUnsynced(b - 2 * 86400, b), "two days before build -> unsynced");
        CHECK(!transmit::clockLooksUnsynced(b - 3600, b), "one hour before build (timezone) -> fine");
        CHECK(!transmit::clockLooksUnsynced(b + 86400 * 365, b), "a year later -> fine");
        CHECK(!transmit::clockLooksUnsynced(0, 0), "unknown build date -> no judgement");
        CHECK(transmit::clockLooksUnsynced(0, b), "epoch clock (no RTC) -> unsynced");
    }

    // ------------------------------------------------------------------
    void testLoopback() {
        std::printf("[10] loopback address rule (plaintext remote alert)\n");
        for (const char* a : {"", "localhost:50051", "LOCALHOST:1", "localhost", "127.0.0.1:50051", "127.1.2.3:5",
                              "[::1]:50051", "::1", "dns:///localhost:50051", "ipv4:127.0.0.1:1", "unix:/tmp/s.sock"})
            CHECK(transmit::isLoopbackAddress(a), "loopback: '%s'", a);
        for (const char* a : {"10.0.0.5:50051", "192.168.0.10:50051", "api.example.com:443", "dns:///api.example.com:443",
                              "[2001:db8::1]:443", "128.0.0.1:1", "localhost.example.com:443", "127.0.0.1.evil.com:443",
                              "0.0.0.0:50051"})
            CHECK(!transmit::isLoopbackAddress(a), "remote: '%s'", a);
    }

    // ------------------------------------------------------------------
    void testClassification() {
        std::printf("[7] gRPC status classification, auth signal, message sanitizing\n");
        using transmit::SendOutcome;
        using clip::ClipOutcome;
        struct Row { int code; bool accepted; SendOutcome ev; ClipOutcome cl; bool authed; const char* what; };
        const Row rows[] = {
            {0, true, SendOutcome::Ok, ClipOutcome::Ok, true, "OK accepted"},
            {0, false, SendOutcome::Permanent, ClipOutcome::Permanent, true, "OK accepted=false"},
            {14, false, SendOutcome::Transient, ClipOutcome::Transient, false, "UNAVAILABLE (also TLS handshake failure)"},
            {4, false, SendOutcome::Transient, ClipOutcome::Transient, false, "DEADLINE_EXCEEDED"},
            {8, false, SendOutcome::Transient, ClipOutcome::Transient, false, "RESOURCE_EXHAUSTED"},
            {16, false, SendOutcome::Unauthorized, ClipOutcome::Unauthorized, false, "UNAUTHENTICATED"},
            {7, false, SendOutcome::Permanent, ClipOutcome::Permanent, true, "PERMISSION_DENIED (body camera_id)"},
            {12, false, SendOutcome::Permanent, ClipOutcome::Unsupported, false, "UNIMPLEMENTED"},
            {3, false, SendOutcome::Permanent, ClipOutcome::Permanent, true, "INVALID_ARGUMENT"},
            // 클립만 Transient: nginx 직접 오류 + RST_STREAM → 13 (통합 시험 T7·T9 실측). 이벤트는 그대로
            {13, false, SendOutcome::Permanent, ClipOutcome::Transient, false, "INTERNAL (clip: proxy RST path)"},
            {1, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "CANCELLED"},
            {2, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "UNKNOWN (nginx HTTP 500)"},
            {10, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "ABORTED"},
            {15, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "DATA_LOSS"},
            {17, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "out of range 17"},
            {-1, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "out of range -1"},
            {99, false, SendOutcome::Permanent, ClipOutcome::Permanent, false, "out of range 99"},
        };
        for (const auto& r : rows) {
            CHECK(transmit::classifySendStatus(r.code, r.accepted) == r.ev, "event: %s", r.what);
            CHECK(transmit::classifyClipStatus(r.code, r.accepted) == r.cl, "clip: %s", r.what);
            CHECK(transmit::statusImpliesAuthenticated(r.code) == r.authed, "auth signal: %s", r.what);
        }
        // N1: 서버 메시지 다듬기
        CHECK(transmit::sanitizeServerMessage("invalid device credentials") == "invalid device credentials",
              "short clean message unchanged");
        CHECK(transmit::sanitizeServerMessage("line1\nline2\r\t\x1b[31m") == "line1?line2???[31m",
              "control chars replaced (got %s)", transmit::sanitizeServerMessage("line1\nline2\r\t\x1b[31m").c_str());
        const std::string longmsg(5000, 'h');
        const std::string cut = transmit::sanitizeServerMessage(longmsg);
        CHECK(cut.size() == 203 && cut.substr(200) == "...", "long message cut to 200 + '...' (size=%zu)", cut.size());
        CHECK(transmit::sanitizeServerMessage(std::string(200, 'x')).size() == 200, "exactly 200 not cut");
    }

    // ------------------------------------------------------------------
    // AuthGate 단위 시험: now 를 인자로 받으므로 실제 시간과 무관하게 결정적.
    void testAuthGate() {
        std::printf("[11] AuthGate backoff math, shared rounds, reports (synthetic clock)\n");
        using transmit::AuthGate;
        using std::chrono::milliseconds;
        const auto t0 = AuthGate::Clock::time_point{} + std::chrono::hours(1);
        {
            AuthGate g(AuthGate::Params{milliseconds(1000), milliseconds(4000), milliseconds(10000)});
            CHECK(!g.blocked() && !g.holdUntil(t0), "starts open");
            auto r = g.reject(t0);
            CHECK(r.report == AuthGate::Report::First && r.next_in == milliseconds(1000) && r.rejections == 1,
                  "first rejection: report First, next 1000 (got %lld)", static_cast<long long>(r.next_in.count()));
            CHECK(g.holdUntil(t0 + milliseconds(999)).has_value() && !g.holdUntil(t0 + milliseconds(1000)),
                  "held until retry time, open at retry time");
            // 같은 회차: 다른 워커가 보류 전에 보낸 요청이 늦게 거부됨 → 간격을 다시 늘리지 않는다
            r = g.reject(t0 + milliseconds(5));
            CHECK(r.next_in == milliseconds(995) && r.report == AuthGate::Report::Quiet && r.rejections == 2,
                  "same round: no second escalation (next=%lld)", static_cast<long long>(r.next_in.count()));
            // 다음 회차들: 2000, 4000(상한), 4000
            r = g.reject(t0 + milliseconds(1000));
            CHECK(r.next_in == milliseconds(2000), "round 2: 2000 (got %lld)", static_cast<long long>(r.next_in.count()));
            r = g.reject(t0 + milliseconds(3000));
            CHECK(r.next_in == milliseconds(4000), "round 3: 4000 cap (got %lld)", static_cast<long long>(r.next_in.count()));
            r = g.reject(t0 + milliseconds(7000));
            CHECK(r.next_in == milliseconds(4000), "round 4: stays at cap");
            // 요약 주기(10 s) 도래 → Summary, 마지막 보고 이후 거부 수
            r = g.reject(t0 + milliseconds(11000));
            CHECK(r.report == AuthGate::Report::Summary && r.since_last_report == 5 && r.blocked_for.count() == 11,
                  "summary after log_every (since=%llu blocked=%llds)", static_cast<unsigned long long>(r.since_last_report),
                  static_cast<long long>(r.blocked_for.count()));
            auto a = g.accept(t0 + milliseconds(12000));
            CHECK(a.recovered && a.rejections == 6 && a.blocked_for.count() == 12 && !g.blocked(),
                  "accept: recovered with this episode's count (rej=%llu)", static_cast<unsigned long long>(a.rejections));
            a = g.accept(t0 + milliseconds(12001));
            CHECK(!a.recovered, "second accept: nothing to recover");
            // 새 구간: 간격·횟수 처음부터 (복구 로그 수는 구간 단위)
            r = g.reject(t0 + milliseconds(20000));
            CHECK(r.report == AuthGate::Report::First && r.next_in == milliseconds(1000) && r.rejections == 1,
                  "new episode starts from base and count 1");
        }
        {
            // N8: 하한 — Params 직접 경로에서 0 이 들어와도 서버를 두드리지 않게
            AuthGate g(AuthGate::Params{milliseconds(0), milliseconds(0), milliseconds(0)});
            CHECK(g.params().base == AuthGate::kMinBase && g.params().max >= g.params().base,
                  "base clamped to %lld ms", static_cast<long long>(AuthGate::kMinBase.count()));
            const auto r = g.reject(t0);
            CHECK(r.next_in == AuthGate::kMinBase, "clamped base used");
        }
    }

    // spdlog 출력을 문자열로 잡는다 (로그 수준·횟수 검증).
    struct LogCapture {
        std::ostringstream os;
        std::shared_ptr<spdlog::logger> prev;
        LogCapture() {
            prev = spdlog::default_logger();
            auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(os);
            auto lg = std::make_shared<spdlog::logger>("capture", sink);
            lg->set_level(spdlog::level::info);
            lg->set_pattern("%l %v");
            spdlog::set_default_logger(lg);
        }
        ~LogCapture() { spdlog::set_default_logger(prev); }
        std::size_t count(const std::string& needle) const {
            const std::string s = os.str();
            std::size_t n = 0;
            for (auto p = s.find(needle); p != std::string::npos; p = s.find(needle, p + 1)) ++n;
            return n;
        }
    };

    // 스크립트대로 결과를 돌려주는 가짜 sender. 스크립트가 끝나면 Ok.
    struct Step { transmit::SendOutcome outcome; bool authed; bool exhausted = false; };
    struct FakeSender : transmit::IEventSender {
        std::deque<Step> script;
        std::vector<std::string> calls;
        std::vector<std::chrono::steady_clock::time_point> at;
        std::chrono::milliseconds ok_delay{0};
        void push(transmit::SendOutcome o, bool authed = false) { script.push_back({o, authed, false}); }
        // RESOURCE_EXHAUSTED: 분류는 Transient 그대로, 표시만 붙는다
        void pushExhausted(int n = 1) { for (int i = 0; i < n; ++i) script.push_back({transmit::SendOutcome::Transient, false, true}); }
        transmit::SendResult sendOnce(const std::string& record) override {
            calls.push_back(record);
            at.push_back(std::chrono::steady_clock::now());
            transmit::SendResult r;
            r.event_id = record;
            if (script.empty()) {
                if (ok_delay.count() > 0) std::this_thread::sleep_for(ok_delay);
                r.outcome = transmit::SendOutcome::Ok;
                r.server_authenticated = true;
            } else {
                r.outcome = script.front().outcome;
                r.server_authenticated = script.front().authed;
                r.resource_exhausted = script.front().exhausted;
                script.pop_front();
                r.detail = r.resource_exhausted ? "grpc 8: received message larger than max"
                         : r.outcome == transmit::SendOutcome::Unauthorized ? "grpc 16: invalid device credentials"
                         : r.outcome == transmit::SendOutcome::Transient   ? "grpc 14: failed to connect to all addresses"
                                                                            : "grpc 7: camera_id mismatch";
            }
            return r;
        }
    };

    // 메모리 대신 쓰는 가짜 저장소 (Redis 모드 경로). 어떤 연산이 불렸는지 센다.
    struct FakeStore : transmit::IEventStore {
        std::deque<std::string> q;
        int removed = 0, dead_lettered = 0;
        transmit::StoreStatus append(const std::string& r) override { q.push_back(r); return transmit::StoreStatus::Ok; }
        transmit::PeekResult peekOldest() override {
            transmit::PeekResult p;
            if (q.empty()) { p.status = transmit::StoreStatus::Empty; return p; }
            p.status = transmit::StoreStatus::Ok;
            p.record = q.front();
            return p;
        }
        transmit::StoreStatus removeOldest(const std::string& e) override {
            if (q.empty() || q.front() != e) return transmit::StoreStatus::Mismatch;
            q.pop_front(); ++removed; return transmit::StoreStatus::Ok;
        }
        std::vector<std::string> dead;   // dead-letter 에 실제로 들어간 bytes
        int dead_fail = 0;               // 남은 dead-letter 실패 횟수(저장소 오류 흉내), 시도 수는 dead_tries
        int dead_tries = 0;
        using transmit::IEventStore::deadLetterOldest;
        transmit::StoreStatus deadLetterOldest(const std::string& e, const std::string& stored) override {
            ++dead_tries;
            if (dead_fail > 0) { --dead_fail; return transmit::StoreStatus::Error; }
            if (q.empty() || q.front() != e) return transmit::StoreStatus::Mismatch;
            q.pop_front(); ++dead_lettered; dead.push_back(stored); return transmit::StoreStatus::Ok;
        }
        std::int64_t pendingCount() override { return static_cast<std::int64_t>(q.size()); }
        bool available() const override { return true; }
        std::uint64_t droppedCount() const override { return 0; }
        std::uint64_t deadLetteredCount() const override { return static_cast<std::uint64_t>(dead_lettered); }
    };

    // 시간 의존 시험은 간격을 넉넉히(200 ms 단위) — 느린 CI/노트북 부하에서도 흔들리지 않게.
    constexpr std::chrono::milliseconds kAuthBase{200};
    constexpr std::chrono::milliseconds kAuthMax{600};

    transmit::EventForwarder::Params fastParams() {
        transmit::EventForwarder::Params p;
        p.camera_id = "cam-test";
        p.backoff_base = std::chrono::milliseconds(5);
        p.backoff_max = std::chrono::milliseconds(20);
        p.idle_tick = std::chrono::milliseconds(2);
        p.log_every_sent = 0;
        p.auth_backoff_base = kAuthBase;
        p.auth_backoff_max = kAuthMax;
        p.auth_log_every = std::chrono::milliseconds(60000);
        return p;
    }

    // 이벤트 i → 레코드 "rec<timestamp>" (forwarder 의 수용 순서 검증용)
    std::string encodeTs(const graph::Event& ev, const transmit::EventStamp&) {
        return "rec" + std::to_string(ev.timestamp_ns);
    }

    void pushEvents(common::BoundedQueue<graph::Event>& q, int n) {
        for (int i = 1; i <= n; ++i) {
            graph::Event ev;
            ev.timestamp_ns = static_cast<std::uint64_t>(i);
            q.push(ev);
        }
    }

    template <class Pred>
    bool runUntil(transmit::EventForwarder& f, Pred done, std::chrono::milliseconds limit) {
        const auto end = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < end) {
            f.step();
            if (done()) return true;
        }
        return false;
    }

    void drain(transmit::EventForwarder& f, common::BoundedQueue<graph::Event>& q) {
        q.shutdown();
        const auto lvl = spdlog::default_logger()->level();
        spdlog::default_logger()->set_level(spdlog::level::off);
        while (f.step()) {}
        spdlog::default_logger()->set_level(lvl);
    }

    double gapMs(const std::vector<std::chrono::steady_clock::time_point>& at, std::size_t i) {
        return std::chrono::duration<double, std::milli>(at[i] - at[i - 1]).count();
    }

    // J1: forwarder 가 스탬프에 판정 시각을 넘기는지 (judged − wall = steady 간격, judged 0 → 같음)
    void testForwarderJudgedStamp() {
        std::printf("[8j] EventForwarder: stamp carries the judged wall time\n");
        common::BoundedQueue<graph::Event> q(16);
        FakeSender s;
        std::vector<long long> diff;
        transmit::EventForwarder f(fastParams(), q, s, nullptr,
                                   [&](const graph::Event& ev, const transmit::EventStamp& st) {
                                       diff.push_back(st.judged_wall_ms - st.wall_time_unix_ms);
                                       return encodeTs(ev, st);
                                   });
        const auto now = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                        std::chrono::steady_clock::now().time_since_epoch()).count());
        graph::Event fall;
        fall.timestamp_ns = now - 3'000'000'000ULL;   // 발생 = 판정 − 2 s
        fall.judged_ns = now - 1'000'000'000ULL;
        graph::Event plain;
        plain.timestamp_ns = now - 500'000'000ULL;   // judged_ns 0
        q.push(fall);
        q.push(plain);
        const bool ok = runUntil(f, [&] { return diff.size() == 2; }, std::chrono::milliseconds(2000));
        CHECK(ok && diff[0] == 2000 && diff[1] == 0, "judged - wall = 2000 ms and 0 (got %lld, %lld)",
              diff.empty() ? -1LL : diff[0], diff.size() < 2 ? -1LL : diff[1]);
        drain(f, q);
    }

    void testForwarderUnauthorized() {
        std::printf("[8] EventForwarder: Unauthorized holds records\n");
        using O = transmit::SendOutcome;
        {
            LogCapture cap;
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            for (int i = 0; i < 4; ++i) s.push(O::Unauthorized);
            s.ok_delay = std::chrono::milliseconds(2);
            transmit::EventForwarder f(fastParams(), q, s, nullptr, encodeTs);
            pushEvents(q, 3);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 3; }, std::chrono::milliseconds(5000));
            const auto st = f.stats();
            CHECK(ok && st.sent == 3, "all 3 delivered after credentials fixed (sent=%llu)",
                  static_cast<unsigned long long>(st.sent));
            CHECK(st.auth_failures == 4, "4 rejections counted (got %llu)", static_cast<unsigned long long>(st.auth_failures));
            CHECK(st.dead_lettered == 0 && st.rejected_dropped == 0 && st.memory_dropped == 0,
                  "nothing dropped or dead-lettered");
            CHECK(s.calls.size() == 7, "7 calls = 4 rejected + 3 ok (got %zu)", s.calls.size());
            bool same = s.calls.size() >= 5;
            for (std::size_t i = 0; i < 5 && i < s.calls.size(); ++i) same = same && s.calls[i] == "rec1";
            CHECK(same, "the same head record is retried while unauthorized");
            CHECK(s.calls.size() == 7 && s.calls[5] == "rec2" && s.calls[6] == "rec3", "then the rest in order");
            if (s.at.size() >= 5) {
                // 기대 간격 200/400/600(상한)/600 ms. 하한은 0.95배, 상한은 +250 ms 여유.
                const double g[4] = {gapMs(s.at, 1), gapMs(s.at, 2), gapMs(s.at, 3), gapMs(s.at, 4)};
                const double e[4] = {200, 400, 600, 600};
                bool in_range = true;
                for (int i = 0; i < 4; ++i) in_range = in_range && g[i] >= e[i] * 0.95 && g[i] < e[i] + 250;
                CHECK(in_range, "auth backoff 200/400/600/600 ms (got %.0f/%.0f/%.0f/%.0f)", g[0], g[1], g[2], g[3]);
            }
            CHECK(cap.count("error transmit: server rejected device credentials") == 1, "first rejection logged once at error");
            CHECK(cap.count("device credentials accepted again") == 1 && cap.count("4 rejection(s) in this episode") == 1,
                  "recovery logged once with the episode count");
            const auto l = f.rpcLatency();
            CHECK(l.count == 3 && l.p50_ms >= 1.9 && l.max_ms >= l.p95_ms && l.p95_ms >= l.p50_ms,
                  "rpc latency over ok sends only (n=%zu p50=%.2f p95=%.2f max=%.2f)", l.count, l.p50_ms, l.p95_ms, l.max_ms);
            CHECK(st.rpc_ok == 3 && st.rpc_ok_max_us >= 1900, "rpc stats counters (n=%llu max_us=%llu)",
                  static_cast<unsigned long long>(st.rpc_ok), static_cast<unsigned long long>(st.rpc_ok_max_us));
            drain(f, q);
        }
        {
            // Redis 모드(가짜 저장소): Unauthorized 동안 deadLetterOldest·removeOldest 를 부르지 않는다
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.push(O::Unauthorized);
            s.push(O::Unauthorized);
            FakeStore store;
            spdlog::default_logger()->set_level(spdlog::level::off);
            transmit::EventForwarder f(fastParams(), q, s, &store, encodeTs);
            pushEvents(q, 2);
            runUntil(f, [&] { return f.stats().auth_failures == 2; }, std::chrono::milliseconds(3000));
            CHECK(store.dead_lettered == 0 && store.removed == 0 && store.q.size() == 2,
                  "store mode: rejected records stay in the store (dead=%d removed=%d size=%zu)", store.dead_lettered,
                  store.removed, store.q.size());
            const bool ok = runUntil(f, [&] { return f.stats().sent == 2; }, std::chrono::milliseconds(3000));
            CHECK(ok && store.removed == 2 && store.dead_lettered == 0 && store.q.empty(), "store mode: drained in order after ok");
            drain(f, q);
            spdlog::default_logger()->set_level(spdlog::level::warn);
        }
        {
            // Unauthorized ↔ Transient 교차: 어느 것도 버리지 않는다
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.push(O::Unauthorized);
            s.push(O::Transient);
            s.push(O::Unauthorized);
            s.push(O::Transient);
            spdlog::default_logger()->set_level(spdlog::level::off);
            transmit::EventForwarder f(fastParams(), q, s, nullptr, encodeTs);
            pushEvents(q, 2);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 2; }, std::chrono::milliseconds(5000));
            const auto st = f.stats();
            CHECK(ok && st.auth_failures == 2 && st.transient_failures == 2 && st.rejected_dropped == 0 &&
                      st.memory_dropped == 0 && s.calls.size() == 6 && s.calls[4] == "rec1" && s.calls[5] == "rec2",
                  "U/T/U/T then ok: all kept, order kept (calls=%zu)", s.calls.size());
            drain(f, q);
            spdlog::default_logger()->set_level(spdlog::level::warn);
        }
        {
            // Permanent: 인증 통과 신호(PERMISSION_DENIED)면 보류 해제, nginx 류(UNKNOWN)면 보류 유지 (N2)
            for (const bool authed : {true, false}) {
                common::BoundedQueue<graph::Event> q(16);
                FakeSender s;
                s.push(O::Unauthorized);
                s.push(O::Permanent, authed);
                transmit::AuthGate gate(transmit::AuthGate::Params{kAuthBase, kAuthMax, std::chrono::milliseconds(60000)});
                auto p = fastParams();
                p.auth_gate = &gate;
                spdlog::default_logger()->set_level(spdlog::level::off);
                transmit::EventForwarder f(p, q, s, nullptr, encodeTs);
                pushEvents(q, 2);
                runUntil(f, [&] { return s.calls.size() == 2; }, std::chrono::milliseconds(3000));
                CHECK(f.stats().rejected_dropped == 1 && gate.blocked() == !authed,
                      "permanent (authed=%d): record dropped, gate %s", authed, authed ? "released" : "kept");
                drain(f, q);
                spdlog::default_logger()->set_level(spdlog::level::warn);
            }
        }
        {
            // 장기 Transient 진단: after(100 ms) 지나면 error 1회, every(10 s) 안에는 반복 안 함. 빈 hint 면 없음.
            for (const bool with_hint : {true, false}) {
                LogCapture cap;
                common::BoundedQueue<graph::Event> q(16);
                FakeSender s;
                for (int i = 0; i < 1000; ++i) s.push(O::Transient);
                auto p = fastParams();
                if (with_hint) p.unavailable_hint = "CHECK-TLS-HINT";
                p.unavailable_hint_after = std::chrono::milliseconds(100);
                p.unavailable_hint_every = std::chrono::milliseconds(10000);
                transmit::EventForwarder f(p, q, s, nullptr, encodeTs);
                pushEvents(q, 1);
                runUntil(f, [] { return false; }, std::chrono::milliseconds(400));
                if (with_hint)
                    CHECK(cap.count("CHECK-TLS-HINT") == 1 && cap.count("error transmit: server unreachable for") == 1,
                          "hint logged once after 100 ms (count=%zu)", cap.count("CHECK-TLS-HINT"));
                else
                    CHECK(cap.count("server unreachable for") == 0, "no hint when hint is empty");
                CHECK(f.stats().sent == 0 && f.stats().memory_pending == 1, "record kept during outage");
                drain(f, q);
            }
        }
    }

    // ------------------------------------------------------------------
    struct FakeClipSender : clip::IClipSender {
        std::deque<clip::ClipOutcome> script;
        std::atomic<int> calls{0};
        std::string encodeMeta(const clip::ClipMeta& m) const override { return m.event_id; }
        clip::ClipSendResult sendOnce(const std::string&, const std::string&) override {
            ++calls;
            clip::ClipSendResult r;
            if (script.empty()) {
                r.outcome = clip::ClipOutcome::Ok;
                r.server_authenticated = true;
            } else {
                r.outcome = script.front();
                script.pop_front();
                r.detail = "grpc 16: invalid device credentials";
            }
            return r;
        }
        void cancel() override {}
    };

    // cancel() 될 때까지 막혀 있다가 Unauthorized 를 돌려준다 (종료 중 도착한 결과 흉내).
    struct BlockingClipSender : clip::IClipSender {
        std::mutex m;
        std::condition_variable cv;
        bool cancelled = false;
        std::atomic<bool> entered{false};
        std::string encodeMeta(const clip::ClipMeta& m2) const override { return m2.event_id; }
        clip::ClipSendResult sendOnce(const std::string&, const std::string&) override {
            entered = true;
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return cancelled; });
            clip::ClipSendResult r;
            r.outcome = clip::ClipOutcome::Unauthorized;
            r.detail = "grpc 16: invalid device credentials";
            return r;
        }
        void cancel() override {
            { std::lock_guard<std::mutex> lk(m); cancelled = true; }
            cv.notify_all();
        }
    };

    template <class Pred>
    bool waitUntil(Pred p, std::chrono::milliseconds limit) {
        const auto end = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < end) {
            if (p()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return p();
    }

    // [18] dead-letter 필터 (post-freeze F 후속: 거부된 레코드에서 장면 사진을 뺀다 — 여기서는 proto 없이 가짜 필터)
    void testForwarderDeadLetterFilter() {
        std::printf("[18] EventForwarder: dead-letter stores the filtered record\n");
        using O = transmit::SendOutcome;
        const auto lvl = spdlog::default_logger()->level();
        spdlog::default_logger()->set_level(spdlog::level::off);
        auto run = [&](transmit::EventForwarder::DeadLetterFilter filter, bool with_store, FakeStore& store,
                       transmit::EventForwarder::Stats& st, std::vector<std::string>& sent) {
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.push(O::Permanent, true);   // rec1 거부, rec2 는 Ok
            transmit::EventForwarder f(fastParams(), q, s, with_store ? &store : nullptr, encodeTs);
            if (filter) f.setDeadLetterFilter(std::move(filter));
            pushEvents(q, 2);
            runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(3000));
            st = f.stats();
            sent = s.calls;
            drain(f, q);
        };
        transmit::EventForwarder::Stats st;
        std::vector<std::string> sent;
        {
            FakeStore store;
            run([](const std::string& r) { return r + "-stripped"; }, true, store, st, sent);
            CHECK(store.dead == std::vector<std::string>{"rec1-stripped"} && st.dead_lettered == 1 && store.q.empty() &&
                      sent == (std::vector<std::string>{"rec1", "rec2"}),
                  "filter applied: dead-letter holds '%s', the original was sent, next record proceeds",
                  store.dead.empty() ? "-" : store.dead[0].c_str());
        }
        {
            FakeStore store;
            run(nullptr, true, store, st, sent);
            CHECK(store.dead == std::vector<std::string>{"rec1"} && st.dead_lettered == 1, "no filter: stored unchanged");
        }
        {
            FakeStore store;
            run([](const std::string&) -> std::string { throw std::runtime_error("boom"); }, true, store, st, sent);
            FakeStore store2;
            transmit::EventForwarder::Stats st2;
            run([](const std::string&) { return std::string(); }, true, store2, st2, sent);
            CHECK(store.dead == std::vector<std::string>{"rec1"} && st.dead_lettered == 1 &&
                      store2.dead == std::vector<std::string>{"rec1"} && st2.dead_lettered == 1,
                  "filter throws / returns empty: the original is stored, nothing lost");
        }
        {
            FakeStore unused;
            int called = 0;
            run([&](const std::string& r) { ++called; return r; }, false, unused, st, sent);
            CHECK(st.rejected_dropped == 1 && st.dead_lettered == 0 && called == 0 && st.sent == 1,
                  "memory mode: rejected record dropped as before, filter not called");
        }
        {   // dead-letter 이동이 실패하면(저장소 오류) 같은 레코드를 쉬지 않고 다시 보내지 않는다: idle_tick 뒤에 다시 본다
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            for (int i = 0; i < 50; ++i) s.push(O::Permanent, true);
            FakeStore store;
            store.dead_fail = 3;
            auto p = fastParams();
            p.idle_tick = std::chrono::milliseconds(50);
            transmit::EventForwarder f(p, q, s, &store, encodeTs);
            pushEvents(q, 1);
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = runUntil(f, [&] { return f.stats().dead_lettered == 1; }, std::chrono::milliseconds(3000));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            // 실패 3 번 + 성공 1 번 = RPC 4 회, 사이마다 idle_tick(50 ms) → 150 ms 이상. backoff 가 없으면 수 ms 에 끝난다
            CHECK(ok && s.calls.size() == 4 && store.dead_tries == 4 && ms >= 140.0 && store.dead == std::vector<std::string>{"rec1"},
                  "dead-letter move fails 3 times: 4 sends spaced by idle_tick (%.0f ms, want >= 140), then moved",
                  ms);
            drain(f, q);
        }
        spdlog::default_logger()->set_level(lvl);
    }

    // [19] 큰 레코드 안전망 (post-freeze F 후속, scene_jpeg 크기 상한을 없앤 대신)
    void testForwarderBigRecord() {
        std::printf("[19] EventForwarder: a big record that keeps getting RESOURCE_EXHAUSTED is dead-lettered\n");
        using O = transmit::SendOutcome;
        constexpr std::size_t kBig = 1024 * 1024 + 4096;
        // 이벤트 1 은 큰 레코드(1 MiB + 4 KB), 나머지는 작다
        auto enc = [](const graph::Event& ev, const transmit::EventStamp&) {
            std::string r = "rec" + std::to_string(ev.timestamp_ns);
            if (ev.timestamp_ns == 1) r.resize(kBig, 'x');
            return r;
        };
        auto strip = [](const std::string& r) { return r.substr(0, 4) + "-stripped"; };
        CHECK(transmit::EventForwarder::Params{}.big_record_bytes == 1048576 &&
                  transmit::EventForwarder::Params{}.big_record_max_exhausted == 5,
              "defaults: 1 MiB, 5 times in a row");
        {   // 큰 레코드 5 번 → dead-letter(장면 뺀 사본), 다음 레코드 진행
            LogCapture cap;
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(5);
            FakeStore store;
            transmit::EventForwarder f(fastParams(), q, s, &store, enc);
            f.setDeadLetterFilter(strip);
            pushEvents(q, 2);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(5000));
            const auto st = f.stats();
            CHECK(ok && s.calls.size() == 6 && s.calls[4].size() == kBig && s.calls[5] == "rec2",
                  "big record sent 5 times, then the next record (calls %zu)", s.calls.size());
            CHECK(store.dead == std::vector<std::string>{"rec1-stripped"} && st.dead_lettered == 1 &&
                      st.big_record_discarded == 1 && st.rejected_dropped == 0 && store.q.empty(),
                  "dead-lettered through the filter (dead=%llu big=%llu)", (unsigned long long)st.dead_lettered,
                  (unsigned long long)st.big_record_discarded);
            CHECK(cap.count("warning transmit: id=") == 1 && cap.count(std::to_string(kBig) + " bytes") == 1 &&
                      cap.count("RESOURCE_EXHAUSTED 5 times in a row") == 1,
                  "one warn with the record size");
            CHECK(st.transient_failures == 5, "all five count as transient failures (%llu)",
                  (unsigned long long)st.transient_failures);
            drain(f, q);
        }
        const auto lvl = spdlog::default_logger()->level();
        spdlog::default_logger()->set_level(spdlog::level::off);
        {   // 작은 레코드는 몇 번을 받아도 계속 재시도
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(12);
            FakeStore store;
            transmit::EventForwarder f(fastParams(), q, s, &store, encodeTs);
            pushEvents(q, 1);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(5000));
            const auto st = f.stats();
            CHECK(ok && s.calls.size() == 13 && st.dead_lettered == 0 && st.big_record_discarded == 0 &&
                      st.transient_failures == 12 && store.removed == 1,
                  "small record: 12 x RESOURCE_EXHAUSTED -> still retried, then sent (calls %zu, dead %llu)",
                  s.calls.size(), (unsigned long long)st.dead_lettered);
            drain(f, q);
        }
        {   // 4 번 뒤 Ok → dead-letter 아님
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(4);
            FakeStore store;
            transmit::EventForwarder f(fastParams(), q, s, &store, enc);
            pushEvents(q, 1);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(5000));
            CHECK(ok && s.calls.size() == 5 && f.stats().dead_lettered == 0 && store.removed == 1 && store.dead.empty(),
                  "4 x exhausted then ok: sent, not dead-lettered (calls %zu)", s.calls.size());
            drain(f, q);
        }
        {   // 중간에 다른 Transient(UNAVAILABLE)가 끼면 다시 0 부터: 4 + 단절 1 + 4 → 그대로, 그 뒤 5 번째에서 dead-letter
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(4);
            s.push(O::Transient);
            s.pushExhausted(5);
            FakeStore store;
            transmit::EventForwarder f(fastParams(), q, s, &store, enc);
            pushEvents(q, 1);
            runUntil(f, [&] { return s.calls.size() >= 9; }, std::chrono::milliseconds(5000));
            const bool kept = f.stats().dead_lettered == 0 && store.q.size() == 1;
            runUntil(f, [&] { return f.stats().dead_lettered == 1; }, std::chrono::milliseconds(5000));
            CHECK(kept && f.stats().dead_lettered == 1 && s.calls.size() == 10,
                  "another result in between resets the count (kept after 4+1+4 %d, dead-lettered on the 5th in a row, calls %zu)",
                  kept, s.calls.size());
            drain(f, q);
        }
        {   // 맨 앞이 다른 큰 레코드로 바뀌면 앞 레코드의 횟수를 이어 세지 않는다: A 4 번 → A 가 밀려남 → B 는 1 번째부터
            auto two_big = [](const graph::Event& ev, const transmit::EventStamp&) {
                std::string r = "rec" + std::to_string(ev.timestamp_ns);
                r.resize(kBig, static_cast<char>('a' + ev.timestamp_ns));
                return r;
            };
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(4);
            FakeStore store;
            transmit::EventForwarder f(fastParams(), q, s, &store, two_big);
            pushEvents(q, 2);
            runUntil(f, [&] { return s.calls.size() >= 4; }, std::chrono::milliseconds(5000));
            store.q.pop_front();          // 용량 초과로 A 가 밀려난 상황
            s.pushExhausted(4);
            runUntil(f, [&] { return s.calls.size() >= 8; }, std::chrono::milliseconds(5000));
            const bool kept = f.stats().dead_lettered == 0 && store.q.size() == 1;   // B 는 4 번 받았을 뿐
            s.pushExhausted(1);
            runUntil(f, [&] { return f.stats().dead_lettered == 1; }, std::chrono::milliseconds(5000));
            CHECK(kept && f.stats().dead_lettered == 1 && s.calls.size() == 9 && s.calls[4].substr(0, 4) == "rec2",
                  "head changes to another big record: its count starts at 1 (kept after 4 %d, dead-lettered on its 5th, calls %zu)",
                  kept, s.calls.size());
            drain(f, q);
        }
        {   // 내보낸 뒤 다음 레코드는 backoff 처음 간격부터: 큰 레코드 5 번(간격 40→80→160→320) 뒤 다음 레코드가 Transient
            //   1 번 → 그 재시도는 base(40 ms) 뒤. 이어받았다면 640 ms(상한) 뒤다.
            auto p = fastParams();
            p.backoff_base = std::chrono::milliseconds(40);
            p.backoff_max = std::chrono::milliseconds(640);
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(5);
            s.push(O::Transient);
            FakeStore store;
            transmit::EventForwarder f(p, q, s, &store, enc);
            pushEvents(q, 2);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(5000));
            const double gap = s.at.size() == 7 ? gapMs(s.at, 6) : -1.0;
            CHECK(ok && s.calls.size() == 7 && gap >= 35.0 && gap < 300.0,
                  "after the discard the next record retries from the base interval (%.0f ms, want about 40, not 640)", gap);
            drain(f, q);
        }
        {   // 메모리 모드: 폐기하고 다음으로. 끔(0): 큰 레코드도 계속 재시도
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            s.pushExhausted(5);
            transmit::EventForwarder f(fastParams(), q, s, nullptr, enc);
            pushEvents(q, 2);
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(5000));
            const auto st = f.stats();
            common::BoundedQueue<graph::Event> q2(16);
            FakeSender s2;
            s2.pushExhausted(8);
            auto p = fastParams();
            p.big_record_bytes = 0;
            FakeStore store2;
            transmit::EventForwarder f2(p, q2, s2, &store2, enc);
            pushEvents(q2, 1);
            const bool ok2 = runUntil(f2, [&] { return f2.stats().sent == 1; }, std::chrono::milliseconds(5000));
            CHECK(ok && st.rejected_dropped == 1 && st.big_record_discarded == 1 && s.calls.back() == "rec2",
                  "memory mode: big record dropped after 5, next record sent");
            CHECK(ok2 && s2.calls.size() == 9 && f2.stats().dead_lettered == 0, "off (0 bytes): big record retried until ok (calls %zu)",
                  s2.calls.size());
            drain(f, q);
            drain(f2, q2);
        }
        spdlog::default_logger()->set_level(lvl);
    }

    // [20] outbox 가 밀리면 새 UnknownDetected 는 장면 없이 (post-freeze F 후속)
    void testSceneBacklogGuard() {
        std::printf("[20] SceneBacklogGuard: no scene_jpeg for new UnknownDetected while the outbox is backed up\n");
        using Guard = transmit::SceneBacklogGuard;
        using Ms = std::chrono::milliseconds;
        CHECK(Guard::Params{}.skip_pending == 1000, "default threshold 1000 pending");
        {
            LogCapture cap;
            Guard::Params gp;
            gp.skip_pending = 3;
            gp.log_every = Ms(60000);
            Guard g(gp);
            const auto t0 = Guard::Clock::now();
            const bool below = !g.shouldSkip(0, t0) && !g.shouldSkip(2, t0);
            const bool unknown = !g.shouldSkip(-1, t0);
            const bool at = g.shouldSkip(3, t0 + Ms(1));
            bool more = true;
            for (int i = 0; i < 5; ++i) more = more && g.shouldSkip(10 + i, t0 + Ms(1000 * (i + 1)));
            CHECK(below && unknown && at && more && g.active(),
                  "skips at pending >= 3, not below, not when the count is unknown");
            CHECK(cap.count("warning scene: outbox backlog 3 >= 3") == 1 && cap.count("warning scene:") == 1,
                  "first skip warns once, quiet inside the summary interval");
            const bool later = g.shouldSkip(50, t0 + Ms(61001));
            CHECK(later && cap.count("warning scene: outbox backlog still 50") == 1 &&
                      cap.count("6 more UnknownDetected without scene_jpeg (7 in this backlog)") == 1,
                  "summary after 60 s with the count");
            const bool down = !g.shouldSkip(2, t0 + Ms(62000)) && !g.shouldSkip(1, t0 + Ms(62001));
            CHECK(down && !g.active() && cap.count("info scene: outbox backlog is down to 2") == 1 &&
                      cap.count("7 sent without it") == 1,
                  "below the threshold: cleared, info once");
            const bool again = g.shouldSkip(3, t0 + Ms(63000));
            CHECK(again && cap.count("warning scene: outbox backlog 3 >= 3") == 2, "a new backlog warns again");
        }
        {   // hysteresis: 해제는 기준의 90% 아래. 기준 근처에서 오르내려도 로그가 번갈아 찍히지 않는다
            LogCapture cap;
            Guard::Params gp;
            gp.skip_pending = 100;
            gp.log_every = Ms(60000);
            Guard g(gp);
            const auto t0 = Guard::Clock::now();
            const bool idle_band = !g.shouldSkip(95, t0) && !g.shouldSkip(99, t0);   // 꺼진 상태의 90–99: 싣는다
            const bool on = g.shouldSkip(100, t0);
            bool flap = true;
            for (int i = 0; i < 20; ++i) flap = flap && g.shouldSkip(i % 2 ? 101 : 99, t0 + Ms(10 * (i + 1)));
            const bool band = g.shouldSkip(90, t0 + Ms(300)) && g.active();          // 90 = 아직 유지
            CHECK(idle_band && on && flap && band && cap.count("scene:") == 1,
                  "pending moving around the threshold (99/101 x20, then 90): stays on, one warn, no info (%zu lines)",
                  cap.count("scene:"));
            const bool off = !g.shouldSkip(89, t0 + Ms(400)) && !g.active() && !g.shouldSkip(99, t0 + Ms(401));
            CHECK(off && cap.count("info scene: outbox backlog is down to 89 (< 90% of 100)") == 1 && cap.count("scene:") == 2,
                  "released below 90%% (89), info once, 99 after that carries the scene");
        }
        {
            Guard::Params gp;
            gp.skip_pending = 0;
            Guard off(gp);
            CHECK(!off.shouldSkip(1000000) && !off.active(), "0 = off");
        }
        {
            // EventForwarder + 가짜 저장소: main 의 인코더와 같은 모양(장면 있는 Unknown → 대기 수 확인 → 장면 유무).
            // 서버는 계속 Transient(끊김) → outbox 가 쌓인다. 기준 3: 1–3 번째는 장면 있음, 4 번째부터 없음.
            const auto lvl = spdlog::default_logger()->level();
            spdlog::default_logger()->set_level(spdlog::level::off);
            common::BoundedQueue<graph::Event> q(16);
            FakeSender s;
            for (int i = 0; i < 400; ++i) s.push(transmit::SendOutcome::Transient);
            FakeStore store;
            Guard::Params gp;
            gp.skip_pending = 3;
            Guard g(gp);
            auto p = fastParams();
            p.backoff_base = std::chrono::milliseconds(200);   // 수용이 전송보다 먼저 끝나게
            p.backoff_max = std::chrono::milliseconds(200);
            transmit::EventForwarder f(p, q, s, &store,
                [&](const graph::Event& ev, const transmit::EventStamp&) {
                    const auto* u = std::get_if<graph::UnknownData>(&ev.payload);
                    std::string r = "rec" + std::to_string(ev.timestamp_ns);
                    if (!u || u->scene.empty()) return r + "|plain";
                    return r + (g.shouldSkip(store.pendingCount()) ? "|no-scene" : "|scene");
                });
            for (int i = 1; i <= 6; ++i) {
                graph::Event ev;
                ev.timestamp_ns = static_cast<std::uint64_t>(i);
                if (i != 5) {   // 5 번째는 다른 종류(Loitering) — 보호와 무관
                    graph::UnknownData u;
                    u.scene = cv::Mat(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
                    ev.type = graph::EventType::UnknownDetected;
                    ev.payload = u;
                }
                q.push(ev);
            }
            runUntil(f, [&] { return f.stats().accepted == 6; }, std::chrono::milliseconds(3000));
            const std::vector<std::string> want{"rec1|scene", "rec2|scene", "rec3|scene", "rec4|no-scene", "rec5|plain",
                                                "rec6|no-scene"};
            CHECK(std::vector<std::string>(store.q.begin(), store.q.end()) == want,
                  "forwarder: records accepted at pending >= 3 carry no scene, earlier ones and other types unchanged");
            drain(f, q);
            spdlog::default_logger()->set_level(lvl);
        }
    }

    // [21] 장면 JPEG 재사용(SceneJpegMemo). 인코더·훅은 main 의 배선과 같은 순서로 쓴다: 인코더 clear → (직렬화) → store,
    // 훅 takeFor(keyframe) → 비었으면 직접 인코딩. 직렬화는 proto 대신 "rec<ts>|<scene JPEG>" 로 흉내 낸다.
    void testSceneJpegMemo() {
        std::printf("[21] SceneJpegMemo: the clip keyframe reuses the scene JPEG of the same event only\n");
        const auto lvl = spdlog::default_logger()->level();
        spdlog::default_logger()->set_level(spdlog::level::off);
        transmit::SceneJpegMemo memo;
        std::vector<std::string> keyframes;   // 훅이 이벤트마다 만든 대표 이미지 JPEG
        std::vector<int> reused;              // 그 이벤트가 장면 bytes 를 다시 썼는가
        bool empty_after_hook = true;
        common::BoundedQueue<graph::Event> q(16);
        FakeSender s;
        FakeStore store;
        transmit::EventForwarder f(fastParams(), q, s, &store,
            [&](const graph::Event& ev, const transmit::EventStamp&) {
                memo.clear();
                std::string rec = "rec" + std::to_string(ev.timestamp_ns) + "|";
                const auto* u = std::get_if<graph::UnknownData>(&ev.payload);
                if (!u || u->scene.empty()) return rec;
                std::string jpg = transmit::encodeFrameJpeg(u->scene, "check");
                rec += jpg;
                if (ev.timestamp_ns == 3) {   // 최악: 기억한 뒤에 직렬화가 실패 — 훅은 불리지 않는다
                    memo.store(u->scene, std::move(jpg));
                    throw std::runtime_error("serialize failed");
                }
                memo.store(u->scene, std::move(jpg));
                return rec;
            });
        f.setAcceptHook([&](const graph::Event& ev, const transmit::EventStamp&) {
            std::string jpg = memo.takeFor(ev.keyframe);
            reused.push_back(jpg.empty() ? 0 : 1);
            if (jpg.empty()) jpg = transmit::encodeFrameJpeg(ev.keyframe, "check");
            keyframes.push_back(std::move(jpg));
            empty_after_hook = empty_after_hook && memo.empty();
        });
        auto frame = [](int v) {
            cv::Mat m(360, 640, CV_8UC3, cv::Scalar(v, v, v));
            cv::rectangle(m, cv::Rect(10 * v, 20, 100, 200), cv::Scalar(255 - v, 40, 200), -1);
            return m;
        };
        auto unknown = [&](std::uint64_t ts, const cv::Mat& current, bool clip) {
            graph::Event ev;
            ev.timestamp_ns = ts;
            ev.type = graph::EventType::UnknownDetected;
            ev.payload = graph::UnknownData{};
            transmit::attachEventFrames(ev, current, ts, clip, 640, 360);   // 클립 대상이면 keyframe 과 scene 이 같은 버퍼
            return ev;
        };
        // 1: 클립 대상 Unknown → 같은 버퍼 → 다시 씀
        graph::Event e1 = unknown(1, frame(1), true);
        // 2: scene 과 keyframe 이 다른 버퍼(내용도 다름) → 직접 인코딩
        graph::Event e2 = unknown(2, frame(2), true);
        e2.keyframe = frame(9);
        // 3: 인코더가 기억한 뒤 예외 → 훅 없음. 4: 3 의 scene 과 같은 버퍼(같은 포인터)를 keyframe 으로 가진 다른 종류
        //    이벤트 → 3 의 bytes 가 쓰이면 안 된다(4 의 인코더가 clear 로 시작)
        graph::Event e3 = unknown(3, frame(3), true);
        graph::Event e4;
        e4.timestamp_ns = 4;
        e4.keyframe = std::get<graph::UnknownData>(e3.payload).scene;
        // 5: 클립 대상이 아닌 Unknown(keyframe 없음) → 훅은 불리지만 다시 쓰지 않고, 훅 뒤에는 비어 있다
        graph::Event e5 = unknown(5, frame(5), false);
        const bool shared = e1.keyframe.data == std::get<graph::UnknownData>(e1.payload).scene.data &&
                            e4.keyframe.data == std::get<graph::UnknownData>(e3.payload).scene.data && e5.keyframe.empty();
        const std::string scene3 = transmit::encodeFrameJpeg(std::get<graph::UnknownData>(e3.payload).scene, "check");
        for (auto* e : {&e1, &e2, &e3, &e4, &e5}) q.push(*e);
        runUntil(f, [&] { return f.stats().accepted == 4 && f.stats().encode_failed == 1; }, std::chrono::milliseconds(3000));
        drain(f, q);
        spdlog::default_logger()->set_level(lvl);
        const bool counts = shared && keyframes.size() == 4 && reused.size() == 4 && store.q.size() + s.calls.size() >= 4;
        CHECK(counts && f.stats().encode_failed == 1, "five events: four accepted (hook called), one encode failure (hook not called)");
        if (counts) {
            const std::string rec1 = s.calls.empty() ? std::string() : s.calls[0];
            CHECK(reused[0] == 1 && rec1 == "rec1|" + keyframes[0] && keyframes[0].size() > 100,
                  "clip-type Unknown: keyframe bytes are the scene bytes of its record (%zu bytes, reused %d)",
                  keyframes[0].size(), reused[0]);
            CHECK(reused[1] == 0 && keyframes[1] == transmit::encodeFrameJpeg(e2.keyframe, "check") &&
                      keyframes[1] != transmit::encodeFrameJpeg(std::get<graph::UnknownData>(e2.payload).scene, "check"),
                  "different buffer: keyframe is encoded from its own frame (reused %d)", reused[1]);
            CHECK(reused[2] == 0 && keyframes[2] == scene3 && !scene3.empty(),
                  "after an encode exception the stale memo is not handed to the next event with the same pointer (reused %d)",
                  reused[2]);
            CHECK(reused[3] == 0 && keyframes[3].empty() && empty_after_hook && memo.empty(),
                  "non-clip Unknown: nothing reused, memo empty after every hook call");
        }
        {   // 단위: 빈 JPEG·빈 장면은 기억하지 않는다, takeFor 는 한 번만 준다
            transmit::SceneJpegMemo m;
            const cv::Mat a(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
            m.store(a, "");
            const bool none = m.empty() && m.takeFor(a).empty();
            m.store(cv::Mat(), "jpeg");
            const bool none2 = m.empty();
            m.store(a, "jpeg");
            const std::string first = m.takeFor(a);
            CHECK(none && none2 && first == "jpeg" && m.takeFor(a).empty() && m.takeFor(cv::Mat()).empty(),
                  "unit: empty JPEG or scene is not kept, bytes are handed out once");
        }
    }

    void testUploaderUnauthorized() {
        std::printf("[9] ClipUploader: Unauthorized holds clips\n");
        {
            LogCapture cap;
            clip::ClipSpool::Params sp;   // root 빈 값 = 메모리 스풀
            clip::ClipSpool spool(sp);
            FakeClipSender s;
            s.script = {clip::ClipOutcome::Unauthorized, clip::ClipOutcome::Unauthorized};
            clip::ClipUploader::Params up;
            up.auth_retry_base = std::chrono::milliseconds(300);
            up.auth_retry_max = std::chrono::milliseconds(500);
            clip::ClipUploader u(up, spool, s);
            spool.put("ev-1", 1000, ".mp4", "ev-1", std::string(1024, 'x'));

            CHECK(u.step(), "first attempt runs");
            CHECK(s.calls == 1 && u.stats().unauthorized == 1, "rejected once");
            CHECK(!u.step() && s.calls == 1, "held: no send before the retry time (calls=%d)", s.calls.load());
            spool.put("ev-2", 2000, ".mp4", "ev-2", std::string(1024, 'y'));   // 새 클립이 와도
            u.notify();
            CHECK(!u.step() && s.calls == 1, "still held after a new clip arrives (calls=%d)", s.calls.load());
            std::this_thread::sleep_for(std::chrono::milliseconds(350));
            CHECK(u.step() && s.calls == 2 && u.stats().unauthorized == 2, "second attempt after 300 ms");
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            CHECK(!u.step() && s.calls == 2, "doubled interval (500 ms cap) not yet over at 300 ms");
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            CHECK(u.step() && s.calls == 3, "third attempt ok");
            CHECK(u.step() && s.calls == 4, "next clip goes right away");
            const auto st = u.stats();
            CHECK(st.sent == 2 && st.dead == 0 && st.unauthorized == 2, "sent=2 dead=0 (sent=%llu dead=%llu)",
                  static_cast<unsigned long long>(st.sent), static_cast<unsigned long long>(st.dead));
            CHECK(spool.stats().memory == 0 && spool.stats().pending == 0, "spool drained");
            CHECK(cap.count("error clip upload: server rejected device credentials") == 1, "first rejection logged once at error");
            CHECK(cap.count("clip upload: device credentials accepted again") == 1, "recovery logged");
        }
        {
            // 종료 중 도착한 Unauthorized: 취소 결과로 보고 보관(cancelled), 인증 보류는 걸지 않는다
            spdlog::default_logger()->set_level(spdlog::level::off);
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            BlockingClipSender s;
            transmit::AuthGate gate;
            clip::ClipUploader::Params up;
            up.auth_gate = &gate;
            up.idle_tick = std::chrono::milliseconds(20);
            clip::ClipUploader u(up, spool, s);
            spool.put("ev-1", 1000, ".mp4", "ev-1", std::string(1024, 'x'));
            u.start();
            u.notify();
            const bool entered = waitUntil([&] { return s.entered.load(); }, std::chrono::milliseconds(2000));
            u.stop();
            const auto st = u.stats();
            CHECK(entered && st.cancelled == 1 && st.unauthorized == 0 && st.dead == 0 && !gate.blocked() &&
                      spool.stats().memory == 1,
                  "unauthorized during shutdown -> kept as cancelled, gate untouched (cancelled=%llu unauth=%llu)",
                  static_cast<unsigned long long>(st.cancelled), static_cast<unsigned long long>(st.unauthorized));
            spdlog::default_logger()->set_level(spdlog::level::warn);
        }
        {
            // 스레드 모드 + notify: 보류 중엔 notify 로 깨어나도 안 보내고, 보류가 끝나면 스스로 보낸다
            spdlog::default_logger()->set_level(spdlog::level::off);
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            FakeClipSender s;
            transmit::AuthGate gate(transmit::AuthGate::Params{std::chrono::milliseconds(400), std::chrono::milliseconds(400),
                                                               std::chrono::milliseconds(60000)});
            clip::ClipUploader::Params up;
            up.auth_gate = &gate;
            up.idle_tick = std::chrono::milliseconds(20);
            clip::ClipUploader u(up, spool, s);
            gate.reject(transmit::AuthGate::Clock::now());   // 다른 워커가 막 거부당한 상태
            u.start();
            spool.put("ev-1", 1000, ".mp4", "ev-1", std::string(1024, 'x'));
            u.notify();
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            const int early = s.calls.load();
            const bool later = waitUntil([&] { return u.stats().sent == 1; }, std::chrono::milliseconds(2000));
            u.stop();
            CHECK(early == 0 && later && s.calls == 1 && !gate.blocked(),
                  "thread mode: held despite notify (early calls=%d), sent after the hold, gate released", early);
            spdlog::default_logger()->set_level(spdlog::level::warn);
        }
    }

    // ------------------------------------------------------------------
    // 13) Transient 로그: 한 클립만 계속 실패(다른 클립은 나감) → keeping/reachable 이 번갈아 찍히지 않음,
    //     실패가 이어지면 주기 요약 warn
    struct PerClipSender : clip::IClipSender {
        std::string bad;    // 이 event_id 는 항상 INTERNAL(Transient)
        bool all_bad = false;   // 진짜 단절: 모든 클립 Transient
        std::deque<clip::ClipOutcome> forced;   // 있으면 클립과 무관하게 먼저 소비 (Unauthorized 끼워 넣기)
        std::atomic<int> calls{0};
        std::string encodeMeta(const clip::ClipMeta& m) const override { return m.event_id; }
        clip::ClipSendResult sendOnce(const std::string& meta, const std::string&) override {
            ++calls;
            clip::ClipSendResult r;
            if (!forced.empty()) {
                r.outcome = forced.front();
                forced.pop_front();
                r.detail = "grpc 16: invalid device credentials";
                return r;
            }
            if (all_bad || meta == bad) {
                r.outcome = clip::ClipOutcome::Transient;
                r.detail = "grpc 13: Received RST_STREAM with error code 0";
            } else {
                r.outcome = clip::ClipOutcome::Ok;
                r.server_authenticated = true;
            }
            return r;
        }
        void cancel() override {}
    };

    void testUploaderTransientLogs() {
        std::printf("[13] ClipUploader: transient logs (one bad clip, summary)\n");
        {
            LogCapture cap;
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool13";
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            PerClipSender s;
            s.bad = "ev-bad";
            clip::ClipUploader::Params up;
            up.backoff_base = std::chrono::milliseconds(1);
            up.backoff_max = std::chrono::milliseconds(2);
            up.transient_log_every = std::chrono::milliseconds(300);
            clip::ClipUploader u(up, spool, s);

            spool.put("ev-bad", 1000, ".mp4", "ev-bad", std::string(1024, 'x'));
            CHECK(u.step() && u.stats().transient == 1, "bad clip fails");
            for (int i = 0; i < 4; ++i) {   // 새 클립(fresh) 성공 → 막혀 있던 bad 재실패, 반복
                const std::string ev = "ev-" + std::to_string(i);
                spool.put(ev, 2000 + i, ".mp4", ev, std::string(1024, 'y'));
                u.step();
                u.step();
            }
            const auto st = u.stats();
            CHECK(st.sent == 4 && st.transient == 5 && st.dead == 0, "sent=%llu transient=%llu",
                  static_cast<unsigned long long>(st.sent), static_cast<unsigned long long>(st.transient));
            CHECK(cap.count("-> keeping clips, retry with backoff") == 1 && cap.count("server reachable again") == 1,
                  "no flapping: keeping=%zu reachable=%zu", cap.count("-> keeping clips, retry with backoff"),
                  cap.count("server reachable again"));
            CHECK(cap.count("transient failure(s) in the last") == 0, "no summary before the period");
            // 실패 간격은 주기보다 짧게(창 유지), 창 시작부터는 주기를 넘게
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            CHECK(u.step() && u.stats().transient == 6, "bad clip fails again (within the window)");
            CHECK(cap.count("transient failure(s) in the last") == 0, "still no summary at 150 ms");
            std::this_thread::sleep_for(std::chrono::milliseconds(170));
            CHECK(u.step() && u.stats().transient == 7, "bad clip fails again after the period");
            CHECK(cap.count("warning clip upload: 7 transient failure(s) in the last") == 1 &&
                      cap.count("(last: grpc 13: Received RST_STREAM") == 1,
                  "one summary warn with count and last reason");
            u.step();   // 바로 다음 실패는 요약하지 않음 (다음 주기까지)
            CHECK(cap.count("transient failure(s) in the last") == 1, "summary not repeated within the period");
            spool.put("ev-ok", 9000, ".mp4", "ev-ok", std::string(1024, 'z'));
            CHECK(u.step() && u.stats().sent == 5, "other clips still go");
        }
        {
            // 진짜 단절: 서로 다른 클립이 모두 실패 → 첫 warn 1회, 복구 info 1회
            LogCapture cap;
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool13b";
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            PerClipSender s;
            clip::ClipUploader::Params up;
            up.backoff_base = std::chrono::milliseconds(1);
            up.backoff_max = std::chrono::milliseconds(2);
            clip::ClipUploader u(up, spool, s);
            for (int i = 0; i < 3; ++i) {
                const std::string ev = "ev-" + std::to_string(i);
                spool.put(ev, 1000 + i, ".mp4", ev, std::string(1024, 'y'));
                s.bad = ev;
                u.step();
            }
            s.bad.clear();
            while (u.step()) {}
            CHECK(u.stats().sent == 3 && cap.count("-> keeping clips, retry with backoff") == 1 &&
                      cap.count("server reachable again") == 1,
                  "outage: keeping=%zu reachable=%zu sent=%llu", cap.count("-> keeping clips, retry with backoff"),
                  cap.count("server reachable again"), static_cast<unsigned long long>(u.stats().sent));
        }
        // 공통: 디스크 스풀 + 짧은 backoff 업로더
        auto mkSpool = [&](const std::string& sub) {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/" + sub;
            sp.fsync = false;
            return sp;
        };
        clip::ClipUploader::Params fast;
        fast.backoff_base = std::chrono::milliseconds(1);
        fast.backoff_max = std::chrono::milliseconds(2);
        fast.auth_retry_base = std::chrono::milliseconds(300);
        fast.auth_retry_max = std::chrono::milliseconds(300);
        fast.transient_log_every = std::chrono::milliseconds(300);
        {
            // 막힌 클립이 맨 앞인 채 진짜 단절: 새 클립이 실패하는 순간 첫 warn 이 다시 나온다
            LogCapture cap;
            clip::ClipSpool spool(mkSpool("spool13c"));
            PerClipSender s;
            s.bad = "ev-bad";
            clip::ClipUploader u(fast, spool, s);
            spool.put("ev-bad", 1000, ".mp4", "ev-bad", std::string(1024, 'x'));
            u.step();   // bad 실패 → warn 1
            spool.put("ev-1", 2000, ".mp4", "ev-1", std::string(1024, 'y'));
            u.step();   // ev-1 성공 → reachable 1
            u.step();   // bad 재실패 → debug
            u.step();   // bad 재실패 → debug (다른 클립 성공 이력 유지)
            CHECK(cap.count("-> keeping clips, retry with backoff") == 1, "stuck clip alone: one warn");
            s.all_bad = true;   // 서버 단절
            spool.put("ev-2", 3000, ".mp4", "ev-2", std::string(1024, 'z'));
            u.step();   // 새 클립 실패 → 단절 신호 → warn 2
            u.step();   // bad (다른 클립 실패 뒤라 이력 없음) → 이미 down → debug
            CHECK(cap.count("-> keeping clips, retry with backoff") == 2,
                  "outage behind a stuck clip still warns when a new clip fails (keeping=%zu)",
                  cap.count("-> keeping clips, retry with backoff"));
        }
        {
            // 인증 거부를 거친 뒤 막힌 클립이 다시 Transient → 첫 warn 이 가려지지 않는다
            LogCapture cap;
            clip::ClipSpool spool(mkSpool("spool13d"));
            PerClipSender s;
            s.bad = "ev-bad";
            clip::ClipUploader u(fast, spool, s);
            spool.put("ev-bad", 1000, ".mp4", "ev-bad", std::string(1024, 'x'));
            u.step();   // warn 1
            spool.put("ev-1", 2000, ".mp4", "ev-1", std::string(1024, 'y'));
            u.step();   // ev-1 성공 → reachable
            s.forced = {clip::ClipOutcome::Unauthorized};
            CHECK(u.step() && u.stats().unauthorized == 1, "bad clip gets Unauthorized");
            std::this_thread::sleep_for(std::chrono::milliseconds(320));   // 인증 보류(300 ms) 끝
            CHECK(u.step() && u.stats().transient == 2, "bad clip transient again after the hold");
            CHECK(cap.count("-> keeping clips, retry with backoff") == 2,
                  "transient after Unauthorized warns again (keeping=%zu)",
                  cap.count("-> keeping clips, retry with backoff"));
        }
        {
            // 집계 창: 오래된 실패가 다음 요약에 섞이지 않는다 (성공으로 닫힘 / 주기 넘는 공백 = 새 창)
            LogCapture cap;
            clip::ClipSpool spool(mkSpool("spool13e"));
            PerClipSender s;
            s.bad = "ev-a";
            clip::ClipUploader u(fast, spool, s);
            spool.put("ev-a", 1000, ".mp4", "ev-a", std::string(1024, 'x'));
            u.step();   // 실패 1 (창 열림)
            std::this_thread::sleep_for(std::chrono::milliseconds(320));
            u.step();   // 공백 > 주기 → 새 창, 바로 요약하지 않음
            CHECK(cap.count("transient failure(s) in the last") == 0, "gap longer than the period opens a new window");
            s.bad.clear();
            u.step();   // ev-a 성공 → 창 닫힘
            std::this_thread::sleep_for(std::chrono::milliseconds(320));
            s.bad = "ev-b";
            spool.put("ev-b", 2000, ".mp4", "ev-b", std::string(1024, 'y'));
            u.step();   // 새 실패 1건
            CHECK(cap.count("transient failure(s) in the last") == 0 && cap.count("-> keeping clips") == 2,
                  "closed window: a later single failure warns once without an instant summary (keeping=%zu)",
                  cap.count("-> keeping clips"));
        }
        for (const char* sub : {"spool13", "spool13b", "spool13c", "spool13d", "spool13e"}) {
            std::error_code ec;   // 셸 없이 정리 (system() 반환값 무시 경고 없음)
            std::filesystem::remove_all(g_dir + "/" + sub, ec);
        }
    }

    // ------------------------------------------------------------------
    // S3: 이벤트 워커와 클립 업로더가 AuthGate 하나를 공유
    void testSharedGate() {
        std::printf("[12] shared auth state between event and clip workers\n");
        using O = transmit::SendOutcome;
        {
            // 이벤트 쪽 거부 → 클립 쪽 보류 → 클립 쪽 Ok → 양쪽 해제 → 이벤트 배출
            LogCapture cap;
            transmit::AuthGate gate(transmit::AuthGate::Params{std::chrono::milliseconds(300), std::chrono::milliseconds(600),
                                                               std::chrono::milliseconds(60000)});
            common::BoundedQueue<graph::Event> q(16);
            FakeSender es;
            es.push(O::Unauthorized);
            auto fp = fastParams();
            fp.auth_gate = &gate;
            transmit::EventForwarder f(fp, q, es, nullptr, encodeTs);
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            FakeClipSender cs;
            clip::ClipUploader::Params up;
            up.auth_gate = &gate;
            clip::ClipUploader u(up, spool, cs);

            pushEvents(q, 1);
            runUntil(f, [&] { return f.stats().auth_failures == 1; }, std::chrono::milliseconds(1000));
            spool.put("ev-1", 1000, ".mp4", "ev-1", std::string(1024, 'x'));
            CHECK(gate.blocked() && !u.step() && cs.calls == 0, "event-side rejection holds clip uploads (calls=%d)",
                  cs.calls.load());
            std::this_thread::sleep_for(std::chrono::milliseconds(330));
            CHECK(u.step() && cs.calls == 1 && u.stats().sent == 1 && !gate.blocked(), "clip ok after the hold releases the gate");
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(1000));
            CHECK(ok && es.calls.size() == 2, "event worker drains without another rejection (calls=%zu)", es.calls.size());
            CHECK(cap.count("error transmit: server rejected device credentials") == 1 &&
                      cap.count("error clip upload: server rejected") == 0,
                  "only the rejected worker logs the first rejection");
            CHECK(cap.count("clip upload: device credentials accepted again") == 1 &&
                      cap.count("transmit: device credentials accepted again") == 0,
                  "recovery logged once, by the worker that saw it");
            drain(f, q);
        }
        {
            // 클립 쪽 거부 → 이벤트 쪽 보류(보내지 않음) → 보류가 끝나면 이벤트 쪽이 보내고 해제
            spdlog::default_logger()->set_level(spdlog::level::off);
            transmit::AuthGate gate(transmit::AuthGate::Params{std::chrono::milliseconds(300), std::chrono::milliseconds(600),
                                                               std::chrono::milliseconds(60000)});
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            FakeClipSender cs;
            cs.script = {clip::ClipOutcome::Unauthorized};
            clip::ClipUploader::Params up;
            up.auth_gate = &gate;
            clip::ClipUploader u(up, spool, cs);
            common::BoundedQueue<graph::Event> q(16);
            FakeSender es;
            auto fp = fastParams();
            fp.auth_gate = &gate;
            transmit::EventForwarder f(fp, q, es, nullptr, encodeTs);

            spool.put("ev-1", 1000, ".mp4", "ev-1", std::string(1024, 'x'));
            CHECK(u.step() && gate.blocked(), "clip-side rejection blocks the gate");
            pushEvents(q, 1);
            runUntil(f, [] { return false; }, std::chrono::milliseconds(150));
            CHECK(es.calls.empty() && f.stats().memory_pending == 1, "event worker holds during the clip-side block (calls=%zu)",
                  es.calls.size());
            const bool ok = runUntil(f, [&] { return f.stats().sent == 1; }, std::chrono::milliseconds(1000));
            CHECK(ok && es.calls.size() == 1 && !gate.blocked(), "event worker sends after the hold and releases the gate");
            // 스풀에 ev-1 이 남아 있으니 게이트가 풀렸다면 반드시 바로 보낸다 ("클립만 계속 보류" 회귀를 잡는다)
            CHECK(u.step() && cs.calls == 2 && u.stats().sent == 1,
                  "clip worker sends the held clip once the event side released the gate (calls=%d sent=%llu)",
                  cs.calls.load(), static_cast<unsigned long long>(u.stats().sent));
            drain(f, q);
            spdlog::default_logger()->set_level(spdlog::level::warn);
        }
    }

}

namespace {
    // 클립 스트림 deadline 고정 (8162859: 10 s -> 60 s). 실측-Jetson s1(Tailscale)에서 클립 1개 처리량이
    // 125 KB/s-1 MB/s 로 흔들려 10 s 에 걸렸다. 바꾸려면 측정 근거와 함께 이 시험도 고친다.
    void testClipSenderDefaults() {
        std::printf("[14] GrpcClipSender::Params defaults\n");
        const transmit::GrpcClipSender::Params p{};
        CHECK(p.stream_timeout == std::chrono::milliseconds(60000), "clip stream_timeout %lld ms (want 60000)",
              static_cast<long long>(p.stream_timeout.count()));
        // 진행 감시 기본값(post-freeze C): 조각 정체 15 s, ack 30 s + payload ÷ 125 KB/s
        CHECK(p.stall_timeout == std::chrono::milliseconds(15000) && p.finish_timeout == std::chrono::milliseconds(30000) &&
                  p.min_rate_bytes_per_sec == 125000,
              "clip stall %lld ms / finish %lld ms / min rate %zu B/s (want 15000 / 30000 / 125000)",
              static_cast<long long>(p.stall_timeout.count()), static_cast<long long>(p.finish_timeout.count()),
              p.min_rate_bytes_per_sec);
        // 전체 deadline 은 크기 비례(조각 녹화 도입): stream_timeout + payload ÷ min_rate
        using ms = std::chrono::milliseconds;
        using S = transmit::GrpcClipSender;
        CHECK(S::streamDeadline(p, 0) == ms(60000), "deadline of an empty payload = stream_timeout (%lld ms)",
              static_cast<long long>(S::streamDeadline(p, 0).count()));
        CHECK(S::streamDeadline(p, 1'500'000) == ms(72000), "1.5 MB event clip: %lld ms (want 72000 = 60 s + 12 s)",
              static_cast<long long>(S::streamDeadline(p, 1'500'000).count()));
        CHECK(S::streamDeadline(p, 12'500'000) == ms(160000),
              "12.5 MB payload: %lld ms (want 160000; the fixed 60 s could not finish it at 125 KB/s)",
              static_cast<long long>(S::streamDeadline(p, 12'500'000).count()));
        S::Params q = p;
        q.min_rate_bytes_per_sec = 0;
        q.stream_timeout = ms(5000);
        CHECK(S::streamDeadline(q, 50'000'000) == ms(5000), "min rate 0 turns the size part off (%lld ms, want 5000)",
              static_cast<long long>(S::streamDeadline(q, 50'000'000).count()));
        // 큰 값에서 넘치지 않는다(payload × 1000 을 먼저 하지 않음) · 나머지는 ms 로 내림
        CHECK(S::sizeBudget(static_cast<std::size_t>(1) << 40, 125000).count() == (std::int64_t{1} << 40) / 125 &&
                  S::sizeBudget(static_cast<std::size_t>(1) << 60, 125000).count() == (std::int64_t{1} << 60) / 125,
              "size budget does not overflow for a 1 TiB payload (%lld ms)",
              static_cast<long long>(S::sizeBudget(static_cast<std::size_t>(1) << 40, 125000).count()));
        CHECK(S::sizeBudget(124999, 125000) == ms(999) && S::sizeBudget(1, 125000) == ms(0),
              "size budget rounds down to ms (%lld, %lld; want 999, 0)",
              static_cast<long long>(S::sizeBudget(124999, 125000).count()),
              static_cast<long long>(S::sizeBudget(1, 125000).count()));
    }

    mode_t modeOf(const std::string& p) {
        struct stat st{};
        return ::lstat(p.c_str(), &st) == 0 ? (st.st_mode & 07777) : 07777;
    }

    // 녹화 조각 스풀(Params.fifo): 오래된 것부터 보내고, 차면 오래된 것부터 버린다. ".ts" 확장자.
    void testSegmentSpool() {
        std::printf("[22] segment spool (fifo, .ts, drop-oldest)\n");
        const auto name = [](int i) { return "cam-r1-s" + std::to_string(i); };
        {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool22a";
            sp.fsync = false;
            sp.fifo = true;
            clip::ClipSpool spool(sp);
            for (int i = 0; i < 3; ++i) spool.put(name(i), 1000 + 10 * i, ".ts", "meta", std::string(100, 'x'));
            struct stat st{};
            CHECK(::stat((sp.root + "/pending/0000000001000_cam-r1-s0.ts").c_str(), &st) == 0,
                  "22a: a segment is stored with its own extension (.ts)");
            std::string order;
            for (int i = 0; i < 3; ++i) {
                const auto it = spool.next();
                if (!it) break;
                order += it->event_id + (it->ext == ".ts" ? "" : "(ext?)") + " ";
                if (i == 0) {            // 첫 조각이 한 번 실패해도 자리를 지킨다(뒤 조각이 앞지르지 않는다)
                    spool.retry(*it);
                    const auto again = spool.next();
                    order += again ? "retry:" + again->event_id + " " : "retry:none ";
                    if (again) spool.done(*again);
                } else {
                    spool.done(*it);
                }
            }
            CHECK(order == "cam-r1-s0 retry:cam-r1-s0 cam-r1-s1 cam-r1-s2 ", "22a: fifo sends the oldest first, a retried one keeps its place (%s)",
                  order.c_str());
            // 기본(이벤트 클립) 스풀은 그대로: 새 것 먼저
            clip::ClipSpool::Params ev;
            ev.root = g_dir + "/spool22a-ev";
            ev.fsync = false;
            clip::ClipSpool evs(ev);
            for (int i = 0; i < 3; ++i) evs.put(name(i), 1000 + 10 * i, ".mp4", "meta", std::string(100, 'x'));
            const auto first = evs.next();
            CHECK(first && first->event_id == name(2), "22a: the event clip spool still sends the newest first");
        }
        {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool22b";
            sp.fsync = false;
            sp.fifo = true;
            sp.max_bytes = 350;          // 조각 하나 = 104 바이트(meta 4 + payload 100) → 3 개까지
            sp.min_free_bytes = 0;
            clip::ClipSpool spool(sp);
            for (int i = 0; i < 5; ++i) spool.put(name(i), 1000 + 10 * i, ".ts", "meta", std::string(100, 'x'));
            const auto st = spool.stats();
            const auto it = spool.next();
            CHECK(st.pending == 3 && st.evicted == 2 && it && it->event_id == name(2),
                  "22b: over the cap the oldest segments are dropped, the rest go oldest first (pending %zu, evicted %llu, next %s)",
                  st.pending, static_cast<unsigned long long>(st.evicted), it ? it->event_id.c_str() : "-");
            // 재시작 복구: 남은 .ts 조각을 그대로 읽는다
            clip::ClipSpool again(sp);
            const auto rec = again.next();
            CHECK(again.stats().pending == 3 && rec && rec->ext == ".ts" && rec->event_id == name(2) && rec->payload.size() == 100,
                  "22b: a restart recovers the .ts segments, oldest first");
            // dead-letter 로 간 .ts 도 상한에서 지워진다
            clip::ClipSpool::Params dp = sp;
            dp.root = g_dir + "/spool22c";
            dp.max_dead = 1;
            clip::ClipSpool ds(dp);
            for (int i = 0; i < 2; ++i) {
                ds.put(name(i), 1000 + 10 * i, ".ts", "meta", std::string(100, 'x'));
                const auto d = ds.next();
                if (d) ds.dead(*d);
            }
            struct stat s0{}, s1{};
            CHECK(::stat((dp.root + "/dead/0000000001000_cam-r1-s0.ts").c_str(), &s0) != 0 &&
                      ::stat((dp.root + "/dead/0000000001010_cam-r1-s1.ts").c_str(), &s1) == 0 && ds.stats().dead == 1,
                  "22c: dead-lettered .ts segments are trimmed with their payload (dead %zu)", ds.stats().dead);
        }
    }

    void testStuckSegment() {
        std::printf("[23] stuck head segment (dead-letter only while the server is known reachable)\n");
        using Clock = transmit::AuthGate::Clock;
        const int N = 4;
        const auto name = [](int i) { return "cam-r1-s" + std::to_string(i); };
        const auto mk = [&](const std::string& sub, bool fifo) {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/" + sub;
            sp.fsync = false;
            sp.fifo = fifo;
            return sp;
        };
        const auto params = [&](transmit::AuthGate& gate) {
            clip::ClipUploader::Params up;
            up.backoff_base = std::chrono::milliseconds(1);
            up.backoff_max = std::chrono::milliseconds(2);
            up.auth_gate = &gate;
            up.stuck_max_transient = N;
            return up;
        };
        const auto fill = [&](clip::ClipSpool& spool, int n) {
            for (int i = 0; i < n; ++i) spool.put(name(i), 1000 + 10 * i, ".ts", name(i), std::string(100, 'x'));
        };
        const auto ull = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
        {   // a) 조용한 구간: 다른 RPC 가 없다 → 증거 없음 → 몇 번이든 보관
            LogCapture cap;
            transmit::AuthGate gate;
            gate.accept(Clock::now());   // 연속 실패가 시작되기 전의 성공은 증거가 아니다
            clip::ClipSpool spool(mk("spool23a", true));
            PerClipSender s;
            s.bad = name(0);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 3);
            for (int i = 0; i < 3 * N; ++i) u.step();
            const auto st = u.stats();
            CHECK(st.transient == 3u * N && st.dead == 0 && st.stuck_dead == 0 && st.sent == 0 && spool.stats().pending == 3 &&
                      spool.stats().dead == 0,
                  "23a: no other request succeeded -> the head segment is kept after %d failures (transient %llu, dead %llu, sent %llu)",
                  3 * N, ull(st.transient), ull(st.dead), ull(st.sent));
            CHECK(cap.count("-> dead-letter") == 0, "23a: no dead-letter log");
            // 오래된 증거: 연속 실패 중에 성공이 있었지만 유효 시간이 지났다 → 여전히 보관
            auto old = params(gate);
            // 유효 시간은 넉넉하게: 아래 "새 증거" 단계에서 accept → 그 step 의 실패 판정까지가 이 안이어야 한다
            // (부하가 걸린 장비에서 스풀 읽기 + 전송이 수십 ms 걸려도 흔들리지 않게). sleep_for 는 최소 시간을 보장한다.
            old.stuck_evidence_max_age = std::chrono::milliseconds(500);
            clip::ClipSpool spool2(mk("spool23a2", true));
            clip::ClipUploader u2(old, spool2, s);
            fill(spool2, 2);
            u2.step();
            gate.accept(Clock::now());
            std::this_thread::sleep_for(std::chrono::milliseconds(520));
            for (int i = 0; i < 2 * N; ++i) u2.step();
            CHECK(u2.stats().dead == 0 && u2.stats().sent == 0 && spool2.stats().pending == 2,
                  "23a: evidence older than its lifetime does not count (dead %llu)", ull(u2.stats().dead));
            // 새 증거: 그 앞의 실패(증거가 없던 것)는 세지 않는다 → 증거 뒤의 실패가 N 번이 돼야 한다
            for (int i = 0; i < N - 1; ++i) {
                gate.accept(Clock::now());
                u2.step();
            }
            const bool not_yet = u2.stats().dead == 0;
            gate.accept(Clock::now());
            u2.step();
            CHECK(not_yet && u2.stats().dead == 1 && u2.stats().stuck_dead == 1,
                  "23a: failures without fresh evidence are not counted; %d failures after fresh evidence -> dead-letter "
                  "(held %d, dead %llu)", N, not_yet, ull(u2.stats().dead));
        }
        {   // b) 서버 도달 확인 + N 번 실패 → dead-letter, 다음 조각 진행
            LogCapture cap;
            transmit::AuthGate gate;
            clip::ClipSpool::Params sp = mk("spool23b", true);
            clip::ClipSpool spool(sp);
            PerClipSender s;
            s.bad = name(0);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 3);
            u.step();                    // 첫 실패
            gate.accept(Clock::now());   // 그 뒤 다른 RPC(이벤트 전송·이벤트 클립)가 성공
            // 증거 뒤 N-1 번(첫 실패는 증거보다 앞이라 세지 않는다). accept 하나는 N/2 번까지만 뒷받침한다 → 중간에 하나 더
            for (int i = 1; i < N; ++i) {
                if (i == 1 + N / 2) gate.accept(Clock::now());
                u.step();
            }
            const auto before = u.stats();
            const bool kept = before.transient == static_cast<std::uint64_t>(N) && before.dead == 0 && spool.stats().pending == 3;
            u.step();                    // 증거 뒤 N 번째 실패
            const auto at = u.stats();
            struct stat d0{};
            CHECK(kept && at.transient == static_cast<std::uint64_t>(N + 1) && at.dead == 1 && at.stuck_dead == 1 && at.sent == 0 &&
                      spool.stats().pending == 2 && spool.stats().dead == 1 &&
                      ::stat((sp.root + "/dead/0000000001000_cam-r1-s0.ts").c_str(), &d0) == 0,
                  "23b: kept for %d failures, dead-lettered at failure %d after the evidence into dead/ (transient %llu, dead %llu, "
                  "pending %zu)", N, N, ull(at.transient), ull(at.dead), spool.stats().pending);
            while (u.step()) {}
            CHECK(u.stats().sent == 2 && u.stats().dead == 1 && spool.stats().pending == 0 && s.calls.load() == N + 3,
                  "23b: the segments behind it go out (sent %llu, calls %d)", ull(u.stats().sent), s.calls.load());
            CHECK(cap.count("warning clip upload: 0000000001000_cam-r1-s0 failed 5 times in a row") == 1 &&
                      cap.count(", 4 of them while other requests reached the server") == 1 &&
                      cap.count("-> dead-letter, moving on") == 1,
                  "23b: one warn names the segment and both counts");
            // 로그 상태 정리: 버린 뒤의 성공은 복구가 아니다(서버는 계속 닿았다)
            CHECK(cap.count("server reachable again") == 0, "23b: no 'server reachable again' after a stuck dead-letter");
        }
        {   // c) 성공으로 끊긴 연속은 새로 센다
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23c", true));
            PerClipSender s;
            s.bad = name(0);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            u.step();
            gate.accept(Clock::now());
            for (int i = 1; i < N - 1; ++i) u.step();   // s0: N-1 번 실패
            s.bad = name(1);
            u.step();                                    // s0 성공 → 연속 끝
            const bool sent0 = u.stats().sent == 1 && u.stats().dead == 0;
            u.step();                                    // s1 첫 실패(증거보다 앞)
            for (int i = 0; i < N - 1; ++i) {            // s1: 증거 뒤 N-1 번(앞 조각의 횟수를 이어받지 않는다)
                gate.accept(Clock::now());
                u.step();
            }
            CHECK(sent0 && u.stats().dead == 0 && spool.stats().pending == 1,
                  "23c: a success ends the streak, the next segment starts from zero (dead %llu)", ull(u.stats().dead));
            // 같은 클립: 실패 N-1 → 다른 클립 성공 → 다시 실패. 횟수는 새로 세고, 이 업로더 자신의 성공은 증거가 아니다
            transmit::AuthGate gate2;
            clip::ClipSpool evs(mk("spool23c2", false));
            PerClipSender s2;
            s2.bad = "ev-bad";
            clip::ClipUploader u2(params(gate2), evs, s2);
            evs.put("ev-bad", 1000, ".mp4", "ev-bad", std::string(100, 'x'));
            u2.step();
            gate2.accept(Clock::now());
            for (int i = 1; i < N - 1; ++i) u2.step();
            evs.put("ev-ok", 2000, ".mp4", "ev-ok", std::string(100, 'y'));
            u2.step();                                    // 새 클립이 먼저 나가 성공(자기 accept)
            const bool ok1 = u2.stats().sent == 1;
            for (int i = 0; i < 2 * N; ++i) u2.step();   // ev-bad 가 다시 N 번 넘게 실패 — 연속 시작 뒤의 증거가 없다
            for (int i = 0; i < N - 1; ++i) {            // 증거 뒤 N-1 번
                gate2.accept(Clock::now());
                u2.step();
            }
            const bool held = u2.stats().dead == 0 && evs.stats().pending == 1;
            gate2.accept(Clock::now());
            u2.step();
            CHECK(ok1 && held && u2.stats().dead == 1 && u2.stats().stuck_dead == 1,
                  "23c: the count restarts after another clip's success and the uploader's own success is not evidence "
                  "(sent %d, held %d, dead %llu)", ok1, held, ull(u2.stats().dead));
        }
        {   // d) Permanent 는 그대로(첫 거부에 dead, stuck 으로 세지 않음) / 0 = 끔
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23d", true));
            PerClipSender s;
            s.forced.push_back(clip::ClipOutcome::Permanent);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            u.step();
            const auto st1 = u.stats();
            while (u.step()) {}
            CHECK(st1.dead == 1 && st1.stuck_dead == 0 && st1.transient == 0 && u.stats().sent == 1 && spool.stats().dead == 1,
                  "23d: a permanent rejection is dead-lettered at once as before (dead %llu, stuck %llu)", ull(st1.dead),
                  ull(st1.stuck_dead));
            auto off = params(gate);
            off.stuck_max_transient = 0;
            clip::ClipSpool spool2(mk("spool23d2", true));
            PerClipSender s2;
            s2.bad = name(0);
            clip::ClipUploader u2(off, spool2, s2);
            fill(spool2, 2);
            for (int i = 0; i < 3 * N; ++i) {
                u2.step();
                gate.accept(Clock::now());
            }
            CHECK(u2.stats().dead == 0 && u2.stats().sent == 0 && spool2.stats().pending == 2,
                  "23d: 0 = off (the event clip uploader's default): kept however often it fails");
        }
        {   // e) 긴 단절로 연속이 이미 길다 → 서버가 돌아오고 실패 한 번으로는 버리지 않는다(증거 뒤의 실패만 센다)
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23e", true));
            PerClipSender s;
            s.all_bad = true;
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            for (int i = 0; i < 5 * N; ++i) u.step();   // 단절: accept 없음
            gate.accept(Clock::now());                   // 복구: 이벤트 하나가 받아들여졌다
            u.step();                                    // 그 뒤 실패 한 번
            const auto one = u.stats();
            CHECK(one.transient == 5u * N + 1 && one.dead == 0 && spool.stats().pending == 2 && spool.stats().dead == 0,
                  "23e: a streak of %d built during an outage + one failure after recovery -> kept (dead %llu)", 5 * N,
                  ull(one.dead));
            for (int i = 0; i < N - 2; ++i) u.step();   // 증거 뒤 N-1 번까지
            const bool held = u.stats().dead == 0;
            s.all_bad = false;
            while (u.step()) {}                          // 조각 경로도 돌아왔다 → 그대로 나간다
            CHECK(held && u.stats().dead == 0 && u.stats().sent == 2 && spool.stats().pending == 0,
                  "23e: %d failures after recovery are still kept and the segment goes out once the server takes it (sent %llu)",
                  N - 1, ull(u.stats().sent));
        }
        {   // f) 이벤트는 받는데 조각 경로만 죽은 서버: 버리는 것은 조각 하나까지. g) 업로드 하나가 성공하면 잠금 해제
            LogCapture cap;
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23f", true));
            PerClipSender s;
            s.all_bad = true;
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 5);
            for (int i = 0; i < 10 * N; ++i) {
                gate.accept(Clock::now());   // 이벤트 accept 가 계속 온다
                u.step();
            }
            const auto st = u.stats();
            CHECK(st.transient == 10u * N && st.dead == 1 && st.stuck_dead == 1 && st.sent == 0 && spool.stats().pending == 4 &&
                      spool.stats().dead == 1,
                  "23f: events keep being accepted while every segment fails -> one dead-letter only (dead %llu, pending %zu)",
                  ull(st.dead), spool.stats().pending);
            CHECK(cap.count("-> dead-letter, moving on") == 1 && cap.count("already dead-lettered and no upload has succeeded") == 1,
                  "23f: one dead-letter warn, then one warn that the next segment is kept");
            // g) 조각 하나(s1)가 올라간다 → 잠금 해제. 그 뒤의 나쁜 조각(s2)은 다시 증거 뒤 N 번에 버린다
            s.all_bad = false;
            s.bad = name(2);
            u.step();
            const bool sent1 = u.stats().sent == 1 && u.stats().dead == 1;
            u.step();                                    // s2 첫 실패
            for (int i = 0; i < N - 1; ++i) {
                gate.accept(Clock::now());
                u.step();
            }
            const bool held = u.stats().dead == 1;
            gate.accept(Clock::now());
            u.step();                                    // 증거 뒤 N 번째
            const bool dead2 = u.stats().dead == 2 && u.stats().stuck_dead == 2;
            while (u.step()) {}
            CHECK(sent1 && held && dead2 && u.stats().sent == 3 && spool.stats().pending == 0 && spool.stats().dead == 2,
                  "23g: one successful upload releases the latch, the next stuck segment is dead-lettered again "
                  "(sent1 %d, held %d, dead %llu, sent %llu)", sent1, held, ull(u.stats().dead), ull(u.stats().sent));
            CHECK(cap.count("server reachable again") == 1,
                  "23g: 'server reachable again' once, for the real recovery of the clip path (%d)",
                  static_cast<int>(cap.count("server reachable again")));
        }
        {   // h) Unauthorized 는 연속을 끊는다: 그 앞의 실패는 이어 세지 않고, 잠금도 풀지 않는다
            transmit::AuthGate gate(transmit::AuthGate::Params{transmit::AuthGate::kMinBase, transmit::AuthGate::kMinBase,
                                                               std::chrono::milliseconds(600000)});
            clip::ClipSpool spool(mk("spool23h", true));
            PerClipSender s;
            s.bad = name(0);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            u.step();
            for (int i = 0; i < N - 1; ++i) {
                gate.accept(Clock::now());
                u.step();                                // 증거 뒤 N-1 번
            }
            s.forced.push_back(clip::ClipOutcome::Unauthorized);
            u.step();                                    // 인증 거부 → 보류
            const bool rejected = u.stats().unauthorized == 1 && !u.step();
            for (int i = 0; i < N; ++i) {
                gate.accept(Clock::now());               // 다른 워커가 받아들여짐 → 보류 해제 + 증거
                u.step();                                // 새 연속: 첫 실패는 증거보다 뒤라 세지 않는다 → N-1 번
            }
            const auto mid = u.stats();
            const bool held = mid.dead == 0 && mid.transient == 2u * N && spool.stats().pending == 2;
            gate.accept(Clock::now());
            u.step();
            CHECK(rejected && held && u.stats().dead == 1 && u.stats().stuck_dead == 1,
                  "23h: Unauthorized ends the streak, the count starts again after it (rejected %d, held %d, transient %llu, "
                  "dead %llu)", rejected, held, ull(mid.transient), ull(u.stats().dead));
            // 잠금 중 Unauthorized 는 잠금을 풀지 않는다(성공한 업로드가 아니다)
            s.bad.clear();
            s.all_bad = true;
            u.step();
            s.forced.push_back(clip::ClipOutcome::Unauthorized);
            u.step();
            for (int i = 0; i < 3 * N; ++i) {
                gate.accept(Clock::now());
                u.step();
            }
            CHECK(u.stats().unauthorized == 2 && u.stats().dead == 1 && spool.stats().pending == 1,
                  "23h: Unauthorized does not release the latch (dead %llu)", ull(u.stats().dead));
        }
        {   // i) accept 하나가 뒷받침하는 실패는 ceil(N/2) 번까지: 첫 실패 → accept 한 번 → 진짜 단절로는 버리지 않는다
            LogCapture cap;
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23i", true));
            PerClipSender s;
            s.all_bad = true;
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            u.step();                    // 첫 실패
            gate.accept(Clock::now());   // 이벤트 하나가 받아들여졌다 → 그 뒤로 단절
            for (int i = 0; i < 5 * N; ++i) u.step();
            const auto st = u.stats();
            CHECK(st.transient == 5u * N + 1 && st.dead == 0 && st.stuck_dead == 0 && spool.stats().pending == 2 &&
                      spool.stats().dead == 0 && cap.count("-> dead-letter") == 0,
                  "23i: one accept, then %d failures inside its lifetime -> kept (transient %llu, dead %llu)", 5 * N,
                  ull(st.transient), ull(st.dead));
            // k) 다른 accept 가 하나 더 오면 나머지를 채운다 → 정확히 하나만 dead-letter
            gate.accept(Clock::now());
            for (int i = 0; i < N - clip::ClipUploader::stuckPerAcceptCap(N) - 1; ++i) u.step();
            const bool not_yet = u.stats().dead == 0;
            u.step();                    // 두 번째 accept 뒤 N - ceil(N/2) 번째 = 세어진 N 번째
            const auto at = u.stats();
            for (int i = 0; i < 5 * N; ++i) {
                gate.accept(Clock::now());
                u.step();
            }
            CHECK(not_yet && at.dead == 1 && at.stuck_dead == 1 && u.stats().dead == 1 && spool.stats().pending == 1 &&
                      spool.stats().dead == 1 && cap.count("-> dead-letter, moving on") == 1 &&
                      cap.count(fmt::format(", {} of them while other requests reached the server", N)) == 1,
                  "23k: a second, different accept completes the count -> exactly one dead-letter (held %d, dead %llu -> %llu)",
                  not_yet, ull(at.dead), ull(u.stats().dead));
        }
        {   // k2) "다른 accept" 는 시각으로 구분한다: 같은 시각의 accept 는 같은 것(덜 센다), 시각이 바뀌면 다른 것
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23k2", true));
            PerClipSender s;
            s.bad = name(0);
            clip::ClipUploader u(params(gate), spool, s);
            fill(spool, 2);
            u.step();
            const auto t = Clock::now();
            for (int i = 0; i < 3 * N; ++i) {
                gate.accept(t);          // 같은 시각이 다시 찍힌다
                u.step();
            }
            const bool same_kept = u.stats().dead == 0 && spool.stats().pending == 2;
            gate.accept(t + std::chrono::nanoseconds(1));
            for (int i = 0; i < N; ++i) u.step();
            CHECK(same_kept && u.stats().dead == 1 && u.stats().stuck_dead == 1,
                  "23k: an accept with the same timestamp is the same accept, a later one is a different one (kept %d, dead %llu)",
                  same_kept, ull(u.stats().dead));
        }
        {   // j) notify 가 backoff 대기를 끊는 경우(녹화 중: 조각이 스풀에 들어올 때마다): 재시도가 아무리 촘촘해도 accept 하나로는 버리지 않는다
            transmit::AuthGate gate;
            clip::ClipSpool spool(mk("spool23j", true));
            PerClipSender s;
            s.bad = name(0);
            auto up = params(gate);
            up.backoff_base = up.backoff_max = std::chrono::milliseconds(5000);   // notify 없이는 5 s 에 한 번
            clip::ClipUploader u(up, spool, s);
            fill(spool, 2);
            // 전송 중에 온 notify(대기 전에 이미 서 있다): 다음 대기를 건너뛴다 — 건너뛰지 않으면 step 하나가 5 s 걸린다.
            // 한도 4 s(< backoff 한 번): 대기를 한 번이라도 다 채우면 넘는다. 넘으면 더 돌리지 않는다(깨졌을 때 5 s × 21 을
            // 기다리지 않고 한 번의 대기로 끝나게).
            const auto limit = std::chrono::milliseconds(4000);
            const auto t0 = std::chrono::steady_clock::now();
            u.notify();
            u.step();                    // 첫 실패
            gate.accept(Clock::now());   // 그 뒤의 accept 하나
            for (int i = 0; i < 5 * N && std::chrono::steady_clock::now() - t0 < limit; ++i) {
                u.notify();
                u.step();
            }
            const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
            CHECK(took < limit && u.stats().transient == 1u + 5u * N && u.stats().dead == 0 &&
                      spool.stats().pending == 2,
                  "23j: a notify before each wait skips the 5 s backoff (%llu of %d failures in %lld ms) and one accept still "
                  "does not dead-letter (dead %llu)", ull(u.stats().transient), 1 + 5 * N,
                  static_cast<long long>(took.count()), ull(u.stats().dead));
            // 워커 스레드로도 같다(같은 연속이 이어진다 — accept 는 위의 하나뿐)
            const auto base = u.stats().transient;
            u.start();
            const bool first = waitUntil([&] { return u.stats().transient >= base + 1; }, std::chrono::milliseconds(4000));
            // 전송 중이든 대기 중이든 계속 notify: 전송 중에 온 것은 남아서 다음 대기를 건너뛰게 한다
            const bool many = waitUntil(
                [&] {
                    u.notify();
                    return u.stats().transient >= base + 1u + 5u * N || u.stats().dead > 0;
                },
                std::chrono::milliseconds(4000));   // < backoff 한 번: 대기를 다 채우면 5 s 에 한 번이라 닿지 못한다
            const auto st = u.stats();
            u.stop();
            CHECK(first && many && st.transient >= base + 1u + 5u * N && st.dead == 0 && st.sent == 0 &&
                      spool.stats().pending == 2 && spool.stats().dead == 0,
                  "23j: with the worker running, notify cuts every backoff wait (%llu failures against a 5 s backoff); still "
                  "the one accept -> kept (dead %llu)", ull(st.transient - base), ull(st.dead));
        }
        {   // l) 작은 값: 1 은 accept 한 번 뒤의 실패 한 번으로 찬다(상한 1). 2·3 은 서로 다른 accept 가 둘 필요하다
            CHECK(clip::ClipUploader::stuckPerAcceptCap(1) == 1 && clip::ClipUploader::stuckPerAcceptCap(2) == 1 &&
                      clip::ClipUploader::stuckPerAcceptCap(3) == 2 && clip::ClipUploader::stuckPerAcceptCap(20) == 10,
                  "23l: per-accept cap is ceil(K/2): 1 -> 1, 2 -> 1, 3 -> 2, 20 -> 10");
            for (const int k : {1, 2, 3}) {
                transmit::AuthGate gate;
                clip::ClipSpool spool(mk("spool23l" + std::to_string(k), true));
                PerClipSender s;
                s.bad = name(0);
                auto up = params(gate);
                up.stuck_max_transient = k;
                clip::ClipUploader u(up, spool, s);
                fill(spool, 2);
                u.step();
                gate.accept(Clock::now());
                for (int i = 0; i < 3 * N; ++i) u.step();
                const auto one = u.stats().dead;   // accept 하나: k = 1 만 버린다
                gate.accept(Clock::now());
                for (int i = 0; i < 3 * N; ++i) u.step();
                CHECK(one == (k == 1 ? 1u : 0u) && u.stats().dead == 1 && u.stats().stuck_dead == 1,
                      "23l: K=%d: dead after one accept %llu, after a second accept %llu", k, ull(one), ull(u.stats().dead));
            }
        }
    }

    void testSpoolPermissions() {
        std::printf("[15] clip spool permissions (dirs 0700, files 0600, safe parent, refusal logged once)\n");
        const mode_t old = ::umask(022);   // 흔한 기본값: 그냥 만들면 0755 / 0644 가 된다
        // 15a 새 스풀
        {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool15a";
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            const auto r = spool.put("ev-a", 1000, ".mp4", "meta", std::string(64, 'x'));
            const std::string pend = sp.root + "/pending/0000000001000_ev-a";
            CHECK(r == clip::ClipSpool::PutResult::Disk && modeOf(sp.root) == 0700 && modeOf(sp.root + "/tmp") == 0700 &&
                      modeOf(sp.root + "/pending") == 0700 && modeOf(sp.root + "/dead") == 0700,
                  "15a: new spool dirs are 0700 under umask 022 (root %o pending %o)", modeOf(sp.root),
                  modeOf(sp.root + "/pending"));
            CHECK(modeOf(pend + ".mp4") == 0600 && modeOf(pend + ".hdr") == 0600,
                  "15a: clip and meta files are 0600 (payload %o, hdr %o)", modeOf(pend + ".mp4"), modeOf(pend + ".hdr"));
        }
        // 15b 이전 버전이 남긴 열린 디렉터리 + 0644 클립 → 좁혀서 그대로 복구(지우지 않음)
        {
            const std::string root = g_dir + "/spool15b";
            ::mkdir(root.c_str(), 0755);
            ::mkdir((root + "/pending").c_str(), 0755);
            const std::string pend = root + "/pending/0000000002000_ev-b";
            writeFile(pend + ".mp4", std::string(32, 'y'), 0644);
            writeFile(pend + ".hdr", "meta", 0644);
            clip::ClipSpool::Params sp;
            sp.root = root;
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            CHECK(spool.stats().disk_ok && spool.stats().recovered == 1 && spool.stats().pending == 1,
                  "15b: old 0644 clip is kept and recovered (disk_ok %d, recovered %llu)", spool.stats().disk_ok,
                  static_cast<unsigned long long>(spool.stats().recovered));
            CHECK(modeOf(root) == 0700 && modeOf(root + "/pending") == 0700 && modeOf(pend + ".mp4") == 0600 &&
                      modeOf(pend + ".hdr") == 0600,
                  "15b: open dirs narrowed to 0700 and files to 0600 (root %o pending %o mp4 %o hdr %o)", modeOf(root),
                  modeOf(root + "/pending"), modeOf(pend + ".mp4"), modeOf(pend + ".hdr"));
        }
        // 15c 하위 디렉터리가 심볼릭 링크 → 디스크 안 씀(메모리로 강등), 링크 대상에 아무것도 안 생김
        {
            const std::string root = g_dir + "/spool15c", elsewhere = g_dir + "/spool15c_elsewhere";
            ::mkdir(root.c_str(), 0700);
            ::mkdir(elsewhere.c_str(), 0755);
            const int sl = ::symlink(elsewhere.c_str(), (root + "/pending").c_str());
            clip::ClipSpool::Params sp;
            sp.root = root;
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            const auto r = spool.put("ev-c", 3000, ".mp4", "meta", std::string(16, 'z'));
            std::error_code ec;
            CHECK(sl == 0 && !spool.stats().disk_ok && r == clip::ClipSpool::PutResult::Memory &&
                      std::filesystem::is_empty(elsewhere, ec) && modeOf(elsewhere) == 0755,
                  "15c: symlinked pending/ -> disk not used, clip kept in memory, link target untouched (disk_ok %d)",
                  spool.stats().disk_ok);
        }
        // 15d root 의 부모가 남에게 쓰기 가능(sticky 없음) → 디스크 안 씀. sticky 를 켜면(/tmp 1777 처럼) 씀.
        {
            const std::string open = g_dir + "/spool15d_open";
            ::mkdir(open.c_str(), 0700);
            ::chmod(open.c_str(), 0777);   // umask 와 무관하게 확정
            LogCapture cap;
            clip::ClipSpool::Params sp;
            sp.root = open + "/spool";
            sp.fsync = false;
            {
                clip::ClipSpool spool(sp);
                CHECK(!spool.stats().disk_ok && cap.count("spool parent") == 1,
                      "15d: parent 0777 without sticky -> disk not used, one error (disk_ok %d, errors %zu)",
                      spool.stats().disk_ok, cap.count("spool parent"));
            }
            ::chmod(open.c_str(), 01777);
            clip::ClipSpool spool(sp);
            CHECK(spool.stats().disk_ok, "15d: same parent with the sticky bit (1777) -> disk used (disk_ok %d)",
                  spool.stats().disk_ok);
        }
        // 15d' 부모 0775 + 내 기본 group = Ubuntu 기본(umask 002)에서 data/ 가 만들어지는 모양 → 디스크 씀(리뷰 회귀 방지).
        //       같은 0775 라도 다른 group(내가 속한 보조 group)이면 그 group 원이 바꿀 수 있어 거부.
        {
            const std::string grp = g_dir + "/spool15d_grp";
            ::mkdir(grp.c_str(), 0700);
            ::chmod(grp.c_str(), 0775);
            clip::ClipSpool::Params sp;
            sp.root = grp + "/spool";
            sp.fsync = false;
            {
                clip::ClipSpool spool(sp);
                CHECK(spool.stats().disk_ok, "15d': parent 0775 owned by my own group -> disk used (disk_ok %d)",
                      spool.stats().disk_ok);
            }
            gid_t groups[64];
            const int ng = ::getgroups(64, groups);
            gid_t other = ::getegid();
            for (int i = 0; i < ng; ++i) if (groups[i] != ::getegid()) { other = groups[i]; break; }
            if (other != ::getegid() && ::chown(grp.c_str(), static_cast<uid_t>(-1), other) == 0) {
                std::error_code ec;
                std::filesystem::remove_all(sp.root, ec);
                clip::ClipSpool spool(sp);
                CHECK(!spool.stats().disk_ok, "15d': parent 0775 owned by another group (%u) -> disk not used (disk_ok %d)",
                      static_cast<unsigned>(other), spool.stats().disk_ok);
            } else {
                std::printf("  [skip] 15d': no supplementary group to test a foreign-group parent\n");
                ++g_skip;
            }
        }
        // 15d" root 가 링크(허용)면 링크 대상의 부모도 본다: 대상이 0777(sticky 없음) 아래면 거부
        {
            const std::string open = g_dir + "/spool15d_lnk_open", target = open + "/real", link = g_dir + "/spool15d_lnk";
            ::mkdir(open.c_str(), 0700);
            ::chmod(open.c_str(), 0777);
            ::mkdir(target.c_str(), 0700);
            const int sl = ::symlink(target.c_str(), link.c_str());
            clip::ClipSpool::Params sp;
            sp.root = link;
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            CHECK(sl == 0 && !spool.stats().disk_ok,
                  "15d\": root symlink whose target sits under a 0777 parent -> disk not used (disk_ok %d)",
                  spool.stats().disk_ok);
            ::unlink(link.c_str());
        }
        // 15e 거부 사유는 상태가 바뀔 때만 error 1회: 재시도(retry_disk_ms=0 → put 마다)해도 같은 줄이 쌓이지 않고,
        // 고쳐지면 디스크로 돌아간다
        {
            const std::string root = g_dir + "/spool15e", elsewhere = g_dir + "/spool15e_elsewhere";
            ::mkdir(root.c_str(), 0700);
            ::mkdir(elsewhere.c_str(), 0700);
            const int sl = ::symlink(elsewhere.c_str(), (root + "/pending").c_str());
            LogCapture cap;
            clip::ClipSpool::Params sp;
            sp.root = root;
            sp.fsync = false;
            sp.retry_disk_ms = 0;
            clip::ClipSpool spool(sp);
            for (int i = 0; i < 3; ++i) spool.put("ev-e" + std::to_string(i), 4000 + i, ".mp4", "m", std::string(8, 'e'));
            CHECK(sl == 0 && !spool.stats().disk_ok && cap.count("is not a directory") == 1,
                  "15e: 1 start + 3 retries with the same refusal -> one error line (errors %zu)",
                  cap.count("is not a directory"));
            ::unlink((root + "/pending").c_str());
            const auto r = spool.put("ev-e9", 4009, ".mp4", "m", std::string(8, 'e'));
            CHECK(r == clip::ClipSpool::PutResult::Disk && spool.stats().disk_ok && cap.count("is not a directory") == 1,
                  "15e: refusal fixed -> back on disk, no extra error (disk_ok %d)", spool.stats().disk_ok);
        }
        // 15f 쓰기 확인용 .probe 는 남지 않는다(성공 경로)
        {
            clip::ClipSpool::Params sp;
            sp.root = g_dir + "/spool15f";
            sp.fsync = false;
            clip::ClipSpool spool(sp);
            struct stat st{};
            CHECK(spool.stats().disk_ok && ::lstat((sp.root + "/tmp/.probe").c_str(), &st) != 0,
                  "15f: no .probe left in tmp/ after the write check");
        }
        ::umask(old);
        std::error_code ec;
        for (const char* sub : {"spool15a", "spool15b", "spool15c", "spool15c_elsewhere", "spool15d_open", "spool15d_grp", "spool15d_lnk_open", "spool15e",
                                "spool15e_elsewhere", "spool15f"})
            std::filesystem::remove_all(g_dir + "/" + sub, ec);
    }
    // [16] 클립 업로드 진행 감시자(post-freeze C): 기한 안에 arm 이 없으면 한 번만 fire, arm 이 이어지면 안 함,
    //      arm(0) 은 해제, fire 뒤 arm 은 무시. 시간 여유는 넉넉히(Jetson 이 바빠도 흔들리지 않게 10배 이상).
    void testProgressWatchdog() {
        std::printf("[16] clip upload progress watchdog (stall detection without server keepalive)\n");
        using namespace std::chrono_literals;
        using Clock = std::chrono::steady_clock;
        {   // 16a: arm(50 ms) 뒤 진행 없음 → 한 번 fire
            std::atomic<int> n{0};
            const auto t0 = Clock::now();
            std::atomic<std::int64_t> at_ms{-1};
            common::ProgressWatchdog wd([&] {
                at_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                ++n;
            });
            wd.arm(50ms);
            std::this_thread::sleep_for(600ms);
            CHECK(n == 1 && wd.fired() && at_ms >= 50, "16a: no progress -> fired once after the limit (n %d, at %lld ms)",
                  n.load(), static_cast<long long>(at_ms.load()));
        }
        {   // 16b: 20 ms 마다 arm(150 ms) 를 400 ms 동안 → fire 없음, 멈추면 fire
            std::atomic<int> n{0};
            common::ProgressWatchdog wd([&] { ++n; });
            for (int i = 0; i < 20; ++i) {
                wd.arm(150ms);
                std::this_thread::sleep_for(20ms);
            }
            const int during = n;
            std::this_thread::sleep_for(800ms);
            CHECK(during == 0 && n == 1, "16b: steady progress -> no fire (%d), stalled -> one fire (%d)", during, n.load());
        }
        {   // 16c: arm(0) 해제 → fire 없음; fire 뒤의 arm 은 무시(두 번째 fire 없음)
            std::atomic<int> n{0};
            common::ProgressWatchdog wd([&] { ++n; });
            wd.arm(50ms);
            wd.arm(0ms);
            std::this_thread::sleep_for(300ms);
            const int disarmed = n;
            wd.arm(30ms);
            std::this_thread::sleep_for(400ms);
            wd.arm(30ms);
            std::this_thread::sleep_for(400ms);
            CHECK(disarmed == 0 && n == 1, "16c: arm(0) disarms (%d fires), re-arm after a fire is ignored (%d total)",
                  disarmed, n.load());
        }
        {   // 16d: 기한이 먼 상태에서 소멸 → 바로 끝남(감시 스레드가 종료를 기다리게 하지 않음), fire 없음
            std::atomic<int> n{0};
            const auto t0 = Clock::now();
            {
                common::ProgressWatchdog wd([&] { ++n; });
                wd.arm(60000ms);
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            CHECK(n == 0 && ms < 1000.0, "16d: destroyed while armed -> returns at once (%.1f ms), no fire", ms);
        }
    }
    // ---- 17: 종료 유예(J3) — 남은 클립 업로드를 grace 안에 마무리, 못 끝내면 디스크 스풀에 보존 ----
    // 한 건에 delay 만큼 걸리는 가짜 sender. cancel() 이면 바로 CANCELLED(Transient)로 돌아온다.
    struct SlowClipSender : clip::IClipSender {
        std::chrono::milliseconds delay{100};
        std::deque<clip::ClipOutcome> script;   // 비면 Ok
        std::mutex m;
        std::condition_variable cv;
        bool cancelled = false;
        std::atomic<int> ok{0};
        std::string encodeMeta(const clip::ClipMeta& mm) const override { return mm.event_id; }
        clip::ClipSendResult sendOnce(const std::string&, const std::string&) override {
            clip::ClipSendResult r;
            std::unique_lock<std::mutex> lk(m);
            if (!script.empty()) {
                r.outcome = script.front();
                script.pop_front();
                r.detail = "grpc 14: unavailable";
                return r;
            }
            if (cv.wait_for(lk, delay, [&] { return cancelled; })) {
                r.outcome = clip::ClipOutcome::Transient;
                r.detail = "grpc 1: cancelled";
                return r;
            }
            r.outcome = clip::ClipOutcome::Ok;
            r.server_authenticated = true;
            ++ok;
            return r;
        }
        void cancel() override {
            { std::lock_guard<std::mutex> lk(m); cancelled = true; }
            cv.notify_all();
        }
    };

    void testShutdownGrace() {
        std::printf("[17] ClipUploader: shutdown grace (drain)\n");
        using DE = clip::ClipUploader::DrainEnd;
        using ms = std::chrono::milliseconds;
        spdlog::default_logger()->set_level(spdlog::level::off);
        auto put = [](clip::ClipSpool& sp, int n) {
            for (int i = 0; i < n; ++i) {
                const std::string id = "ev-" + std::to_string(i);
                sp.put(id, 1000 + i, ".mp4", id, std::string(2048, static_cast<char>('a' + i)));
            }
        };
        auto diskParams = [](const std::string& root) {
            clip::ClipSpool::Params p;
            p.root = root;
            p.fsync = false;
            p.free_bytes = [](const std::string&) { return std::uint64_t(100) << 30; };
            return p;
        };
        clip::ClipUploader::Params up;
        up.idle_tick = ms(1000);   // drain 의 notify 가 깨우는지도 본다(안 깨우면 1 s 씩 늘어짐)
        {   // a) 유예 안에 다 보냄
            const std::string root = g_dir + "/grace_a";
            clip::ClipSpool spool(diskParams(root));
            SlowClipSender s;
            s.delay = ms(80);
            clip::ClipUploader u(up, spool, s);
            u.start();
            put(spool, 3);
            u.notify();
            const auto r = u.drain(ms(3000), nullptr);
            u.stop();
            CHECK(r.end == DE::Empty && r.left == 0 && s.ok == 3 && r.waited < ms(1500),
                  "17a: 3 clips sent within the grace (end=%d left=%zu ok=%d %lld ms)", static_cast<int>(r.end), r.left,
                  s.ok.load(), static_cast<long long>(r.waited.count()));
            std::filesystem::remove_all(root);
        }
        {   // b) 시간 초과 → 남은 것과 끊긴 것은 디스크 스풀에 남고 다음 실행이 복구(유실 0)
            const std::string root = g_dir + "/grace_b";
            int left_after = -1;
            int sent = 0;
            {
                clip::ClipSpool spool(diskParams(root));
                SlowClipSender s;
                s.delay = ms(250);
                clip::ClipUploader u(up, spool, s);
                u.start();
                put(spool, 5);
                u.notify();
                const auto t0 = std::chrono::steady_clock::now();
                const auto r = u.drain(ms(600), nullptr);
                u.stop();
                const auto total = std::chrono::duration_cast<ms>(std::chrono::steady_clock::now() - t0);
                sent = s.ok.load();
                left_after = static_cast<int>(spool.stats().pending + spool.stats().memory);
                CHECK(r.end == DE::Timeout && r.waited >= ms(600) && total < ms(1000),
                      "17b: grace over at 600 ms, stop cancels the in-flight clip at once (%lld ms total)",
                      static_cast<long long>(total.count()));
                CHECK(u.stats().cancelled == 1, "17b: the in-flight clip counted as cancelled (%llu)",
                      static_cast<unsigned long long>(u.stats().cancelled));
            }
            clip::ClipSpool next_run(diskParams(root));
            const int recovered = static_cast<int>(next_run.stats().pending);
            CHECK(sent >= 1 && sent + recovered == 5 && recovered == left_after,
                  "17b: no clip lost: sent %d + recovered by the next run %d = 5", sent, recovered);
            std::filesystem::remove_all(root);
        }
        {   // c) grace 0 = 기다리지 않음(이전 동작)
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            s.delay = ms(500);
            clip::ClipUploader u(up, spool, s);
            u.start();
            put(spool, 2);
            const auto r = u.drain(ms(0), nullptr);
            u.stop();
            CHECK(r.end == DE::Timeout && r.waited < ms(50) && r.left >= 1,
                  "17c: grace 0 returns at once (%lld ms, left %zu)", static_cast<long long>(r.waited.count()), r.left);
        }
        {   // d) 서버에 닿지 않음(Transient) → 유예를 다 쓰지 않고 바로
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            s.script = {clip::ClipOutcome::Transient, clip::ClipOutcome::Transient, clip::ClipOutcome::Transient};
            clip::ClipUploader u(up, spool, s);
            u.start();
            put(spool, 2);
            u.notify();
            const auto r = u.drain(ms(5000), nullptr);
            u.stop();
            CHECK(r.end == DE::Unreachable && r.waited < ms(1000) && r.left == 2,
                  "17d: server unreachable ends the grace early (end=%d %lld ms, left %zu)", static_cast<int>(r.end),
                  static_cast<long long>(r.waited.count()), r.left);
        }
        {   // e) 두 번째 신호(abort) → 바로
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            s.delay = ms(2000);
            clip::ClipUploader u(up, spool, s);
            u.start();
            put(spool, 2);
            u.notify();
            std::atomic<bool> abort{false};
            std::thread t([&] {
                std::this_thread::sleep_for(ms(150));
                abort = true;
            });
            const auto r = u.drain(ms(5000), &abort);
            t.join();
            u.stop();
            CHECK(r.end == DE::Aborted && r.waited >= ms(140) && r.waited < ms(500),
                  "17e: second signal ends the grace (%lld ms)", static_cast<long long>(r.waited.count()));
        }
        {   // g) 유예 전의 실패(오래된 Transient)로는 건너뛰지 않음 — 지금 서버가 받으면 끝까지 보냄 (리뷰 J3-1)
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            s.delay = ms(60);
            s.script = {clip::ClipOutcome::Transient};
            clip::ClipUploader::Params gp = up;
            gp.backoff_base = ms(3000);   // backoff 대기 중에 유예가 시작 → drain 이 깨워야 함
            gp.backoff_max = ms(3000);
            clip::ClipUploader u(gp, spool, s);
            put(spool, 2);
            u.start();
            waitUntil([&] { return u.stats().transient == 1; }, ms(1000));
            std::this_thread::sleep_for(ms(30));
            const auto r = u.drain(ms(4000), nullptr);
            u.stop();
            CHECK(r.end == DE::Empty && s.ok == 2 && r.waited < ms(1500),
                  "17g: an old failure does not skip the grace; drain wakes the backoff (end=%d ok=%d %lld ms)",
                  static_cast<int>(r.end), s.ok.load(), static_cast<long long>(r.waited.count()));
        }
        {   // h) 유예 중 인증 거부 → 바로(credentials)
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            s.script = {clip::ClipOutcome::Unauthorized};
            clip::ClipUploader u(up, spool, s);
            u.start();
            put(spool, 1);
            const auto r = u.drain(ms(5000), nullptr);
            u.stop();
            CHECK(r.end == DE::Unreachable && r.waited < ms(1000) && r.left == 1,
                  "17h: credentials rejected during the grace ends it early (%lld ms)",
                  static_cast<long long>(r.waited.count()));
        }
        {   // f) 업로더가 안 돌면(시작 전·이미 stop) 바로
            clip::ClipSpool spool(clip::ClipSpool::Params{});
            SlowClipSender s;
            clip::ClipUploader u(up, spool, s);
            put(spool, 1);
            const auto r = u.drain(ms(5000), nullptr);
            CHECK(r.end == DE::NotRunning && r.waited < ms(50), "17f: not running -> returns at once");
        }
        spdlog::default_logger()->set_level(spdlog::level::warn);
    }
}  // namespace

int main() {
    spdlog::set_level(spdlog::level::warn);
    char tmpl[] = "/tmp/transmit_auth_check.XXXXXX";
    if (!::mkdtemp(tmpl)) {
        std::printf("mkdtemp failed\n");
        return 1;
    }
    g_dir = tmpl;

    testMetadataValue();
    testSecretFile();
    testDocumentedRecipe();
    testCaBundle();
    testPrepare();
    testClock();
    testLoopback();
    testClassification();
    testAuthGate();
    testForwarderJudgedStamp();
    testForwarderUnauthorized();
    testForwarderDeadLetterFilter();
    testForwarderBigRecord();
    testSceneBacklogGuard();
    testSceneJpegMemo();
    testUploaderUnauthorized();
    testSharedGate();
    testUploaderTransientLogs();
    testClipSenderDefaults();
    testSpoolPermissions();
    testSegmentSpool();
    testStuckSegment();
    testProgressWatchdog();
    testShutdownGrace();

    ::rmdir(g_dir.c_str());
    std::printf("\ntransmit_auth_check: %d passed, %d failed, %d skipped\n", g_pass, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
