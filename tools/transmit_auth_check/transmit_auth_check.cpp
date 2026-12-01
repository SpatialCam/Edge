// 전송 보안(TLS 설정 + 기기 비밀번호) 자가 검증. gRPC 서버·Redis·카메라·모델 불필요.
//
// 검증 항목:
//   1) metadata 값 규칙: 0x21–0x7E 만 (서버 발급 base64url 24자 통과, 공백/제어/비ASCII 거부)
//   2) 비밀번호 파일: 0600 + 끝 개행 제거, \r\n 제거, group/other 권한 → 거부(chmod 600 안내),
//      없음/빈 파일/공백/여러 줄/너무 김/디렉터리 → 거부, 오류 문구에 비밀번호 값이 없음
//   3) 문서화한 생성 방법: install -m 600 /dev/null <path> 후 쓰기 → 통과 / umask 022 에서 그냥 쓰기 → 거부
//   4) CA 묶음: PEM 개수, PEM 없음/파일 없음 거부, 시스템 묶음(있으면) 읽힘
//   5) prepareTransmitSecurity 조합 규칙 (TLS 기본·평문 경고·CAMERA_ID 필수 등), summary 에 비밀번호 없음
//   6) 시계 검사: 빌드 날짜보다 하루 넘게 이르면 unsynced
//
// 실행: ./transmit_auth_check   (실패 시 exit 1)

#include "transmit/transmit_security.hpp"

#include <spdlog/spdlog.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include <sys/stat.h>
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

    const std::string kPem1 = "-----BEGIN CERTIFICATE-----\nMIIBfake1\n-----END CERTIFICATE-----\n";
    const std::string kPem2 = "-----BEGIN CERTIFICATE-----\nMIIBfake2\n-----END CERTIFICATE-----\n";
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
        ::unlink(p.c_str());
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
        CHECK(r.ok && r.certs == 2 && r.pem == kPem1 + kPem2, "two PEM blocks (certs=%d err=%s)", r.certs,
              r.error.c_str());

        writeFile(p, "not a certificate\n", 0644);
        r = transmit::loadCaBundle(p);
        CHECK(!r.ok && contains(r.error, "no PEM"), "no PEM -> refused (err=%s)", r.error.c_str());

        r = transmit::loadCaBundle(path("missing.pem"));
        CHECK(!r.ok, "missing -> refused");

        struct stat st {};
        if (::stat(transmit::kDefaultCaBundle, &st) == 0) {
            r = transmit::loadCaBundle(transmit::kDefaultCaBundle);
            CHECK(r.ok && r.certs > 50, "system bundle readable (certs=%d err=%s)", r.certs, r.error.c_str());
            std::printf("  info: %s has %d certificates\n", transmit::kDefaultCaBundle, r.certs);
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

        // f) 평문 + 비밀번호 → 경고
        in2 = in;
        in2.tls = false;
        s = transmit::prepareTransmitSecurity(in2);
        CHECK(s.ok && s.credential.enabled() && !s.channel.tls, "plaintext + secret -> ok (err=%s)", s.error.c_str());
        CHECK(s.warnings.size() == 1 && contains(s.warnings[0], "PLAINTEXT"), "plaintext warning");
        CHECK(s.channel.root_certs_pem.empty(), "no CA read in plaintext mode");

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

}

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

    ::rmdir(g_dir.c_str());
    std::printf("\ntransmit_auth_check: %d passed, %d failed, %d skipped\n", g_pass, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
