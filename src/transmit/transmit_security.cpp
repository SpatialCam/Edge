#include "transmit/transmit_security.hpp"

// CA 묶음은 OpenSSL 로 실제 X.509 파싱(PEM_read_bio_X509) — libssl-dev 필수(CMake 가 강제).
#include <openssl/bio.h>
#include <openssl/err.h>
#include <openssl/pem.h>
#include <openssl/x509.h>

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace edge::transmit {

    namespace {

        // 읽기 상한: 비밀번호 파일은 kMaxSecretBytes + 개행이면 충분하고, 그보다 크면 잘못 넣은 파일이다.
        constexpr std::size_t kSecretReadLimit = kMaxSecretBytes + 64;
        // CA 묶음 상한 (ca-certificates.crt ≈ 200 KB). 잘못된 경로(대용량 파일) 방어.
        constexpr std::size_t kCaReadLimit = 16u << 20;

        std::string errnoText(int e) { return std::strerror(e); }

        // 파일 전체를 limit+1 바이트까지 읽는다(넘었는지 알 수 있게). 실패 시 false + err.
        bool readCapped(const std::string& path, std::size_t limit, std::string& out, std::string& err) {
            std::ifstream f(path, std::ios::binary);
            if (!f) {
                err = "cannot open " + path + " (" + errnoText(errno) + ")";
                return false;
            }
            out.clear();
            out.resize(limit + 1);
            f.read(out.data(), static_cast<std::streamsize>(out.size()));
            if (f.bad()) {
                err = "cannot read " + path;
                return false;
            }
            out.resize(static_cast<std::size_t>(f.gcount()));
            return true;
        }

        // 이미 연 fd 에서 limit+1 바이트까지 읽는다.
        bool readFdCapped(int fd, std::size_t limit, std::string& out) {
            out.clear();
            char buf[512];
            while (out.size() <= limit) {
                const ssize_t n = ::read(fd, buf, sizeof(buf));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) break;
                out.append(buf, static_cast<std::size_t>(n));
            }
            return true;
        }

        std::size_t countOccurrences(const std::string& s, std::string_view needle) {
            std::size_t n = 0;
            for (auto pos = s.find(needle); pos != std::string::npos; pos = s.find(needle, pos + needle.size())) ++n;
            return n;
        }

        constexpr std::string_view kBegin = "-----BEGIN CERTIFICATE-----";
        constexpr std::string_view kEnd = "-----END CERTIFICATE-----";

        bool parseCertificateBlock(const std::string& block) {
            BIO* bio = BIO_new_mem_buf(block.data(), static_cast<int>(block.size()));
            if (!bio) return false;
            // 암호 콜백을 막는다: 암호화 표시(Proc-Type: 4,ENCRYPTED)가 붙은 블록이면 OpenSSL 기본 콜백이 터미널에서
            // 암호를 묻느라 시작이 멈출 수 있다 → 암호 없음(0)을 돌려 그 블록을 파싱 실패로 처리.
            pem_password_cb* no_password = [](char*, int, int, void*) -> int { return 0; };
            X509* x = PEM_read_bio_X509(bio, nullptr, no_password, nullptr);
            const bool ok = x != nullptr;
            if (x) X509_free(x);
            BIO_free(bio);
            ERR_clear_error();   // 깨진 블록이 남긴 오류 큐가 gRPC 의 OpenSSL 호출로 새지 않게
            return ok;
        }

        // 파싱되는 PEM 인증서 블록만 모은다. 블록 단위로 잘라 각각 검사 — 깨진 블록이 뒤의 정상 블록을 막지 않게.
        // 걸러 내는 이유(실측, gRPC 1.30): 깨진 블록이 하나라도 섞인 묶음을 넘기면 gRPC 가 루트 인증서를 하나도
        // 못 읽고("Could not load any root certificate") 모든 RPC 가 UNAVAILABLE "Empty update" 가 된다
        // — 엣지는 단절로 보고 영원히 재시도한다. 좋은 블록만 넘기면 정상 연결된다.
        int collectParsableCertificates(const std::string& pem, std::string& good) {
            int ok = 0;
            good.clear();
            for (auto b = pem.find(kBegin); b != std::string::npos; b = pem.find(kBegin, b + kBegin.size())) {
                const auto e = pem.find(kEnd, b);
                if (e == std::string::npos) break;
                std::string block = pem.substr(b, e + kEnd.size() - b) + "\n";
                if (parseCertificateBlock(block)) {
                    ++ok;
                    good += block;
                }
            }
            return ok;
        }

        std::string modeText(mode_t m) {
            char mode[8];
            std::snprintf(mode, sizeof(mode), "%04o", static_cast<unsigned>(m & 07777));
            return mode;
        }

        // gRPC 대상 문자열에서 호스트 부분만. "dns:///h:p", "ipv4:h:p", "[::1]:p", "h:p", "h".
        std::string hostOf(std::string_view target) {
            for (std::string_view scheme : {"dns:///", "dns:", "ipv4:", "ipv6:"}) {
                if (target.substr(0, scheme.size()) == scheme) {
                    target.remove_prefix(scheme.size());
                    break;
                }
            }
            if (!target.empty() && target.front() == '[') {
                const auto close = target.find(']');
                return std::string(target.substr(1, close == std::string_view::npos ? std::string_view::npos : close - 1));
            }
            const auto first = target.find(':');
            if (first != std::string_view::npos && target.find(':', first + 1) == std::string_view::npos)
                target = target.substr(0, first);   // host:port (콜론이 둘 이상이면 포트 없는 IPv6)
            return std::string(target);
        }

    }

    bool isValidMetadataValue(std::string_view v) {
        if (v.empty()) return false;
        for (const char c : v) {
            const auto u = static_cast<unsigned char>(c);
            if (u < 0x21 || u > 0x7E) return false;
        }
        return true;
    }

    bool isLoopbackAddress(std::string_view target) {
        if (target.empty()) return true;   // agent 기본값 localhost:50051
        if (target.substr(0, 5) == "unix:" || target.substr(0, 14) == "unix-abstract:") return true;
        std::string host = hostOf(target);
        for (auto& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (host == "localhost" || host == "::1" || host == "ip6-localhost") return true;
        // 127.0.0.0/8
        unsigned a = 0, b = 0, c = 0, d = 0;
        char tail = 0;
        if (std::sscanf(host.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) == 4)
            return a == 127 && b <= 255 && c <= 255 && d <= 255;
        return false;
    }

    std::string checkSecretFileStat(const struct stat& st, uid_t euid, const std::string& path) {
        if (!S_ISREG(st.st_mode)) return "device secret file " + path + " is not a regular file";
        // ssh 개인키와 같은 규칙: 소유자 외에 읽을 수 있으면 거부(이미 새었을 수 있는 비밀번호로 동작하지 않게).
        if ((st.st_mode & (S_IRWXG | S_IRWXO)) != 0)
            return "device secret file " + path + " is accessible by group/other (mode " + modeText(st.st_mode) +
                   ") -> run: chmod 600 " + path;
        // 다른 사용자가 만든(=바꿀 수 있는) 파일의 비밀번호로 동작하지 않게. root 소유는 배포 도구가 만든 경우.
        if (st.st_uid != euid && st.st_uid != 0)
            return "device secret file " + path + " is owned by uid " + std::to_string(st.st_uid) +
                   ", not the running user (uid " + std::to_string(euid) + ") or root -> run: chown " +
                   std::to_string(euid) + " " + path;
        return {};
    }

    SecretLoadResult loadDeviceSecret(const std::string& path) {
        SecretLoadResult r;
        // open → fstat(같은 fd): 검사한 파일과 읽는 파일이 같다(stat 후 교체되는 경합 없음).
        // O_NONBLOCK: 경로가 FIFO 면 쓰는 쪽을 기다리며 시작이 멈추지 않게(열고 나서 fstat 이 일반 파일 아님으로 거부).
        // O_NOCTTY: 터미널 장치 경로여도 제어 터미널로 잡지 않게. 일반 파일 읽기에는 영향 없음.
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
        if (fd < 0) {
            r.error = "device secret file " + path + ": " + errnoText(errno);
            return r;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            r.error = "device secret file " + path + ": " + errnoText(errno);
            ::close(fd);
            return r;
        }
        if (std::string err = checkSecretFileStat(st, ::geteuid(), path); !err.empty()) {
            r.error = std::move(err);
            ::close(fd);
            return r;
        }
        std::string data;
        const bool read_ok = readFdCapped(fd, kSecretReadLimit, data);
        ::close(fd);
        if (!read_ok) {
            r.error = "device secret file " + path + ": read failed";
            return r;
        }
        if (data.size() > kSecretReadLimit) {
            r.error = "device secret file " + path + " is too large (> " + std::to_string(kSecretReadLimit) +
                      " bytes) -> wrong file?";
            return r;
        }
        if (data.size() >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
            static_cast<unsigned char>(data[1]) == 0xBB && static_cast<unsigned char>(data[2]) == 0xBF) {
            r.error = "device secret file " + path +
                      " starts with a UTF-8 BOM (saved by a Windows editor?) -> save it as plain ASCII without BOM";
            return r;
        }
        // 끝 개행만 제거 (echo/편집기가 붙이는 \n, Windows 편집기의 \r\n). 앞뒤 공백은 지우지 않고 거부한다
        // — 서버 발급값에 공백이 없으므로, 공백이 있으면 복사 실수다.
        while (!data.empty() && (data.back() == '\n' || data.back() == '\r')) data.pop_back();
        if (data.empty()) {
            r.error = "device secret file " + path + " is empty";
            return r;
        }
        if (data.size() > kMaxSecretBytes) {
            r.error = "device secret in " + path + " is longer than " + std::to_string(kMaxSecretBytes) + " bytes";
            return r;
        }
        if (!isValidMetadataValue(data)) {
            r.error = "device secret in " + path +
                      " has characters outside printable ASCII 0x21-0x7E (spaces, control chars, or a "
                      "multi-line file?)";
            return r;
        }
        r.ok = true;
        r.secret = std::move(data);
        return r;
    }

    CaLoadResult loadCaBundle(const std::string& path) {
        CaLoadResult r;
        std::string data, err;
        if (!readCapped(path, kCaReadLimit, data, err)) {
            r.error = "CA bundle: " + err;
            return r;
        }
        if (data.size() > kCaReadLimit) {
            r.error = "CA bundle " + path + " is too large (> 16 MiB) -> wrong file?";
            return r;
        }
        r.markers = static_cast<int>(countOccurrences(data, "-----BEGIN CERTIFICATE-----"));
        std::string good;
        r.certs = collectParsableCertificates(data, good);
        if (r.certs == 0) {
            r.error = "CA bundle " + path + " contains no parsable PEM certificate (" + std::to_string(r.markers) +
                      " BEGIN marker(s))";
            return r;
        }
        if (r.certs != r.markers)
            r.warning = "CA bundle " + path + ": " + std::to_string(r.markers - r.certs) + " of " +
                        std::to_string(r.markers) + " PEM block(s) do not parse -> using the " +
                        std::to_string(r.certs) + " that do";
        r.ok = true;
        r.pem = std::move(good);   // 좋은 블록만 (gRPC 는 깨진 블록이 섞이면 묶음 전체를 못 쓴다)
        return r;
    }

    SecuritySetup prepareTransmitSecurity(const SecurityInput& in) {
        SecuritySetup s;
        s.channel.tls = in.tls;

        if (in.tls) {
            const CaLoadResult ca = loadCaBundle(in.ca_file);
            if (!ca.ok) {
                s.error = ca.error + " (GRPC_TLS_CA_FILE; GRPC_TLS=0 only for local plaintext servers)";
                return s;
            }
            if (!ca.warning.empty()) s.warnings.push_back(ca.warning);
            s.channel.root_certs_pem = ca.pem;
            s.ca_certs = ca.certs;
            s.channel.server_name_override = in.server_name_override;
            if (!in.server_name_override.empty())
                s.warnings.push_back("GRPC_TLS_SERVER_NAME=" + in.server_name_override +
                                     " overrides server certificate name verification -> development only");
            if (in.secret_file.empty()) {
                s.error = "GRPC_TLS=1 but DEVICE_SECRET_FILE is not set -> the server would reject every RPC "
                          "(set GRPC_TLS=0 for a local plaintext server)";
                return s;
            }
        } else if (!in.server_name_override.empty()) {
            s.warnings.push_back("GRPC_TLS_SERVER_NAME is ignored when GRPC_TLS=0");
        }

        if (!in.secret_file.empty()) {
            if (in.camera_id.empty()) {
                s.error = "DEVICE_SECRET_FILE is set but CAMERA_ID is empty -> set CAMERA_ID to the id the "
                          "server issued with the secret";
                return s;
            }
            if (!isValidMetadataValue(in.camera_id)) {
                s.error = "CAMERA_ID has characters outside printable ASCII 0x21-0x7E";
                return s;
            }
            SecretLoadResult sec = loadDeviceSecret(in.secret_file);
            if (!sec.ok) {
                s.error = sec.error;
                return s;
            }
            s.credential.camera_id = in.camera_id;
            s.credential.secret = std::move(sec.secret);
        }

        if (!in.tls) {
            const bool remote = !isLoopbackAddress(in.server_address);
            if (remote) {
                // 별도 허용 스위치는 두지 않는다(사용자 결정) — 막지는 않되 운영 로그에서 눈에 띄게 error 로.
                s.alerts.push_back(std::string("GRPC_TLS=0 with a non-loopback server (") + in.server_address +
                                   "): " + (s.credential.enabled() ? "device secret and event data are" :
                                                                     "event data are") +
                                   " sent in PLAINTEXT -> dev only");
            } else if (s.credential.enabled()) {
                s.warnings.push_back("device secret is sent in PLAINTEXT (GRPC_TLS=0) -> local development only");
            }
        }

        std::ostringstream os;
        os << "tls=" << (in.tls ? "on" : "OFF (plaintext)");
        if (in.tls) {
            os << ", ca_file=" << in.ca_file << " (" << s.ca_certs << " certs)";
            if (!s.channel.server_name_override.empty())
                os << ", server_name_override=" << s.channel.server_name_override;
        }
        if (s.credential.enabled())
            os << ", device auth=on (camera_id=" << s.credential.camera_id << ", secret_file=" << in.secret_file
               << ", " << s.credential.secret.size() << " bytes)";
        else
            os << ", device auth=off";
        s.summary = os.str();
        s.ok = true;
        return s;
    }

    bool clockLooksUnsynced(std::time_t now, std::time_t build_time) {
        if (build_time <= 0) return false;   // 빌드 날짜를 모르면 판단하지 않는다
        constexpr std::time_t kSlack = 24 * 60 * 60;   // __DATE__ 는 날짜 단위 + 시간대 차이
        return now + kSlack < build_time;
    }

    std::time_t buildDateUtc() {
        // __DATE__ = "Mmm dd yyyy" (dd 는 한 자리면 앞이 공백)
        static constexpr const char* kMonths = "JanFebMarAprMayJunJulAugSepOctNovDec";
        const char* d = __DATE__;
        char mon[4] = {d[0], d[1], d[2], 0};
        const char* p = std::strstr(kMonths, mon);
        if (!p) return 0;
        std::tm tm{};
        tm.tm_mon = static_cast<int>((p - kMonths) / 3);
        tm.tm_mday = std::atoi(d + 4);
        tm.tm_year = std::atoi(d + 7) - 1900;
        return ::timegm(&tm);
    }

}
