#include "transmit/transmit_security.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include <sys/stat.h>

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

        std::size_t countOccurrences(const std::string& s, std::string_view needle) {
            std::size_t n = 0;
            for (auto pos = s.find(needle); pos != std::string::npos; pos = s.find(needle, pos + needle.size())) ++n;
            return n;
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

    SecretLoadResult loadDeviceSecret(const std::string& path) {
        SecretLoadResult r;
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0) {
            r.error = "device secret file " + path + ": " + errnoText(errno);
            return r;
        }
        if (!S_ISREG(st.st_mode)) {
            r.error = "device secret file " + path + " is not a regular file";
            return r;
        }
        // ssh 개인키와 같은 규칙: 소유자 외에 읽을 수 있으면 거부(이미 새었을 수 있는 비밀번호로 동작하지 않게).
        if ((st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
            char mode[8];
            std::snprintf(mode, sizeof(mode), "%04o", static_cast<unsigned>(st.st_mode & 07777));
            r.error = "device secret file " + path + " is accessible by group/other (mode " + mode +
                      ") -> run: chmod 600 " + path;
            return r;
        }

        std::string data, err;
        if (!readCapped(path, kSecretReadLimit, data, err)) {
            r.error = "device secret file: " + err;
            return r;
        }
        if (data.size() > kSecretReadLimit) {
            r.error = "device secret file " + path + " is too large (> " + std::to_string(kSecretReadLimit) +
                      " bytes) -> wrong file?";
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
        r.certs = static_cast<int>(countOccurrences(data, "-----BEGIN CERTIFICATE-----"));
        if (r.certs == 0) {
            r.error = "CA bundle " + path + " contains no PEM certificate";
            return r;
        }
        r.ok = true;
        r.pem = std::move(data);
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
            s.channel.root_certs_pem = ca.pem;
            s.ca_certs = ca.certs;
            s.channel.server_name_override = in.server_name_override;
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
            if (!in.tls)
                s.warnings.push_back("device secret is sent in PLAINTEXT (GRPC_TLS=0) -> local development only");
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
