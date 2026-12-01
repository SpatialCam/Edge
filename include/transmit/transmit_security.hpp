#pragma once

// 엣지 → 서버 전송 보안 설정: TLS(서버 인증) + 기기 비밀번호(기기 인증).
//
// 이 헤더와 구현은 grpc 에 의존하지 않는다 — 설정 검증·파일 로딩을 gRPC 없는 check 에서 시험하고,
// USE_GRPC=OFF 빌드에서도 컴파일되게. gRPC 쪽 적용(채널 credentials, metadata)은 grpc_channel.* 이 한다.
//
// 계약 (서버 interceptor 와 동일해야 함, proto 변경 없음):
//   모든 RPC 의 gRPC metadata 에  x-camera-id: <CAMERA_ID>,  x-device-secret: <기기 비밀번호>
//   서버는 비밀번호(bcrypt)를 검증하고, 메시지 본문의 camera_id 가 인증된 기기와 같은지 본다.
//   UNAUTHENTICATED   = 자격 증명 문제(없음/틀림/모르는 기기/폐기) → 엣지는 보관 + 긴 backoff
//   PERMISSION_DENIED = 본문 camera_id 불일치(그 레코드만의 문제) → 엣지는 그 레코드만 dead-letter

#include <ctime>
#include <string>
#include <string_view>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

namespace edge::transmit {

    inline constexpr const char* kCameraIdMetadataKey = "x-camera-id";
    inline constexpr const char* kDeviceSecretMetadataKey = "x-device-secret";

    // 운영 기본 CA 묶음 (Debian/Ubuntu/L4T ca-certificates). gRPC 버전별 기본 루트 탐색에 기대지 않고
    // 이 파일을 직접 읽어 넘긴다 → 어떤 루트로 검증하는지 로그로 확인 가능.
    inline constexpr const char* kDefaultCaBundle = "/etc/ssl/certs/ca-certificates.crt";

    // 비밀번호 길이 상한 (서버 발급 = base64url 24자). 잘못된 파일(인증서 등)을 넣은 실수 차단용.
    inline constexpr std::size_t kMaxSecretBytes = 256;

    // 채널 수준 보안 (서버 인증). tls=false 면 평문(로컬 목 서버/노트북 서버 전용).
    struct ChannelSecurity {
        bool tls = true;
        std::string root_certs_pem;         // 빈 값 + tls = gRPC 기본 루트(테스트용). 운영은 항상 채운다
        std::string server_name_override;   // 개발용 검증 이름 override(자체 서명 localhost 등). 운영은 빈 값
    };

    // 호출 수준 자격 증명 (기기 인증). secret 이 비면 metadata 를 붙이지 않는다.
    // 값은 절대 로그에 남기지 않는다.
    struct DeviceCredential {
        std::string camera_id;
        std::string secret;
        bool enabled() const { return !secret.empty(); }
    };

    // gRPC ASCII metadata 값으로 쓸 수 있는가: 비어 있지 않고, 모든 바이트가 0x21–0x7E(공백·제어문자 없음).
    bool isValidMetadataValue(std::string_view v);

    // gRPC 대상 주소가 이 기기 안인가 (localhost, 127.0.0.0/8, ::1, unix:, 빈 값 = agent 기본 localhost).
    // 평문(GRPC_TLS=0)이 원격으로 나가는지 판단하는 데 쓴다.
    bool isLoopbackAddress(std::string_view target);

    // 비밀번호 파일 메타데이터 검사 (fstat 결과): 일반 파일, group/other 권한 없음, 소유자 = 실행 사용자 또는 root.
    // 문제가 없으면 빈 문자열. euid 를 인자로 받아 다른 소유자 경로를 시험할 수 있게.
    std::string checkSecretFileStat(const struct stat& st, uid_t euid, const std::string& path);

    struct SecretLoadResult {
        bool ok = false;
        std::string secret;   // ok 일 때만
        std::string error;    // 사람이 읽을 사유 (비밀번호 값은 넣지 않는다)
    };
    // 비밀번호 파일 읽기 + 검증: open(O_CLOEXEC) 후 같은 fd 를 fstat 해 checkSecretFileStat (검사한 파일 = 읽는 파일),
    // UTF-8 BOM 거부(안내 문구), 끝 개행(\n, \r\n) 제거 후 비어 있지 않음, kMaxSecretBytes 이하, isValidMetadataValue.
    SecretLoadResult loadDeviceSecret(const std::string& path);

    struct CaLoadResult {
        bool ok = false;
        std::string pem;
        int markers = 0;      // "-----BEGIN CERTIFICATE-----" 개수
        int certs = 0;        // 실제로 파싱된 인증서 수 (0 이면 거부). 검증기 = caValidatorName()
        std::string error;
        std::string warning;  // 파싱 안 되는 블록이 섞여 있음 (markers != certs)
    };
    CaLoadResult loadCaBundle(const std::string& path);
    // CA 블록 검증기 이름: "OpenSSL X.509"(개발 헤더 있음, PEM_read_bio_X509) 또는 "DER structure"(내장 대체 검사:
    // base64 → Certificate SEQUENCE{SEQUENCE, SEQUENCE, BIT STRING} 구조·길이). 시작 로그 summary 에 표시.
    const char* caValidatorName();

    // PipelineConfig 에서 넘어오는 원시 설정 (config 는 transmit 헤더를 모르므로 main 이 옮겨 담는다).
    struct SecurityInput {
        bool tls = true;
        std::string ca_file = kDefaultCaBundle;
        std::string server_name_override;
        std::string secret_file;   // 빈 값 = 인증 metadata 안 보냄 (TLS 면 시작 거부)
        std::string camera_id;     // 원시값(빈 값 가능). 인증이 켜지면 필수
        std::string server_address;   // GRPC_SERVER_ADDRESS 원시값(빈 값 = agent 기본 localhost) — 평문 원격 경고용
    };

    struct SecuritySetup {
        bool ok = false;
        std::string error;                   // ok=false 일 때 시작 거부 사유
        std::vector<std::string> warnings;   // 시작은 하되 알릴 것 (평문 loopback 으로 비밀번호 전송, name override 등)
        std::vector<std::string> alerts;     // 시작은 하되 error 로 알릴 것 (평문으로 원격 서버에 전송)
        ChannelSecurity channel;
        DeviceCredential credential;
        int ca_certs = 0;
        std::string summary;                 // 시작 로그 한 줄 (비밀번호 값 없음)
    };
    // 규칙:
    //   tls && CA 파일 못 읽음/파싱되는 인증서 0개 → 거부 (일부만 깨졌으면 경고)
    //   tls && secret_file 비어 있음             → 거부 (운영 경로에서 인증 없이 나가지 않게)
    //   tls && server_name_override              → 경고 (개발 전용)
    //   secret_file 지정 && 로드 실패            → 거부 (권한이 열려 있으면 chmod 600 안내)
    //   인증 켜짐 && camera_id 비어 있음/형식 위반 → 거부
    //   !tls && loopback 아닌 서버               → alert(error 로그) — 비밀번호 유무와 무관, 허용 스위치 없음
    //   !tls && loopback && 인증 켜짐            → 경고 (평문으로 비밀번호 전송 — 개발 전용)
    //   !tls && server_name_override             → 경고 (무시됨)
    SecuritySetup prepareTransmitSecurity(const SecurityInput& in);

    // 시스템 시계가 이 바이너리 빌드 시각보다 하루 이상 이르면 true → 인증서 유효기간 검사가 실패한다
    // (Jetson: RTC 배터리 없음/NTP 미동기 부팅). now/build 를 인자로 받아 시험 가능하게.
    bool clockLooksUnsynced(std::time_t now, std::time_t build_time);
    // 이 번역 단위의 컴파일 날짜(__DATE__, UTC 자정 근사). 파싱 실패 시 0.
    std::time_t buildDateUtc();

}
