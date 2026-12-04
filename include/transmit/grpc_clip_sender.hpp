#pragma once

#include "clip/i_clip_sender.hpp"
#include "transmit/transmit_security.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * StreamVideoClip(stream ClipChunk) client-streaming 1회 전송 + 결과 분류.
     *
     * meta = 직렬화된 ClipHeader(encodeMeta). total_bytes 는 보낼 때 payload 크기로 다시 채운다
     * (스풀에 저장된 값보다 실제로 보내는 bytes 가 정답).
     *
     * 분류(classifyClipStatus, grpc_status_policy.hpp — 이벤트와 같은 규칙): OK+accepted → Ok /
     *       OK+!accepted → Permanent / UNIMPLEMENTED → Unsupported / UNAUTHENTICATED → Unauthorized /
     *       UNAVAILABLE·DEADLINE_EXCEEDED·RESOURCE_EXHAUSTED·INTERNAL → Transient / 그 외 → Permanent.
     *       (INTERNAL 은 클립만: 프록시 직접 오류 + RST_STREAM 이 13 으로 보이는 경로 — grpc_status_policy.hpp)
     * 스트림 중간 실패(Write false)는 Finish() 의 상태로 판정한다(서버가 abort 한 사유가 거기 있음).
     * 진행 감시(stall_timeout / finish_timeout)가 끊은 스트림은 CANCELLED 가 아니라 Transient("stream stalled")다.
     *
     * 채널은 makeEdgeChannel 로 별도 생성(설정은 GrpcClientAgent 와 동일). 같은 args 라 gRPC 가 하위 연결을
     * 공유할 수 있고, 메타 RPC 는 HTTP/2 프레임 단위로 끼어든다.
     * 스레드: sendOnce 는 업로더 단일 스레드, cancel 은 어느 스레드에서나(진행 중 ClientContext::TryCancel).
     */
    class GrpcClipSender final : public clip::IClipSender {
    public:
        struct Params {
            std::string server_address = "localhost:50051";
            // 스트림 전체 deadline. 60 s(12-03, 이전 10 s): 실측-Jetson s1(Tailscale 경유)에서 클립 1개 처리량이
            // 125 KB/s–1 MB/s 로 흔들려 10 s deadline 에 걸렸고, Transient 는 처음부터 다시 보내 대역을 낭비했다.
            // 클립 1개 약 1.5 MB(360p30 1200 kbps) 를 125 KB/s 로도 끝낼 여유. 대가: 끊긴 스트림 감지가 최대 60 s 늦다.
            // 크기 비례(조각 녹화 도입, 12-04): 실제 deadline = stream_timeout + payload ÷ min_rate_bytes_per_sec
            // (streamDeadline). 고정 60 s 는 125 KB/s 에서 7.5 MB 까지만 끝낼 수 있다 [계산] — 큰 payload(긴 조각,
            // 비트레이트를 올린 설정)는 몇 번을 다시 보내도 같은 자리에서 끊겼다. 이벤트 클립(약 1.5 MB)은 +12 s 라
            // 정상 전송에는 영향이 없고, 끊긴 연결은 진행 감시(stall/finish)가 먼저 잡는다.
            std::chrono::milliseconds stream_timeout{60000};
            // 진행 감시(post-freeze C, common/progress_watchdog.hpp): 끊긴 연결을 전체 deadline 보다 일찍 안다.
            //   stall_timeout  : 조각(64 KB) 하나의 Write 가 이만큼 막히면 끊는다. 125 KB/s 에서 조각 1개 ≈ 0.5 s
            //                    [계산] → 15 s 는 약 30배 여유. HTTP/2 흐름 제어 창이 차면 Write 가 막힌다.
            //   finish_timeout : 마지막 조각 뒤 서버 응답(Ack)을 기다리는 기본 한도(서버 저장 시간 포함). sync Write 는
            //                    bytes 가 소켓에 넘어가면 반환하므로 HTTP/2 창·소켓 버퍼에 쌓인 잔량이 이 단계에서
            //                    빠져나간다 → 실제 한도 = finish_timeout + payload ÷ min_rate (리뷰: 3 MB 를 125 KB/s 로
            //                    보내면 잔량 drain 만 약 24 s [계산]). 연결이 죽었는데 남은 bytes 가 버퍼에 다 들어간
            //                    경우 여기서 걸린다.
            //   0 = 끔(전체 stream_timeout 만). 걸리면 Transient("stream stalled") → 업로더가 보관·재시도하고,
            //   다음 전송은 새 채널(새 연결)로 연다 — 죽은 TCP 연결이 READY 로 남아 재시도마다 같은 정체를 겪지 않게.
            //   감지 상한: write 단계 15 s, ack 단계 30 s + 크기 비례(1.5 MB 클립 ≈ 42 s) — 전: 60 s. 서버 설정 변경 불필요.
            std::chrono::milliseconds stall_timeout{15000};
            std::chrono::milliseconds finish_timeout{30000};
            // finish 한도와 전체 deadline 의 크기 비례 몫 (실측 최저 처리량, 8162859). 0 = 크기 비례 끔(고정 한도만)
            std::size_t min_rate_bytes_per_sec = 125000;
            std::chrono::milliseconds reconnect_backoff_max{1000};
            std::size_t chunk_bytes = 64 * 1024;
            ChannelSecurity security;     // GrpcClientAgent 와 같은 값
            DeviceCredential credential;  // 〃
        };

        // payload 를 최저 처리량으로 보내는 데 드는 시간(ms). min_rate 0 = 0. 큰 값에서도 넘치지 않게 나눗셈을 먼저 한다.
        static std::chrono::milliseconds sizeBudget(std::size_t payload_bytes, std::size_t min_rate_bytes_per_sec) {
            if (min_rate_bytes_per_sec == 0) return std::chrono::milliseconds{0};
            const std::uint64_t b = payload_bytes, r = min_rate_bytes_per_sec;
            return std::chrono::milliseconds{static_cast<std::int64_t>(b / r * 1000 + (b % r) * 1000 / r)};
        }
        // 스트림 1회의 전체 deadline(지금부터의 길이) = stream_timeout + payload ÷ min_rate. header-only → 시험이 gRPC 없이 본다.
        static std::chrono::milliseconds streamDeadline(const Params& p, std::size_t payload_bytes) {
            return p.stream_timeout + sizeBudget(payload_bytes, p.min_rate_bytes_per_sec);
        }

        explicit GrpcClipSender(Params p);
        ~GrpcClipSender() override;

        GrpcClipSender(const GrpcClipSender&) = delete;
        GrpcClipSender& operator=(const GrpcClipSender&) = delete;

        std::string encodeMeta(const clip::ClipMeta& m) const override;
        clip::ClipSendResult sendOnce(const std::string& meta, const std::string& payload) override;
        void cancel() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}