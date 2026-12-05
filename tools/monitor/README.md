# tools/monitor — edge_capture 바깥에서 도는 지표 수집

`edge_capture` 는 건드리지 않는다. CMake 타깃이 아니고, 파이프라인은 이 도구의 존재를 모른다.
exporter 가 죽어도 파이프라인에는 영향이 없다.

## 구성

- `edge_exporter.py` — Python 3 표준 라이브러리만 쓴다. `127.0.0.1:9477/metrics` 만 연다(다른 주소로 여는 옵션은 없다).
  - 파이프라인 로그(info 수준)를 따라 읽는다. 파일 경로 또는 디렉터리(가장 최근 `*.log`)를 받는다.
  - `tegrastats` 를 자식 프로세스로 띄워 CPU·GPU·메모리·온도·전력을 읽는다.
  - Redis 에는 `LLEN <prefix>:outbox`, `LLEN <prefix>:deadletter` 두 명령만 보낸다(127.0.0.1).
  - 스풀 디렉터리의 파일 수와 바이트를 센다(읽기만).
- `config.alloy.example` — Grafana Alloy 가 위 주소를 15초마다 읽어 remote_write 로 내보내는 설정 예시.
- `edge-exporter.service.example`, `alloy.service.d-override.conf.example` — systemd 예시(자원 상한 포함). 자동 설치하지 않는다.

## 밖으로 나가는 것

숫자만 나간다. 로그 줄에서 숫자 필드를 지표로 옮기고 줄은 버린다. track id, event id, profile id 는
저장하지 않고 라벨로도 쓰지 않는다. 라벨은 `camera`(명령줄 값) 하나와 고정된 작은 집합
(`stage`, `queue`, `kind`, `state`, `result`, `type`, `end`, `stat`, `level`, `core`, `zone`, `rail`)뿐이다.
로그 자체는 보내지 않는다.

## 실행

```
python3 tools/monitor/edge_exporter.py --log <로그 파일 또는 디렉터리> --camera <라벨> \
    [--spool <CLIP_SPOOL_DIR>] [--redis-prefix edge:<CAMERA_ID>] [--from-end] [--no-tegrastats]
curl -s 127.0.0.1:9477/metrics
```

파이프라인은 지금처럼 손으로 띄우고 출력을 `| tee <로그 파일>` 로 남기면 된다.
로그 수준은 info 를 전제한다(debug 줄은 읽자마자 버린다).

## 지표 읽는 법

- 파이프라인이 로그에 찍는 누적값(`*_total` 대부분)은 그대로 옮긴다. 파이프라인이 다시 뜨면 0 부터
  다시 오르므로 `rate()`/`increase()` 로 본다. 다시 뜬 시각은 `edge_process_start_time_seconds`.
- `edge_events_total`, `edge_fall_rejected_total`, `edge_log_lines_total` 은 exporter 가 줄을 세어 만든다.
  exporter 가 다시 뜨면 0 부터다.
- `edge_log_last_line_age_seconds` 가 계속 커지면 파이프라인이 멈췄거나 로그 경로가 틀린 것이다
  (통계 줄은 1초마다 나온다).
- `edge_spool_pending*` 는 파이프라인이 말한 값, `edge_spool_dir_*` 는 디렉터리를 직접 센 값이다.
- `edge_event_failures_total` 은 종료 때의 totals 줄에서만 나온다. 도는 동안의 적체는
  `edge_event_outbox_depth`(Redis) 로 본다.
- 추론 시간(ms)은 로그에 없어서 지표가 없다.

## 시험

```
python3 tools/monitor/test_edge_exporter.py
```

입력 줄은 모두 지어낸 것이다(모양만 파이프라인과 같다). `src/` 의 로그 형식을 바꾸면 여기 줄도 같이 바꾼다.
