# 설치 순서 (사람이 직접 실행)

여기 명령은 자동으로 실행되지 않는다. 다운로드와 `sudo` 가 들어 있으므로 Jetson 에서 사람이 직접 친다.
파이프라인(`edge_capture`)은 이 설치와 무관하게 지금처럼 손으로 띄운다.

## 0. 어디서 실행하나

동결된 `~/Edge` 는 pull 하지 않는다(동결 커밋에는 `tools/monitor` 가 없고, 있어서도 안 된다).
`tools/monitor` 가 든 별도 체크아웃에서 실행한다. 아래 명령의 상대 경로는 그 체크아웃의 맨 위를 기준으로 한다.

```
cd ~/postfreeze/Edge-push        # 또는 tools/monitor 가 든 새 clone
ls tools/monitor/edge_exporter.py
```

## 1. Grafana Alloy (arm64, 버전 고정)

버전 1.22.0 의 arm64 deb 를 받아 해시를 확인한 뒤 설치한다.

**아래 해시는 이 문서를 쓴 쪽이 파일을 받아 직접 대조한 값이 아니다.** 릴리스 페이지
(<https://github.com/grafana/alloy/releases/tag/v1.22.0>)에 적힌 `alloy-1.22.0-1.arm64.deb` 의 sha256
(또는 그 릴리스의 SHA256SUMS 파일)과 아래 값이 같은지 눈으로 대조한 뒤에 실행한다. 다르면 실행하지 않는다.

```
mkdir -p ~/alloy-dl && cd ~/alloy-dl
curl -fLO https://github.com/grafana/alloy/releases/download/v1.22.0/alloy-1.22.0-1.arm64.deb
echo "860933dcdf9535b7b4503e92ae15722668e45c252be8f095a7ad1ae61fff5b8a  alloy-1.22.0-1.arm64.deb" | sha256sum -c - \
  && sudo dpkg -i alloy-1.22.0-1.arm64.deb \
  && sudo systemctl disable --now alloy
cd -
```

해시가 맞지 않으면 `dpkg` 는 실행되지 않는다. 마지막 줄은 설정을 넣기 전까지 Alloy 를 꺼 둔다.
apt 저장소를 등록하지 않으므로 `apt upgrade` 로 버전이 바뀌지 않는다.

익명 사용 통계 전송을 끈다. `/etc/default/alloy` 의 `CUSTOM_ARGS` 줄을 다음처럼 둔다.

```
sudoedit /etc/default/alloy      # CUSTOM_ARGS="--disable-reporting"
```

## 2. 비밀값 파일 (값은 사람만 본다)

Grafana Cloud 스택의 Prometheus 항목에서 remote_write URL, 사용자(인스턴스 ID), 쓰기 전용 토큰
(`metrics:write` 범위만)을 만든다.

```
sudo install -d -m 700 /etc/spatialcam
sudo install -m 600 /dev/null /etc/spatialcam/alloy.env
sudoedit /etc/spatialcam/alloy.env
```

파일 내용은 네 줄이다(따옴표 없이). 넷째 줄은 비밀이 아니고, 이 장비가 보내는 모든 지표에 붙는 카메라 이름이다
(exporter 의 `--camera` 와 같은 값을 쓴다. 영문·숫자·`_.-` 만).

```
GRAFANA_PROM_URL=...
GRAFANA_PROM_USER=...
GRAFANA_PROM_TOKEN=...
EDGE_CAMERA_LABEL=...
```

앞의 세 값은 레포, 로그, 채팅에 적지 않는다. systemd 가 root 로 이 파일을 읽어 Alloy 에 넘기므로 소유자는 root 그대로 둔다.

## 3. Alloy 설정과 자원 상한

```
sudo install -m 644 tools/monitor/config.alloy.example /etc/alloy/config.alloy
sudo install -d /etc/systemd/system/alloy.service.d
sudo install -m 644 tools/monitor/alloy.service.d-override.conf.example \
    /etc/systemd/system/alloy.service.d/override.conf
sudo systemctl daemon-reload
alloy fmt /etc/alloy/config.alloy > /dev/null && echo "syntax ok"
```

`alloy fmt` 는 문법만 본다. 함수 이름(`sys.env`)이나 값이 맞는지는 5번에서 Alloy 를 켠 뒤 로그로 확인한다.
켰을 때 `sys.env` 를 모른다는 오류가 나오면 설정 파일의 `sys.env` 를 `env` 로 바꾼다(옛 버전의 이름).

자원 상한(CPUQuota, MemoryMax)이 이 커널에서 실제로 걸리는지 확인한다. 둘 다 `=y` 여야 한다.

```
zcat /proc/config.gz | grep -E 'CONFIG_CFS_BANDWIDTH=|CONFIG_MEMCG='
```

## 4. exporter

평가 전에는 systemd 에 넣지 않고 손으로 띄워도 된다. 파이프라인보다 낮은 우선순위로 띄운다.

```
nice -n 10 python3 -B tools/monitor/edge_exporter.py --log <로그 파일> --camera <라벨> --from-end \
    --spool <CLIP_SPOOL_DIR> --redis-prefix edge:<CAMERA_ID> &
curl -s 127.0.0.1:9477/metrics | head
```

`--log` 는 파일 하나를 가리킨다. `--from-end` 는 exporter 를 다시 띄웠을 때 파일에 이미 있던 줄을 또 세지 않게 한다
(README 의 "다시 띄울 때" 참고).

systemd 로 둘 때는 `edge-exporter.service.example` 의 `<...>` 를 채워
`/etc/systemd/system/edge-exporter.service` 로 복사한 뒤 켜고, 상한이 걸렸는지 본다.

```
sudo systemctl daemon-reload
sudo systemctl enable --now edge-exporter
systemctl show edge-exporter -p CPUQuotaPerSecUSec -p MemoryMax     # 100ms 와 67108864 가 보여야 한다
```

## 5. 켜기와 확인

```
sudo systemctl enable --now alloy
systemctl status alloy --no-pager | head -5
systemctl show alloy -p CPUQuotaPerSecUSec -p MemoryMax              # 200ms 와 268435456
journalctl -u alloy -n 30 --no-pager        # 설정 오류(sys.env)나 remote_write 오류(401, 403)가 없는지
ss -ltn | grep -E '9477|12345'              # 9477 과 Alloy 의 12345 가 127.0.0.1 로만 열려 있는지
```

Grafana 에서 `edge_frames_inferred_total` 이 `camera` 라벨과 함께 보이면 끝이다.

## 6. 끄기와 지우기

```
sudo systemctl disable --now alloy
sudo systemctl disable --now edge-exporter      # systemd 로 띄웠을 때만
sudo dpkg -r alloy
sudo shred -u /etc/spatialcam/alloy.env
```
