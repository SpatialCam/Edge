# 설치 순서 (사람이 직접 실행)

여기 명령은 자동으로 실행되지 않는다. 다운로드와 `sudo` 가 들어 있으므로 Jetson 에서 사람이 직접 친다.
파이프라인(`edge_capture`)은 이 설치와 무관하게 지금처럼 손으로 띄운다.

## 1. Grafana Alloy (arm64, 버전 고정)

버전 1.22.0 의 arm64 deb 를 받아 해시를 확인한 뒤 설치한다. 아래 해시는 GitHub 릴리스 페이지
(<https://github.com/grafana/alloy/releases/tag/v1.22.0>)에 적힌 값을 옮긴 것이다.
**설치 전에 릴리스 페이지의 값과 아래 값이 같은지 눈으로 한 번 더 확인한다.** 다르면 설치하지 않는다.

```
mkdir -p ~/alloy-dl && cd ~/alloy-dl
curl -fLO https://github.com/grafana/alloy/releases/download/v1.22.0/alloy-1.22.0-1.arm64.deb
echo "860933dcdf9535b7b4503e92ae15722668e45c252be8f095a7ad1ae61fff5b8a  alloy-1.22.0-1.arm64.deb" | sha256sum -c -
# "alloy-1.22.0-1.arm64.deb: OK" 가 나올 때만 다음 줄을 실행
sudo dpkg -i alloy-1.22.0-1.arm64.deb
sudo systemctl disable --now alloy        # 설정을 넣기 전까지 꺼 둔다
```

apt 저장소를 등록하지 않으므로 `apt upgrade` 로 버전이 바뀌지 않는다.

## 2. 비밀값 파일 (값은 사람만 본다)

Grafana Cloud 스택의 Prometheus 항목에서 remote_write URL, 사용자(인스턴스 ID), 쓰기 전용 토큰
(`metrics:write` 범위만)을 만든다.

```
sudo install -d -m 700 /etc/spatialcam
sudo install -m 600 /dev/null /etc/spatialcam/alloy.env
sudoedit /etc/spatialcam/alloy.env
```

파일 내용은 세 줄이다(따옴표 없이).

```
GRAFANA_PROM_URL=...
GRAFANA_PROM_USER=...
GRAFANA_PROM_TOKEN=...
```

이 값은 레포, 로그, 채팅에 적지 않는다.

## 3. Alloy 설정과 자원 상한

```
sudo install -m 644 tools/monitor/config.alloy.example /etc/alloy/config.alloy
sudo install -d /etc/systemd/system/alloy.service.d
sudo install -m 644 tools/monitor/alloy.service.d-override.conf.example \
    /etc/systemd/system/alloy.service.d/override.conf
sudo chgrp alloy /etc/spatialcam /etc/spatialcam/alloy.env 2>/dev/null || true   # systemd 가 root 로 읽으므로 없어도 된다
sudo systemctl daemon-reload
alloy fmt /etc/alloy/config.alloy > /dev/null && echo "config ok"    # 문법 확인. sys.env 를 모른다고 하면 env 로 바꾼다
```

## 4. exporter

평가 전에는 systemd 에 넣지 않고 손으로 띄워도 된다.

```
python3 tools/monitor/edge_exporter.py --log <로그 파일 또는 디렉터리> --camera <라벨> \
    --spool <CLIP_SPOOL_DIR> --redis-prefix edge:<CAMERA_ID> &
curl -s 127.0.0.1:9477/metrics | head
```

systemd 로 둘 때는 `edge-exporter.service.example` 의 `<...>` 네 곳을 채워
`/etc/systemd/system/edge-exporter.service` 로 복사한 뒤 `sudo systemctl enable --now edge-exporter`.

## 5. 켜기와 확인

```
sudo systemctl enable --now alloy
systemctl status alloy --no-pager | head -5
journalctl -u alloy -n 20 --no-pager        # remote_write 오류(401, 403)가 없는지
ss -ltn | grep -E '9477|12345'              # 9477 과 Alloy 의 12345 가 127.0.0.1 로만 열려 있는지
```

Grafana 에서 `edge_yolo_fps` 가 보이면 끝이다.

## 6. 끄기와 지우기

```
sudo systemctl disable --now alloy edge-exporter
sudo dpkg -r alloy
sudo shred -u /etc/spatialcam/alloy.env
```
