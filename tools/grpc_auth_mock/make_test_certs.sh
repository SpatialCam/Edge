#!/bin/bash
# 시험용 인증서 생성 (grpc_auth_mock.py 용). 운영에는 쓰지 않는다 — 운영은 EC2 nginx 의 Let's Encrypt.
#
# 만드는 것 (<outdir>, 기본 ${TMPDIR:-/tmp}/sc-auth/certs — 레포 안에 시험 키를 만들지 않게):
#   ca.pem / ca.key                  시험용 CA (엣지 GRPC_TLS_CA_FILE 에 넣는다)
#   server.pem / server.key          SAN = localhost, 127.0.0.1   (정상)
#   wrongname.pem / wrongname.key    SAN = wrong.example          (이름 불일치 시험)
#   expired.pem / expired.key        SAN = localhost, 2020-01-01 ~ 2020-01-02 (만료 시험)
#
# 사용: tools/grpc_auth_mock/make_test_certs.sh [outdir]
set -euo pipefail
out=${1:-${TMPDIR:-/tmp}/sc-auth/certs}
mkdir -p "$out"
cd "$out"

openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.pem -days 30 \
    -subj "/CN=SpatialCam Test CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null

leaf() {   # leaf <name> <subjectAltName>
    local name=$1 san=$2
    openssl req -newkey rsa:2048 -nodes -keyout "$name.key" -out "$name.csr" -subj "/CN=$name" 2>/dev/null
    printf 'subjectAltName=%s\nextendedKeyUsage=serverAuth\nbasicConstraints=CA:FALSE\n' "$san" > "$name.ext"
}

leaf server "DNS:localhost,IP:127.0.0.1"
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial -days 30 \
    -extfile server.ext -out server.pem 2>/dev/null

leaf wrongname "DNS:wrong.example"
openssl x509 -req -in wrongname.csr -CA ca.pem -CAkey ca.key -CAcreateserial -days 30 \
    -extfile wrongname.ext -out wrongname.pem 2>/dev/null

# 만료 인증서: x509 -req 는 과거 날짜를 못 주므로 openssl ca 로 시작/끝 날짜를 지정한다.
leaf expired "DNS:localhost,IP:127.0.0.1"
mkdir -p ca_db
: > ca_db/index.txt
echo 1000 > ca_db/serial
cat > ca_db/ca.cnf <<EOF
[ca]
default_ca = test
[test]
database = ca_db/index.txt
serial = ca_db/serial
new_certs_dir = ca_db
default_md = sha256
policy = any
copy_extensions = none
[any]
commonName = supplied
EOF
openssl ca -batch -config ca_db/ca.cnf -cert ca.pem -keyfile ca.key -in expired.csr -out expired.pem \
    -startdate 20200101000000Z -enddate 20200102000000Z -extfile expired.ext -notext 2>/dev/null

rm -f ./*.csr ./*.ext ca.srl
chmod 600 ./*.key
echo "test certificates in $(pwd):"
for c in ca server wrongname expired; do
    printf '  %-10s %s | %s\n' "$c" "$(openssl x509 -in $c.pem -noout -enddate)" \
        "$(openssl x509 -in $c.pem -noout -ext subjectAltName 2>/dev/null | tail -n +2 | tr -d ' ')"
done
