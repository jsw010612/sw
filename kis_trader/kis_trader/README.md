# 바닥 다이버전스 자동매매 (한국투자증권)

백테스트로 검증한 최종 규칙을 그대로 실행하는 프로그램이에요.
과거 신호 191건을 가짜 증권사로 하루씩 돌려본 결과, 97%가 백테스트 수익과 1%p 안에서 일치했어요.

## 흐름

| 시간 | 하는 일 |
|---|---|
| 16:20 | GitHub 스캐너(`signals_v2.py`)가 오늘 신호를 `state/signals_v2.json`에 저장 |
| 18:30 `evening` | 신호를 받아서 내일 살 목록을 만듦 → 폰 알림 |
| 08:40 `morning` | 장전 동시호가에 **전일 종가 +5% 지정가**로 매수 (5% 넘게 갭이 뜨면 안 사짐) |
| 09:05 `open` | 안 사진 주문을 취소하고, 체결된 종목의 손절선·저항선을 정함 |
| 15:22 `close` | 15:20 가격을 종가로 보고 판단 → 손절·트레일링 매도 / 불타기 / 재매수 주문 (종가 동시호가) |
| 15:45 `after` | 체결 확인 · 상태 정리 · 하루 요약 알림 |

## 파일

| 파일 | 내용 | 고칠 일 |
|---|---|---|
| `config.yaml` | 모든 숫자 (비중·손절·불타기·안전 한도·모드) | **여기만 고치면 됨** |
| `.env` | 앱키·시크릿·계좌번호·알림 주제 | 키를 다시 받으면 여기만 |
| `rules.py` | 매매 규칙 (증권사와 무관한 계산) | 규칙을 바꿀 때 |
| `kis.py` | 한국투자 API 통신 | 증권사 API가 바뀔 때 |
| `main.py` | 작업 순서 (언제 무엇을 주문하나) | 거의 안 고침 |
| `data/` | 상태(`state.json`)·매매기록(`trades.csv`)·로그(`log.txt`) | 자동 생성. 지우면 기록 사라짐 |

## 처음 설치 (클라우드 서버, 우분투 기준)

```bash
sudo timedatectl set-timezone Asia/Seoul        # 서버 시간을 한국 시간으로
sudo apt update && sudo apt install -y python3-pip unzip
unzip kis_trader.zip && cd kis_trader
pip3 install -r requirements.txt
mkdir -p data && cp .env.example .env && nano .env   # 키·계좌번호 입력 후 저장
chmod 600 .env
python3 main.py check                           # 연결 점검 (주문 안 냄)
```

## 단계별로 켜기

1. **모의투자 + 기록만:** `mode: demo`, `dry_run: true`
   - 며칠 돌리면서 알림과 `data/trades.csv`에 남는 "낼 주문"이 맞는지 봅니다.
2. **모의투자 실제 주문:** `mode: demo`, `dry_run: false`
   - 모의계좌에서 체결·취소·잔고 대조가 되는지 확인합니다.
3. **실전:** `mode: real`, `dry_run: false`
   - 처음엔 `safety` 한도를 작게 잡으세요 (예: 주문 한 건 100만, 하루 300만).

## 자동 실행 등록 (cron)

`crontab -e`에 아래를 넣으세요. `/home/ubuntu/kis_trader`는 실제 폴더 경로로 바꿉니다.

```
40 8  * * 1-5 cd /home/ubuntu/kis_trader && python3 main.py morning >> data/cron.txt 2>&1
5  9  * * 1-5 cd /home/ubuntu/kis_trader && python3 main.py open    >> data/cron.txt 2>&1
22 15 * * 1-5 cd /home/ubuntu/kis_trader && python3 main.py close   >> data/cron.txt 2>&1
45 15 * * 1-5 cd /home/ubuntu/kis_trader && python3 main.py after   >> data/cron.txt 2>&1
30 18 * * 1-5 cd /home/ubuntu/kis_trader && python3 main.py evening >> data/cron.txt 2>&1
```

## 자주 쓰는 명령

- `python3 main.py status`: 보유 종목별 손절선·고점·저항선·불타기 여부를 봅니다.
- `python3 main.py check`: 키·계좌·시세가 정상인지 점검합니다.
- **긴급 정지:** `touch STOP`으로 STOP 파일을 만들면 매수·매도 주문을 모두 멈춥니다. 다시 켜려면 `rm STOP`.
- **시간과 상관없이 실행 (점검용):** `python3 main.py close --force`

## 자동 안전장치

| 상황 | 프로그램이 하는 일 | 내가 할 일 |
|---|---|---|
| 보유 종목에 **분할·병합·권리락** (전일 종가가 기록과 15% 넘게 다르거나 락 표시) | 그 종목만 판단 멈춤 + "⚠ 확인 필요" 알림 | 원인 확인 후 `python3 main.py adjust 코드 비율` (예: 1→5 분할이면 0.2) 또는 `unfreeze 코드` |
| **거래정지** (오늘 거래 없음) | 그날 판단 건너뜀 + 알림 | 공시 확인 |
| **신호 파일이 오늘 것이 아님** (GitHub 스캐너 실패) | 저녁에 알림 | GitHub Actions '자동매매 신호' 결과 확인 |
| **서버가 멈춤** | 매일 15:45 '오늘 마감' 알림이 안 옴 | 알림이 안 오면 서버 확인. `.env`에 `HEALTHCHECK_URL`(healthchecks.io 무료)을 넣으면 안 올 때 메일 경고 |
| **상태 파일 손상** | 매일 `data/backup/`에 60일치 백업 | 문제 시 최근 백업을 `data/state.json`으로 복사 |

서버 디스크 자체가 망가지는 경우까지 대비하려면, Lightsail에서 **자동 스냅샷**을 켜두세요 (월 몇백 원 수준).

## 지켜야 할 것

- `.env`와 `data/` 폴더는 GitHub에 올리지 마세요. 키와 계좌 정보가 들어 있습니다.
- 계좌에서 직접 사고팔면 프로그램 기록과 달라져요. 그러면 `after` 작업이 "수량 불일치" 알림을 보냅니다. 이 계좌는 프로그램 전용으로 쓰세요.
- 신호를 거르거나 규칙을 중간에 바꾸면 백테스트 결과가 적용되지 않아요. 10번 연속 손절도 정상 범위입니다.
- 키를 새로 발급받으면 `.env`만 바꾸고 `data/token_*.json`을 지우세요 (다음 실행 때 새 토큰을 받음).

## 백테스트와 다른 점

- **불타기 당일 상한가 마감:** 사는 사람만 있어서 불타기 주문이 안 사질 수 있어요. 안 사지면 그 종목은 불타기를 건너뜁니다.
- **판단 시점:** 15:20 가격으로 판단하고 종가 동시호가에 주문해서, 실제 종가와 조금 다를 수 있어요.
- **쉬는 돈:** 이자 상품 운용은 들어 있지 않아요. 남는 현금은 계좌의 CMA나 예수금 이자 기능을 쓰세요.
