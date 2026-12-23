# SCRUM-80 KAMIS 수집기 Docker 이미지와 `kamis-daily` 한 번 실행 진입점

> **상태: 이미지 정의와 진입점을 추가했습니다. 예약 실행·알림·DB 적재·이미지 배포는 이 저장소 밖입니다.**
> 수집·정규화·동결 로직과 기존 명령의 동작은 바꾸지 않았습니다. 이 작업 중 KAMIS 요청은 0건입니다(테스트는 가짜 전송).
>
> 후속 결과 (2026-12-23 기준): 운영 일일 배치는 매일 오전 10시(KST)에 시작해 `kamis-daily` 수집 → BE 실측 적재 → 가격 이력 CSV → `service-forecast`
> → BE 예측 적재 순서로 이어집니다([BE 가격 조회 API 8절](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/price/price-read-api.md),
> [BE 예측 적재 1.3](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-122-service-forecast-load.md)). 예약 스크립트는 이 저장소 밖입니다.
> 이미지는 SCRUM-116부터 `service-forecast`도 실행하므로 LightGBM·NumPy를 포함합니다(2장). 서비스 범위는 SCRUM-121 이후 14지역·12품목·166조합이고(3장 표),
> 0 이하 가격은 SCRUM-126(PR #43, [`0699fdc`](https://github.com/AgriHungry/agrihungry-ml/commit/0699fdc))부터 수집·정규화에서 격리되어 고정 표본에 들어가지 않습니다(3.2).

## 1. 목적과 경계

운영 서버(EC2 1대, Docker, 시간대 UTC)에서 매일 예약 스크립트가 ① 이 이미지로 "DB 최신일 다음 날 ~ 어제(KST)"를
수집해 BE가 읽는 고정 표본을 만들고 ② BE의 적재 전용 실행으로 DB에 넣습니다. 이 저장소는 ①만 담당합니다.

```
kamis-daily = 수집(kamis_collector.collect, --send 동작)
            → 정규화 출력(kamis_quality.build_outputs, kamis-collect와 같은 순서)
            → 고정 표본(kamis_freeze.freeze)
```

같은 함수를 프로세스 안에서 재사용하며 기존 CLI를 서브프로세스로 부르지 않습니다. 예측은 범위 밖입니다.

## 2. 이미지

- `Dockerfile`: `python:3.13-slim` 두 단계. 빌드 단계에서 `uv sync --locked --no-dev --no-editable`로 `uv.lock`대로 런타임
  의존성(`pymysql[rsa]`, `python-dotenv`, SCRUM-116부터 `lightgbm`·`numpy`)과 패키지만 `.venv`에 설치하고, 최종 이미지는 그 `.venv`와 `config/`만 가져옵니다.
  LightGBM이 쓰는 OpenMP 런타임 `libgomp1`만 `apt`로 더합니다. uv 바이너리·pytest·ruff는 최종 이미지에 없습니다.
- 작업 디렉터리 `/app`, 사용자 `app`(uid 10001, root 아님). 기본 카탈로그 `config/kamis_service_catalog.json`(SCRUM-41부터. 이전에는 `kamis_sample_catalog.json`)이 상대 경로로 쓰입니다. `config/` 전체가 이미지에 들어가므로 `Dockerfile`·`.dockerignore`는 바꾸지 않았습니다.
- `ENTRYPOINT ["agrihungry-ml"]`, 기본 인자 `--help`.
- `.dockerignore`는 허용 목록(`pyproject.toml`, `uv.lock`, `README.md`, `src/`, `config/`)뿐이라 `.env*`, `data/`, `reports/`,
  `artifacts/`, `tests/`, `docs/`, `.git`은 빌드 컨텍스트에 들어가지 않습니다. 비밀값은 이미지에 없고 실행 때 환경 변수로만 받습니다.
- tzdata는 넣지 않았습니다. KST를 고정 오프셋 UTC+9로 계산하기 때문입니다(한국은 서머타임 없음, 3장).

```sh
docker build -t agrihungry-ml:local .
docker run --rm agrihungry-ml:local --help
```

## 3. `kamis-daily`

```sh
docker run --rm -e KAMIS_CERT_KEY -e KAMIS_CERT_ID \
  -v <호스트 폴더>:/data agrihungry-ml:local \
  kamis-daily --out-root /data
# 기간을 지정하면 (DB 최신일 다음 날 ~ 어제)
  kamis-daily --out-root /data --start 2026-12-01 --end 2026-12-05
```

`-e NAME`(값 없이)은 호출자의 환경 변수를 그대로 넘깁니다. 키 값을 명령줄·로그에 쓰지 마십시오. `<호스트 폴더>`는 컨테이너 사용자
(uid 10001)가 쓸 수 있어야 합니다(또는 `--user "$(id -u):$(id -g)"`).

| 인자 | 기본 | 설명 |
| --- | --- | --- |
| `--start`, `--end` | 둘 다 KST 어제 | `YYYY-MM-DD`. `--end`는 KST 오늘보다 앞이어야 함 |
| `--out-root` | (필수) | run·정규화·동결 산출물을 둘 상위 폴더 |
| `--items` | 카탈로그의 서비스 조합 | 생략하면 서비스 품목 × 지역(제외 조합 빼고) 166질의(SCRUM-121). 품목 키를 주면 그 품목을 카탈로그 전 지역에서 수집 |
| `--max-requests` | 계획 질의 수 × 3(최대 1000) | 이 실행의 요청 예산(재시도 포함). 하루치는 498(SCRUM-121 전 기본 90) |
| `--catalog` | `config/kamis_service_catalog.json` | 작업 디렉터리 기준 |

SCRUM-121: 인자 없는 하루치는 166질의이고 요청 간격 기본 2초라 **최소 약 5분 30초**입니다(소요 예상과 메모리 판단은 [SCRUM-121 6장](scrum121-item-expansion.md)). SCRUM-41부터 기본 수집 지역은 14곳입니다.
새 9곳의 `markets`는 비어 있어 시장 행이 `UNKNOWN`으로 남지만 0/10 판정에는 유효 관측으로 셉니다. 서비스 지역을 9곳 더 수집합니다 — 수원 `3111`, 성남 `3112`, 고양 `3138`, 용인 `3145`, 천안 `3411`, 순천 `3613`, 안동 `3714`, 창원 `3814`, 제주 `3911`.
KAMIS 공식 API 문서(`openapi_list.do?action=detail&boardno=17`)의 소매 선택 가능 지역 후보 11곳을 마스터가 2026-12-07에 조회했습니다
(`kamis-collect`, 임시 카탈로그, 양파·사과, 2026-11-07~2026-12-06, 요청 22건, COMPLETE). 9곳은 두 품목 모두 평일 19일에 값이 있었고,
의정부 `3113`·김해 `3818`은 두 품목 모두 `001`(값 없음)이라 **추가하지 않았습니다**. 가격 원값은 문서에 적지 않습니다.

재시도·요청 간격·타임아웃은 `kamis-collect`의 기본값 그대로이며 바꾸는 인자는 없습니다.

### 3.1 KST 처리

수집기의 "오늘" 판정(`make_spec(today=…)`)은 호출자가 `today`를 주면 그 값을 쓰고, `kamis-collect`는 호스트 로컬 날짜를 줍니다.
`kamis-daily`는 시계의 절대 시각을 UTC+9로 바꾼 날짜를 `today`로 **명시 주입**하고 `yesterday = today - 1일`을 기본 기간으로 씁니다.
그래서 호스트가 UTC여도 KST 00~09시에 어제가 거부되지 않으며 `TZ` 환경 변수는 필요 없습니다. 기존 `kamis-collect`의 코드·동작은
바꾸지 않았습니다(`collect_cli.py`, `kamis_collector.py`, `kamis_freeze.py` 무변경, `cli.py`는 하위 명령 등록만 추가).

### 3.2 종료 코드

| 코드 | 의미 | 호출자 동작 |
| --- | --- | --- |
| 0 | 수집 완료, 고정 표본 생성, **유효 MARKET 관측 ≥ 1**(`market_observations`) | BE 적재 실행 |
| 10 | 적재할 것 없음: 수집은 완료됐지만 유효 시장 관측 0건(행 없음, 가격이 모두 `-`, 구간 밖 행만 와서 전부 격리 등. 표본은 생성됨), 또는 `--start`가 `--end`보다 늦어 요청 없이 종료(이미 최신) | 정상으로 취급, 적재 생략 |
| 1 | 인증 변수 없음(요청 0건) | 실패 |
| 2 | 사용법 오류(`--end`가 오늘 이상, 알 수 없는 품목 등) 또는 run 폴더가 이미 있음 | 실패 |
| 3 | 수집 중단·실패(source 200/900, 형태 불명, TLS, 재시도 소진 등)·산출물 검증 실패·예기치 못한 오류(함수 전체에서 잡아 예외 문구 없이 3과 요약 한 줄) | 실패, 적재 금지 |
| 5 | 수집 미완료(요청 예산 소진 또는 Retry-After 대기 연기) | 실패, 적재 금지 |

기존 코드와의 관계: 0·1·2·3·5는 `kamis-collect`와 같은 뜻이고 10은 `kamis-daily`만 씁니다. 다른 명령에서 10을 쓰는 곳은 없습니다
(`check-config`·`kamis-probe`·`check-db-config`·`kamis-collect`·`kamis-freeze-market`는 0~5 범위).
`--start > --end`를 사용법 오류가 아니라 10으로 한 것은 "DB 최신일 다음 날"이 어제보다 늦어지는 정상적인 날을 호출자가 오류로 오인하지 않게 하기 위해서입니다. 요약의 `reason`이 `START_AFTER_END`입니다.

**0/10 기준: 시장 행 수가 아니라 유효 관측 수.** BE 적재기는 가격이 `-`(`DASH`)인 시장 행을 거부하지 않고 그 날짜를 `MISSING`으로
저장하며, 한 번 저장된 날짜는 값이 달라진 재입력을 거부합니다(`UNAPPROVED_ACTUAL_CHANGE`). KAMIS의 전날 값 공표 시각이 확인되지 않았으므로,
유효 관측이 하나도 없는 표본을 적재하면 아직 공표 전이었을 뿐인 날짜가 `MISSING`으로 굳을 수 있습니다. 그래서 `market_observations ≥ 1`일 때만 0이고,
행은 있어도(`market_rows ≥ 1`, 전부 `-`) 관측이 0이면 10(`NO_MARKET_OBSERVATIONS`)입니다. 다음 날 실행이 같은 날짜를 다시 받습니다.

**구간 밖 행만 온 경우.** 하루 요청에 KAMIS가 넓은 구간을 돌려주는 것은 알려진 원본 동작이고(`kamis-source-contract.md` 8.2) 구간 밖 행은
`QUARANTINE_OUT_OF_REQUEST_RANGE`로 격리됩니다. 관측이 0인데 이 격리가 1건 이상이면 종료 코드는 10을 유지하되 요약 `reason`에
`NO_VALID_MARKET_OBSERVATIONS_OUT_OF_REQUEST_RANGE_ROWS_QUARANTINED`를 적어 "행 자체가 없음"과 구분합니다(실패로 올리지 않음: 주말 요청의 정상 동작과 겹치므로).

**0 이하 가격(SCRUM-126, PR #43).** 시장 행의 가격이 0이거나 음수이면 `QUARANTINE_NONPOSITIVE_PRICE`로 격리합니다. 유효 관측도 `-`(결측)도 아니며
`market_rows.csv`·`market_observations.csv` 어디에도 넣지 않아(BE 적재기가 표본 전체를 거부하지 않도록) 적재 입력에 나타나지 않습니다. 원본 행은 `rows.csv`·`quarantine.csv`에 남고
요약의 `market_quarantined`·`market_quarantined_by_reason`과 `manifest.json`의 `counts`로 셉니다. 이 격리 때문에 유효 관측이 0이 되면 종료 코드 10입니다.

**argparse 오류**(형식이 틀린 `--start`/`--end`, 필수 `--out-root` 누락)는 argparse 동작대로 stdout이 비고 종료 코드 2입니다. 요약 JSON이 없습니다.

### 3.3 출력과 산출물

stdout은 **한 줄 JSON**입니다. 키: `command`, `status`, `start`, `end`, `queries`, `complete`, `run_id`, `snapshot`, `market_rows`(가격 `-` 행 포함),
`market_observations`(유효 관측, 0/10 기준), `exit_code`, 상황에 따라 `collect_status`, `reason`, 그리고 수집이 완료된 경우
`market_quarantined`(격리된 시장 행 수)·`market_quarantined_by_reason`(사유별 건수, 값 없음; 기존 `manifest.json`의 `counts`에서 읽음). 가격값·인증값·예외 문구는 없습니다. 진단은 stderr에 고정 코드로만 나옵니다.
`status`: `SNAPSHOT_CREATED`, `NO_MARKET_OBSERVATIONS`(이전 이름 `NO_MARKET_ROWS`), `NOTHING_TO_COLLECT`, `INCOMPLETE`, `STOPPED`, `FAILED`, `USAGE_ERROR`, `MISSING_CREDENTIALS`.

`<out-root>/` 아래, run 이름 `daily_<시작일>_<종료일>_<UTC 실행시각>`(예: 기본 실행(어제 KST=12-05, UTC 12-06 03:05에 실행)이면 `daily_20261205_20261205_20261206T030500Z`):

| 위치 | 내용 |
| --- | --- |
| `runs/<run_id>/` | run.json, catalog.json, checkpoint.json, raw 응답 |
| `processed/<run_id>/`, `reports/<run_id>/` | 정규화 CSV·품질 리포트 |
| `frozen/<run_id>/` | **BE가 읽는 고정 표본**: `manifest.json`, `market_rows.csv`, `market_observations.csv` |

run 폴더는 실행마다 새로 만들고, 네 폴더 중 하나라도 이미 있으면 덮어쓰지 않고 종료 코드 2로 실패합니다. 미완료 run의 재개는
이 명령의 범위가 아닙니다(다음 날 새 run이 다시 받습니다). 미완료·중단 run에는 `processed/`·`reports/`가 생기지 않으며
(정규화는 수집 완료 뒤에만 실행), 그 진단은 `kamis-report`로 `runs/<run_id>`를 읽어 합니다. 산출물에는 가격 원값이 들어 있으므로 저장소에 올리지 않습니다.

## 4. 호출자가 지켜야 할 것

1. 적재 전에 종료 코드를 구분합니다: **0만 적재**, 10은 정상 종료(적재 생략), 그 밖은 실패(알림·적재 금지).
2. 실패한 날은 다음 날 실행이 "DB 최신일 다음 날 ~ 어제"로 같은 날짜를 새 run에서 다시 수집합니다. 같은 폴더를 재사용하지 않습니다.
3. 정지 조건(200/900 등)은 같은 날 자동 재시도하지 않는 것이 수집기의 규칙입니다. 원인 확인 전에는 반복 실행하지 마십시오.
4. 요청 한도를 위해 같은 날 중복 실행(동시 실행 포함)을 피합니다. 예약 쪽에서 잠금을 두십시오(이 명령은 잠금이 없음).
5. 동결 표본 `frozen/<run_id>` 이름이 표본 ID입니다. 적재 실행에는 이 경로를 그대로 넘깁니다.
6. **종료 코드로 판정합니다.** 요약 JSON은 0·10이 아닐 때 없을 수 있습니다(argparse 오류 2, 프로세스 강제 종료 등). 로그에 남는 stdout은 참고용입니다.
7. `docker run --init`을 권장합니다. 컨테이너의 PID 1은 기본 신호 처리가 없어 SIGTERM이 무시될 수 있습니다.
8. 겹쳐 실행하지 않습니다(잠금은 호출자 몫, 위 4번).
9. 실패한 run 폴더(`runs/`의 중단·미완료분 등)는 계속 쌓이므로 호출자가 보관 기간을 정해 정리합니다. 이 명령은 지우지 않습니다.

## 5. 알려진 한계

- KAMIS가 전날 값을 몇 시에 공표하는지 확인하지 못했습니다. 아침 일찍 실행하면 어제 행이 아직 없어 10(행 0건)이 될 수 있고,
  그 경우 다음 날 실행이 같은 날짜를 다시 받습니다(DB 최신일 기준 구간). 실행 시각은 예약 쪽 결정입니다. (후속: 운영 실행 시각은 오전 10시 KST입니다. 공표 시각 자체는 여전히 확인하지 못했습니다.)
- 이미 적재한 과거 값이 KAMIS에서 정정되더라도 반영하지 않습니다(어제 이후 구간만 수집).
- 예약·알림·잠금·로그 보관·DB 적재·이미지 배포는 이 저장소 밖입니다.
- 이 장비에서는 Docker 데몬이 꺼져 있어 이미지 빌드를 실행하지 못했습니다. 빌드와 `--help`·인증 없음 종료 코드 확인은 CI가 합니다.
- 카탈로그는 잠정 표본 정의이며 내용은 바꾸지 않았습니다([SCRUM-69](scrum69-actual-catalog-handoff.md)).

- **부분 공표**: 실행 시점에 일부 지역·시장만 올라와 있으면 그 상태로 수집·적재되고, 적재된 날짜는 다시 수집되지 않습니다(구간이 "DB 최신일 다음 날"부터라서).
  이를 줄이는 것은 호출자의 실행 시각 선택입니다. 유효 관측 기준(0/10)은 "하나도 없음"만 막을 뿐 "일부만 있음"은 막지 못합니다.

## 6. 검증

`uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`(새 테스트 `tests/test_kamis_daily.py`). CI에는 이미지 빌드(푸시 없음)와
`--help`, `kamis-daily --help`, 비 root 확인, `kamis-collect` 계획 출력(기본 카탈로그 경로), 인증 없는 `kamis-daily`가 코드 1로 끝나는지 확인하는 단계가 있습니다.
