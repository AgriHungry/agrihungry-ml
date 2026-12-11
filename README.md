# agrihungry-ml

AgriHungry 농산물 가격 데이터 수집 준비 및 ML 기반 저장소입니다.

> **현재 범위 (SCRUM-39 진행 중)**
> - 단건 소스 프로브(`kamis-probe`), 재개 가능한 직렬 표본 수집기(`kamis-collect`), 오프라인
>   정규화·품질 리포트(`kamis-report`)와 MARKET 전용 고정 표본 내보내기(`kamis-freeze-market`)가 있습니다.
>   프로브·수집기는 `--send` 없이는 요청을 보내지 않습니다.
> - 2026-11-30 표본 수집 run 1개(5지역 × 4품목 × 2022-11-30~2026-11-29, 120건 모두 `000`)를 로컬에서 실행했습니다.
>   **4년 요청 구간을 받았다는 뜻이지 4년 밀집 이력이 아닙니다**(계절 품종). 결과와 고정 표본:
>   [docs/scrum39-sample-findings.md](docs/scrum39-sample-findings.md). 데이터 파일은 git 무시이며 저장소에 없습니다.
> - 표본 카탈로그(`config/kamis_sample_catalog.json`)는 **잠정 탐색 표본**이며 최종 지원 품목/`itemId`가 아닙니다.
> - `forecast-batch`는 그 오프라인 산출물의 로컬 실행 기록(중복 실행·실패·신선도 경계)일 뿐이며 서비스 배치가 아닙니다(SCRUM-72).
> - 운영 모델·DB 적재는 없습니다. `baseline-compare`는 고정 표본에 대한 오프라인 기준 모델 비교 실험(SCRUM-43/68 탐색)일 뿐이며,
>   모델 선택·학습은 SCRUM-43, 데이터 계약은 SCRUM-40에서 다룹니다.
> - `check-config`는 환경변수 **존재 여부만** 확인하며 인증 정보가 유효한지 검증하지 않습니다.

수집 계획: [docs/collection-plan.md](docs/collection-plan.md) (잠정안)
SCRUM-39 수집 결과·고정 표본: [docs/scrum39-sample-findings.md](docs/scrum39-sample-findings.md)
KAMIS 원본 계약(프로브 확인 사실): [docs/kamis-source-contract.md](docs/kamis-source-contract.md)
가격 데이터 계약 — Notion 결정 상태와 저장소 대조: [docs/price-data-contract.md](docs/price-data-contract.md)
가격 입출력 — BE 병합 스키마와 ML 필드 대응·열린 차이: [docs/price-contract-reconciliation.md](docs/price-contract-reconciliation.md)
예측 선택·수용 정책(SCRUM-44, 잠정): [docs/scrum44-selection-policy.md](docs/scrum44-selection-policy.md)
초기 실측 카탈로그·지역×품목 인계(SCRUM-69, 권고·승인 전): [docs/scrum69-actual-catalog-handoff.md](docs/scrum69-actual-catalog-handoff.md)
모델 결과 산출물·인수 근거(SCRUM-70): [docs/scrum70-output-evidence.md](docs/scrum70-output-evidence.md)
1년 주별 틀·신선도 대조(SCRUM-70): [docs/scrum70-year-artifact.md](docs/scrum70-year-artifact.md)
1년 주별 예측 후보·시간순 검증(SCRUM-70, 채택 안 됨): [docs/scrum70-year-candidate.md](docs/scrum70-year-candidate.md)
예측 배치 로컬 실행 기록(SCRUM-72): [docs/scrum72-batch-foundation.md](docs/scrum72-batch-foundation.md)
ML → BE 배치 인계 계약·검증 표본(SCRUM-71, local/test 전용): [docs/scrum71-be-handoff.md](docs/scrum71-be-handoff.md)
(`be-handoff --evaluation-id <라벨>`: opt-in v2 부가 출력 `forecast-v2/forecast-batch.json`, 10장)
수집기 Docker 이미지와 `kamis-daily` 한 번 실행 진입점(SCRUM-80): [docs/scrum80-collector-image.md](docs/scrum80-collector-image.md)
개발·검증 흐름: [docs/development-workflow.md](docs/development-workflow.md)

## 요구 사항

| 도구 | 버전 |
| --- | --- |
| Python | 3.13 이상 (`.python-version`: 3.13, 로컬 확인 3.13.0, CI는 setup-uv로 3.13 고정) |
| uv | 0.8.22에서 확인 |

## 설치 (PowerShell)

```powershell
cd D:\path\to\agrihungry-ml
uv --version
uv sync --locked
```

uv는 `.python-version`(3.13)에 맞는 인터프리터로 `.venv`를 만듭니다. 3.13이 없으면 `uv python install 3.13`으로 설치합니다.
`uv sync --locked`는 `uv.lock`과 일치하는 `.venv`를 만듭니다. 의존성을 바꿀 때는 `uv add <패키지>` 후 `uv.lock`을 함께 커밋합니다.

## 인증 정보 입력

KAMIS Open API는 인증 ID(`KAMIS_CERT_ID`)와 인증 키(`KAMIS_CERT_KEY`)가 필요합니다. 현재 단계에서는 필수가 아닙니다.

```powershell
Copy-Item .env.example .env.local
notepad .env.local   # 값 입력 후 저장
```

- `.env.local`을 포함한 모든 `.env*` 파일은 git에서 무시되며 `.env.example`만 추적합니다.
- 키 값을 명령줄 인자, 채팅, 이슈, 커밋, 로그에 붙여넣지 마십시오.
- 프로세스 환경변수가 파일보다 **우선**합니다. 환경변수가 정의돼 있으면(빈 값이라도) 파일 값을 쓰지 않습니다.
- 값이 비어 있거나 공백뿐이면 누락으로 처리합니다.

## 실행 / 점검 명령

```powershell
uv run agrihungry-ml --help
uv run agrihungry-ml check-config                          # 기본: 현재 디렉터리의 .env.local
uv run agrihungry-ml check-config --env-file D:\path\to\.env.local
python -m agrihungry_ml --help                             # .venv 활성화 시
```

`check-config`는 저장소 루트에서 실행하는 것을 기준으로 합니다(기본 경로가 현재 작업 디렉터리 기준 `.env.local`). 다른 디렉터리에서 실행할 때는 `--env-file`을 지정하십시오.

| 종료 코드 | 의미 |
| --- | --- |
| 0 | 필수 변수 모두 설정됨 (네트워크 요청 없음, 유효성 미검증) |
| 1 | 누락된 변수 있음 (변수 **이름**만 출력) |
| 2 | 사용법 오류 또는 지정한 env 파일 없음 |

### KAMIS 소스 프로브

```powershell
# 계획만 출력 (기본, 네트워크 요청 없음)
uv run agrihungry-ml kamis-probe --country 3311 --category 200 --item 211 --kind 03 --rank 04 --start 2026-10-31 --end 2026-11-29
# 요청 1건 전송, sanitize된 응답·manifest를 data/raw/kamis_probe/에 저장
uv run agrihungry-ml kamis-probe ... --send
```

코드는 공식 코드표에서 확인한 값만 사용하십시오. 종료 코드·안전 규칙은 [docs/kamis-source-contract.md](docs/kamis-source-contract.md) 6장.

### KAMIS 표본 수집기 (재개 가능, 직렬)

```powershell
# 계획만 출력 (기본: 네트워크·인증 정보·파일 쓰기 없음)
uv run agrihungry-ml kamis-collect --start 2026-10-31 --end 2026-11-29 --run-dir data/raw/kamis_runs/pilot-20261031-20261129
uv run agrihungry-ml kamis-collect --start 2022-11-30 --end 2026-11-29 --run-dir data/raw/kamis_runs/full-20221130-20261129 --list-queries
# 실제 전송: 요청 예산 필수. 같은 인자로 다시 실행하면 checkpoint에서 재개합니다.
uv run agrihungry-ml kamis-collect --start 2026-10-31 --end 2026-11-29 --run-dir data/raw/kamis_runs/pilot-20261031-20261129 --send --max-requests 20
# 오프라인 재생성 (네트워크·인증 없음, checkpoint 변경 없음, 결과 결정적)
uv run agrihungry-ml kamis-report --run-dir data/raw/kamis_runs/pilot-20261031-20261129
```

- 계획 규모(현재 카탈로그 5지역 × 4품목): 파일럿 30일 = **20건**, 4년(2022-11-30~2026-11-29) = 6구간 × 20 = **120건**.
- `--catalog`(`kamis-collect` 기본 `config/kamis_sample_catalog.json`, `kamis-daily` 기본 `config/kamis_service_catalog.json`의 서비스 조합 — 12품목 × 14지역에서 제외 조합을 뺀 166개, `kamis-collect`는 `--service`로 같은 조합), `--regions 3211,3311`, `--items cabbage,apple`로 부분 실행.
  카탈로그·기간·필터가 바뀌면 같은 run 디렉터리 재개를 거부합니다(새 디렉터리 사용).
- 산출물: `data/raw/kamis_runs/<run>/`(run.json·catalog.json·checkpoint.json·시도별 원본 raw/),
  `data/processed/kamis_runs/<run>/`(rows/observations/quarantine CSV, sample_metadata.json),
  `reports/kamis_runs/<run>/`(quality.csv/json/md). 모두 git 무시.
- 종료 코드: 0 완료(또는 계획 출력), 5 미완료(예산 소진, `Retry-After`/요청 간격 대기 연기), 3 중단(200/900,
  알 수 없는 구조, TLS/출처 오류, 재시도 소진, 표현 불가 `Retry-After`, 산출물 해시 불일치), 1 인증 변수 없음,
  2 사용법 오류(유한하지 않은 `nan`/`inf` 설정값 포함, 파일·네트워크 접근 전 거부)·run 식별자 불일치.
- 재시도 대기·요청 간격은 checkpoint에 먼저 기록되므로, 중단·강제 종료 후 즉시 재실행해도 서버 `Retry-After`와
  `--min-interval-s`를 지킵니다. 남은 대기가 `--max-wait-s`(기본 60초, 최대 600초) 이하일 때만 프로세스 안에서 기다리고,
  더 길면 연기(종료 5)합니다. 긴 블로킹 대기에 의존하지 말고 연기 후 그 시각 이후에 다시 실행하세요.
- 세부 규칙: [docs/collection-plan.md](docs/collection-plan.md) 9장.

### MARKET 전용 고정 실험 표본 (오프라인)

```powershell
uv run agrihungry-ml kamis-freeze-market --run-dir data/raw/kamis_runs/history_20221130_20261129 `
  --out data/processed/frozen/scrum39_20261130_market_v1
```

- 완료된 run과 그 `rows/observations/quarantine.csv`·`sample_metadata.json`을 해시로 검증한 뒤 `market_rows.csv`(요청 구간 안
  MARKET 행, null 가격 포함), `market_observations.csv`(유효 MARKET 관측), `manifest.json`을 씁니다. `평균`·`평년`·구간 밖 행과 0 이하 가격 시장 행은 제외.
- 네트워크·인증 정보·`.env*`를 사용하지 않습니다. 같은 입력·코드로 다시 실행하면 `UNCHANGED`(바이트 그대로), 입력·코드·표본
  파일이 다르면 덮어쓰지 않고 거부합니다(종료 3). `--processed-dir` 기본값은 `data/processed/kamis_runs/<run-id>`.

### 운영용 가격 예측 산출물 (`service-forecast`, SCRUM-116)

```powershell
uv run agrihungry-ml service-forecast --history-csv <가격 이력.csv> --base-date 2026-12-10 --out-dir <산출물 폴더>
```

- 입력 CSV(`source_region_code,product_code,price_date,price`)와 기준일로 서비스 조합(12품목, 166개) × +1·7·14·28일 예측과 10~90% 구간을
  만들어 `forecast_artifact.json`·`forecast-batch.json`을 씁니다. 모델은 `--model`(기본 `lgbm-spread-v1`: 가격 + 소매·도매 가격 차, `--wholesale-csv`가 없으면 가격 전용)로 바꿔 끼울 수 있습니다.
  도매 일 집계는 `uv run agrihungry-ml wholesale-collect --data-dir <폴더> --env-file <키 파일>`(요청 전송)로 만듭니다:
  [docs/scrum125-wholesale-spread-model.md](docs/scrum125-wholesale-spread-model.md).
  내보내기 전 검사에 하나라도 걸리면 파일 없이 종료 코드 4. 계약·검사·종료 코드: [docs/service-forecast-contract.md](docs/service-forecast-contract.md).

### 부스팅 후보 비교 (오프라인, SCRUM-115)

```powershell
uv sync --locked   # LightGBM·NumPy는 SCRUM-116부터 일반 의존성(기본 설치·Docker 이미지에 포함)
uv run agrihungry-ml boosting-compare --snapshot-dir data/processed/frozen/<snapshot> --out-dir reports/boosting_compare
```

- 조정 구간에서 설정을 고르고 시험 구간을 한 번 채점해 persistence·기준 모델과 같은 공통 표본에서 비교하며 80% 예측구간 포함률도 냅니다.
  선택 의존성이 없으면 이유를 알리고 종료 코드 6으로 끝납니다. 결과·한계·권고: [docs/scrum115-boosting-candidate.md](docs/scrum115-boosting-candidate.md). 운영 반영 아님.

### 기준 모델 비교 실험 (오프라인, opt-in, SCRUM-43/68 탐색용)

```powershell
uv run agrihungry-ml baseline-compare --snapshot-dir data/processed/frozen/scrum39_20261130_market_v1
```

- 고정 표본 `market_rows.csv`를 잠정 규칙 `REGION_MEDIAN_V1_PROVISIONAL`(유효 시장 중앙값, UNKNOWN 시장 포함·병합 금지,
  `-`는 MISSING·0 아님)로 지역 일별 집계한 뒤, 시간순(학습 ~2025-11-29 / 검증 2025-11-30~2026-11-29) rolling-origin으로
  persistence·28일 관측 평균/중앙값·52주 계절 naive·학습 구간 적합 평균회귀를 비교합니다.
- `--candidate`를 주면 SCRUM-69 ridge 후보를 같은 분할·공통 행에서 함께 채점해 `model_selection.{json,md}`를 씁니다.
  결과와 지원 범위 제안(최종 아님): [docs/scrum69-model-selection.md](docs/scrum69-model-selection.md).
- 로컬 파일만 읽습니다(네트워크·인증·DB 없음). 표본은 읽기 전용이며 실행 전후 manifest 체크섬을 검증합니다(불일치 종료 3).
  결과는 `reports/baseline_comparison/<snapshot-id>/`(git 무시)에 결정적으로 씁니다.
- 지표: 품목·단위별 MAE(원)와 `WAPE_V1` = sum(|예측−실측|)/sum(|실측|)(비율, 소수 4자리; Markdown은 %). 공통 cohort(`wape_common`)와
  모델 자체 coverage(`wape_own`)를 n과 함께 따로 보고하며, 빈 표본·0 분모는 `null`과 이유(`EMPTY_SAMPLE`/`ZERO_DENOMINATOR`)로 남깁니다.
- 설계·결과·한계: [docs/scrum68-baseline-comparison.md](docs/scrum68-baseline-comparison.md). 최종 모델 선택이 아닙니다.
- 조합(지역×품목×단위)별 분할 coverage(`series_coverage`), 조합별 타깃·공통 채점 n(`runs[].scored_by_series`),
  기록된 누수 경계(`runs[].leakage_checks`)와 horizon별 실제 검증 창도 함께 씁니다: [docs/scrum67-time-series-validation.md](docs/scrum67-time-series-validation.md).

### 오프라인 예측 산출물 (SCRUM-70, 서비스 결과 아님)

```powershell
uv run agrihungry-ml forecast-artifact --snapshot-dir data/processed/frozen/scrum39_20261130_market_v1 --base-date 2026-11-30
```

- 고정 표본에 persistence와 [SCRUM-44 잠정 정책](docs/scrum44-selection-policy.md)을 적용해 한 `baseDate`의 h 1·7·14·28 결과를
  `reports/forecast_artifact/<snapshot-id>/base-<날짜>-lag<n>/forecast_artifact.{json,md}`(git 무시)에 씁니다. `modelVersion`·`generatedAt`·
  `interval`·예측구간은 `null`이며 DB 적재용 배치가 아닙니다. 1년 예측은 지원하지 않습니다.
- 로컬 파일만 읽고 표본 체크섬을 검증합니다. 종료 코드: 0 완료, 2 사용법 오류, 3 표본 없음·체크섬 불일치·불변식 위반.
- 근거·한계·남은 결정: [docs/scrum70-output-evidence.md](docs/scrum70-output-evidence.md).

### 1년 주별 틀 (SCRUM-70, 1년 예측 아님)

```powershell
uv run agrihungry-ml forecast-year-artifact --snapshot-dir data/processed/frozen/scrum39_20261130_market_v1 --base-date 2026-11-30
```

- 한 `baseDate`의 52주 대상일을 `reports/forecast_year_artifact/<snapshot-id>/base-<날짜>-lag<n>/`(git 무시)에 씁니다. 값은 잠정 정책이
  수용하는 h 7·14·28에만 있고 **나머지 49주와 모든 예측구간은 `null`**입니다. 1년 예측 상태는 `UNMET`입니다.
- 종료 코드: 0 완료(값이 없어도), 2 사용법 오류, 3 표본 없음·체크섬 불일치·불변식 위반.
- 근거·7일 신선도 대조·남은 작업: [docs/scrum70-year-artifact.md](docs/scrum70-year-artifact.md).

### 1년 주별 예측 후보와 시간순 검증 (SCRUM-70, 채택 안 됨)

```powershell
uv run agrihungry-ml forecast-year-candidate --snapshot-dir data/processed/frozen/scrum39_20261130_market_v1 --base-date 2026-11-30
```

- persistence와 seasonal naive 중 품목·구간별로 1년 이전 표적에서 선택한 값을 52주에 냅니다. 이어지는 1년의 holdout 평가를 함께
  `reports/forecast_year_candidate/<snapshot-id>/base-<날짜>-lag<n>/`(git 무시)에 씁니다. **상태는 `NOT_ACCEPTED`**이며 예측구간·
  `modelVersion`은 `null`입니다.
- 종료 코드: 0 완료, 2 사용법 오류, 3 표본 없음·체크섬 불일치·불변식 위반·누수 검사 불합격(선택·평가 표본 0 포함).
- 설계·표본 수·오차·채택 불가 이유: [docs/scrum70-year-candidate.md](docs/scrum70-year-candidate.md).

### 오프라인 예측 실행 기록 (SCRUM-72, 서비스 배치 아님)

```powershell
uv run agrihungry-ml forecast-batch --snapshot-dir data/processed/frozen/scrum39_20261130_market_v1 --base-date 2026-12-03
```

- 위 산출물을 `(baseDate, lag)` 슬롯마다 한 번 실행하고 `reports/forecast_batch/`(git 무시)에 추가 전용 기록을 남깁니다. 입력·코드가
  같으면 재실행은 쓰지 않고 기존 결과를 확인하며, 실패는 고정 코드로 기록합니다. 끝나지 않은 시도는 슬롯을 막고 자동으로 지우지 않습니다.
- 네트워크·DB를 쓰지 않으며 BE `batch_key`·`model_version`·배치 상태가 아닙니다.
- 종료 코드: 0 완료(또는 이미 완료), 2 사용법 오류, 3 시도 실패·기록 불일치, 4 완료했지만 예측 0건, 5 끝나지 않은 시도가 슬롯 점유.
- 경계·재현·남은 결정: [docs/scrum72-batch-foundation.md](docs/scrum72-batch-foundation.md).

### 로컬 MySQL 설정 점검 (기본: 연결하지 않음) / 읽기 전용 연결 점검 (`--connect`)

```powershell
uv run agrihungry-ml check-db-config                       # 기본: 오프라인 형식 점검만 (.env.local 또는 환경변수의 ML_DB_*)
uv run agrihungry-ml check-db-config --connect             # 명시적 선택: 자기 PC MySQL에 1회 연결, SELECT VERSION()만
uv run agrihungry-ml check-db-config --connect --timeout 3 # 단계별 네트워크 제한 시간(1~30초, 기본 5초)
```

- 각자 **자기 PC의** MySQL(BE 저장소 `compose.yaml`)을 가리키는 설정을 검증합니다. 기본 실행은 소켓을 열지 않고 드라이버도
  불러오지 않으므로 "준비됨"이 접속 가능을 뜻하지는 않습니다. 사용자 이름·비밀번호는 읽은 그대로(앞뒤 공백 포함) 쓰고,
  공백뿐이면 누락으로 봅니다. 비밀번호·사용자 이름은 어떤 경우에도 출력하지 않습니다.
- `--connect`를 줄 때만 loopback 대상에 한 번 연결해 `SELECT VERSION()` 하나만 실행하고 연결을 닫습니다. DDL·데이터 변경·
  마이그레이션·계정 문장은 실행하지 않고, 테이블을 읽지 않으므로 **스키마가 있는지는 알려 주지 않습니다**. 실패는 고정 코드
  (`DB_AUTH_FAILED`, `DB_TIMEOUT`, `DB_CONNECT_FAILED` 등)로만 보고하고 드라이버 메시지는 출력하지 않습니다.
- loopback이 아닌 호스트는 `--connect` 여부와 관계없이 연결 전에 종료 3으로 의도적으로 거부합니다. 원격·공유 인스턴스는
  지원하지 않으며, 그 단계에서 가드 코드와 TLS 검증을 바꿔야 합니다.
- 종료 코드: 0 준비됨(기본)·연결됨(`--connect`), 1 변수 누락, 2 사용법·env 파일·잘못된 값, 3 loopback 아닌 호스트,
  5 연결 점검 실패.
- 계획·선행 조건·남은 결정: [docs/local-db-integration.md](docs/local-db-integration.md).

## 품질 점검 (CI와 동일)

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build --wheel
```

CI 정의: `.github/workflows/ci.yml` (위 명령 + CLI 스모크 테스트).

## 디렉터리

```
src/agrihungry_ml/
  config.py          # .env.local / 환경변수 로딩 (값은 출력하지 않음)
  cli.py             # agrihungry-ml 명령
  collect_cli.py     # kamis-collect / kamis-report / kamis-freeze-market 명령
  collection/        # KAMIS 프로브(전송·sanitize), 표본 카탈로그·계획, 재개형 수집기
  preprocessing/     # KAMIS 정규화·품질 리포트, MARKET 고정 표본 (ML 전처리 미구현)
config/              # 비밀 아닌 KAMIS 표본 카탈로그 (공식 코드표 근거, 잠정)
  models/            # 예측 모델 (미구현, SCRUM-43)
tests/               # pytest
docs/                # 수집 계획, 개발 흐름
data/raw/            # 원본 JSON 응답 (로컬 전용, git 무시)
data/processed/      # 정규화 CSV 등 (로컬 전용, git 무시)
reports/             # 품질 리포트 (로컬 전용, git 무시)
artifacts/           # 모델 산출물 (로컬 전용, git 무시)
```

`data/`, `reports/`, `artifacts/`에는 `.gitkeep`만 추적됩니다. 원본 데이터는 ML 전처리 결과와 분리해 보관합니다.
