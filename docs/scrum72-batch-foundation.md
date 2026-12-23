# SCRUM-72 예측 배치 준비: 로컬 실행 기록 (2026-12-03)

> **상태: 로컬 격리 구현과 검증. SCRUM-72·SCRUM-45 인수 완료가 아닙니다.** 서비스 예측 배치·DB 적재·스케줄러는 **없고**,
> 1년·주별 예측은 **미검증**입니다. 이 문서의 기록 형식은 ML 로컬 도구의 동작이며 BE 계약이나 팀 결정이 아닙니다.
> 작성 Claude Code (Orca task_540ec4802235) · 브랜치 `feat/SCRUM-72-batch-foundation`, 기준 origin/dev `b247450`.
> KAMIS·외부 가격 API 호출 0, DB·서버 연결 0, R2 접근 0, 표본 읽기 전용, Jira·Notion·BE 저장소는 읽기만 함.
>
> 후속 결과 (2026-12-23 기준): 이 문서의 "서비스 예측 배치·DB 적재·스케줄러 없음"은 2026-12-03 상태입니다. 현재 운영 일일 배치는 오전 10시(KST)에 `kamis-daily` 수집 → BE 실측 적재 →
> `service-forecast`(SCRUM-116, 166조합 × +1·7·14·28일) → BE 예측 적재 순서로 돌고, DB 쓰기는 ML이 아니라 BE 일회성 적재기가 합니다
> ([수집 이미지](scrum80-collector-image.md), [예측 산출물 계약](service-forecast-contract.md), [BE 예측 적재](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-122-service-forecast-load.md)).
> `forecast-batch`(이 문서)는 오프라인 산출물용 로컬 실행 기록으로 남아 있으며 서비스 경로가 아닙니다. 6장의 `batch_key`·`model_version`·`prediction_interval`은 서비스 경로에서
> 정해졌습니다(`batch_key` = `<model_version>-<yyyymmdd(기준일)>`, `model_version` = 모델 이름, `prediction_interval` = `D1_D7_D14_D28`, [예측 산출물 계약 5.1](service-forecast-contract.md)).
> 아래 본문과 표는 2026-12-03 기록이며 바꾸지 않았습니다.

## 1. 착수 전에 확인한 기존 작업

| 확인 | 내용 |
| --- | --- |
| ML `dev` `b247450` | 수집기(시도별 manifest·checkpoint, [collection-plan.md](collection-plan.md) 9장), `forecast-artifact`([SCRUM-70](scrum70-output-evidence.md)) 있음. 예측 실행 기록·적재기·스케줄러 없음. 최근 PR #12–#23은 병합 상태 |
| BE `origin/dev` `58e7d12`(로컬 추적 ref, fetch 안 함) | `V202612011700__create_price.sql` blob `661922a`(이전 대조와 같음), `docs/db/price.md` blob `3934e9d`. 배치 키·재시도·오래된 `RUNNING`은 §8 #16 미결 |
| Jira SCRUM-45 / 72 | 인수 조건: 중복 실행에도 결과 중복 방지, 시계열·예측 쓰기, 재시도·재수집, 휴장·수집 실패, 배치 실패 기록. 두 티켓 모두 `해야 할 일`, 댓글 없음 |
| Jira SCRUM-71 (이영후, ML 실측·예측 배치 2h) | `해야 할 일`. Notion [SCRUM-40 공동 확인](https://app.notion.com/p/42a790e5641881329b03e34abb89dab8): ML 수집기의 manifest 식별자, 반복 실패·복구, 정정 근거 검토가 SCRUM-71(·45)에 연결, 정정 승인·운영 적용은 SCRUM-45 |
| Notion D20·D21, [SCRUM-44 → 70 요청](https://app.notion.com/p/42b790e564188166be35de1e918956c3) | persistence 잠정, 검증 h는 1·7·14·28. 2026-12-03 사용자 채택 방향: 향후 1년 표시는 **주별을 우선 검토**. 검증 완료나 공동 인수가 아님 |

**겹치지 않도록 만들지 않은 것:** `collection_ref`·수집 manifest 발급, 실측 가격 적재·정정, DB 쓰기, 공통 `itemId`·`regionId`
매핑, 운영 지역·품목 목록, 서비스 `calc_rule_version`, `batch_key`, `model_version`, `prediction_interval`.
SCRUM-71과 SCRUM-72의 "ML 배치" 세부 분담은 확인한 근거에 적혀 있지 않습니다.

## 2. 만든 것: `forecast-batch`

코드: [`models/forecast_batch.py`](../src/agrihungry_ml/models/forecast_batch.py), CLI는 `experiment_cli.py`. 모델·집계·산출물
([`forecast_artifact.py`](../src/agrihungry_ml/models/forecast_artifact.py))은 바꾸지 않고 호출합니다.

```
<ledger-dir>/base-<날짜>-lag<n>/            # 슬롯 = (baseDate, lag)
  attempt-0001.claim.json                   # 시작: trigger, 입력·코드 지문, pid, 시각
  attempt-0001.forecast_artifact.json       # 3.4 검사를 통과한 뒤에만
  attempt-0001.result.json                  # 마지막에 씀. 있어야 시도가 끝난 것
```

각 파일은 임시 파일에 쓴 뒤 hard link로 게시합니다. 부분 파일이 보이지 않고 기존 파일은 바뀌지 않습니다(hard link가 없는
파일시스템에서는 동작하지 않음). **입력·코드 지문**은 `baseDate`, lag, 표본 폴더의 파일별 sha256, 패키지 버전, 산출 소스와
`forecast_batch.py`의 sha256입니다. 재현 지문일 뿐 모델 버전이나 배치 키가 아닙니다.

| 종료 코드 | 뜻 |
| --- | --- |
| 0 | 완료, 또는 같은 지문의 완료 기록을 확인하고 아무것도 쓰지 않음 |
| 2 | 사용법 오류(lag < 1, 날짜 초과, 표본 안의 기록 폴더, 없는 열린 시도 번호). 아무것도 쓰지 않음 |
| 3 | 이번 시도 실패(기록됨), 기록 불일치, 기록된 산출물 변경, 기록 폴더 I/O 오류 |
| 4 | 완료했지만 예측 0건. 같은 지문으로 다시 실행해도 4 |
| 5 | 끝나지 않은 시도가 슬롯을 점유, 또는 동시 시작에서 짐. 아무것도 실행하지 않음 |

## 3. 검증 가능한 경계

테스트: [`tests/test_forecast_batch.py`](../tests/test_forecast_batch.py)(합성 입력만).

### 3.1 중복 실행

| 상황 | 동작 |
| --- | --- |
| 열린 시도가 없고 같은 지문의 완료 시도가 있음(뒤에 다른 시도가 있어도) | 산출물 sha256 확인 후 무변경. 산출물이 바뀌었거나 없으면 `RECORDED_ARTIFACT_CHANGED`, 새 시도도 만들지 않음 |
| 같은 슬롯, 입력 또는 코드가 달라짐 | 새 시도(`INPUT_OR_CODE_CHANGED`). 이전 파일은 그대로 |
| 동시에 시작 | 같은 번호의 claim은 하나만 생성됨. 나머지는 `OPEN_ATTEMPT` 또는 `CLAIM_LOST`(5) |

"어느 결과가 최신인가"는 이 기록이 정하지 않습니다. 범위는 **한 기록 폴더** 안이며, 다른 폴더·다른 PC 사이의 중복은 막지 못합니다.

### 3.2 실패 기록과 중단

| 상황 | 동작 |
| --- | --- |
| 표본 없음·체크섬 불일치·행 수 불일치·집계 불변식 위반 | 시도 `FAILED` + 고정 코드(예: `CHECKSUM_MISMATCH:market_rows.csv`) |
| 그 밖의 예외 | `UNEXPECTED_<종류>`만 기록. 메시지에 원천 값이 섞일 수 있어 남기지 않음 |
| 실패 뒤 재실행 | 새 시도(`RETRY_AFTER_FAILURE` 또는 `INPUT_OR_CODE_CHANGED`). 횟수 상한·자동 재시도 없음(D19·D23 미정) |
| 강제 종료·Ctrl-C(산출물을 쓴 뒤 포함) | claim만 남음. 성공으로 세지 않고 이후 실행은 5 |
| 열린 시도 정리 | 운영자가 프로세스 종료를 확인한 뒤 `--close-open-attempt N`. `OPERATOR_CLOSED_OPEN_ATTEMPT`로 실패 기록 후 새 시도 |
| 닫힌 뒤 옛 프로세스가 뒤늦게 끝남 | 결과를 덮지 못함(`ATTEMPT_CLOSED_BY_ANOTHER_PROCESS`) |
| 번호 빈칸, claim 없는 result, 읽을 수 없는 기록, 중간의 열린 시도 | `LEDGER_*` 오류(3). 고치거나 그 위에 쓰지 않음 |

### 3.3 입력 신선도

- 기준은 [SCRUM-44 잠정 정책](scrum44-selection-policy.md) 2.2의 **시리즈별** cutoff 기준 7일뿐입니다(7일 사용, 8일 기권, cutoff
  이후 관측 제외). 배치 전체를 거부하는 신선도 임계값은 승인된 값이 없어 **만들지 않았습니다.**
- 결과 기록의 `freshness`에 cutoff, 마지막 원천 날짜와 cutoff의 차이, 생산 대상 시리즈 중 예측이 있는 수와 없는 사유별 수를 남깁니다.
- 일부 시리즈만 기권하면 `COMPLETED`(0), 전부 기권하면 `COMPLETED_NO_PREDICTIONS`(4)입니다. 이 단어는 BE의
  `SUCCEEDED`/`FAILED`가 아닙니다. 전부 기권한 실행을 서비스 배치로 어떻게 남길지는 미결입니다(SCRUM-70 6장).
- `last_source_date`는 표본 전체의 값입니다. 일부 시리즈만 오래된 경우는 사유별 수와 산출물의 시리즈별 마지막 관측일로 봅니다.

### 3.4 예측 결측과 잘못된 값

산출물은 기록 전에 다시 검사하며, 하나라도 어긋나면 **시도 전체 실패**이고 산출물 파일을 남기지 않습니다.

| 검사 | 실패 코드 |
| --- | --- |
| 요청과 산출물의 `baseDate`·cutoff 일치 | `REQUEST_MISMATCH` |
| 정책 20개 조합이 모두 정확히 한 번, 범위 표기 일치 | `POLICY_SERIES_MISSING`, `DUPLICATE_SERIES`, `SCOPE_MISMATCH` |
| 예측점이 있음 ⇔ 지원·조건부 대상이고 마지막 유효 관측이 7일 이내 | `PREDICTION_PRESENCE_VIOLATES_SCOPE_OR_AGE`, `INPUT_AGE_INCONSISTENT` |
| 점이 없으면 내부 사유 필수, 있으면 사유 없음 | `NO_RESULT_REASON_INCONSISTENT` |
| 점이 있으면 h 1·7·14·28 전부, 대상일 = `baseDate + h`, 구간 `null` | `HORIZON_SET_INVALID`, `TARGET_DATE_MISMATCH`, `UNVALIDATED_BOUND_PRESENT` |
| 값은 유한·양수, HALF_UP 소수 넷째 자리 뒤에도 양수, `DECIMAL(14,4)` 범위(작업 결정, [적재 매핑](price-db-adapter-mapping.md) 6.2) | `PREDICTION_NOT_FINITE`, `PREDICTION_NONPOSITIVE`, `PREDICTION_ROUNDS_NONPOSITIVE`, `PREDICTION_OUT_OF_RANGE` |

결측은 "점 없음 + 사유"로만 표현합니다. 0·`null`·`NaN`인 예측점은 결측으로 바꾸지 않고 거부합니다. 값은 검사만 하며 반올림해
저장하지 않습니다(DB 변환은 적재기 몫). "h 네 개 전부 또는 없음"은 persistence의 성질이며 BE 스키마의 제약이 아닙니다.

## 4. 재현

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
$env:PYTHONUTF8=1
$snap = "<표본 폴더>"
uv run agrihungry-ml forecast-batch --snapshot-dir $snap --base-date 2026-12-03 --ledger-dir reports/scrum72/ledger  # 두 번
uv run agrihungry-ml forecast-batch --snapshot-dir $snap --base-date 2026-12-05 --ledger-dir reports/scrum72/ledger
uv run agrihungry-ml forecast-batch --snapshot-dir $snap --base-date 2026-12-06 --ledger-dir reports/scrum72/ledger
```

[관측] 2026-12-03, Windows, 표본 `scrum39_20261130_market_v1`(마지막 원천 날짜 2026-11-27), lag 1. 실행 전후 표본 세 파일의
sha256은 [SCRUM-70](scrum70-output-evidence.md) 3장 표와 같습니다. 산출 파일은 git 무시 경로에만 있고 가격 값은 커밋하지 않았습니다.

| `baseDate` | 결과 (종료 코드) | 예측 있는 생산 대상 시리즈 / 점 | 산출물 sha256 |
| --- | --- | --- | --- |
| 12-03 | `COMPLETED` (0) | 10/10, 40 | `2fb0eda13388d503e2d7745a91cab6002c892295947b6d5b8e28e5b03aeed3af`(SCRUM-70 3.2와 같음) |
| 12-03 재실행 | 기존 기록, 무변경 (0) | 같음 | 같음 |
| 12-05 | `COMPLETED` (0) | 10/10, 40 | `e1ac3e5cd0395738e70b69ed71e5b75b5fd60262bff337f6b412352cf7e71a53` |
| 12-06 | `COMPLETED_NO_PREDICTIONS` (4), 재실행도 4 | 0/10, 0 (`LAST_OBSERVATION_OLDER_THAN_LIMIT` 10) | `b1b467b8c2c9cdf11433b2e45c659956736e086492bb6befc268e3838d998b49` |

[관측] 빈 기록 폴더에 12-03을 별도 프로세스 6개로 동시에 시작: 1개 완료, 5개는 종료 코드 5(`OPEN_ATTEMPT` 4, `CLAIM_LOST` 1), 시도 1건.
한 번의 관측이며, 경합 경계 자체는 테스트(선점 실패, 8개 스레드)로 확인합니다. 실패·강제 중단 경로는 합성 입력 테스트로만 확인했습니다.

## 5. SCRUM-45 인수 조건과의 거리

| 인수 조건 | 이번 상태 |
| --- | --- |
| 중복 실행에도 결과 중복 방지 | 로컬 예측 산출물에 한해 확인. DB 유일 키·`batch_key` 재시도는 **미구현** |
| 시계열 데이터·예측 결과 쓰기 | **없음**. 운영 스키마 쓰기 0 |
| 재시도·재수집 | 예측 재실행의 로컬 기록만. 수집 재시도·재수집 연계 없음 |
| 휴장과 수집 실패 | **없음**. `COLLECTION_FAILED`를 만들지 않고, 원천 행 없는 날을 해석하지 않음 |
| 배치 실패 기록 | 로컬 파일 기록만. DB `FAILED` 배치·알림·관측(SCRUM-54) 없음 |
| 예측 성능 | 새 평가 없음. 근거는 SCRUM-69의 h 1·7·14·28 과거 holdout뿐. **1년·주별 성능 주장 없음** |

## 6. 서비스 배치 전에 남은 결정

| 항목 | 이 로컬 도구의 동작 (선례로 삼지 않음) | 결정 |
| --- | --- | --- |
| `batch_key` 형식(A6), 같은 키 재시도(A7) | 키 없음. 슬롯 + 지문 + 시도 번호 | ML, BE·ML |
| 오래된 `RUNNING`(A8) | 자동 정리 없음, 운영자 명시 정리 | BE·ML |
| 예측 0건 실행의 서비스 상태, 이전 배치 노출·신선도 한계 | 별도 로컬 결과와 종료 코드 4 | BE·ML (SCRUM-70 6장) |
| `model_version`(M6), `prediction_interval`(M7), 숫자 `itemId`·`regionId`, 운영 목록, `calc_rule_version` | 만들지 않음 | 팀·BE·ML |
| 실행 시각·재시도 횟수·알림 | 없음 | D19·D23, SCRUM-54 |
| 주별 날짜 기준과 검증, 1년 범위 | h 1·7·14·28만. 주별 출력 없음 | D21·D22, 팀 |
| SCRUM-71과의 ML 배치 분담, 수집 manifest와 이 기록의 연결 | 연결 없음 | 이영후·고경민 |

기록 폴더는 로컬·git 무시이며 백업·보존 기간이 없습니다. 산출물 외의 기록 파일 변조는 감지하지 않습니다.
