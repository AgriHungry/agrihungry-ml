# SCRUM-70 모델 결과 산출물과 인수 근거 (2026-12-03)

> 후속(2026-12-04): 52주 틀 산출물과 사용자가 채택한 7일 표시 신선도 기준의 대조는 [scrum70-year-artifact.md](scrum70-year-artifact.md).
> 아래 본문은 작성 시점 기록입니다.

> 후속 결과 (2026-12-23 기준): 이 문서의 "1년 예측 미충족 · `modelVersion` 없음 · 서비스 배치·DB 적재 없음"은 2026-12-03~04 시점의 상태입니다. 이후 `service-forecast`(SCRUM-116)가 예측 생산자가 되어 운영 일일 배치가 `lgbm-price-v1`의 예측(기준일 +1·7·14·28일, 10~90% 구간, `modelVersion` = 모델 이름)을 BE에 적재하고 14지역 · 12품목 중 166조합을 제공합니다([service-forecast-contract.md](service-forecast-contract.md), [BE 예측 적재 기록](https://github.com/AgriHungry/agrihungry-back-spring/blob/ae4fe33/docs/verification/SCRUM-122-service-forecast-load.md)). 지원 범위·구간·`modelVersion` 규칙의 현재 상태는 [SCRUM-44 후속 결과](scrum44-selection-policy.md)에 정리했습니다. 1년(52주) 예측은 지금도 제공하지 않으며 52주 후보는 채택되지 않았습니다([scrum70-year-candidate.md](scrum70-year-candidate.md)).

> **상태: 오프라인 산출물과 근거 정리. SCRUM-70·SCRUM-44 인수 완료가 아닙니다.** 1년 예측은 **미충족**, `modelVersion`은 **없음**,
> 서비스 배치·DB 적재는 **없음**입니다. 적용한 지원 범위는 [SCRUM-44 정책](scrum44-selection-policy.md)(이하 S44, **잠정**)이며 이 작업에서
> 바꾸지 않았습니다. 팀·사용자 승인을 새로 받은 항목은 없습니다.
> 작성 Claude Code · 브랜치 `feat/SCRUM-70-output-evidence`, 기준 origin/dev `0a4be43`. KAMIS 호출 0, DB·서버 연결 0, 표본 읽기 전용,
> Notion·Jira는 읽기만 함.

## 1. 인수 조건 대조

기준: Jira SCRUM-70(담당 범위 "모델 비교·결과 산출물·품목 지원 범위")과 상위 SCRUM-44("선정 기준·지원 지역/품목·빈 결과·검증된 예측구간
여부를 기록. 모델 버전과 기준일·대상일을 포함한 1년 예측 결과 생성"), Notion 수신 요청
[SCRUM-44 → SCRUM-70](https://app.notion.com/p/42b790e564188166be35de1e918956c3)(`요청됨`, 필요일 2026-12-10). 2026-12-03에 읽었습니다.

| 항목 | 상태 | 근거 |
| --- | --- | --- |
| 모델 비교 | h 1·7·14·28 근거 있음, 이번에 재현 | [S69](scrum69-model-selection.md), 3.1 |
| 지원 지역·품목, 선정 기준 | **잠정** (팀 승인·BE 운영 목록 없음) | S44 1·2장 |
| `baseDate`·`targetDate` 결과 산출물 | 오프라인 파일로 생성 가능(h 1·7·14·28). **서비스 결과 아님** | 2장, 3.2 |
| 모델 버전 | **미충족** (발급 규칙 미정) | 2장, 7장 |
| 1년 예측 | **미충족** | 4장 |
| 예측 구간 | 검증된 구간 없음, `null` | 5장 |
| 빈 결과 | 생산자 쪽 동작은 산출물·테스트로 확인. 공개 응답(과거 배치 노출)은 **미결** | 5·6장 |
| 이영후 대조, 1년·빈 결과·과거 배치의 공동 인수 | **남음** (수신 요청의 done_when) | — |

## 2. 산출물: `forecast-artifact`

고정 표본에 persistence를 적용해 한 `baseDate`의 파일(`forecast_artifact.{json,md}`)을 씁니다. 코드:
[`models/forecast_artifact.py`](../src/agrihungry_ml/models/forecast_artifact.py). 모델·집계·표본 검증은 기존 구현을 그대로 호출합니다.
S44의 범위 표는 코드에 **옮겨 적은 것**이며, 정책이 바뀌면 함께 고쳐야 합니다. BE가 관리하기로 한 운영 지역·품목 목록을 대신하지 않습니다.

| 필드 | 산출물의 값 | 규칙·결정 상태 |
| --- | --- | --- |
| `base_date`, `information_cutoff` | 실행 인자, `base_date − lag`(기본 1) | S44 2.2. lag 1은 잠정, 게시 시각 미검증 |
| `predictions[].target_date`, `horizon_days` | `base_date + 1·7·14·28` | 검증된 h만. 다른 h를 요청하는 옵션 없음 |
| `predicted_price` | cutoff 이하 마지막 유효 지역 중앙값(7일 이내), 원 | 반올림·`DECIMAL(14,4)` 변환은 적재기 몫(적재 매핑 6.2) |
| `lower_bound`, `upper_bound` | `null` | 검증된 구간 없음 |
| `model.name` / `model.model_version` | `persistence` / `null` | D24 `방향 미정`, 적재 매핑 M6 |
| `generated_at`, `interval` | `null` | 서비스 배치가 아님, `prediction_interval` 값 미정(M7) |
| `input.file_sha256`, `code.source_sha256` | 표본·소스 파일 해시 | 재현 지문. **모델 버전이 아님** |
| `input.last_source_date`, `cutoff_days_after_last_source_date` | 표본의 마지막 원천 날짜와 cutoff의 차이 | 입력이 오래됐는지 확인용 |
| `series[].internal_no_result_reason` | `SCOPE_HELD`, `SCOPE_NOT_ELIGIBLE`, `NO_OBSERVATION_BY_CUTOFF`, `LAST_OBSERVATION_OLDER_THAN_LIMIT` | 내부 기록용. 공개 실패 사유 코드는 만들지 않음 |
| `service_blockers` | 적재할 수 없는 이유 목록 | 7장 |

시리즈 식별은 BE 컬럼 이름(`category_code`·`product_code`·`variety_code`·`grade_code`·`unit`·`source_region_code`)이며 숫자 `itemId`·`regionId`는
없습니다. 정책의 20개 조합은 자료가 없어도 항목이 나오고, 표본에만 있는 다른 조합은 `NOT_ELIGIBLE`로 나옵니다.

## 3. 재현과 검증

표본 `scrum39_20261130_market_v1`(요청 구간 2022-11-30–2026-11-29, 마지막 원천 날짜 2026-11-27). 저장소에 복사하지 않습니다.
실행 전후 sha256은 S69 기록과 같습니다.

| 파일 | sha256 |
| --- | --- |
| `manifest.json` | `572db455d98764418c06876bd4554a105675cbd8611c3550fb41d593ab5d6ee1` |
| `market_rows.csv` | `c29097fd8702f820ec24cc488f5f5c5c45b71f244e8496c40f022ad6789a2a2d` |
| `market_observations.csv` | `4be722125474e8f1cd62d39e732699648b8d40e0f345c01b5496f59b14e2dad9` |

```powershell
uv sync --locked
$env:PYTHONUTF8=1
$snap = "<표본 폴더>"
uv run agrihungry-ml baseline-compare --candidate --snapshot-dir $snap --out-dir reports/scrum70/model_selection
uv run agrihungry-ml forecast-artifact --snapshot-dir $snap --base-date 2026-11-30 --out-dir reports/scrum70/forecast_artifact
```

### 3.1 SCRUM-69 비교 재현

[관측] `model_selection.json` `88c486b2442619e5fade7539e073aaa9332a8046ae0467be09efe1462134ac31`, `model_selection.md`
`18dc164d78b3a5533aafa4b88e2bbb676bcd3203ba96bc4f4668cf862d074a29` — S69 2장 기록과 바이트 동일.

### 3.2 산출물 실행 결과 (lag 1)

| `baseDate` | cutoff | 마지막 원천 날짜 뒤 | 예측 있는 시리즈 / 점 | 결과 없음 | JSON sha256 |
| --- | --- | --- | --- | --- | --- |
| 2026-11-30 | 11-29 | 2일 | 10 / 40 | 보류 10 | `f78b357012cddc6cb83946899eab4262718e9843db113887a26fc78cf440192e` |
| 2026-12-03 | 12-02 | 5일 | 10 / 40 | 보류 10 | `2fb0eda13388d503e2d7745a91cab6002c892295947b6d5b8e28e5b03aeed3af` |
| 2026-12-10 | 12-09 | 12일 | 0 / 0 | 보류 10, 7일 초과 10 | `56094548c207fa042a60469574685a09e4a2519589227cf35c8af944b3b5c461` |

- 지원·조건부 10개 시리즈의 마지막 유효 관측은 모두 2026-11-27입니다. 따라서 **이 표본으로는 `baseDate` 12-05까지만 값이 나오고
  12-06부터 전부 기권**합니다(12-05·12-06 실행으로 확인). 새 관측을 담은 새 고정 표본 없이는 이후 날짜의 결과가 없습니다.
- 12-03 산출물은 11-28–12-02의 수집 자료 없이 11-27 값을 씁니다(7일 이내라 규칙상 허용). 실제 원천에 그 사이 값이 있는지는 확인하지 않았습니다.
- 이 대상일들의 실측은 표본에 없으므로 **산출물 값의 정확도는 평가되지 않았습니다.** 정확도 근거는 S69의 과거 holdout뿐입니다.
- 두 번 실행해 JSON·Markdown 모두 바이트 동일. JSON에 소스 해시가 들어가므로 `SOURCE_FILES`나 패키지 버전이 바뀌면 해시도 바뀝니다.
- 11-30·12-03·12-10의 20개 시리즈 값·마지막 관측일·기권을 저장소 코드를 불러오지 않는 별도 스크립트(`csv` + `statistics.median`, 저장소에
  추가하지 않음)로 `market_rows.csv`에서 다시 계산해 일치했습니다.
- 파일은 이 작업 worktree의 `reports/scrum70/`(git 무시)에만 있습니다. 가격 값은 저장소에 커밋하지 않았습니다(원천 이용·재배포 조건 미정).

### 3.3 S44 수용 예시와의 대응

| S44 5장 | 확인 |
| --- | --- |
| A1–A4 (7일·8일 경계, `MISSING`, cutoff 이후 관측) | `tests/test_forecast_artifact.py` |
| A5 (지역 간 대체 없음), A7 (보류 품목), A9 (다른 단위) | 같은 파일(합성 입력) |
| A6 (h=365·h=2 없음) | h는 코드 상수, 테스트가 1·7·14·28만 확인 |
| A8 (이전 배치) | **구현·판정 없음** (6장) |
| A10 (`modelVersion` 없는 적재) | 적재기가 없어 확인 불가. 산출물은 `model_version: null`과 차단 사유만 기록 |

## 4. 1년 목표와 검증 범위

| 구분 | 사실 |
| --- | --- |
| 목표 | Notion 15 "현재 적용 중인 기준": 최근 3년으로 향후 1년 예측. SCRUM-44 인수 조건에도 "1년 예측 결과 생성" |
| 검증한 것 | h 1·7·14·28. "검증 1년"은 타깃을 모은 기간이며 365일 앞 예측이 아님 |
| h=365, 현재 분할 | [관측] `baseline-compare --horizons 365` 실행: lag 1·3 모두 **test tasks 0**. 기준일이 2025-11-30 이후여야 해서 가장 이른 타깃(2026-11-30)이 검증 끝(11-29) 뒤 |
| 산출물 | `one_year_forecast.status = UNMET`. h를 늘리는 옵션 없음 |

**결정 필요 (선택지, 어느 것도 채택되지 않음):**

| 안 | 내용 | 대가·조건 |
| --- | --- | --- |
| Y1 | 이번 인수 범위를 h≤28로 합의하고 1년은 후속 작업으로 분리 | SCRUM-44·70 인수 조건 문구를 바꾸는 팀 합의 필요 |
| Y2 | 장기 검증 실험을 별도로 설계(예: 학습 끝을 2024-11-29로 당겨 h=365 타깃 확보) | 승인된 비교 분할과 다름. 표본이 2022-11-30부터라 학습 창은 약 2년(h=365 적합 라벨은 약 1년). 이번에 실행하지 않았고 성능을 예상할 근거 없음. 검증 뒤에도 미달일 수 있음 |
| Y3 | 검증 없이 persistence를 365일까지 연장 | S44 4장이 수용하지 않음. 권하지 않음 |

[제안] 12-10 필요일을 고려하면 Y1(필요하면 Y2를 후속으로)입니다. 승인 전까지 1년 예측 인수 조건은 **미충족**입니다.

## 5. 간격·구간·`null`·빈 결과

서로 다른 네 가지입니다.

| 개념 | 현재 |
| --- | --- |
| horizon `targetDate − baseDate` | 1·7·14·28일 |
| 예측점 간격 | 불규칙한 4점. 일별 연속(1–28)도 주별도 아님 |
| `prediction_interval`(BE) / API `interval` | 허용 값 **미정**(D21·D22, M7). API v2 I-4 예시의 `"DAY"`와 "일별·향후 1년 출발안"은 가안 |
| 예측구간 `lowerBound`·`upperBound` | 검증 안 됨, `null` |

`interval` 선택지(BE·ML): (a) "날짜 단위 대상일"이라는 한 값으로 네 점을 담고 h는 날짜 차로 복원 — 점이 성긴 것을 FE가 알아야 함.
(b) h마다 다른 값 — 6.3 조회가 `prediction_interval`로 거르므로 한 요청이 한 점만 받음. 이 산출물은 어느 쪽도 정하지 않습니다.

`null`·빈 값의 뜻:

| 상황 | 산출물 | 해석 제한 |
| --- | --- | --- |
| 보류·자격 없음·7일 초과·관측 없음 | `predictions: []` + 내부 사유 | 적재 시 "행 없음". 0원·대체값 없음 |
| 구간, `modelVersion`, `generatedAt`, `interval` | `null` | 값이 없다는 뜻이며 0이나 기본값이 아님 |
| 주말·비수기 `targetDate` | 값이 있을 수 있음 | 평가는 관측 있는 타깃만 채점해 그런 날의 정확도는 모름 |
| 배추·무 가을 h=28 | 보류로 결과 없음 | S69 공통 표본 0(`EMPTY_SAMPLE`) — 성능 주장 불가 |

## 6. 기권해도 이전 배치가 반환되는 문제 (미결)

- [관측] BE `dev` `9711b7f`의 `docs/db/price.md`(blob `3934e9d`) 6.3 조회는 "요청 item·지역·간격의 **결과가 있는** `SUCCEEDED` 배치 중 최신"입니다.
  그 쿼리를 합성 행으로 SQLite 메모리 DB에서 실행하면, 최신 배치에 결과가 없는 지역은 **이전 배치**가 선택됩니다(BE·MySQL 실행 아님).
- [관측] 같은 문서 6.1·6.2는 정상 배치에 특정 조합 결과가 없으면 "미생성"이며 `available:false, predictions:[]`라고 적습니다. 이전 배치에 그
  조합의 결과가 있을 때는 6.3과 다르게 읽힙니다.
- [관측] 같은 커밋의 `PriceSchemaTest.latestNormalBatchSelection`은 조건에 맞는 결과가 없는 배치를 고르지 않는 쿼리를 확인합니다.
- [관측] I-4 예측 조회 API는 BE `dev`에 없고, 열린 초안 PR #16(head `28d7df6`)도 I-4를 범위 밖으로 둡니다. **구현 전에 정할 수 있습니다.**
- 이 표본의 예: 12-05까지의 `baseDate` 배치가 적재돼 있고 12-06 이후 전부 기권하면, 현재 쿼리로는 그 이전 배치가 기한 없이 선택됩니다.

| 안 | 내용 | 대가·조건 |
| --- | --- | --- |
| F1 | 현재 조회 유지, 화면에 `baseDate` 표시 | 변경 없음. 지난 대상일이나 오래된 값이 `available:true`로 보일 수 있음 |
| F2 | `baseDate`가 N일보다 오래된 배치는 제외 | 스키마 변경 없음. N 결정 필요. N 이내의 이전 배치는 계속 보임 |
| F3 | 조합과 무관하게 최신 `SUCCEEDED` 배치를 먼저 고르고 그 안에 결과가 없으면 `available:false` | 스키마 변경 없음. 모든 배치가 전체 범위를 실행해야 함(부분 재실행이 다른 조합을 비움). 전부 기권한 실행도 결과 0건의 `SUCCEEDED`로 남기기로 합의해야 함. 최신 실행이 `FAILED`·미실행이면 여전히 이전 배치 |
| F4 | 배치별 평가 대상·기권을 저장하고 조회에 반영 | 가장 명확. BE 마이그레이션과 적재기 계약 필요 |

[제안, 구속력 없음] S44 3.3의 잠정 권고(최신 `baseDate`에서 기권한 조합에는 이전 예측을 노출하지 않는 방향 검토)를 따른다면 스키마
변경 없는 안은 F3이며, 최신 실행의 실패·중단으로 오래된 배치가 남는 경우는 F2를 함께 써야 제한됩니다. **BE·ML 합의 전이며 S44 A8은 판정 보류입니다.**

## 7. 남은 조건

| 조건 | 선택지·필요한 것 | 결정 |
| --- | --- | --- |
| 1년 예측 | 4장 Y1–Y3 | 팀 |
| 과거 배치 노출 | 6장 F1–F4, BE 문서 6.1·6.2와 6.3의 정리 | BE·ML |
| `modelVersion` (D24, M6) | (a) 규칙 변경 때 사람이 올리는 이름, (b) 모델·집계 규칙·코드 개정의 조합(`VARCHAR(64)`). 소스 해시는 재현 지문으로만 씀 | ML·팀 |
| `batch_key` (A6), `prediction_interval`·`interval` (M7) | 5장 | BE·ML |
| 지원 범위·허용 WAPE·최소 n·고오차 지역 | S44 1·6장 잠정안 확정 | 팀(W30) |
| 숫자 `itemId`·`regionId`, 운영 목록, 서비스 `calc_rule_version` | BE 카탈로그와 대조 | BE·ML |
| 서비스 생산자·적재기, 운영 lag·마감 시각, 일별 수집 | 위 결정 뒤 구현. 산출물 명령은 적재기가 아님 | ML |
| 새 고정 표본 | 12-06 이후 `baseDate`에 필요. 이번 작업은 KAMIS를 호출하지 않음 | ML |
