# SCRUM-70 1년 주별 예측 산출물과 인수 준비 (2026-12-04)

> 후속 결과 (2026-12-23 기준): 이 문서의 "1년 예측 미충족 · `modelVersion` 없음 · 서비스 배치·DB 적재 없음"은 2026-12-03~04 시점의 상태입니다. 이후 `service-forecast`(SCRUM-116)가 예측 생산자가 되어 운영 일일 배치가 `lgbm-price-v1`의 예측(기준일 +1·7·14·28일, 10~90% 구간, `modelVersion` = 모델 이름)을 BE에 적재하고 14지역 · 12품목 중 166조합을 제공합니다([service-forecast-contract.md](service-forecast-contract.md), [BE 예측 적재 기록](https://github.com/AgriHungry/agrihungry-back-spring/blob/ae4fe33/docs/verification/SCRUM-122-service-forecast-load.md)). 지원 범위·구간·`modelVersion` 규칙의 현재 상태는 [SCRUM-44 후속 결과](scrum44-selection-policy.md)에 정리했습니다. 1년(52주) 예측은 지금도 제공하지 않으며 52주 후보는 채택되지 않았습니다([scrum70-year-candidate.md](scrum70-year-candidate.md)).

> **상태: 오프라인 틀(frame) 생성·검증. 1년 예측은 여전히 `UNMET`이며 SCRUM-70·SCRUM-44 인수 완료가 아닙니다.**
> 52주 대상일 중 값이 있을 수 있는 것은 h 7·14·28 세 주뿐이고 나머지 49주는 `null`입니다. 서비스 배치·DB 적재·`modelVersion`·
> 검증된 예측구간은 없습니다.
> 작성 Claude Code (Orca task_41e79c57837b) · 브랜치 `feat/SCRUM-70-year-artifact`, 기준 origin/dev `68e71d9`.
> KAMIS 호출 0, DB·서버 연결 0, 표본은 복사본을 읽기 전용으로 사용, Notion·Jira·BE·FE는 읽기만 함.

> 후속(2026-12-04): 52주에 값을 낸 **채택되지 않은** 후보와 시간순 검증은 [scrum70-year-candidate.md](scrum70-year-candidate.md).
> 아래의 49주 `null` 틀과 `UNMET`은 그대로입니다.

## 1. 착수 전에 확인한 기존 작업

| 확인 | 내용 | 이번에 중복하지 않은 것 |
| --- | --- | --- |
| [SCRUM-70 산출물](scrum70-output-evidence.md) | `forecast-artifact`: h 1·7·14·28, 1년 `UNMET`, 이전 배치 문제 F1–F4 | 단기 산출물·선택지 분석은 그대로 사용 |
| [SCRUM-69](scrum69-model-selection.md) 7장 | 주별 h7–364·h365 사후 평가. 장기 성능 주장 근거 불충분 | 새 모델·새 평가 없음 |
| [SCRUM-44 정책](scrum44-selection-policy.md)(잠정) | h 1·7·14·28만, h=365 미지원, 주별 예측 제공 안 함, 구간 `null` | 정책을 바꾸지 않음 |
| [SCRUM-72](scrum72-batch-foundation.md)·[71](scrum71-offline-batch-validation.md) | 로컬 실행 기록·수집–배치 경계 | 실행 기록에 새 산출물을 연결하지 않음 |
| Notion [SCRUM-44 → 70 요청](https://app.notion.com/p/42b790e564188166be35de1e918956c3)(`진행 중`, 필요일 12-10) | 12-03 사용자 채택: 1년 표시는 **주별 우선 검토**, 검증 전 구간 `null`, **기준일이 서비스 날짜 기준 7일 이내인 성공 결과만 표시**(작업 권장값) | 다시 묻지 않고 적용 대상으로 대조 |
| Jira SCRUM-44·70 | 인수 조건 "모델 버전과 기준일·대상일을 포함한 1년 예측 결과 생성". SCRUM-70 `해야 할 일` | 변경하지 않음 |

**두 근거는 별개입니다.** 단기 h 1·7·14·28 holdout(수용 근거, 잠정)과 1년 사후 평가(타깃마다 기준일이 `target − h`인 한계 기록)를
산출물에서도 서로 다른 필드에 두며, 사후 평가에 표본이 있어도 어떤 주의 값도 생기지 않습니다.

## 2. 산출물: `forecast-year-artifact`

코드 [`models/weekly_year_artifact.py`](../src/agrihungry_ml/models/weekly_year_artifact.py). **새 예측 계산이 없습니다.** 값은
기존 `forecast-artifact`의 h 7·14·28 결과를 그대로 옮기고, 기존 `forecast-artifact`·`forecast-batch`의 동작은 바꾸지 않았습니다.

| 식별 대상 | 필드 | 값·규칙 |
| --- | --- | --- |
| 기준일 | `base_date`, `information_cutoff`, `availability_lag_days` | 실행 인자(필수, 기본 "오늘" 없음), cutoff = `base_date − lag`(기본 1, 잠정) |
| 대상일 | `weekly_slots[].target_date`, `week`, `horizon_days` | `base_date + 7k`, k=1..52(마지막 h=364). 주별 날짜 기준은 미정(`weekly_grid.date_rule_status`). h=365 칸은 없음 |
| 값 | `weekly_slots[].predicted_price` | h 7·14·28만. 그 밖은 `null` — persistence 값을 연장하지 않음 |
| 값 없는 이유(내부) | `weekly_slots[].no_value_reason` | 시리즈 전체가 기권이면 그 사유(`SCOPE_HELD`, `SCOPE_NOT_ELIGIBLE`, `NO_OBSERVATION_BY_CUTOFF`, `LAST_OBSERVATION_OLDER_THAN_LIMIT`), 값이 있는 시리즈의 나머지 주는 `HORIZON_NOT_ACCEPTED` |
| 예측 구간 | `lower_bound`, `upper_bound`, `prediction_bounds.status` | 모두 `null`, `NOT_VALIDATED` |
| 모델 버전 | `model.model_version` | `null`(발급 규칙 미정, D24·M6) |
| 모델 코드 식별 | `model.offline_reproduction_id`, `code.source_sha256` | `offline-persistence-age7-<값을 정하는 소스 4개 해시 12자리>`. 재현용이며 **`modelVersion`이 아님** |
| 지원 지역·품목 | `series[]`(5개 식별 값·`source_region_code`·`scope`), `items[]` | `items[]`는 품목·단위·범위별 값 있는 지역과 없는 지역(사유) |
| 빈 결과 | `result_status`(`HAS_VALUES`/`NO_VALUES`), `summary.slots_without_value_by_reason` | 전부 기권해도 20개 정책 조합 × 52칸이 사유와 함께 남음 |
| 데이터 시점 | `series[].last_valid_observed_date`, `age_days_at_cutoff`, `input.last_source_date` | 시리즈별 마지막 유효 관측일 |
| 표시 기한 | `display_freshness.last_displayable_service_date` | `base_date + 7`. 기록만 하며 **강제하는 코드는 없음**(5장) |
| 1년 상태 | `one_year_forecast` | `UNMET`, 값이 있을 수 있는 마지막 대상일 `base_date + 28` |
| 장기 한계 기록 | `post_hoc_evidence` | 품목·단위 × 주별 h의 공통 n·persistence MAE·WAPE(SCRUM-69 7장 함수 재사용, 지역 합산). `role`은 수용 아님 |
| 적재 불가 사유 | `service_blockers` | 단기 산출물의 항목 + h>28 미수용, 주별 날짜 규칙 미정 |

`predictions`라는 키를 쓰지 않습니다. `null` 칸은 예측점이 아니며(S44 A6), 적재기는 없습니다.

## 3. 지원 범위와 빈 결과 [관측]

표본 `scrum39_20261130_market_v1`(마지막 원천 날짜 2026-11-27). `baseDate` 2026-11-30, lag 1.

| 품목 (품종·등급·단위) | 범위(S44 잠정) | 값 있는 지역 | 시리즈당 값 있는 칸 | 나머지 |
| --- | --- | --- | --- | --- |
| 양파 245-00 상품 1kg | `SUPPORTED` | 3211·3214·3311·3511·3711 | 3/52 (12-07, 12-14, 12-28) | 49칸 `HORIZON_NOT_ACCEPTED` |
| 사과 후지 411-05 상품 10개 | `CONDITIONAL` | 같은 5개 | 3/52 | 같음 |
| 배추 가을 211-03 1포기 | `HELD` | 없음 | 0/52 | `SCOPE_HELD` |
| 무 가을 231-03 1개 | `HELD` | 없음 | 0/52 | `SCOPE_HELD` |

| `baseDate` (lag) | cutoff | 결과 | 값 있는 시리즈 / 칸 (전체 1,040) | 없는 칸 | 표시 기한 |
| --- | --- | --- | --- | --- | --- |
| 11-30 (1) | 11-29 | `HAS_VALUES` | 10 / 30 | 미수용 490, 보류 520 | 12-07 |
| 11-30 (3) | 11-27 | `HAS_VALUES` | 10 / 30 | 같음 | 12-07 |
| 12-04 (1) | 12-03 | `HAS_VALUES` | 10 / 30 | 같음 | 12-11 |
| 12-05 (1) | 12-04 | `HAS_VALUES` | 10 / 30 | 같음 | 12-12 |
| 12-06 (1) | 12-05 | `NO_VALUES` | 0 / 0 | 7일 초과 520, 보류 520 | (값 없음) |

- 12-06부터는 새 고정 표본 없이는 결과가 없습니다. 이번 작업은 KAMIS를 호출하지 않았습니다.
- 대상일의 실측은 표본에 없어 **이 값들의 정확도는 평가되지 않았습니다.**
- [관측] 별도 사후 평가 기록(lag 1)에서 주별 52개 h 중 공통 표본이 0인 것은 배추 39개(h42–308 범위), 무 38개(h42–301 범위),
  양파·사과 0개입니다. 표본이 있는 h도 SCRUM-69 7.4–7.5의 한계(인접 타깃 겹침, 유의성 검정 없음, h364는 두 모델이 같은 입력)가
  그대로입니다.

## 4. 재현과 검증

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
$env:PYTHONUTF8=1
$snap = "<표본 폴더>"
uv run agrihungry-ml forecast-year-artifact --snapshot-dir $snap --base-date 2026-11-30 --out-dir reports/scrum70-year/a
```

출력 `<out-dir>/<snapshot-id>/base-<날짜>-lag<n>/forecast_year_artifact.{json,md}`(git 무시). 종료 코드: 0 완료(값이 하나도 없어도),
2 사용법 오류, 3 표본 없음·체크섬 불일치·불변식 위반·안전하지 않은 `snapshot_id`.

표본 sha256은 [SCRUM-70](scrum70-output-evidence.md) 3장 표와 같고 실행 전후 동일합니다.

| `baseDate` (lag) | JSON sha256 |
| --- | --- |
| 11-30 (1), 두 번 실행해 JSON·Markdown 바이트 동일 | `78e34cd1c19c26c1bf0dcc1ff1573709088f9211848ca67cb49cad28c9cc135d` |
| 11-30 (3) | `a8acadb21646454f658428ec7ee86434387f37da78509e3c8d589a6f5ce1e1b7` |
| 12-04 (1) | `959730ce7ece257a1e99eda3216345986d4b0d10fc4348f6fff65bccd1344bfd` |
| 12-05 (1) | `d4a86d47f75775d68353bf1dbf3ca0019f5964f001ce8e1c78740fd1276183fd` |
| 12-06 (1) | `07e73caabf3bfdab677317b02880e26c6fafbb846c6fa457bf89b58d1a19c18a` |

- JSON에 소스 해시가 들어가므로 `SOURCE_FILES`(7개)나 패키지 버전이 바뀌면 해시도 바뀝니다.
- [관측] 위 5개 산출물의 5,200칸(대상일·h·값·사유 유무·구간 `null`·마지막 관측일)을 저장소 코드를 불러오지 않는 별도 스크립트
  (`csv` + `statistics.median`, 저장소에 추가하지 않음)로 `market_rows.csv`에서 다시 계산해 일치했습니다. 이 스크립트는 범위 표를
  품목 코드로 옮겨 적었으며 사후 평가는 다시 계산하지 않았습니다.
- 사후 평가 칸 중 h 7·91·182·273·357·364의 공통 n·persistence MAE(네 품목)는 SCRUM-69 7.3 표와 같습니다.
- 테스트 [`tests/test_weekly_year_artifact.py`](../tests/test_weekly_year_artifact.py)(합성 입력): 사후 평가에 표본이 있어도 h 35·364는
  `null`, 기권 시리즈의 52칸 사유, cutoff 이후 값이 칸에 닿지 않음, CLI 결정성·입력 거부·표본 불변.
- 같은 표본의 단기 `forecast-artifact`(11-30) JSON은 이제 `54bb5cb8…`로 SCRUM-70 3.2의 `f78b357…`와 다릅니다. 원인은 PR #25의
  `backtest.py` 변경이 소스 해시에 반영된 것이며, `backtest.py` 해시만 `245a079` 값으로 바꾸면 `f78b357…`가 그대로 재현됩니다.

## 5. 7일 신선도 기준과 이전 성공 배치: 현재 코드·계약 대조

**7일 규칙이 두 개이며 서로 다릅니다.**

| 규칙 | 기준 | 상태 |
| --- | --- | --- |
| 입력 신선도(S44 2.2) | `cutoff − 마지막 유효 관측일 ≤ 7` | ML 구현·테스트 있음 |
| 표시 신선도(12-03 사용자 채택) | `서비스 날짜 − baseDate ≤ 7`, 초과·확인 불가면 결과 없음, 기준일과 데이터 시점 표시 | **ML·BE·FE 어디에도 강제 코드 없음** |

대조 대상: BE `dev` `58fdcb9`, FE `dev` `eb5ded5`(GitHub에서 읽기만, 실행하지 않음), BE 초안 PR #44(`a4041c7`, 파일 목록·diff 검색만).

| 위치 | [관측] 현재 | 채택 기준과의 차이 |
| --- | --- | --- |
| BE `docs/db/price.md` §6.3(W7) | 결과가 있는 `SUCCEEDED` 배치 중 `base_date` 최신. 날짜 하한 없음 | 오래된 배치가 기한 없이 선택됨 |
| BE 같은 문서 §6.1·6.2 | 정상 배치에 조합 결과가 없으면 "미생성", `available:false` | 이전 배치에 결과가 있으면 §6.3과 다르게 읽힘(기존 F 문제) |
| BE API | `PriceController`는 I-0–I-3만. I-4 없음, 가격 읽기 API는 기본 503 | **구현 전에 규칙을 넣을 수 있음** |
| BE 스키마 | `base_date NOT NULL`. 정보 마감일·마지막 관측일 컬럼 없음(§8 #9) | "데이터 시점"을 응답할 근거가 저장되지 않음 |
| API v2 I-4 | `baseDate`, `generatedAt` 있음. 데이터 시점 필드 없음 | 필드 추가 합의 필요 |
| FE `usePriceExplorer.js`·`PriceExplorer.vue` | 예측을 `today+1 … today+30`으로 요청, 점이 있으면 표시. 예측 문구에는 대상일 범위·모델만 있고 예측 `baseDate`·데이터 시점·신선도 판단 없음 | 기준일·데이터 시점 표시 없음. 30일 뒤의 주별 칸은 요청하지 않음 |
| ML 산출물 | `last_displayable_service_date`, 시리즈별 마지막 관측일 기록 | 서비스 날짜를 모르므로 강제하지 않음 |

[관측] §6.3 쿼리를 합성 행(12-05 배치에 결과 있음, 12-06 배치는 전부 기권)으로 **SQLite 메모리 DB**에서 실행(BE·MySQL 아님):

| 서비스 날짜 | 현재 W7 | W7 + `base_date ≥ 서비스 날짜 − 7` | 최신 실행을 먼저 고른 뒤(F3) + 7일 |
| --- | --- | --- | --- |
| 12-06 | 12-05 배치 | 12-05 배치 | 없음 |
| 12-12 | 12-05 배치 | 12-05 배치 | 없음 |
| 12-13 | 12-05 배치 | 없음 | 없음 |

- **7일 기준만으로는 이전 배치 노출이 없어지지 않고 7일로 제한될 뿐입니다.** 이번 기준일에 기권한 조합의 이전 값이 7일 안에서는
  계속 보입니다. 채택 기준은 이를 금지한다고 적지 않았고 S44 3.3의 잠정 권고(구속력 없음)는 비노출 검토입니다.
- **두 7일은 합쳐집니다.** lag 1에서 관측은 `baseDate`보다 8일 전까지 허용되고 결과는 `baseDate + 7`까지 표시될 수 있어, 화면의 값이
  **최대 15일 전 관측**일 수 있습니다. 이 표본의 예: 11-27 관측 → 12-05 배치 → 12-12 표시. 데이터 시점 표시가 필요한 이유입니다.

### 필요한 작업 (이번에 하지 않음)

| # | 작업 | 저장소·결정 |
| --- | --- | --- |
| R1 | I-4 구현 시 KST 서비스 날짜 기준 `base_date ≥ 오늘 − 7` 적용, 해당 없으면 `available:false`, `predictions:[]`. 7일·8일 경계 테스트. 미래 `base_date` 처리 명시 | BE |
| R2 | 7일 안의 이전 배치를 기권 조합에 보일지 확정. 비노출이면 F3(전 범위를 실행한 배치, 전부 기권도 결과 0건 `SUCCEEDED`) 또는 F4. 최신 실행이 `FAILED`·미실행이면 F3도 R1의 7일만 남음 | BE·ML |
| R3 | 데이터 시점 저장·응답: 배치의 정보 마감일과 조합별 마지막 관측일(마이그레이션·I-4 필드·적재기) | BE·ML |
| R4 | 예측 `baseDate`·데이터 시점 표시, 주별 표시를 한다면 30일 요청 창 변경 | FE |
| R5 | 서비스 생산자·적재기. 선행: `modelVersion`·`batch_key`·`prediction_interval`·숫자 ID·`calc_rule_version` | ML, 팀·BE·ML |
| R6 | 12-06 이후 `baseDate`용 새 고정 표본과 일별 수집(추가 KAMIS 호출은 현재 보류) | ML, 사용자 |

## 6. 공동 인수 상태

| SCRUM-70·44 인수 항목 | 상태 | 남은 확인 |
| --- | --- | --- |
| 선정 기준·지원 지역/품목·빈 결과·구간 여부 기록 | 근거 있음(잠정 범위) | 이영후 대조, 팀 확정 |
| 기준일·대상일 | 오프라인 산출물에 있음 | 주별 날짜 규칙(D21·D22) |
| 모델 버전 | **미충족** | 발급 규칙 |
| 1년 예측 결과 | **미충족** — 52주 틀은 만들었으나 49주가 `null` | 아래 Y1/Y2 |
| 빈 결과·과거 배치 노출 | 대조 완료, **구현 없음** | R1–R3 |
| 통합 확인(적재 → API → 화면) | **수행하지 않음** | R4·R5 |
| 이영후의 이번 산출물 교차 확인 | **없음** | 4장 명령으로 재현 |

1년 요구는 둘 중 하나가 필요합니다([SCRUM-70](scrum70-output-evidence.md) 4장). **Y1:** 이번 인수 범위를 h≤28로 합의하고 1년은 후속으로
분리. **Y2:** 장기 horizon의 수용 기준(허용 오차·최소 n)을 먼저 정하고 새 검증 구간에서 평가. 현재 표본의 사후 평가는 이미 결과를 본
구간이라 그대로 수용 근거로 바꾸지 않는 것이 안전합니다. 49칸에 persistence 값을 채워 보여 주는 안(Y3)은 S44 4장이 수용하지 않아
구현하지 않았습니다.
