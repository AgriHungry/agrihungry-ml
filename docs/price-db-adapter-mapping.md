# ML 타입 → BE 가격 스키마 적재 어댑터 매핑 (SCRUM-65 ML 몫)

> **상태: 매핑 계약(작업 결정 반영).** BE가 SCRUM-65로 작성 중인 가격 스키마에 현재 ML 타입을 어떻게 옮길지 적습니다.
> 2026-12-01 사용자가 승인한 작업 결정(9.1, W1~W4)을 반영했으며, 작업 결정은 팀 검토·구현에 따라 바뀔 수 있습니다. 그 밖에
> 정해지지 않은 것은 "미결"로 남기고 결정 주체를 적습니다(9.3). 결정 상태의 대조는 [price-data-contract.md](price-data-contract.md)(SCRUM-66)를
> 따르며 이 문서는 그 범위를 바꾸지 않습니다.
>
> - 작성 2026-12-01 KST · Claude Code. 기반 ML commit `8dfaa88`(`feat/SCRUM-65-price-io-contract`).
> - BE 기준: BE 저장소 `docs/db/price.md`와 Flyway 마이그레이션 `src/main/resources/db/migration/V202612011700__create_price.sql`
>   (버전 `202612011700`). BE 작업이 진행 중이므로 특정 리비전에 고정하지 않습니다. 적재기를 구현할 때 그 시점의 두 파일과 다시 대조하고,
>   BE 문서의 미결 번호(#n)는 대조 시점의 번호로 읽습니다.
> - 이 작업에서 한 일: 문서만 작성. DB 연결 0, 쓰기 0, KAMIS 호출 0, 코드 변경 0.
> - 2026-12-02 SCRUM-40 개정(문서만): 같은 관측 판단에서 `collection_ref`를 뺐습니다(5.3). 근거는 Notion `SCRUM-40 · collection_ref 발급과 실측 정정 경계`에서
>   경민님이 채택한 방향이며 그 항목 상태는 `논의 중`, BE·ML 공동 확인 전입니다 — **팀 합의가 아닙니다.** 현재 ML 구현 증거와 이 방향은 5.5에서 구분합니다.
>   이 개정은 BE 로컬 git 커밋 `569ecf51065f4cff81a415b3156070b9bfdc4400`(`docs/db/price.md` §5.4·§5.5·§8 #18·#20)과 대조했고(5.5), 운영 적재기는 구현하지 않았습니다.
>
> **구현 현황 (2026-12-23 기준):** 이 문서는 ML이 DB에 쓰는 어댑터를 가정하고 쓴 매핑이지만, 실제 적재는 **BE 일회성 적재기**(`com.agrihungry.price.load`)가 ML 산출물을 읽어 합니다.
> ML 코드에는 여전히 DB 쓰기·어댑터가 없고(DB 접근은 `check-db-config --connect`의 `SELECT VERSION()`뿐) 아래 "ML 계정·ML이 보장·ML이 중단" 서술은 **적재기 설계 때의 계약 방향**입니다.
> - 실측: ML은 `kamis-daily`로 고정 표본(`market_rows.csv`·`manifest.json`)을 만들고, BE 적재기가 시장 행에서 지역 대표 중앙값을 계산해 `price_daily_actual`에 씁니다. 서비스 `calc_rule_version` 이름은 `REGION_MEDIAN_V1`(BE 문서)입니다.
>   `COLLECTION_FAILED`를 만드는 곳은 ML·BE 어느 쪽에도 없습니다. 0 이하 시장 가격은 ML이 수집·정규화에서 격리해 표본에 넣지 않습니다(3.1, SCRUM-126).
> - 예측: ML `service-forecast`(SCRUM-116)가 `forecast_artifact.json`과 v2 머리 `forecast-batch.json`을 만들고(6.1), BE 적재기가 검증 후 `price_prediction_*`에 씁니다. 서비스는 14지역·12품목·166조합(`service-actual-v3`)입니다.
> - 운영 일일 배치는 오전 10시(KST)에 시작합니다. 근거: [BE 가격 조회 API 8절](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/price/price-read-api.md),
>   [BE 적재 경로](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-72-be-batch-load.md), [예측 산출물 계약](service-forecast-contract.md), [수집 이미지](scrum80-collector-image.md).
> - 시장 관측일 컬럼: `price_source_market.first_observed_date`·`last_observed_date`는 2026-12-23 BE 마이그레이션 `V202612231000__drop_price_source_market_observed_dates.sql`로 삭제됐습니다. 본문의 시장 관측일 서술은 삭제를 반영해 고쳤습니다(2.3).
> - 아래 `파일:줄` 인용은 작성 시점(`8dfaa88`)의 줄 번호이며 이후 코드 변경으로 어긋난 곳이 있습니다(고친 곳은 최신 줄). 함수 이름을 기준으로 읽으십시오.

## 0. 코드를 만들지 않은 이유

어댑터(매핑·검증 함수)는 **호출할 정상 진입점이 없어서** 만들지 않았습니다(2026-12-01 기준). 2026-12-23 기준으로도 ML에는 어댑터가 없습니다. 적재는 BE 적재기가 ML 산출물 파일을 읽어 하기 때문입니다(위 구현 현황).

| 후보 입력 | 현재 생산자 | 서비스 행을 만드는가 |
| --- | --- | --- |
| `DailyAggregate` (`preprocessing/region_daily.py`) | `baseline-compare`(오프라인 실험) 경로에서만 사용: `models/backtest.py`가 `aggregate`를 호출하고 `models/baselines.py`·`experiment_cli.py`는 타입·오류만 가져옴 | 아니오. 규칙 이름도 `REGION_MEDIAN_V1_PROVISIONAL`(실험용) |
| 예측값 | (2026-12-01) `backtest.run_backtest` 안의 `dict[str, float \| None]`(사후 검증용 hindcast). 이후 `service-forecast`가 서비스 예측 산출물을 만듦(6.1) | 2026-12-01: 아니오. 배치·모델 버전 개념 없음 |
| 시장 식별 | `kamis_quality.build_row` → `market_rows.csv` | 파일 산출만, DB 대상 없음 |

호출자 없는 매핑 모듈은 검증되지 않는 죽은 코드가 되므로, 적재기(`local-db-integration.md` 4-4·4-5)를 만들 때 이 문서를 근거로
함께 구현하기로 했습니다(실제 적재기는 BE에 구현됐고 ML 쪽 어댑터는 만들지 않았습니다). 아래 "어댑터 검증"은 그때 넣을 **중단(오류) 조건**입니다. 실측 값은 자르거나 반올림하거나 추정해 채우지 않으며,
예측값만 W3의 정해진 규칙(HALF_UP, 소수 넷째 자리)으로 양자화합니다.

## 1. 카탈로그 조회 (ML은 SELECT만, W1)

ML 계정은 `price_region`·`price_item`에 SELECT만 갖습니다(W1). 어댑터는 코드 → ID로 **조회만** 하고 없으면 멈춥니다.

| ML 값 | BE 컬럼 | 비고·어댑터 검증 |
| --- | --- | --- |
| `SeriesKey.country_code` (= 요청 `p_countrycode`) | `price_region.source_region_code` → `id` | 행 없음 → 중단(`REGION_NOT_IN_CATALOG`) |
| `SeriesKey.category_code` | `price_item.category_code` | KAMIS 부류 |
| `SeriesKey.item_code` | `price_item.product_code` | 이름만 다름(ML `item` = BE `product`) |
| `SeriesKey.kind_code` | `price_item.variety_code` | 이름만 다름(KAMIS `kind` = 품종) |
| `SeriesKey.rank_code` | `price_item.grade_code` | 이름만 다름(KAMIS `rank` = 등급) |
| `SeriesKey.unit` | `price_item.unit` | 정보조사 단위 문자열. 집계에 들어가는 행은 `unit_status=MATCH`(catalog 단위와 정확히 같음)라 원문 그대로 |
| `SeriesKey.item_key` (`cabbage` 등) | 없음 | ML 표본 카탈로그 키. 쓰지 않고 조회에도 쓰지 않음 |
| 요청 `p_convert_kg_yn=N` | 없음(전제) | BE는 N 전제. `Y` 계열을 적재하려 하면 중단 |

- 5개 키 조합의 `price_item` 행이 없으면 중단(`ITEM_NOT_IN_CATALOG`). 문자열 비교는 `utf8mb4_0900_as_cs`(대소문자·끝 공백 구분)이므로 정규화하지 않은 값으로 조회합니다.
- **단위 변경(W1):** 원천 단위가 catalog 단위와 다르면 ML은 그 행을 격리하고(`kamis_quality.build_row`·`disposition`, `QUARANTINE_UNIT_MISMATCH`)
  집계·적재하지 않습니다. 바뀐 단위는 **BE 카탈로그 관리자가 승인해 별도 `itemId`(새 `price_item` 행)로 등록**하며, 기존 행의 단위는 고치지 않습니다.
  등록 뒤에는 그 단위가 catalog 단위가 되는 ML 표본 카탈로그 갱신을 거쳐 새 item으로 적재됩니다(ML 카탈로그 갱신 절차는 적응 작업, 9.2).
- `active=false`인 지역·품목에 실측·예측을 써도 되는지는 **미결 A1**(9.3).

## 2. 원천 시장 `price_source_market`

### 2.1 값 매핑

| ML (`MarketId`, `market_rows.csv`) | BE | 변환 |
| --- | --- | --- |
| `code_status = OFFICIAL_TABLE` + `code` = 비어 있지 않은 공식 코드(7자리) | `market_code_status = CONFIRMED` + `market_code` = 같은 코드(NOT NULL·비어 있지 않음) | 상태 어휘만 변환(9.2 M1), 코드는 그대로 |
| `code_status = UNKNOWN` + `code = ""` | `market_code_status = UNKNOWN` + `market_code = NULL` | 상태는 같음, 빈 문자열 `""` → SQL `NULL` |
| `OFFICIAL_TABLE` + `code = ""` | (대응 없음 — BE CHECK 위반) | 생산자는 만들지 않지만 `region_daily._market`이 막지 않으므로 어댑터가 중단(`CONFIRMED_WITHOUT_CODE`) |
| `UNKNOWN` + 비어 있지 않은 `code` | (대응 없음) | `region_daily._market`이 이미 `UNKNOWN_MARKET_WITH_CODE`로 거부 |
| `name` (= 응답 `marketname` 원문, `_src_str`로 그대로 보존) | `source_market_name` | 원문 그대로. 트림·정규화 없음. 100자 초과면 중단(자르지 않음) |
| 지역 = `SeriesKey.country_code` | `region_id` | 1장 조회 결과 |

ML 생산자(`kamis_quality.build_row`, `kamis_quality.py:202-204`)는 공식 코드표(`config/kamis_sample_catalog.json`)의 같은 지역 시장
목록에서 응답 `marketname`과 **이름이 정확히 같은** 시장을 찾고(`kamis_catalog.Region.market_code_for`), 찾은 코드가 비어 있지 않으면
`OFFICIAL_TABLE`, 비어 있으면(못 찾으면) 코드 `""` + `UNKNOWN`을 붙입니다. 카탈로그 시장코드는 로드 때 `^\d{7}$`로 검증되므로
(`kamis_catalog.py:42`) 생산자가 내는 `OFFICIAL_TABLE` 코드는 항상 7자리입니다. BE의 "지역코드 + 시장명으로 확인한 시장코드"와 같은
판정이므로 상태 어휘 변환과 `UNKNOWN`의 `""` → `NULL` 변환만 필요합니다.

### 2.2 식별·쓰기 규칙

1. `CONFIRMED`: `(region_id, market_code)`로 SELECT.
   - 없음 → INSERT(`created_at`, `updated_at` 채움).
   - 있음 + `source_market_name`이 응답 원문과 **바이트 단위로 같음** → 무변경(갱신하던 관측일 컬럼은 삭제, 2.3).
   - 있음 + 이름 다름 → **적재 중단, 검토 대상 보고**(이름 덮어쓰기 금지). 이 중단은 ML 제안이며, BE 스키마는 "병합·식별 컬럼 변경 없음"까지만 강제합니다.
2. `UNKNOWN`: `(region_id, unknown_market_name = 원문)`으로 SELECT, 없으면 INSERT. `unknown_market_name`은 생성 컬럼이라 쓰지 않습니다.
3. 같은 지역·같은 이름의 `UNKNOWN`·`CONFIRMED` 행을 합치거나 서로 옮기지 않습니다. 기존 행의 식별 컬럼은 UPDATE하지 않습니다(BE §7의 컬럼 단위 권한 제안과 일치).

**현재 코드와의 상호작용:** ML은 코드를 이름 일치로만 얻으므로, 원천이 시장 이름을 바꾸면 그 응답은 기존 `CONFIRMED` 코드로
매핑되지 않고 **새 `UNKNOWN` 행**이 됩니다. 1번의 "이름 다름 → 중단"은 응답이 아니라 **ML 카탈로그의 시장명이 바뀐 경우**에만 일어납니다.
병합 금지와는 맞으며, 그 사실을 남길 검토 기록 절차는 미결입니다(9.3).

### 2.3 관측일 (컬럼 삭제로 해당 없음)

- **2026-12-23:** BE 마이그레이션 `V202612231000__drop_price_source_market_observed_dates.sql`가 `price_source_market`의 `first_observed_date`·`last_observed_date`를 삭제했습니다(두 컬럼을 채우는 코드가 없었습니다). BE 적재기는 시장 행을 시장 코드·이름과 시각 컬럼만으로 넣습니다.
- 이 절에 있던 갱신 규칙 제안(LEAST/GREATEST)과 `-`(DASH) 행 포함 여부(A2)는 대상 컬럼이 없어 해당 없음입니다. 시장별 관측일이 필요해지면 다시 설계합니다.

## 3. 지역 대표 실측 `price_daily_actual` (+ `_market`)

### 3.1 값 매핑 (`DailyAggregate` 한 개 → 실측 행 한 개)

| `DailyAggregate` | BE `price_daily_actual` | 변환·어댑터 검증 |
| --- | --- | --- |
| `key` | `region_id`, `item_id` | 1장 |
| `obs_date` | `price_date` | 원천 조사일 KST 그대로 |
| `status = TRADED` | `status = 'TRADED'` | 1:1 |
| `status = MISSING` | `status = 'MISSING'` | 1:1. ML도 "그날 원천 행이 있는 시장이 모두 `-`"일 때만 MISSING |
| (생산자 없음) | `status = 'COLLECTION_FAILED'` | 9.2 M5 |
| 원천 행 없는 날 | **행 없음** | ML도 행을 만들지 않음. 어댑터가 달력을 채우지 않음 |
| `price: Fraction \| None` | `price DECIMAL(14,4)` | 3.2 |
| `valid_market_count` | `valid_market_count` | 같음. `len(markets)`와 같아야 함(아니면 중단) |
| `dash_count` | `missing_market_count` | 이름만 다름 |
| `unknown_valid_count` | 없음 | 쓰지 않음(`_market` 링크 + 시장 상태 조인으로 재구성 가능) |
| `markets` (VALID 시장, 정렬) | `price_daily_actual_market` 행들 | 시장마다 2장 규칙으로 얻은 `source_market_id` + 같은 `region_id`. MISSING은 링크 0행 |
| `RULE_VERSION` 상수 | `calc_rule_version` | `REGION_MEDIAN_V1_PROVISIONAL`은 실험용이라 서비스 적재에 쓰지 않음. 서비스 이름은 BE 문서가 `REGION_MEDIAN_V1`로 정함(2026-12-05, 적재 실행 설정) |
| (없음) | `collection_ref` | 현재 생산자 없음(9.2 M5). `TRADED`/`MISSING`은 `NULL`. 이 컬럼 값은 같은 관측 판단(5.3)에 쓰이지 않음 |
| (없음) | `created_at`, `updated_at` | 4장 |

BE CHECK와의 정합(현재 코드로 이미 성립): `TRADED` → `price > 0`, `valid_market_count ≥ 1`;
`MISSING` → `price NULL`, `valid=0`, `dash_count ≥ 1`(그날 셀이 비어 있지 않음). 어댑터는 그래도 쓰기 전 같은 조건을 확인하고 어긋나면 중단합니다.

분류와 집계는 다릅니다. 분류 함수 `parse_price`는 `"0"`·`"1,234.5"`도 `VALID`로 받습니다(`kamis_quality.py:83-96`). 집계 `region_daily`가 `VALID` 행 중 정수가 아닌 값은 `VALID_WITHOUT_INTEGER_PRICE`, 0 이하는 `NONPOSITIVE_PRICE`로 **실행 전체를 중단**합니다(`region_daily.py:163-169`, 격리 아님). 그래서 0·소수 가격은 `TRADED`로 가지 않습니다(근거: `scrum66-team-contract-review.md` F3).
**2026-12-23 정정(SCRUM-126, ML PR #43, [`0699fdc`](https://github.com/AgriHungry/agrihungry-ml/commit/0699fdc)):** 정규화 `build_row`는 MARKET 행의 가격이 0이거나 음수이면 `parse_price` 결과를 덮어써 `price_status=NONPOSITIVE`, 처분 `QUARANTINE_NONPOSITIVE_PRICE`(`price_krw` 빈값)로 **격리**합니다. 이 행은 `market_rows.csv`에서도 빠져 고정 표본·집계·적재 입력에 들어가지 않고(원본은 `rows.csv`·`quarantine.csv`에 남고 manifest가 셈) 0원이 유효 관측으로 적재되지 않습니다. 소수 가격(`"1,234.5"`)은 이전처럼 `VALID`로 분류되고 집계가 중단합니다. 위 집계의 `NONPOSITIVE_PRICE` 중단은 방어선으로 남아 있습니다.

### 3.2 정밀도 (실측은 정확한 값만)

- 현재 규칙의 중앙값은 정수 가격들의 중앙값이라 분모가 1 또는 2입니다 → 항상 소수 첫째 자리 이하로 정확하며 `DECIMAL(14,4)`에 손실 없이 들어갑니다(BE 테스트의 `2985.5`).
- MySQL은 `DECIMAL`의 넘치는 소수 자릿수를 오류 없이 반올림하므로 스키마가 정확성을 강제하지 못합니다. 그래서 쓰는 쪽(ML)이
  **정확성을 먼저 확인**합니다: `s = p * 10**4`가 정수가 아니면 중단(`PRICE_EXCEEDS_SCALE`), 절댓값이 `9999999999.9999`를 넘으면
  중단(`PRICE_OUT_OF_RANGE`), 통과하면 `Decimal(int(s)).scaleb(-4)`. 드라이버에는 `float`이 아닌 `Decimal`로 넘깁니다.
- 실측에는 W3의 양자화를 적용하지 않습니다(W3은 예측값 전용).
- 표시용 HALF_UP 정수는 저장하지 않습니다(API 계층). `backtest._round_krw`(Python `round`, 은행가 반올림)는 실험 보고용이며 적재에 쓰지 않습니다.

### 3.3 ID 확보

`_market` 링크는 실측 행의 `id`가 필요합니다. 업서트 뒤 같은 트랜잭션에서 유일 키 `(region_id, item_id, price_date)`로 `id`를 SELECT합니다
(`ON DUPLICATE KEY UPDATE id = LAST_INSERT_ID(id)` 방식도 가능, 구현 때 선택).

## 4. 시각

- `created_at`·`updated_at`·`generated_at`은 DEFAULT가 없어 ML이 채웁니다. 값 = **KST 벽시계**의 naive `datetime`(마이크로초).
  호스트 타임존과 무관하게 `ZoneInfo("Asia/Seoul")`로 만든 뒤 tzinfo를 뗍니다. `DATETIME`은 세션 `time_zone`의 영향을 받지 않습니다.
- (2026-12-01) 당시 ML에는 이 시계 함수가 없었습니다. 현재 `service-forecast`는 `generated_at`을 KST 벽시계(offset 없음, `YYYY-MM-DDTHH:MM:SS`)로 쓰고 `kamis-daily`는 고정 오프셋 UTC+9로 KST 날짜를 정합니다.
  DB의 `created_at`·`updated_at`은 BE 적재기가 KST 시계(`PriceLoadConfiguration.kst`)로 채웁니다.

## 5. 트랜잭션·멱등성 경계 (실측, W2)

### 5.1 시작 전

1. 스키마 가드: `flyway_schema_history`에서 `version`이 `202612011700` 이상이고 `success=1`인지 확인, 아니면 쓰지 않고 종료
   (`local-db-integration.md` 4-4).
2. 입력 전체를 메모리에서 1·2·3장 검증 → 하나라도 실패하면 **DB에 아무것도 쓰지 않고** 종료.

### 5.2 한 트랜잭션의 범위

**적재 단위(예: 한 시리즈 = 지역·item의 날짜 구간) 하나 = 트랜잭션 하나**(단위 크기는 구현 때 행 수를 보고 정함). 그 안에서 순서대로:

1. 그 단위에 나오는 시장 등록(2장).
2. 날짜마다 5.3 규칙에 따라 `price_daily_actual` INSERT/UPDATE/무변경 → `id` 확보 → `_market` 링크 INSERT(정정이면 교체, 5.4).
3. 커밋. 어느 단계든 실패하면 롤백(실측 행과 링크가 따로 남지 않음 — 행 수 = `valid_market_count`는 CHECK로 표현할 수 없어 같은 트랜잭션에서 ML이 보장).

(2026-12-01 가정) 현재 범위에서 동시 적재기는 없다고 가정합니다. 2026-12-23 기준 일일 배치(오전 10시 KST)가 있으며 같은 날 중복·동시 실행을 피하는 잠금은 호출 스크립트 몫입니다([수집 이미지 4장](scrum80-collector-image.md)).

### 5.3 재실행 규칙 (같은 키 `(region_id, item_id, price_date)`, W2)

**내용 비교 값**(같은 관측인지 판단하는 값) = `status`, `price`, `valid_market_count`, `missing_market_count`, `calc_rule_version`, 사용 시장 집합(링크의 `source_market_id` 집합).
`collection_ref`는 **여기에 넣지 않습니다**(SCRUM-40 방향, 5.5). 이 판단은 실행 식별자의 값·존재 여부(`NULL` 포함)에 의존하지 않습니다.

| 기존 → 새 값 | 동작 |
| --- | --- |
| 없음 → 무엇이든 | INSERT + 링크 INSERT |
| `TRADED`/`MISSING`과 내용 비교 값이 모두 같음(**`collection_ref`가 같든 다르든·`NULL`이든**) | **무변경(no-op).** UPDATE·링크 변경 0행, `updated_at`도 그대로, 기존 `collection_ref`(`NULL` 포함)도 그대로 둔다(행 보존). 새 실행 식별자는 **수집 이력에만** 남고 DB 행에는 쓰지 않는다(5.5). 단순 `ON DUPLICATE KEY UPDATE updated_at=…`는 이를 깨므로 기존 값과 비교한 뒤 바뀔 때만 쓴다 |
| `COLLECTION_FAILED` → `TRADED`/`MISSING` | **허용.** 실측 행 UPDATE + 새 링크 INSERT(실패 행은 링크 0행). 이때 `collection_ref` 컬럼에 저장할 값(실패 때 값 유지·새 식별자·`NULL`)은 **미결**(A10·A11; BE §5.4·#20도 정하지 않음, 5.5) |
| `COLLECTION_FAILED` → `COLLECTION_FAILED`(다른 `collection_ref`의 실패가 다시 옴) | **정하지 않음**(A11, BE #18). 위 "같은 값 → 무변경" 행은 `TRADED`/`MISSING` 기존 행에만 적용하며 실패 행에 확장하지 않는다(BE §5.4도 같은 범위). `collection_ref` 갱신 여부·`updated_at` 처리는 미결이며 이 문서가 값을 정하지 않는다(5.5) |
| `TRADED`/`MISSING` → `COLLECTION_FAILED` | **덮어쓰지 않음.** 기존 행 유지(`updated_at`·`collection_ref` 포함), 실패는 수집 이력(manifest·checkpoint 계열 아티팩트)에만 남음 |
| `TRADED`/`MISSING`의 **내용 비교 값**(상태·가격·시장 수·시장 집합·규칙 버전)이 바뀜(재수집 결과 차이·규칙 개정) | **승인된 정정으로만**(5.4). 승인 없이 들어오면 쓰지 않고 중단·보고(`UNAPPROVED_ACTUAL_CHANGE`). `collection_ref`만 다른 재수집은 여기에 해당하지 않음(위 no-op 행) |
| 기존 행이 이번 입력에 없음 | 손대지 않음(ML에 실측 행 DELETE 권한 없음) |

### 5.4 승인된 정정 (W2)

1. **먼저 감사 가능한 수집 아티팩트에 기록**합니다: 키, 정정 전 값(상태·가격·시장 수·`calc_rule_version`·`collection_ref`·사용 시장 집합),
   정정 후 같은 항목, 규칙 개정(이전·새 `calc_rule_version`), 근거(원천 아티팩트·manifest 식별자·체크섬, 승인 참조).
   **`collection_ref`는 5.3 비교 값에서는 빠졌지만 이 감사 기록의 전·후 값에는 여전히 필요합니다** — 정정 전 행의 근거(`NULL` 포함)와 정정 뒤 값을 남겨야 하고,
   근거 항목에는 이번 정정을 낳은 수집 실행의 식별자가 들어갑니다(형식·발급은 A10). 정정 뒤 행의 `collection_ref` 컬럼 값은 A10·A11 전까지 정하지 않습니다.
   `collection_ref`만 다른 재수집은 정정이 아니므로 이 기록 대상이 아닙니다(수집 이력에만 남음, 5.5).
   기존 수집 아티팩트 규칙대로 배타 생성(덮어쓰기 없음) + 체크섬으로 쓰고, 디스크에 확정(flush·fsync)된 뒤에만 DB 단계로 갑니다.
2. **한 트랜잭션에서 원자적으로 교체**: `price_daily_actual` 행을 같은 `id`로 UPDATE → 그 실측의 기존 `price_daily_actual_market` 행 DELETE →
   새 시장 집합 INSERT → 커밋. 실패하면 롤백되어 정정 전 상태가 그대로 남습니다.
3. 커밋 실패 뒤 재실행은 5.3에 따라 DB 값이 정정 후 값과 같으면 무변경, 다르면 같은 정정 기록으로 다시 시도합니다. DB는 최종 값만 갖고,
   정정 이력은 아티팩트에 남습니다(DB에 이력 테이블 없음).

**ML DELETE 권한은 `price_daily_actual_market`에만** 있습니다(W2). 실측·시장·예측 테이블에는 DELETE가 없습니다.

### 5.5 수집 실행 식별자와 수집 이력 (SCRUM-40, 방향 — 미확정)

**명세 방향(Notion 채택, `논의 중`, 공동 확인 전):** 같은 키의 재수집이 가격·상태·사용 시장·산출 규칙은 같고 `collection_ref`만 다르면 실측 행을 유지하고
수집 이력만 기록합니다. 그래서 새 실행 식별자는 **수집 이력(감사 가능한 수집 아티팩트)에만** 남고, 기존 `TRADED`/`MISSING` 행과 `updated_at`은 보존됩니다(5.3).
BE 로컬 git 커밋 `569ecf5`(BE `docs/db/price.md` §5.4·§5.5·§8 #18·#20)가 같은 방향을 적었고, 그 문서도 팀 합의가 아니라고 적습니다. 두 문서가 같은 내용으로 읽히는 범위는 다음과 같습니다.

- 기존 `TRADED`/`MISSING` 행에서 `collection_ref`만 다르면(`NULL` 포함) 무변경이며 `updated_at`·기존 `collection_ref`를 그대로 두고, 새 식별자는 수집 이력에만 남깁니다(BE §5.4 표 둘째 행, 이 문서 5.3).
- 이 무변경 규칙은 기존 `COLLECTION_FAILED` 행에 확장하지 않으며, 반복 실패(BE #18, A11)와 실패 뒤 유효 값 복구 때 행에 저장할 `collection_ref`(BE #5·#20, A10·A11)는 두 문서 모두 정하지 않습니다.
- 정정은 `collection_ref`만 바꾸는 재수집을 포함하지 않으며, 정정 감사 기록에는 정정 전·후 `collection_ref`(`NULL` 포함)를 남깁니다(5.4; BE §5.5 필드 표는 `before`/`after`를 "비교 값 전체"로 적고 BE §9 주석이 `collection_ref` 포함 불변을 적음).

"행의 `collection_ref`"는 BE 컬럼(근거 식별자)이고 "수집 이력"은 DB 밖 아티팩트의 기록이라 서로 다른 것입니다.

**현재 ML 구현 증거(방향과 구분):** ML 코드에는 적재기가 없고 `collection_ref`·`COLLECTION_FAILED`를 만들거나 비교하는 코드가 없습니다(9.2 M5;
이 저장소에서 이 이름들은 문서에만 나옵니다). 단일 실행 ID는 `DailyAggregate`에 없고 manifest·`checkpoint.json`은 시도 단위 파일입니다. 따라서 이 절의 동작은 모두
**적재기를 만들 때 따를 계약 방향**이며 구현·검증된 동작이 아닙니다.

**열린 항목(추정하지 않음)** — 아래는 이 문서가 정하지 않으며 값·예시도 만들지 않습니다.

- 식별자 **발급**: 누가·언제 발급하는지(Notion 권장안은 "ML 수집기가 수집 실행별 불변 manifest 식별자를 발급해 원본 체크섬과 연결"이지만 확정 아님)와 **형식**(A10).
- **수집 이력 저장 위치·키**: 기존 수집 아티팩트 계열 어디에 어떤 키로 남기는지, 기존 manifest·`checkpoint.json`이 그대로 그 이력인지(A10).
- 기존 `NULL` 행에 나중에 첫 식별자를 채울지(지금은 채우지 않음 — 5.3은 기존 `collection_ref`를 그대로 둠)와 `COLLECTION_FAILED` → `TRADED`/`MISSING` 때 컬럼 값(A10·A11).
- **정정 승인 담당·절차**(A11): 5.4는 승인된 정정의 기록·적용 방식만 정합니다.
- **기존 `COLLECTION_FAILED` 행의 반복 실패**: 다른 식별자의 실패가 다시 올 때 갱신 여부·`updated_at` 처리(A11, BE #18).
- `collectedAt`의 출처(BE API 몫, DB에 근거 컬럼 없음; BE #20).

**BE 문서 대조 결과:** BE `price.md` 569ecf5 §5.4는 "변경 0행" 규칙을 기존 `TRADED`/`MISSING` 행에만 적용하고 기존 `COLLECTION_FAILED` 행의 반복 실패는 #18로 분리하며,
`COLLECTION_FAILED` → `TRADED`/`MISSING` 때 저장할 `collection_ref`는 미결(#5·#20)로 적습니다. 이 문서의 5.3과 같은 범위이므로 별도로 좁혀 읽을 부분이 없습니다.

## 6. 예측 `price_prediction_batch` / `_result`

### 6.1 값 매핑 (2026-12-01 작성 시점에는 ML에 대응 타입이 없었음)

> 2026-12-23 정정: SCRUM-116 이후 `service-forecast`가 서비스 예측 산출물을 만듭니다. 아래 표는 작성 시점 값이고 이 정정이 최신입니다.
> `batch_key` = `<model_version>-<yyyymmdd(기준일)>`(A6), `model_version` = 모델 이름(M6), `prediction_interval` = `D1_D7_D14_D28`(M7), `generated_at` = KST 벽시계 문자열,
> `lower_bound`·`upper_bound` = 10·90% 분위수(모델이 구간을 내면 둘 다 값, 아니면 둘 다 `null`), 예측점 = h 1·7·14·28일. 근거: [예측 산출물 계약 5.1](service-forecast-contract.md),
> `models/service_forecast.py`의 `build_header`. 6.2의 변환·검사는 ML이 아니라 BE 적재기(`ForecastArtifact`)가 DB 쓰기 전에 수행합니다(ML의 내보내기 전 검사와 별개).

| ML 근원 | BE | 상태 |
| --- | --- | --- |
| 없음 | `batch_key` | ML 발급, 형식 **미결 A6**. 재시도 때 같은 키를 다시 쓰는 것이 유일 키의 목적 |
| `Task.base` | `base_date` | 같은 뜻(예측 기준일 KST) |
| `Forecaster.name` (`persistence` 등) | `model_version` | **이름은 버전이 아님.** 발급 규칙 미결(9.3 M6) |
| 없음 | `status` | `RUNNING → SUCCEEDED/FAILED` |
| 없음 | `generated_at` | 결과 생성 완료 시각(4장). `SUCCEEDED`면 필수 |
| `Task.key` | `item_id`, `region_id` | 1장 |
| `Task.target` | `target_date` | 같은 뜻 |
| `Task.horizon`(일 수: 1·7·14·28) | `prediction_interval` | **뜻이 다를 수 있음**(9.3 M7) |
| `predict(...) -> float \| None` | `predicted_price` | `None` → 행을 만들지 않음("미생성"). 값 → 6.2 변환(양수·범위 검사, 실패 시 배치 전체 실패) |
| 없음 | `lower_bound`, `upper_bound` | 검증되지 않은 구간은 **`NULL`**. 값을 공급하면 `predicted`와 같은 6.2 변환·양수 검사(양자화 전후)와 순서 검사 |
| `Task.cutoff`(= 기준일 − lag, 실험 가정) | 없음 | 정보 마감 시점 저장 안 함(9.3) |

`backtest`의 예측은 **사후 검증(hindcast)** 이므로 서비스 예측 배치로 적재하지 않습니다. (2026-12-01) 서비스 예측 생산자는 아직 없었습니다. (2026-12-23) 현재 서비스 예측 생산자는 `service-forecast`입니다.

### 6.2 예측값 정밀도 변환 (W3)

**공급된 값**은 `predicted`와 `None`이 아닌 `lower`·`upper`입니다. `predicted`가 `None`이면 예측 없음(결과 행을 만들지 않음, "미생성"),
`lower`·`upper`가 `None`이면 그 컬럼은 `NULL`입니다(검증 전 구간). `None`은 오류가 아닙니다. 공급된 값마다 순서대로:

1. **원값 검사:** 실수(`int`·`float`, `bool` 제외)이고 유한해야 함(그 밖의 타입·NaN·±∞ → `PREDICTION_NOT_FINITE`).
   **양수여야 함 — `predicted`뿐 아니라 공급된 `lower`·`upper` 모두**(0·음수 → `PREDICTION_NONPOSITIVE`).
   구간이 공급되면 `lower ≤ predicted ≤ upper`(원값 기준, 위반 → `PREDICTION_BOUNDS_INVALID`).
2. **변환:** `d = Decimal(str(value))`. `Decimal(value)`(float 직접 변환)를 쓰지 않습니다 — `Decimal(0.1)`은
   `0.1000000000000000055511151231257827021181583404541015625`가 되지만 `str(0.1)`은 `'0.1'`이므로, 판정이 출력되는 값(최단 왕복 표기)을 따릅니다.
3. **범위 검사(양자화 전):** `d >= Decimal("9999999999.99995")`이면 HALF_UP 결과가 `DECIMAL(14,4)` 최대 `9999999999.9999`를 넘으므로
   **양자화하지 않고** `PREDICTION_OUT_OF_RANGE`. 큰 유한값(예: `1e30`)을 그대로 양자화하면 결과 자릿수가 `decimal` 컨텍스트 정밀도(기본 28)를 넘어
   `InvalidOperation`이 나므로 이 검사가 먼저 와야 합니다. 방어적으로, 양자화에서 `InvalidOperation`이 나면 역시 `PREDICTION_OUT_OF_RANGE`로 처리합니다.
   (1번에서 양수가 보장되므로 하한 쪽 범위는 따로 볼 필요가 없습니다.)
4. **양자화:** `d.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)`(소수 넷째 자리). 3번을 통과한 값은 정수부 10자리 이하라 계수가 14자리를 넘지 않습니다.
5. **양자화 뒤 검사:** **공급된 모든 값이 여전히 양수**여야 함(`0.0000`으로 반올림 → `PREDICTION_ROUNDS_NONPOSITIVE`).
   구간이 공급되면 양자화 뒤에도 `lower ≤ predicted ≤ upper`(HALF_UP은 단조라 원값 순서가 유지되지만 BE CHECK 대상이므로 다시 확인,
   위반 → `PREDICTION_BOUNDS_INVALID`). 저장 값은 BE CHECK(구간 순서, 양수 구간)를 그대로 만족해야 합니다.
6. **배치 전체 실패:** 공급된 값 하나라도 위 검사에 걸리면(형식 오류 값) 그 행만 건너뛰지 않고 **배치 전체를 실패**시킵니다 — 6.3 T2를
   롤백하고 배치는 `SUCCEEDED`가 되지 않으며 `FAILED`로 기록합니다. `None`(예측 없음·검증 전 구간)은 이 규칙의 대상이 아닙니다.

경계 예(값은 모두 15자리 이하 십진수라 `str(float)`가 같은 표기를 돌려줌):

| 모델 출력 | `Decimal(str(x))` | 저장 값 / 결과 |
| --- | --- | --- |
| `3.0` | `3.0` | `3.0000` |
| `1234.56785` | `1234.56785` | `1234.5679` (HALF_UP) |
| `1234.56784` | `1234.56784` | `1234.5678` |
| `0.00005` | `0.00005` (`str` = `'5e-05'`) | `0.0001` (HALF_UP로 양수 유지) |
| `0.00004` | `0.00004` (`str` = `'4e-05'`) | 거부: `0.0000`으로 반올림(`PREDICTION_ROUNDS_NONPOSITIVE`) |
| `0.0`, `-12.5` | — | 거부: 원값이 양수 아님(`PREDICTION_NONPOSITIVE`) |
| `nan`, `inf` | — | 거부(`PREDICTION_NOT_FINITE`) |
| `9999999999.99994` | `9999999999.99994` | `9999999999.9999` |
| `9999999999.99995` | `9999999999.99995` | 거부: 양자화 전 범위 검사(`≥ 9999999999.99995`, HALF_UP이면 `10000000000.0000`)에서 `PREDICTION_OUT_OF_RANGE` |
| `1e30` | `1E+30` | 거부: 양자화 전 범위 검사에서 `PREDICTION_OUT_OF_RANGE`(그대로 양자화하면 `InvalidOperation`) |
| `predicted=None` | — | 예측 없음: 결과 행을 만들지 않음(오류 아님) |
| `predicted=100.0`, `lower=None`, `upper=None` | — | `predicted_price=100.0000`, `lower_bound`·`upper_bound` = `NULL`(검증 전 구간) |
| `predicted=100.0`, `lower=90.00004`, `upper=110.0` | — | `100.0000` / `90.0000` / `110.0000` |
| `predicted=100.0`, `lower=0.00004`, `upper=120.0` | `lower` → `0.00004` | **배치 실패:** 작은 양수 하한이 `0.0000`으로 반올림(`PREDICTION_ROUNDS_NONPOSITIVE`) |
| `predicted=100.0`, `lower=-5.0`, `upper=120.0` | — | **배치 실패:** 음수 하한(`PREDICTION_NONPOSITIVE`, 양자화 전) |
| `predicted=100.0`, `lower=101.0`, `upper=120.0` | — | **배치 실패:** 원값 순서 위반(`PREDICTION_BOUNDS_INVALID`) |

표의 "거부"·"배치 실패"는 모두 6번 규칙에 따라 해당 배치 전체를 실패시킵니다.

### 6.3 트랜잭션·멱등성

1. **T1**: `batch_key`로 SELECT. 없으면 `RUNNING`으로 INSERT하고 커밋. 있으면 **미결 A7**(제안: `SUCCEEDED`면 아무것도 하지 않고 성공 종료,
   `RUNNING`/`FAILED`면 중단·보고 — 결과는 INSERT 전용이라 부분 재개가 불가).
2. **T2**: 6.2를 모두 통과한 결과 전체 INSERT + 배치 `SUCCEEDED`·`generated_at` UPDATE를 **한 트랜잭션**으로 커밋. 그래서 `SUCCEEDED`인데
   결과가 일부만 있는 상태가 생기지 않습니다.
3. T2 실패(6.2 검사 실패 포함, 배치 전체 실패) → 롤백 후 별도 트랜잭션으로 `FAILED` UPDATE(가능할 때). 6.2 검사는 T2 전에 메모리에서 끝내 DB 쓰기 없이 실패시켜도 됩니다. 프로세스가 죽으면 `RUNNING`이 남으며, 오래된 `RUNNING` 처리는 **미결 A8**.
4. (제안) `SUCCEEDED` → 다른 상태로 되돌리지 않음(스키마가 강제하지 않음). 재생성·백필은 **새 `batch_key`**이며 이전 배치·결과는 지우거나 덮어쓰지 않습니다.
5. ML 권한: 결과 INSERT만, 배치 UPDATE는 `status`·`generated_at`·`updated_at`만.

### 6.4 최신 배치 선택 (W4)

서비스가 읽을 배치 = 조건에 맞는 **최신 적격 배치 한 건**: `status = 'SUCCEEDED'`이고 요청한 `item_id`·`region_id`·`prediction_interval`의
결과가 있는 배치 중 `base_date DESC, generated_at DESC, id DESC`의 첫 행. `RUNNING`·`FAILED`와 조건에 맞는 결과가 없는 배치는 제외합니다.
과거 기준일 재실행(백필)이 늦게 생성돼도 더 최근 기준일 배치를 이기지 못하고, 같은 기준일 안에서는 나중에 생성된 재생성이 이깁니다.
조회는 BE API 몫이며, ML은 6.3 T2로 `SUCCEEDED` 배치가 항상 완전한 결과를 갖도록 보장합니다.

## 7. BE 스키마에 대상이 없는 ML 산출

| ML 산출 | BE 스키마 | 영향 |
| --- | --- | --- |
| L0 원천 응답 + manifest(`data/raw`) | 없음(파일 보존이 결정 방향) | 해당 없음 |
| L1 시장 행(`market_rows.csv`, 가격 포함) | 없음(BE 미결: L1 저장 여부) | `local-db-integration.md` 4-5의 "L0 → L1 행 적재"는 대상 테이블이 없음. 시장 단위 가격은 DB에 남지 않고 `price_source_market`(식별)만 남음 |
| 수집 실행·시도 기록(manifest·`checkpoint.json`) | 없음, `collection_ref` 문자열만 | 9.2 M5. 새 실행 식별자의 수집 이력과 정정 기록(5.4)은 DB가 아닌 이 아티팩트 계열에 남음(5.5, 위치·키는 미결 A10) |
| `source_fetch` 등 초안 테이블 이름 | 없음 | `local-db-integration.md` 4-1의 초안 묶음은 BE 스키마와 다름(문서 갱신은 스키마 합의 뒤) |

## 8. 쓰기 전 어댑터 중단 조건 요약

`REGION_NOT_IN_CATALOG`, `ITEM_NOT_IN_CATALOG`, `CONVERT_KG_NOT_N`, `CONFIRMED_WITHOUT_CODE`, `MARKET_NAME_CHANGED_FOR_CODE`,
`VALUE_TOO_LONG`(시장명 100·코드 10·단위 20·규칙 버전 40·`collection_ref` 128·`batch_key`/`model_version` 64·간격 20자),
`MARKET_COUNT_MISMATCH`(`valid_market_count ≠ len(markets)`), `STATUS_SHAPE_INVALID`(3.1의 CHECK 조건), `PRICE_EXCEEDS_SCALE`,
`PRICE_OUT_OF_RANGE`, `UNAPPROVED_ACTUAL_CHANGE`, `PREDICTION_NOT_FINITE`, `PREDICTION_NONPOSITIVE`, `PREDICTION_ROUNDS_NONPOSITIVE`,
`PREDICTION_OUT_OF_RANGE`, `PREDICTION_BOUNDS_INVALID`, `SCHEMA_VERSION_TOO_OLD`. 이름은 구현 때 정하는 예시입니다.
`PREDICTION_*`은 `predicted`와 공급된 `lower`·`upper` 모두에 적용되며 걸리면 배치 전체가 실패합니다(6.2 6번).
실측은 **자르기·반올림·추정 없이 멈춤**, 예측은 6.2 규칙 외의 보정 없이 멈춤이 공통 원칙입니다.

## 9. 결정·적응 작업·미결

### 9.1 작업 결정 (2026-12-01 사용자 승인, 변경 가능)

| # | 결정 | 이 문서 반영 | 해소한 항목 |
| --- | --- | --- | --- |
| W1 | 바뀐 단위는 BE 카탈로그 관리자가 승인해 별도 `itemId`로 등록. ML은 불일치를 격리하고 카탈로그는 SELECT만 | 1장 | 이전 M8(새 item 행을 누가 넣는가), BE 미결 "새 `price_item` 행 등록 주체" |
| W2 | 같은 값 재실행은 무변경, `COLLECTION_FAILED` → 유효 값 허용, 나중 실패는 `TRADED`/`MISSING`을 덮지 않음. 승인된 정정은 전·후 값·규칙 개정·시장 집합·근거를 감사 가능한 수집 아티팩트에 확정 기록한 뒤 실측 + 링크를 원자적으로 교체. ML DELETE는 `price_daily_actual_market`에만 | 5.3·5.4 | 이전 A3(실패로 덮기), A4·BE 미결 "`_market` DELETE 권한", A5(`calc_rule_version` 변경 시 덮어쓰기 — 이력은 아티팩트에 보존), BE 재실행 방향의 "ML 확인 필요" |
| W3 | 예측값: 공급된 모든 금액(`predicted`와 `None`이 아닌 `lower`·`upper`)은 유한·양수, 구간 순서 유지. `Decimal(str(value))` 후 양자화 전 범위 검사(큰 값의 `InvalidOperation`도 범위 초과), HALF_UP 소수 넷째 자리, 양자화 뒤에도 모두 양수·순서 유지. 하나라도 어기면 배치 전체 실패. `None` 예측은 행 없음, 검증 전 구간은 `NULL` | 6.1·6.2 | 이전 M4·A9(예측 저장 정밀도·양자화), BE 미결 "예측값 저장 정밀도·양자화" |
| W4 | 최신 적격 배치 = `SUCCEEDED` + item·지역·간격 결과 있음, `base_date DESC, generated_at DESC, id DESC` | 6.4 | BE 미결 "최신 정상 배치 정렬" |

BE `price.md` 569ecf5 §0의 작업 결정 번호는 이 표와 다릅니다(BE W1 단위, W2 재실행, W3 정정, W4 링크 DELETE, W5 예측 변환, W6 저장 금액 양수, W7 최신 배치). 이 표의 W2는 BE W2~W4, W3은 BE W5·W6, W4는 BE W7에 해당합니다. 이 문서는 BE 문서를 수정하지 않습니다.

W2의 "같은 값"은 5.3이 2026-12-02 SCRUM-40 방향에 따라 `collection_ref`를 제외한 내용 비교 값으로 읽습니다. 이 방향은 W 결정이 아니라 Notion `논의 중` 항목(5.5)이며 W2 승인 범위를 넓히지 않습니다.

### 9.2 남은 적응 작업 (ML 구현, 정책 결정 불필요)

| # | 내용 | 근거 | 처리 |
| --- | --- | --- | --- |
| M1 | 시장 상태 표현 변환: ML은 코드 있음 = `OFFICIAL_TABLE` + 7자리 코드, 코드 없음 = `UNKNOWN` + `""`. BE는 `CONFIRMED` + NOT NULL·비어 있지 않은 코드, `UNKNOWN` + `NULL`. 즉 `OFFICIAL_TABLE`→`CONFIRMED`(코드 그대로), `UNKNOWN`의 `""`→`NULL` | `kamis_quality.py:203-204`, `region_daily.py:80-82`·`126-131` / SQL `ck_price_source_market_code_status` | 어댑터에서 변환(ML 파일 형식은 고정 표본 체크섬과 묶여 있어 바꾸지 않음) |
| M2 | `DailyAggregate`는 DASH 시장의 식별을 버림 → DASH만 있던 시장을 등록할 수 없음 | `region_daily.py:194`(`markets=tuple(sorted(valid))`) | 필요하면 적재기가 `market_rows.csv`도 입력으로 받음 |
| M5 | `COLLECTION_FAILED`·`collection_ref` 생산자 없음. ML 근거(manifest·checkpoint)는 시도 단위 파일이고 단일 실행 ID가 `DailyAggregate`에 없음 | `region_daily.py` 타입 | 형식 결정(A10) 전에는 `COLLECTION_FAILED`를 쓰지 않고, `TRADED`/`MISSING`의 `collection_ref`는 `NULL`. 식별자가 발급돼도 5.3 비교에는 쓰이지 않고 수집 이력(5.5)에만 남음 |
| — | 정정 아티팩트(5.4)의 파일 형식·위치, 확정 쓰기, 체크섬 | W2 | 기존 수집 아티팩트 규칙(배타 생성·체크섬) 재사용 |
| — | W1 뒤 ML 표본 카탈로그를 새 item 단위로 갱신하는 절차 | W1 | 카탈로그 갱신과 함께 |
| — | KST 시계·스키마 가드·5.3 비교 쓰기·6.2 변환 | 4·5·6장 | 적재기와 함께. 호출자 없는 헬퍼를 먼저 만들지 않음 |

### 9.3 남은 미결 (팀·W30/W31 설계, 승인 없음)

| # | 질문 | 결정 주체 |
| --- | --- | --- |
| A1 | `active=false` 지역·품목에 실측·예측을 써도 되는가 | BE·ML |
| A2 | 시장 관측일에 `-` 행을 포함하는가 — **해당 없음(2026-12-23)**: 컬럼 삭제로 닫음(2.3) | BE·ML (D17) |
| A6 | `batch_key` 형식 — **해소(2026-12-23)**: `<model_version>-<yyyymmdd(기준일)>`([예측 산출물 계약 5.1](service-forecast-contract.md)) | ML |
| A7 | 같은 `batch_key`로 재시도 시 기존 `RUNNING`/`FAILED` 처리 (`SUCCEEDED` 되돌림 금지는 6.3 제안) | BE·ML |
| A8 | 오래된 `RUNNING` 배치 정리 | BE·ML |
| A10 | 새 수집 실행 식별자(`collection_ref`)의 발급 주체·시점·형식, 수집 이력의 저장 위치·키(5.5), 기존 `NULL` 행에 첫 값을 채울지, `COLLECTION_FAILED` 생성 근거, `COLLECTION_FAILED` 행의 `calc_rule_version` 값 | BE·ML (D19·D23; BE #5·#20) |
| A11 | 정정 승인 주체·절차(W2는 승인된 정정의 기록·적용 방식만 정함), 기존 `COLLECTION_FAILED` 행에 다른 `collection_ref`의 반복 실패가 올 때 `collection_ref` 갱신 여부·`updated_at` 처리(5.3·BE #18; "같은 값 → 무변경"은 실패 행에 확장하지 않음) | BE·ML |
| M6 | `model_version` 발급(`Forecaster.name`은 모델 종류 이름, `baselines.py` `Forecaster.name`) — **해소(2026-12-23)**: `service-forecast`가 모델 이름(현재 운영 `lgbm-price-v1`)을 씀 | D24 |
| M7 | `prediction_interval` 허용 값과 ML `horizon`(일 수, `backtest.py`)의 관계. horizon은 `target_date − base_date`로 복원 가능 — **해소(2026-12-23)**: 서비스 배치는 `D1_D7_D14_D28`(h 1·7·14·28 전부) | D21·D22 |
| — | 서비스용 `calc_rule_version` 값 — **해소(2026-12-23)**: BE 문서가 `REGION_MEDIAN_V1`로 정함(2026-12-05) | D18 |
| — | 시장 이름 변경·재등장 검토 기록 절차 | D17 |
| — | 지원 지역·품목·간격(W30), 정보 마감 시점 저장, `target_date`·`base_date` 관계, 시장 단위 원천(L1) 저장, 원천의 실제 0원 유효 가격 처리(2026-12-23: ML이 0 이하 MARKET 가격을 격리해 유효 관측으로 내지 않음, 3.1), 테이블·컬럼·계정 이름 | BE 문서 미결 그대로 |
