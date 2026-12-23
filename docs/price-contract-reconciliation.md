# ML 가격 입출력 계약 대조 — BE 병합 스키마 기준 (SCRUM-66)

> **이 문서가 하는 일:** BE `dev`에 병합된 가격 스키마(BE commit `11ebe5c`)와 그 계약 문서를 ML 저장소의 현재 문서·코드와 나란히 놓고,
> ML이 읽고 쓰는 필드·키·상태·단위·원천 관측·실패 근거·권한·예측 출력·트랜잭션 경계를 항목별로 대응시킵니다.
> 각 항목은 아래 네 가지 중 하나로 구분합니다. **새 정책을 정하지 않으며**, 빈 곳은 해결하지 않고 열린 문제로 적습니다.
>
> 작성 2026-12-02 KST · Claude Code (Orca task_12e832904283). 기반 ML commit `683c812`(= `origin/dev`).
> KAMIS 호출 0, OAuth 0, DB·서버 연결 0, 계정·GRANT 생성 0, Notion·Jira 수정 0, 코드·데이터 변경 0. 문서만 변경.
> 검토 보정(2026-12-02): 외부 자원(계정·GRANT·카탈로그 행·공유 DB·EC2)의 "없음"을 "검토한 근거가 만들거나 확인하지 않음"으로 좁혔습니다(0장 근거 범위).
> 낡은 서술 정정(2026-12-02, Orca task_b56139c5090c, ML `dev` `7f06185`): `docs/price-db-adapter-mapping.md`는 ML PR #16(`7f06185`)으로 `dev`에 병합됐습니다.
> 병합된 파일은 `d3bb416`의 파일과 같은 blob(`55f19b0`)이므로 아래 "d3bb416 §n" 인용은 그대로 유효합니다. `683c812` 이후 `src/`·`config/` 변경은 없어 코드 인용도 유효합니다.
> 병합은 팀 승인이 아니며 그 문서의 분류는 바꾸지 않았습니다. 병합 문서의 교차 검토는 [scrum66-team-contract-review.md](scrum66-team-contract-review.md)에 있습니다.
>
> 후속 결과 (2026-12-23 기준): 이 문서는 2026-12-02 시점(ML `683c812`)의 대조 기록이며 본문의 "ML에 적재기·서비스 예측 생산자·스케줄러 없음", `파일:줄` 인용은 그 시점 값입니다. 이후 달라진 것:
> (1) DB 쓰기는 ML이 아니라 BE 일회성 적재기(`com.agrihungry.price.load`)가 ML 산출물(고정 표본 `market_rows.csv`, `forecast-batch.json`)을 읽어 합니다. 운영 DB에 KAMIS 실측이 적재돼 있고 가격 읽기 API가 켜져 있으며,
> 서비스 `calc_rule_version` 이름은 BE 문서가 `REGION_MEDIAN_V1`로 정했습니다(2026-12-05, 적재 때 실행 설정으로 지정, [BE 가격 스키마](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/db/price.md) 머리말·5.1, [BE 적재 경로](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-72-be-batch-load.md)).
> (2) 서비스 카탈로그는 14지역·12품목·166조합(`service-actual-v3`, 성남 바나나·춘천 시금치 제외)입니다([SCRUM-121](scrum121-item-expansion.md)). 6.5의 5 × 4 표본은 초기 탐색 범위였습니다.
> (3) 6.2·R4의 0원 가격: ML PR #43(SCRUM-126, [`0699fdc`](https://github.com/AgriHungry/agrihungry-ml/commit/0699fdc))부터 수집·정규화가 0 이하 MARKET 가격을 `QUARANTINE_NONPOSITIVE_PRICE`로 격리하고 고정 표본에서 뺍니다(집계 중단·표본 전체 거부 방지). 0원은 유효 관측으로 적재되지 않습니다.
> (4) 5장·R12의 `batch_key`·`model_version`·`prediction_interval`은 `service-forecast`가 만듭니다(`<model_version>-<yyyymmdd>`, 모델 이름, `D1_D7_D14_D28`, [예측 산출물 계약 5.1](service-forecast-contract.md)). 운영 모델은 `lgbm-price-v1`입니다.
> (5) 3.3·6.7의 `price_source_market.first_observed_date`·`last_observed_date`: 2026-12-23 BE 마이그레이션 `V202612231000__drop_price_source_market_observed_dates.sql`로 삭제됐습니다. 시장별 관측일이 필요해지면 다시 설계합니다.
> `COLLECTION_FAILED`를 만드는 생산자는 ML·BE 어느 쪽에도 없고(6.6), 실제 DB의 ML 계정·GRANT는 여전히 확인하지 못했습니다(6.7).

## 0. 표기와 전제

| 표기 | 뜻 |
| --- | --- |
| **[스키마]** | BE `11ebe5c`의 Flyway 마이그레이션에 실제로 있는 테이블·컬럼·키·CHECK. DB가 강제함 |
| **[적재기 의무]** | BE `docs/db/price.md`가 "앞으로 만들 ML 적재기가 지켜야 할 계약"으로 적은 규칙. **DB가 강제하지 않으며, 검토한 ML 저장소(`683c812`)에는 그 적재기 구현이 없음** |
| **[제안]** | ML 문서(`dev` 병합 여부와 무관)나 마스터 제안서가 내놓은 안. 저장소 병합은 팀 승인이 아님. 검토한 근거(Notion 결정 행·Jira·BE/ML 문서)로는 팀 전체 승인이 확인되지 않음 — 개인 승인이나 다른 곳의 기록이 있을 수 있으나 이 문서는 확인하지 않음 |
| **[미결]** | 팀(BE·ML)이 정해야 하는 것. 이 문서는 답을 고르지 않음 |
| **[관측]** | 이 작업에서 코드·명령으로 직접 확인한 사실(10장) |

**전제 — 무엇이 아닌가:**

- 병합된 BE 스키마는 **팀이 승인한 확정 계약이 아닙니다.** BE 문서 스스로 "확정 계약이 아니다", 테이블·컬럼·상태 문자열은 "BE 제안이며
  ML과 함께 검토하기 전"이라고 적습니다(`docs/db/price.md` 3~7행). Notion 행의 `결정완료(변경 가능)`도 원문대로 팀 전체 합의나 구현 완료를 뜻하지 않습니다.
- **근거 범위:** 이 문서의 근거는 저장소 코드·문서 검토(1장)와 10장의 로컬 명령뿐입니다. 실제 DB 인스턴스·서버·계정 목록은 조회하지 않았습니다.
  따라서 아래 "없음"은 **검토한 근거가 만들지 않거나 담고 있지 않다**는 뜻이며, 그런 외부 자원이 어디에도 없다는 증명이 아닙니다.
- **검토한 근거가 만들지 않는 것(배포 실재는 미확인):**
  - BE 마이그레이션·문서(`11ebe5c`)는 ML 전용 DB 계정·GRANT를 만들지 않습니다(`price.md` §7 "GRANT·계정 생성은 범위 밖"). 권한 표는 문서입니다.
  - 마이그레이션은 카탈로그 데이터 행을 넣지 않습니다(`price.md` §3). 어떤 DB에 수동으로 넣은 행이 있는지는 확인하지 않았습니다.
  - 공유 DB·EC2를 만드는 코드·설정은 검토한 두 저장소 변경에 없습니다. 실제 서버 존재 여부는 확인하지 않았습니다.
  - 검토한 BE 변경(`11ebe5c`, 3개 파일)은 가격 조회 API를 추가하지 않습니다. BE 저장소 나머지 코드는 이 작업에서 살펴보지 않았습니다.
- **ML 코드 검토 결과(`683c812`):** 가격 테이블에 쓰는 적재기(writer), 서비스 예측 생산자, 스케줄러 구현이 없습니다. ML 코드의 DB 접근은
  `check-db-config --connect`의 `SELECT VERSION()`뿐이므로([local-db-integration.md](local-db-integration.md) 3장) **기존 오프라인 코드에는 가격 DB 행을 쓰는
  경로가 없습니다**(코드 검토 기준. 어떤 DB에 다른 경로로 들어간 행이 있는지는 확인하지 않음). 이 문서에서 "ML이 행을 만든다"는 서술은 모두 앞으로 만들 적재기를 가정한 것입니다.

## 1. 근거

| 근거 | 식별자 | 비고 |
| --- | --- | --- |
| BE 병합 commit | `11ebe5c3deec701f2428249dbcad0d351d510d61` (BE PR #15 병합, 2026-12-01 21:50 KST). 작성 시점 BE 로컬 추적 ref `origin/dev`(fetch 안 함)의 HEAD와 같음. 원격 최신 상태는 확인하지 않음 | `git -C <BE> show`로 읽기만 함 |
| BE 계약 문서 | `docs/db/price.md` blob `3b6b9fdae6234cb224c7e1e2acb420971fabb090` | 아래 `price.md §n`은 이 blob |
| BE 마이그레이션 | `src/main/resources/db/migration/V202612011700__create_price.sql` blob `661922ade9a109a4f869a9bc7044162e27114601` (Flyway 버전 `202612011700`) | 아래 `SQL:n`은 이 blob의 행 번호 |
| BE 스키마 테스트 | `src/test/java/com/agrihungry/price/PriceSchemaTest.java` blob `ab6de0296113a4181fe7ebabd7402eacaeed6661` | 이 작업에서 실행하지 않음(Docker·BE 빌드 미사용). 다루는 범위는 `price.md` §9 |
| ML 저장소 | `683c812` | `docs/*.md`, `src/agrihungry_ml/**`, `config/kamis_sample_catalog.json` |
| ML 어댑터 매핑 문서 | `d3bb416`(`docs/price-db-adapter-mapping.md` 추가). 이 문서 작성 시점(`683c812`)에는 `dev`에 없었으나 이후 **ML PR #16(`7f06185`)으로 `dev`에 병합**, 파일 blob `55f19b0` 동일 | BE `price.md`가 이 파일을 근거로 인용함(10~12행, §5.2, §6.2) — 2.4 참고 |
| 마스터 제안서 | 저장소 밖 `orchestration/2026-12-01/SCRUM-66-ml-mapping-proposal.md` (ML `8dfaa88` 기준) | 일부 주장이 지금은 낡음 — 9장 |
| Notion 가격 결정 DB | `collection://428790e5-6418-81df-8ca2-000b1881698d` | 2026-12-02 Notion MCP로 아래 3행만 읽음(수정 없음) |
| └ SCRUM-65 ① 단위 변경·재수집 쓰기 | `429790e5641881209870f2348588844b`, 상태 **결정완료(변경 가능)**, 마지막 수정 2026-12-01T11:44:08Z | "2026-12-01 사용자 지시로 우선 적용" |
| └ SCRUM-65 ② 예측 정밀도·최신 배치 | `429790e5641881f5bc7eccf885db3c69`, 상태 **결정완료(변경 가능)**, 마지막 수정 2026-12-01T11:48:28Z | 같음 |
| └ D17 공통 숫자형 itemId | `429790e564188164978cf4b1f6dc6c73`, 상태 **논의 중**, 마지막 수정 2026-12-01T06:19:01Z | BE·ML 공동 검토·세부 합의가 남음 |

## 2. 결정 상태 정리

### 2.1 Notion 결정(2026-12-02 읽은 시점, 변경 가능)과 BE 강제 위치

| Notion 결정 (SCRUM-65 ①②, 결정완료(변경 가능)) | BE `price.md` §0 | DB가 강제하는가 |
| --- | --- | --- |
| 예측값과 null이 아닌 구간: 십진 HALF_UP **소수 넷째 자리**, `DECIMAL(14,4)` | W5 | 일부. 양수·순서만 CHECK(`SQL:207-213`). 반올림·초과 거부는 **[적재기 의무]**. MySQL은 넘치는 소수 자릿수를 오류 없이 반올림하므로 스키마가 정밀도를 지키지 못함(`price.md` §2) |
| 비유한 값, 원값 0 이하, 반올림 후 0 이하, 범위 초과, 원값 또는 반올림 후 `lower ≤ predicted ≤ upper` 위반은 거부 | W5 | 반올림 후 값의 양수·순서만 CHECK. 나머지는 [적재기 의무] |
| 거부 시 결과 적재 트랜잭션 롤백, 그 배치는 `SUCCEEDED`가 되지 않음. 정상적인 미생성은 행 없음 | W5, §6.2 | 아니오. [적재기 의무]: 결과 INSERT와 `SUCCEEDED` 전환을 한 트랜잭션에 둠 |
| 최신 배치 = 같은 지역·품목·간격의 결과가 있는 `SUCCEEDED` 중 `base_date DESC, generated_at DESC, id DESC` | W7, §6.3 | 아니오. 조회 기준(쿼리). 인덱스 `idx_price_prediction_batch_status_base_date_generated_at`(`SQL:182`)만 있음. 검토한 BE 변경(`11ebe5c`)에 조회 API 없음 |
| 새 단위는 BE 카탈로그 관리자가 승인해 새 `itemId`로 등록, ML은 불일치 격리·카탈로그 SELECT만 | W1, §3.2 | 유일 키 `(category_code, product_code, variety_code, grade_code, unit)`(`SQL:57`)만. 권한은 문서 |
| 같은 입력 재실행 무변경, 실패 → 유효 갱신 허용, 유효(`TRADED`/`MISSING`)를 나중 실패로 덮지 않음 | W2, §5.4 | 아니오. [적재기 의무] |
| 승인된 정정: 전·후 값·산출 버전·시장 집합·근거를 감사 기록으로 보존 후 실측과 링크를 한 트랜잭션에서 교체 | W3, §5.5 | 아니오. [적재기 의무]. 감사 기록은 DB가 아닌 수집 감사 산출물 |
| ML DELETE는 `price_daily_actual_market`에만 | W4, §7 | 아니오. 문서뿐(마이그레이션에 GRANT 없음) |
| 저장 금액은 모두 양수, 0원 유효 가격 없음 | W6 | 예. `ck_price_daily_actual_status`(`SQL:132-136`), `ck_price_prediction_result_amounts_positive`(`SQL:207-210`) |

### 2.2 여전히 논의 중

- **공통 숫자형 `itemId` (D17 행, 논의 중).** BE 스키마의 `price_item.id`는 "API `itemId` **후보**"이고 `price_region.id`는 "API `regionId` 후보"입니다(`price.md` §3.1·§3.2).
  게시글 태그 품목과 같은 ID 공간인지, ML 문자열 `item_key`(`cabbage` 등)와의 관계는 정해지지 않았습니다. 이 문서는 `price_item.id`를 공통 ID로 **가정하지 않고** "BE 스키마의 FK 대상"으로만 적습니다.

### 2.3 번호 체계 주의

BE `price.md` §0의 W1~W7과 ML 문서 `price-db-adapter-mapping.md`(d3bb416, `dev` `7f06185`에 병합) §9.1의 W1~W4는 **번호가 다릅니다**:
ML W2 = BE W2+W3+W4, ML W3 = BE W5, ML W4 = BE W7. 이 문서는 BE 번호를 씁니다.

### 2.4 BE 문서가 인용한 ML 근거의 상태

BE `price.md`는 `agrihungry-ml/docs/price-db-adapter-mapping.md`(§3.1·§6.2)를 근거로 인용합니다. 이 문서 작성 시점(`683c812`)에는 그 파일이 `dev`에 없었으나
**2026-12-02 ML PR #16(`7f06185`)으로 병합됐습니다**(내용은 `d3bb416`과 같음). 남은 차이: 그 문서는 BE 리비전을 고정하지 않았고("특정 리비전에 고정하지 않습니다"),
BE가 인용한 식별자 M3·M4·M8·A3~A5·A9는 병합본에서 "이전" 번호로만 남아 있습니다(병합본 §9.1). 저장소 병합은 팀 승인이 아니므로 그 문서의 작업 결정(W1~W4) 밖 내용은
계속 **[제안]**으로 인용합니다. 상세는 [scrum66-team-contract-review.md](scrum66-team-contract-review.md).

또 BE `price.md` §5.2는 "ML 정규화는 양의 정수 가격만 유효(VALID)로 통과시킨다"고 적지만, 실제 정규화는 그렇지 않습니다(6.2, 10장 [관측]).

## 3. 카탈로그·키

### 3.1 지역 `price_region`

| ML 값 | BE [스키마] | 상태 |
| --- | --- | --- |
| `RetailQuery.country_code`(`p_countrycode`, `^\d{2,4}$`) | `source_region_code` VARCHAR(10) as_cs, 유일(`SQL:30-37`) | 대응 가능. 조회만(카탈로그 SELECT, W1·§7) |
| ML 카탈로그 `regions[].name`(예 `청주`) | `name` VARCHAR(50) | 표시용. ML은 응답 `countyname`과 이 이름의 정확 일치로 정체성 검사(`kamis_quality.py:179-186`) — BE `name`과 같은 문자열인지 보장 없음 **[미결]** |
| 없음 | `active` | 의미 **[미결]**(`price.md` §8 #17) |

### 3.2 품목 `price_item` — 행 하나 = 품목·품종·등급·단위 조합

| ML 값 (`CatalogItem`, `SeriesKey`) | BE [스키마] | 상태 |
| --- | --- | --- |
| `category_code` | `category_code` | 같음 |
| `item_code` | `product_code` | 이름만 다름 |
| `kind_code` | `variety_code` | 이름만 다름 |
| `rank_code` | `grade_code` | 이름만 다름 |
| `unit`(응답 `kindname` 괄호, `unit_status=MATCH`만 집계) | `unit` VARCHAR(20) as_cs | 원문 그대로. 정규화하지 않음 |
| `item_key` | 없음 | ML 오프라인 별칭. 적재·조회에 쓰지 않음 **[제안]** |
| 카탈로그 `source`: `KAMIS`·`periodRetailProductList`·`RETAIL`·`KRW`·`convert_kg_yn=N`을 로드 때 검증(`kamis_catalog.py:123-131`). `product_class`(`01` 소매)는 파일에 기록만 됨 | **컬럼 없음** | BE는 소매·`N`을 전제로 둠(`price.md` §3.2). 6.4 키 충돌 참고 |
| `retail_unit {name,size}`(표본 카탈로그) | 없음 | 단위 구조화 여부 **[미결]** |

ML 쪽 조회 키(**[제안]**, d3bb416 §1): 5개 컬럼 정확 일치로 `price_item.id`를 SELECT, 없으면 적재 중단. 숫자형 ID를 ML이 발급하지 않습니다.

### 3.3 원천 시장 `price_source_market`

| ML (`MarketId`, `market_rows.csv`) | BE [스키마] | 변환 |
| --- | --- | --- |
| `code_status=OFFICIAL_TABLE` + 7자리 `code` | `market_code_status=CONFIRMED` + `market_code` NOT NULL | 어휘 변환 필요 **[적재기 의무]**(`price.md` §4) |
| `code_status=UNKNOWN` + `code=""` | `UNKNOWN` + `market_code=NULL` | `""` → `NULL` 변환 필요(CHECK `SQL:93-95`) |
| `name`(응답 `marketname` 원문) | `source_market_name` VARCHAR(100) as_cs, 트림 없음 | 그대로 |
| 지역 = 요청 `country_code` | `region_id` FK, 옮기지 않음 | 3.1 조회 결과 |
| 없음 | ~~`first_observed_date`/`last_observed_date`~~ → 삭제(2026-12-23) | ~~갱신 규칙 **[제안]**(d3bb416 §2.3: LEAST/GREATEST). `-` 행 포함 여부 **[미결]**(#17)~~ → 컬럼 삭제로 해당 없음. 필요해지면 다시 설계 |
| 카탈로그 `markets[].market_type` | 없음 | BE에 대응 없음 |

식별 키 **[스키마]**: `CONFIRMED` = `(region_id, market_code)` 유일, `UNKNOWN` = `(region_id, unknown_market_name)` 유일(생성 컬럼). 병합 컬럼 없음.

## 4. 지역 대표 실측 `price_daily_actual` (+ `_market`)

| ML `DailyAggregate` (`region_daily.py:86`) | BE [스키마] | 상태 |
| --- | --- | --- |
| `key` | `region_id`, `item_id` | 3장 조회 |
| `obs_date` (응답 `yyyy`+`regday`) | `price_date` DATE(KST 달력) | 7장 |
| `status=TRADED`/`MISSING` | `status` 같은 문자열 | 1:1 |
| (ML 코드에 생산 경로 없음) | `status=COLLECTION_FAILED` + `collection_ref` 필수 | 6.1 |
| `price: Fraction` 정확 중앙값 | `price DECIMAL(14,4)`, 반올림 없이 정확해야 함 | **[적재기 의무]** 정확성 확인 후 쓰기(`price.md` §2). 현재 입력(양의 정수 중앙값)은 소수 첫째 자리 이하 |
| `valid_market_count` | 같음 | `len(markets)`와 같아야 함, 링크 행 수 일치는 [적재기 의무](`price.md` §5.3) |
| `dash_count` | `missing_market_count` | 이름만 다름. BE는 `-` 시장 수만 뜻함 — `EMPTY`·`NULL` 가격은 대응 없음(6.2) |
| `unknown_valid_count` | 없음 | 링크 + 시장 상태로 재구성 가능 |
| `markets`(VALID 시장만) | `price_daily_actual_market` 링크(복합 FK로 같은 지역만, `SQL:143-155`) | `MISSING`·`COLLECTION_FAILED`는 링크 0 |
| `RULE_VERSION = "REGION_MEDIAN_V1_PROVISIONAL"`(`region_daily.py:31`) | `calc_rule_version` NOT NULL | 서비스 값 **[미결]**(#4). 실험 이름을 서비스에 쓰지 않음 **[제안]** |
| 없음 | `collection_ref` | 6.1 |
| 원천 행 없는 날 → 집계 없음 | 행 없음 | 같음 |

## 5. 예측 `price_prediction_batch` / `price_prediction_result`

검토한 ML 코드(`683c812`)에는 **서비스 예측 생산자가 없습니다.** `backtest`의 예측(`dict[str, float | None]`)은 사후 검증용이며 배치·모델 버전·생성 시각 개념이 없습니다.

| 개념 | BE [스키마] | ML 현재 | 상태 |
| --- | --- | --- | --- |
| 배치 식별 | `batch_key` VARCHAR(64) 유일 | 없음 | 형식 **[미결]** |
| 기준일 | `base_date` DATE | `Task.base`(실험) | 같은 뜻 |
| 모델 버전 | `model_version` VARCHAR(64) | `Forecaster.name`은 모델 종류 이름(버전 아님) | 발급 규칙 **[미결]**(D24) |
| 상태 | `status` `RUNNING`\|`SUCCEEDED`\|`FAILED`, `SUCCEEDED`면 `generated_at` NOT NULL(`SQL:178-179`) | 없음 | 상태 전이 규칙 일부만 결정(2.1). `SUCCEEDED` 되돌림 금지·같은 `batch_key` 재시도·오래된 `RUNNING` 정리 **[미결]**(#16) |
| 생성 시각 | `generated_at` DATETIME(6) KST | 없음 | 7장 |
| 대상일 | `target_date` | `Task.target` | 같은 뜻. `target_date`와 `base_date` 관계 CHECK 없음 **[미결]**(#10) |
| 간격 | `prediction_interval` VARCHAR(20), 허용 값 없음 | `horizon` 일 수 1·7·14·28(`backtest.py:68`) | 뜻이 같은지 **[미결]**(#3, D21·D22). 주별 미제공 |
| 예측값 | `predicted_price` DECIMAL(14,4) NOT NULL, > 0 | `predict() -> float \| None` | `None` → 행 없음. 값 → W5 변환 **[적재기 의무]** |
| 구간 | `lower_bound`·`upper_bound` NULL 허용 | 없음 | 검증 전 NULL |
| 정보 마감 시점·마지막 유효 관측일 | **컬럼 없음** | `Task.cutoff`(실험 가정) | 저장 여부 **[미결]**(#9, D18·D20) |
| 결과 유일 키 | `(batch_id, item_id, region_id, target_date, prediction_interval)` | — | [스키마] |

## 6. 열린 차이와 모순 (해결하지 않음)

### 6.1 원천 기록 추적성 (source-record traceability)

- **[스키마]** 시장 단위 원천 관측(L1) 테이블이 없습니다(`SQL:13` 범위 밖, `price.md` §8 #8). 실측 행에서 원천으로 가는 연결은 선택 컬럼 `collection_ref` 하나(VARCHAR(128))뿐이며
  `TRADED`/`MISSING`에서는 NULL이어도 됩니다. 이 마이그레이션에는 수집 실행 기록 테이블도 없습니다(#5).
- **ML 현재:** `market_observations.csv`는 `query_id`·`source_artifact`·`source_row_indexes`를 가집니다(`kamis_quality.py:331`). 그러나 `DailyAggregate`는 이 출처를 **버리므로**
  대표값 한 건이 어느 원본 파일·행에서 왔는지 집계 결과만으로는 알 수 없습니다. 원천 근거는 시도 단위 manifest·`checkpoint.json` 파일에 있고 단일 실행 ID가 없습니다.
- **결과:** 이 스키마대로 적재되면 DB 행만으로는 `TRADED` 값의 원천 파일을 찾을 수 없습니다(설계상 한계. ML 코드에는 적재 경로가 없음 — 0장). 정정 감사 기록(W3)의 `evidence`(collection_ref + SHA-256)는 그 연결을 **정정 시에만** 남깁니다.
- **[미결]:** `collection_ref` 형식과 필수 여부, 한 실측이 여러 원본(중복 접힘·재수집)에서 왔을 때의 표현, L1 저장 여부.

### 6.2 가격 정규화와 BE 서술의 불일치

- **[관측]** `kamis_quality.parse_price`(`kamis_quality.py:61`, `:81`)는 `"0"`과 `"1,234.5"`를 `VALID`로 받습니다. `disposition`은 그 행을 `OBSERVATION` 후보로 둡니다.
  0·비정수 가격을 거르는 곳은 집계 단계(`region_daily.py:165`, `:169`)이며, **격리가 아니라 `AggregationError`로 전체 집계를 멈춥니다.**
- 따라서 BE `price.md` §5.2의 "ML 정규화는 양의 정수 가격만 유효(VALID)로 통과"와 마스터 제안서 7장의 "0 이하·비숫자는 격리(현재 구현)"는 **현재 코드와 다릅니다.**
  현재 ML 코드에는 DB 적재 경로가 없으므로(0장) 이 차이가 DB 행을 만든 적은 없습니다. 앞으로 적재기가 집계 결과만 입력으로 받는다면
  0원·소수 가격은 집계를 통과하지 못해 DB로 가지 않겠지만, 한 행 때문에 그 집계 실행 전체가 멈춥니다. 원천 0원을 다른 상태로 표현할지는 **[미결]**(`price.md` §5.2).
- 원천 가격 `""`(EMPTY)·JSON null(NULL)은 `NULL_PRICE` disposition이지만 집계는 `DASH`만 받아 멈춥니다(`region_daily.py:54`). BE `missing_market_count`는 `-` 시장 수로 정의돼 있어
  EMPTY·NULL의 대응이 없습니다. **[미결]**.

### 6.3 시장 정체성

- 공식 코드 확인 권한: BE 마이그레이션(`11ebe5c`)에는 공식 시장 코드표 테이블이 없고, ML 쪽 `OFFICIAL_TABLE` 판정은 ML 카탈로그 JSON의 **지역 + 이름 정확 일치**(`kamis_catalog.py:62`)로만 생깁니다.
  §7 제안 권한대로 ML 계정이 `price_source_market`에 `CONFIRMED` 행을 INSERT하게 되면 시장 코드의 기준 원본이 ML 파일이 됩니다(검토한 근거에는 그런 적재기·계정 생성이 없음). 이것이 의도인지 **[미결]**.
- 원천 시장 이름이 바뀌면 ML 정규화는 그 시장을 기존 코드로 잇지 않고 `UNKNOWN`으로 분류합니다(오프라인 CSV 산출). 적재기가 이를 그대로 옮기면 새 `UNKNOWN` 행이 생길 것입니다.
  병합 금지와는 맞지만 검토 기록 절차·위치가 없습니다(#7).
- 같은 이름이 여러 지역에 있는 경우(표본: `E-유통`, `중앙`, `C-유통`)는 스키마가 지역 포함 키로 구분하므로 충돌 없음 **[스키마]**.
- ML 카탈로그 시장 코드 `^\d{7}$`(`kamis_catalog.py:40`) ⊂ BE VARCHAR(10). 시장명 100자 초과는 BE에 들어가지 않으며 자르지 않고 중단하는 것이 **[제안]**.

### 6.4 단위 변경이 만드는 키 충돌

1. **ML 카탈로그는 두 단위를 동시에 가질 수 없습니다.** 같은 `(category, item, kind, rank)` 항목이 두 개면 `CATALOG_DUPLICATE_ITEM_SPEC`로 거부합니다(`kamis_catalog.py:194`).
   BE는 단위만 다른 두 `price_item` 행을 허용합니다(`SQL:57`). W1 뒤 ML이 카탈로그 단위를 새 값으로 바꾸면, **옛 단위로 응답하는 과거 구간을 재수집할 때 그 행은 `QUARANTINE_UNIT_MISMATCH`**(`kamis_quality.py:222`)가 되어
   옛 `itemId`의 누락 보충·정정에 쓸 수 없습니다.
2. **요청 식별자에 단위가 없습니다.** `request_digest`·`query_id`는 요청 파라미터만 해시하므로(`kamis_probe.py:487`) 단위만 다른 두 품목은 같은 요청·같은 원본 파일을 공유합니다.
   카탈로그가 두 항목을 허용하더라도 `DUPLICATE_QUERY_SPEC`(`kamis_catalog.py:289`)로 계획이 거부됩니다. 한 응답의 행을 단위별로 나눠 두 `itemId`로 보내는 경로는 없습니다.
3. **`price_item` 유일 키에 원천·가격 유형·kg 환산 여부가 없습니다.** BE `price.md` §3.2는 "kg 환산 계열은 단위 문자열이 달라 다른 item이 된다"고 적지만,
   본래 단위가 `1kg`인 품목(표본의 양파 `200/245/00/04`, 단위 `1kg`)은 `p_convert_kg_yn=Y`여도 단위 문자열이 `1kg`일 수 있어 **같은 키로 충돌할 수 있습니다**([관측]은 아님 — 환산 응답은 수집하지 않았음).
   도매·다른 원천을 추가할 때도 같은 문제가 생깁니다. 현재는 ML이 `N`·소매만 적재한다는 전제로만 막힙니다 **[미결]**.
4. 승인 전 새 단위로 관측된 날짜는 ML에서 격리되어 집계에 들어가지 않으므로, 적재기가 집계만 옮긴다면 어느 `itemId`에도 행이 생기지 않습니다(`COLLECTION_FAILED`도 아님). 승인 후 보존된 원본(L0)에서 재도출할 수 있지만 그 절차는 정해지지 않았습니다 **[미결]**.
5. `price_daily_actual`·`price_prediction_result` 키에는 `item_id`가 들어가므로 두 item의 실측·예측 자체는 DB에서 충돌하지 않습니다 **[스키마]**. API에서 두 시계열을 어떻게 잇거나 나눌지는 FE·BE 몫 **[미결]**.

### 6.5 지역·품목 제공 여부

- **[스키마]** `price_region.active`, `price_item.active`만 있고 **지역 × 품목 조합의 제공 여부 테이블이 없습니다.** 특정 지역에서만 조사되는 품목이나 API의 "그 지역에 없는 품목" 판정을 표현할 곳이 없습니다.
- **ML 현재:** `build_plan`은 카탈로그 품목 × 지역의 **데카르트 곱**을 요청합니다(`kamis_catalog.py:276`). 조합별 제공 목록이 없습니다.
- `active=false`에 실측·예측을 써도 되는지 **[미결]**(#17). 지원 지역·품목·간격(W30)도 미정이며 표본 5 × 4는 지원 결정이 아닙니다(`price.md` §3).

### 6.6 수집 실패 근거

- **[스키마]** `COLLECTION_FAILED`는 `collection_ref` 필수, 가격·시장 수 0(`SQL:135-136`). `calc_rule_version`도 NOT NULL인데 산출이 없는 행에 무엇을 적을지 **[미결]**(#4).
- **ML 현재:** 시도별 manifest(`IN_PROGRESS` 선점, 결과 코드)와 `checkpoint.json` 시도 기록은 있으나 이를 날짜·지역·품목 단위 `COLLECTION_FAILED`로 바꾸는 코드는 없습니다.
  요청은 (지역, 품목, 최대 1년 구간) 단위라 **실패 한 건이 덮는 날짜 범위**를 어떻게 실측 행으로 펼칠지(주말·비수기 포함 여부)가 정해지지 않았습니다.
- 유효 행을 나중 실패로 덮지 않음(W2)은 결정. 같은 `COLLECTION_FAILED` 행에 다른 실패 근거가 다시 올 때 `collection_ref` 갱신 여부 **[미결]**(#18).

### 6.7 권한

| 테이블 | BE §7 ML 최소 권한(문서) | 상태 |
| --- | --- | --- |
| `price_region`, `price_item` | SELECT | W1 결정 |
| `price_source_market` | SELECT, INSERT, 컬럼 단위 UPDATE(~~`first/last_observed_date`,~~ `updated_at`). 두 컬럼은 2026-12-23 삭제 | BE 제안 |
| `price_daily_actual` | SELECT, INSERT, UPDATE | BE 제안 |
| `price_daily_actual_market` | SELECT, INSERT, DELETE | DELETE 범위는 W4 결정 |
| `price_prediction_batch` | SELECT, INSERT, UPDATE(`status`, `generated_at`, `updated_at`) | BE 제안 |
| `price_prediction_result` | SELECT, INSERT | BE 제안 |
| `flyway_schema_history` | SELECT | 스키마 가드용 BE 제안 |
| 전역 | DDL·GRANT OPTION·FILE 없음 | Notion 방향 |

**검토한 BE 마이그레이션·문서와 ML 저장소는 ML 계정·GRANT를 만들지 않습니다.** 실제 DB 인스턴스에 그런 계정이 있는지는 조회하지 않았습니다.
`price.md` §7 끝(`11ebe5c` 시점 서술)은 로컬 compose 계정 하나가 Flyway·앱을 겸해 권한 분리가 강제되지 않는다고 적습니다. 어느 PC에서도 이 작업이 확인하지는 않았습니다. 계정 이름 **[미결]**(#1).

## 7. KST 날짜·시각

| 항목 | BE [스키마] | ML 현재 | 차이 |
| --- | --- | --- | --- |
| 관측일 | `price_date` DATE = KST 달력 날짜 | 응답 `yyyy`+`regday`를 `date`로 그대로 파싱(`kamis_quality.py:99`) | 원천 날짜를 KST로 간주(대응 가능) |
| 기준일·대상일 | DATE KST | 실험의 `date` | 대응 가능 |
| `created_at`·`updated_at`·`generated_at` | DATETIME(6), **DEFAULT 없음, 쓰는 쪽이 KST 벽시계로 채움**(`price.md` §2) | 수집기 시계는 **호스트 로컬 타임존**의 offset-aware 값(`kamis_collector.py:111`, `kamis_probe.py:484`). KST 고정 시계 함수 없음 | 호스트가 KST가 아니면 그대로 쓰면 틀림. **[제안]**(d3bb416 §4): `ZoneInfo("Asia/Seoul")`로 만든 뒤 tzinfo 제거. 미구현 |
| manifest `requested_at` | 없음(DB 대상 아님) | 로컬 offset 포함 ISO 문자열 | `collection_ref`·감사 기록으로 옮길 때 변환 규칙 **[미결]** |

`DATETIME`은 세션 `time_zone`의 영향을 받지 않으므로 값의 정합은 전적으로 쓰는 쪽 책임입니다.

## 8. 트랜잭션·멱등 경계

### 8.1 실측 (W2·W3)

| 경계 | 근거 | 상태 |
| --- | --- | --- |
| 비교 값 = `status`, `price`, 두 시장 수, `calc_rule_version`, `collection_ref`, 링크 시장 집합 | `price.md` §5.4 | [적재기 의무] |
| 같으면 0행 변경(`updated_at`도 유지), 단순 `ON DUPLICATE KEY UPDATE updated_at=…` 금지 | §5.4 | [적재기 의무] |
| `COLLECTION_FAILED` → `TRADED`/`MISSING`: UPDATE + 링크 INSERT 한 트랜잭션 | §5.4 | [적재기 의무] |
| `TRADED`/`MISSING` → 실패: 쓰지 않음 | §5.4, W2 | [적재기 의무] |
| 유효 값이 바뀜: 승인된 정정만. 감사 기록 배타 생성 → `SELECT … FOR UPDATE`로 `before` 확인 → 실측 UPDATE → 링크 전체 DELETE → 새 링크 INSERT → 커밋 | §5.5, W3 | [적재기 의무]. 정정 기록 형식·위치 세부·승인자 역할 **[미결]**(#5, #19) |
| 입력에 없는 기존 행은 손대지 않음(실측 DELETE 권한 없음) | §5.4 | 권한은 문서뿐 |
| 적재 단위(한 시리즈·구간 = 한 트랜잭션), 시작 전 전체 메모리 검증, 스키마 가드 `202612011700` 이상 | d3bb416 §5.1~5.2 | [제안] |

### 8.2 예측 (W5·W7)

| 경계 | 근거 | 상태 |
| --- | --- | --- |
| T1: `RUNNING` 배치 INSERT | `price.md` §6.1 "BE 제안, ML 확인 필요" | [제안] |
| T2: 결과 전체 INSERT + `SUCCEEDED`·`generated_at` UPDATE를 한 트랜잭션 | §6.1, §6.2 | 결과와 공개 전환의 원자성은 W5 결정의 요구 |
| W5 거부 → T2 롤백, `SUCCEEDED` 불가. 이후 `FAILED` 표시는 별도 트랜잭션(가능할 때) | §6.2 | 결정 + [적재기 의무] |
| 남은 `RUNNING`, 같은 `batch_key` 재시도, `SUCCEEDED` 되돌림 금지 | §8 #16 | **[미결]** |
| 재생성·백필은 새 배치, 이전 배치·결과 보존(§7 제안 권한에 결과 UPDATE·DELETE 없음, 결과 있는 배치 삭제는 FK가 거부) | §6.1, `SQL:200` | [스키마] 일부 + 권한 문서 |

## 9. 낡은 주장 바로잡기

| 낡은 주장 | 위치 | 2026-12-02 확인한 근거 |
| --- | --- | --- |
| BE 저장소에 가격·수집·예측 마이그레이션이 없다 / BE 추적 스키마 6개뿐 | ML [local-db-integration.md](local-db-integration.md) 2·3·5장, [price-data-contract.md](price-data-contract.md) 6·8장, 마스터 제안서 1장(BE `34025cf` 기준) | BE `dev` `11ebe5c`에 `V202612011700__create_price.sql`(7개 테이블) 병합됨. **확정 계약은 아님**(0장) |
| 예측 저장은 고정 소수 **2자리** HALF_UP | 마스터 제안서 7장 [ML 제안] | Notion SCRUM-65 ② 결정완료(변경 가능): **소수 4자리** HALF_UP, `DECIMAL(14,4)`, BE W5 |
| SCRUM-65 두 정책 행(단위 변경·재수집 쓰기 / 예측 정밀도·최신 배치)은 `검토 전`, 미결정 | 마스터 제안서 0·1·7·8·11장(O4·O5) | 두 행 모두 **결정완료(변경 가능)**(2026-12-01T11:44Z·11:48Z 수정). 팀 교차 확인 전이며 바뀔 수 있음 |
| ML 정규화는 0 이하·비숫자 가격을 격리 / 양의 정수만 VALID | 마스터 제안서 7장, BE `price.md` §5.2 | 6.2: 정규화는 0·소수를 VALID로 받고 집계가 오류로 멈춤 |
| ML 계정 권한은 "DELETE 없음" | [local-db-integration.md](local-db-integration.md) 4장 2번(초안 제안) | W4: DELETE는 `price_daily_actual_market`에만(문서뿐) |

이 저장소 안의 낡은 문장은 이 변경에서 짧은 주석·정정으로 고쳤습니다(local-db-integration.md, price-data-contract.md). 마스터 제안서는 저장소 밖이라 고치지 않았습니다.

## 10. 이 작업의 점검 [관측]

| 점검 | 방법 | 결과 |
| --- | --- | --- |
| BE commit 존재·내용 | `git -C <BE> cat-file -t`, `show --stat`, `show <commit>:<path>` | commit, 3개 파일(+900). blob 해시 1장 |
| BE `origin/dev` HEAD | `git log -1 origin/dev` (로컬 추적 ref, fetch 안 함) | `11ebe5c`와 같음 |
| ML 어댑터 매핑 브랜치 | `git fetch origin` 후 `git diff --stat origin/dev...origin/feat/SCRUM-65-price-io-contract` | `price-db-adapter-mapping.md` +312, `price-data-contract.md` +1. 작성 시점 `dev`에 없음(이후 `7f06185`로 병합 — 머리말 정정) |
| 가격 정규화 | `uv run python -c` 로 `parse_price` 호출(네트워크·파일 쓰기 없음) | `'0'` → `(Decimal('0'), 'VALID')`, `'1,234.5'` → `(Decimal('1234.5'), 'VALID')`, `'-'` → DASH, `''` → EMPTY, `None` → NULL |
| Notion 3행 | Notion MCP fetch(읽기만) | 1장 |

## 11. 열린 문제 요약 (결정 주체)

| # | 문제 | 장 | 결정 주체 |
| --- | --- | --- | --- |
| R1 | 공통 숫자형 `itemId`(D17 논의 중), `price_item.id`/`price_region.id`의 API 사용 | 2.2 | BE·ML 공동 검토 |
| R2 | ~~BE가 인용한 ML 어댑터 문서의 병합~~ → `7f06185`로 병합됨. 남은 것: BE가 인용한 이전 판 식별자·W 번호 정렬, 병합 문서의 교차 확인 | 2.3·2.4 | ML·BE |
| R3 | 원천 추적성: `collection_ref` 형식·필수 여부, 수집 실행 기록, L1 저장 | 6.1 | BE·ML (#5, #8) |
| R4 | 원천 0원·소수·EMPTY/NULL 가격의 처리(격리 vs 중단 vs 다른 상태) | 6.2 | BE·ML |
| R5 | 공식 시장 코드의 기준 원본, 이름 변경 검토 기록 | 6.3 | BE·ML (#7) |
| R6 | 단위 변경: ML 카탈로그가 두 단위를 동시에 못 가짐, 요청 식별자 공유, 옛 item 재수집·승인 전 관측 재도출 | 6.4 | ML 구현 + BE 카탈로그 절차 |
| R7 | `price_item` 키에 원천·가격 유형·kg 환산 없음(본래 `1kg` 품목 충돌 가능) | 6.4 | BE·ML |
| R8 | 지역 × 품목 제공 여부 표현, `active=false` 의미 | 6.5 | BE·ML (#17, W30) |
| R9 | `COLLECTION_FAILED` 생성 근거·날짜 펼침·`calc_rule_version` 값·근거 재기록 | 6.6 | BE·ML (#4, #18) |
| R10 | ML 계정·GRANT 실제 생성(검토한 근거는 만들지 않음, 실제 DB는 미확인), 계정 이름 | 6.7 | BE (#1) |
| R11 | KST 벽시계 시계 함수, manifest 시각 변환 | 7 | ML 구현 |
| R12 | 예측: `batch_key`·`model_version` 규칙, `prediction_interval` 값과 horizon, `RUNNING`·재시도, 정보 마감 시점 저장, 대상일·기준일 관계 | 5, 8.2 | ML·팀 (#3, #9, #10, #16, D24) |
| R13 | 정정 승인자 역할, 정정 기록 형식 | 8.1 | 팀 (#19) |
