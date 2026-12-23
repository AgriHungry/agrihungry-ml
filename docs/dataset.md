# 활용 데이터셋

이 문서는 AgriHungry ML이 쓰는 데이터의 출처, 범위, 열 정의, 품질 규칙, 다시 수집하는 방법을 정리한다. 데이터 파일 자체는 저장소에 없고
가격 원값은 이 문서에 적지 않는다. 건수와 기간은 적힌 날짜 기준이다.

## 1. 한눈에 보기

| 이름 | 제공처·API | 쓰임 | 수집 단위 | 수집 명령 |
| --- | --- | --- | --- | --- |
| [KAMIS 일별 소매가격](#2-kamis-일별-소매가격) | KAMIS `periodRetailProductList` | **서비스 실측 적재**, **운영 예측 모델 학습** | 일 × 지역 × 품목·품종·등급(응답은 시장별 행) | `kamis-daily`(일일), `kamis-collect`(과거 이력) |
| [KAMIS 관련 품목 소매가격](#3-kamis-관련-품목-소매가격) | KAMIS `periodRetailProductList` | 실험에만 사용 | 일 × 지역(3곳) × 품목(4종) | `kamis-collect --catalog config/kamis_related_catalog.json` |
| [가락시장 도매 정산](#4-가락시장-도매-정산) | aT `katSale/trades`(공공데이터포털) | 실험에만 사용(`lgbm-spread-v1`, 운영 전환 보류) | 일 × 품목(가락시장 1곳) | `wholesale-collect`, `model-search --stage collect-wholesale` |
| [기상청 ASOS 일자료](#5-기상청-asos-일자료) | 기상청 `AsosDalyInfoService/getWthrDataList`(공공데이터포털) | 실험에만 사용 | 일 × 관측 지점(19곳) | `weather-collect` |
| [NAVER 검색 추이](#6-naver-검색-추이) | NAVER API HUB `search-trend` | 실험에만 사용 | 일 × 키워드 그룹(양파·사과) | `model-search --stage collect-trend` |

명령은 모두 `uv run agrihungry-ml <명령>` 형태다. 운영 예측 모델 `lgbm-price-v1`의 입력은 KAMIS 소매가격 하나다
([service-forecast-contract.md](service-forecast-contract.md)).

## 2. KAMIS 일별 소매가격

### 2.1 출처와 호출 방식

- KAMIS Open API "일별 품목별 소매가격자료(기간별조회)" `periodRetailProductList`, 소매(`01`), KRW, `p_convert_kg_yn=N`(정보조사 단위 그대로).
- 코드는 [KAMIS 공식 문서](https://www.kamis.or.kr/customer/reference/openapi_list.do?action=detail&boardno=17)의 `농축수산물 품목 및 등급 코드표`에서 확인한 값만 쓴다.
- 요청은 HTTPS `www.kamis.or.kr`에 직렬로 보낸다. 한 요청의 조회 기간은 최대 1년이고 수집기는 달력 연도 안으로 구간을 나눈다.
- 응답 구조, 결과 코드, 관측한 특이 동작은 [kamis-source-contract.md](kamis-source-contract.md)에 있다. 과거 보존 기간과 공식 요청 쿼터는 확인하지 못했다.

### 2.2 수집 범위

서비스 수집 대상의 원본은 [`config/kamis_service_catalog.json`](../config/kamis_service_catalog.json)이다. **14개 지역 × 12개 품목에서
성남 바나나와 춘천 시금치를 뺀 166개 지역·품목 조합**이다(선정 근거 [scrum121-item-expansion.md](scrum121-item-expansion.md)).
등급은 모두 상품(`04`)이다.

| 지역(코드) |
| --- |
| 춘천(3211), 강릉(3214), 청주(3311), 전주(3511), 포항(3711), 수원(3111), 성남(3112), 고양(3138), 용인(3145), 천안(3411), 순천(3613), 안동(3714), 창원(3814), 제주(3911) |

| 품목(`key`) | 품목코드·품종코드 | 품목명 / 품종명 | 단위 |
| --- | --- | --- | --- |
| 양파(`onion`) | 245 · 00 | 양파 / 양파 | 1kg |
| 사과(`apple`) | 411 · 05 | 사과 / 후지 | 10개 |
| 바나나(`banana`) | 418 · 02 | 바나나 / 수입 | 100g |
| 당근(`carrot`) | 232 · 01 | 당근 / 무세척(국산) | 1kg |
| 깐마늘(`garlic`) | 258 · 01 | 깐마늘(국산) / 깐마늘(국산) | 1kg |
| 토마토(`tomato`) | 225 · 00 | 토마토 / 토마토 | 1kg |
| 고구마(`sweetpotato`) | 151 · 00 | 고구마 / 밤 | 1kg |
| 대파(`greenonion`) | 246 · 00 | 파 / 대파 | 1kg |
| 시금치(`spinach`) | 213 · 00 | 시금치 / 시금치 | 100g |
| 청양고추(`cheongyang`) | 242 · 03 | 풋고추 / 청양고추 | 100g |
| 상추(`lettuce`) | 214 · 01 | 상추 / 적 | 100g |
| 팽이버섯(`enoki`) | 316 · 00 | 팽이버섯 / 팽이버섯 | 150g |

같은 카탈로그의 배추(`cabbage`)·무(`radish`) 항목은 이전 run용이며 서비스 대상이 아니다. 품목을 고를 때 조사한 후보는
[`config/kamis_candidate_catalog.json`](../config/kamis_candidate_catalog.json)에 있다.

저장소 문서에 기록된 수집 기간:

| 용도 | 지역·품목 | 요청 기간 | 문서 |
| --- | --- | --- | --- |
| 초기 탐색 표본 | 5지역 × 배추·무·양파·사과 | 2022-11-30 ~ 2026-11-29 | [scrum39-sample-findings.md](scrum39-sample-findings.md) |
| 2품목 모델 평가 표본 | 14지역 × 양파·사과 | 2019-11-30 ~ 2026-11-29(첫 관측 2019-12-02) | [scrum115-boosting-candidate.md](scrum115-boosting-candidate.md) |
| 새 10품목 과거 이력 | 138조합 | 2022-11-30 ~ 2026-12-10 | [scrum121-item-expansion.md](scrum121-item-expansion.md) 6.1 |
| 서비스 일일 수집 | 166조합 | 실행 기본값은 어제(KST) 하루 | [scrum80-collector-image.md](scrum80-collector-image.md) |

4년을 요청해도 4년 밀집 이력이 되지는 않는다. 조사하지 않은 날은 행이 없고, 성남·고양·용인·천안은 2023-07부터 값이 있으며,
사과 후지는 여름에 조사 공백이 있다.

### 2.3 정규화한 시장 행의 열 (`rows.csv`, `market_rows.csv`)

`rows.csv`는 원천의 모든 행을, 고정 표본 `market_rows.csv`는 그중 요청 구간 안의 시장 행만 담는다(0 이하 가격 행 제외). 열은 같다.
CSV이므로 저장 형은 모두 문자열이고 아래 "형"은 값의 뜻에 따른 형이다. 정의는
[`preprocessing/kamis_quality.py`](../src/agrihungry_ml/preprocessing/kamis_quality.py)의 `ROW_COLUMNS`·`build_row`다.

| 열 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `query_id` | 문자열 | 수집 계획의 질의 식별자 | |
| `item_key` | 문자열 | 카탈로그 품목 키(예 `onion`) | |
| `request_country_code` | 문자열 | 요청 지역 코드 | |
| `request_category_code` | 문자열 | 요청 부류 코드 | |
| `request_item_code` | 문자열 | 요청 품목 코드 | |
| `request_kind_code` | 문자열 | 요청 품종 코드 | |
| `request_rank_code` | 문자열 | 요청 등급 코드 | |
| `request_convert_kg_yn` | `Y`/`N` | 1kg 환산 요청 여부(현재 `N`) | |
| `request_start` | 날짜 | 요청 구간 시작 | |
| `request_end` | 날짜 | 요청 구간 끝 | |
| `source_artifact` | 문자열 | 원본 응답 파일 이름 | |
| `source_row_index` | 정수 | 원본 응답 안의 행 순번 | |
| `row_type` | 코드 | `MARKET`(시장), `SOURCE_AVERAGE`(평균), `SOURCE_NORMAL_YEAR`(평년), `OTHER` | |
| `src_itemname` | 문자열 | 응답 품목명 원문 | |
| `src_kindname` | 문자열 | 응답 품종명 원문(끝 괄호에 단위) | |
| `src_countyname` | 문자열 | 응답 지역명 원문(또는 `평균`·`평년`) | |
| `src_marketname` | 문자열 | 응답 시장명 원문 | |
| `src_yyyy` | 문자열 | 응답 연도 원문 | |
| `src_regday` | 문자열 | 응답 월/일 원문(`MM/DD`) | |
| `src_price` | 문자열 | 응답 가격 원문 | 원 |
| `src_extra_json` | JSON 문자열 | 위 7개 밖의 응답 필드 | |
| `obs_date` | 날짜 | `src_yyyy`+`src_regday`로 만든 조사일(KST) | |
| `date_status` | 코드 | `VALID`, `INVALID_DATE`, `OUT_OF_REQUEST_RANGE` | |
| `price_krw` | 십진수 | 파싱한 가격. 값이 없거나 쓸 수 없으면 빈칸 | 원 / `unit` |
| `price_status` | 코드 | `VALID`, `DASH`, `NULL`, `EMPTY`, `INVALID`, `NONPOSITIVE` | |
| `unit` | 문자열 | 가격의 기준 단위(예 `1kg`, `10개`) | |
| `unit_source` | 코드 | `KINDNAME`(응답에서 읽음), `INHERITED_FROM_REQUEST`(집계 행) | |
| `unit_status` | 코드 | `MATCH`, `MISMATCH`, `UNPARSEABLE`, `INHERITED` | |
| `identity_status` | 코드 | 응답의 품목·품종·지역이 요청과 같은지: `MATCH`, `MISMATCH`, `NOT_APPLICABLE` | |
| `market_code` | 문자열 | 공식 코드표의 시장 코드. 모르면 빈칸 | |
| `market_code_status` | 코드 | `OFFICIAL_TABLE`, `UNKNOWN`, `NOT_APPLICABLE` | |
| `disposition` | 코드 | 행 처리 결과: `OBSERVATION`, `NULL_PRICE`, `DUPLICATE_COLLAPSED`, `QUARANTINE_*` | |

유효 관측 파일 `observations.csv`·`market_observations.csv`(`OBSERVATION_COLUMNS`)는 위의 `item_key`, `unit`, `unit_source`, `row_type`,
`market_code`, `market_code_status`, `obs_date`, `price_krw`, `query_id`, `source_artifact`에 더해 아래 열을 쓴다.

| 열 | 형 | 뜻 |
| --- | --- | --- |
| `country_code` | 문자열 | 지역 코드 |
| `category_code` | 문자열 | 부류 코드 |
| `item_code` | 문자열 | 품목 코드 |
| `kind_code` | 문자열 | 품종 코드 |
| `rank_code` | 문자열 | 등급 코드 |
| `convert_kg_yn` | `Y`/`N` | 1kg 환산 여부 |
| `county_name` | 문자열 | 지역명 |
| `market_name` | 문자열 | 시장명 |
| `price_raw` | 문자열 | 가격 원문(원) |
| `source_row_count` | 정수 | 이 관측으로 합친 같은 값의 원본 행 수 |
| `source_row_indexes` | 문자열 | 합친 원본 행 순번(`;` 구분) |

### 2.4 지역 일별 값과 서비스 DB

서비스는 시장 행이 아니라 지역·품목·날짜마다 **유효 시장 가격의 중앙값** 하나를 쓴다. 적재는 BE 적재기가 고정 표본을 읽어 한다
(ML 코드는 DB에 쓰지 않는다). 테이블은 `price_daily_actual`(값)과 `price_daily_actual_market`(값을 만든 시장 링크)이다.
아래는 [price-db-adapter-mapping.md](price-db-adapter-mapping.md) 3.1의 대응이며 실제 스키마의 원본은 BE 저장소다.

| 열 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `region_id` | ID | 지역 | |
| `item_id` | ID | 품목·품종·등급·단위 | |
| `price_date` | DATE | 원천 조사일(KST) | |
| `status` | 문자열 | `TRADED`, `MISSING`(그날 시장 행이 모두 `-`), `COLLECTION_FAILED`(현재 만드는 곳 없음) | |
| `price` | DECIMAL(14,4) | 유효 시장 가격의 중앙값. `MISSING`이면 NULL | 원 / 품목 단위 |
| `valid_market_count` | 정수 | 중앙값에 쓴 시장 수 | 곳 |
| `missing_market_count` | 정수 | 값이 `-`인 시장 수 | 곳 |
| `calc_rule_version` | 문자열 | 계산 규칙 이름(서비스 `REGION_MEDIAN_V1`) | |
| `collection_ref` | 문자열 | 수집 실패 참조(현재 NULL) | |
| `created_at`, `updated_at` | DATETIME | 적재·갱신 시각(KST) | |

`service-forecast`의 입력은 이 값을 내보낸 4열 CSV다([계약 4장](service-forecast-contract.md#4-입력-csv-계약)).

| 열 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `source_region_code` | 문자열 | 지역 코드 | |
| `product_code` | 문자열 | 서비스 품목의 품목 코드 | |
| `price_date` | `YYYY-MM-DD` | 조사일 | |
| `price` | 양의 십진수 | 지역 일별 대표가 | 원 / 품목 단위 |

### 2.5 품질 규칙

- 가격은 천 단위 쉼표를 지워 읽는다. `-`, 빈값, null은 결측이며 **0으로 바꾸지 않는다.**
- 시장 행의 0 이하 가격은 `QUARANTINE_NONPOSITIVE_PRICE`로 격리한다. 원본 행은 `rows.csv`·`quarantine.csv`에 남는다.
- 요청 구간 밖 날짜, 잘못된 날짜·가격 형식, 단위 불일치, 품목·품종·지역 불일치, 분류 못 한 행은 격리한다.
- 같은 키(품목·지역·시장·날짜·단위)에 같은 가격이 여러 번이면 하나로 합치고, 가격이 다르면 모두 격리한다.
- `평균`·`평년` 행은 시장 관측으로 쓰지 않는다(`평년`의 정의는 확인하지 못했다).
- 시장 코드를 모르는 시장은 `UNKNOWN`으로 두고 추정하거나 다른 시장과 합치지 않는다. 추가 9지역(수원·성남·고양·용인·천안·순천·안동·창원·제주)의 시장 코드는 비어 있다.
- 조사 행이 없는 날은 값을 만들지 않는다. 보간·대체·이상치 제거를 하지 않으며, 행이 없다는 것만으로 휴장이나 거래 없음으로 보지 않는다.
- 원본 응답은 인증 값을 `<REDACTED>`로 바꿔 저장하고 SHA-256으로 검증한다.

### 2.6 저장 위치

| 위치 | 내용 |
| --- | --- |
| `data/raw/kamis_runs/<run>/`, `data/processed/kamis_runs/<run>/` | `kamis-collect`의 원본과 정규화 CSV(git 제외) |
| `data/processed/frozen/<표본>/` | `kamis-freeze-market`의 고정 표본(git 제외) |
| `reports/kamis_runs/<run>/` | 품질 리포트(git 제외) |
| `<out-root>/{runs,processed,reports,frozen}/` | `kamis-daily` 산출물. 운영 서버의 경로는 이 저장소 밖이다 |
| 서비스 DB `price_daily_actual`, `price_daily_actual_market` | 서비스 실측 |

`.gitignore`는 `data/raw/`와 `data/processed/` 아래만 데이터 경로로 제외한다. 로컬에서 `--out-root`를 줄 때는 `data/raw/daily`처럼 그 아래를 지정한다.

## 3. KAMIS 관련 품목 소매가격

- SCRUM-115 모델 탐색에서 "관련 품목 가격" 특징을 시험하려고 받았다. **운영 모델에는 쓰지 않는다.**
- 범위([`config/kamis_related_catalog.json`](../config/kamis_related_catalog.json)): 춘천(3211)·전주(3511)·수원(3111) × 깐마늘(국산)·대파·배(신고)·감귤(노지), 등급 상품(`04`), 120건(2026-12-10, [scrum115-model-search.md](scrum115-model-search.md) 10장). 요청한 기간은 확인하지 못했다.
- 열, 품질 규칙, 인증 키는 2장과 같다. 탐색 설정은 `data/processed/frozen/scrum115_related_v1`에서 읽는다(git 제외). 마늘의 `깐마늘(국산)(1kg)` 종류명은 당시 연구 리더에서 단위 1kg으로 읽었다.
- 서비스 DB에는 적재하지 않는다.

## 4. 가락시장 도매 정산

- 출처: aT `katSale/trades`(`https://apis.data.go.kr/B552845/katSale/trades`), 가락시장(`110001`). 품목×거래일마다 요청 하나(1,000행을 넘으면 페이지 추가).
- 쓰임: 소매·도매 가격 차 특징. `lgbm-spread-v1`은 코드에 있지만 **운영 전환을 보류했고 운영 모델에는 쓰지 않는다**([scrum125-wholesale-spread-model.md](scrum125-wholesale-spread-model.md)).
- 품목([`config/wholesale_items.json`](../config/wholesale_items.json)): 양파, 사과, 바나나, 깐마늘, 당근, 토마토, 고구마, 대파, 시금치, 청양고추, 팽이버섯 11종을 수집한다. 상추(적)는 대응 품종이 없어 뺐다. 모델 특징에는 양파·사과만 쓴다.
- 수집 기간(2026-12-11 기록): 양파·사과 2019-09-02 ~ 2026-12-10, 나머지 9품목 2025-04-08 ~ 2026-12-10.

`wholesale_daily.csv`의 열([`collection/wholesale_daily.py`](../src/agrihungry_ml/collection/wholesale_daily.py)):

| 열 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `item_key` | 문자열 | 품목 키 | |
| `trade_date` | 날짜 | 정산일 | |
| `quantity_kg` | 소수 | 하루 거래 물량 합 | kg |
| `amount_krw` | 정수 | 하루 거래 금액 합 | 원 |
| `row_count` | 정수 | 합친 정산 행 수 | 행 |

- 품질 규칙: 단위가 kg이고 물량과 금액이 모두 양수인 행만 합친다. kg당 도매가는 금액 합 / 물량 합이다. 일요일은 요청하지 않는다. 최근 3일의 빈 응답은 저장하지 않고 다음에 다시 묻고, 더 오래된 빈 날은 물량 0으로 기록한다. 같은 날이 두 번 있으면 마지막 줄을 쓰고 깨진 줄은 건너뛴다.
- 저장: `--data-dir` 아래 `wholesale_daily.csv`, `raw/110001/`, `calls.jsonl`. 문서에 적힌 로컬 경로는 `data/raw/kat_sale/`(git 제외)다. 서비스 DB 테이블은 없다.
- `model-search --stage collect-wholesale`은 양파·사과의 원본만 받는 연구용 수집이다.

## 5. 기상청 ASOS 일자료

- 출처: 기상청 지상(종관, ASOS) 일자료 `AsosDalyInfoService/getWthrDataList`(공공데이터포털). 지점마다 페이지(999행)로 요청한다.
- 쓰임: SCRUM-115 날씨 특징 실험에만 썼다. 이득이 잡음 수준이라 **운영 모델에 넣지 않았다**([scrum115-boosting-candidate.md](scrum115-boosting-candidate.md) 9장).
- 범위: 2019-09-01 ~ 2026-11-29, 50,291행. 지점([`config/kma_asos_stations.json`](../config/kma_asos_stations.json)) 19곳: 춘천, 강릉, 서울, 수원, 청주, 안동, 포항, 전주, 창원, 목포, 순천, 제주, 천안, 의령군, 영주, 청송군, 의성, 합천, 밀양. 지역 대응과 주산지 지점 선택의 거리 근거는 확인되지 않은 어림이다.

`data/processed/weather/asos_daily.csv`의 열([`collection/kma_asos.py`](../src/agrihungry_ml/collection/kma_asos.py)):

| 열 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `stn_id` | 문자열 | 관측 지점 번호 | |
| `date` | 날짜 | 관측일 | |
| `avg_ta` | 소수 | 평균 기온(`avgTa`) | ℃ |
| `min_ta` | 소수 | 최저 기온(`minTa`) | ℃ |
| `max_ta` | 소수 | 최고 기온(`maxTa`) | ℃ |
| `sum_rn` | 소수 | 일 강수량(`sumRn`) | mm |

- 품질 규칙: 빈값은 CSV에 빈칸으로 둔다. 특징 계산에서는 기온이 관측된 날의 빈 강수량을 0.0으로, 기온도 없는 날은 결측으로 읽는다(자료를 관측해 정한 해석이며 공식 문서로 확인하지 못했다). 같은 지점·날짜가 두 번이면 오류로 멈춘다.
- 저장: 원본 `data/raw/kma_asos/`, 합친 CSV `data/processed/weather/`(git 제외). 서비스 DB 테이블은 없다.

## 6. NAVER 검색 추이

- 출처: NAVER API HUB `search-trend`(`https://naverapihub.apigw.ntruss.com/search-trend/v1/search`), 일 단위.
- 쓰임: SCRUM-115 외부 입력 실험에만 썼다. **운영 모델에 넣지 않았다.**
- 범위: 2019-09-01 ~ 2026-11-29, 양파·사과 각 1요청. 키워드 그룹은 `<품목> 가격`·`<품목>값`·`<품목> 시세` 묶음(`onion_price`, `apple_price`)과 품목명 하나(`onion`, `apple`)다.

정규화한 CSV는 만들지 않고 원본 JSON을 읽는다([`collection/naver_trend.py`](../src/agrihungry_ml/collection/naver_trend.py)). 쓰는 필드:

| 필드 | 형 | 뜻 | 단위 |
| --- | --- | --- | --- |
| `results[].title` | 문자열 | 키워드 그룹 이름 | |
| `results[].data[].period` | 날짜 | 검색일 | |
| `results[].data[].ratio` | 소수 | 요청 전체 기간·그룹의 최댓값을 100으로 한 상대 검색량 | 상대값 |

- 품질 규칙: 응답에 없는 날은 결측(NaN), 0은 0 그대로 둔다. 미래 값이 섞이지 않게 폴드마다 학습 구간 최댓값으로 다시 정규화하며, 그 최댓값이 0이면 그 폴드에서는 결측이다.
- 저장: 설정 `config/model_search.toml`의 `data/raw/naver_trend/`(git 제외). 서비스 DB 테이블은 없다.

## 7. 서비스 DB 적재 현황 (2026-12-23 조회 기준)

건수와 기간만 읽기 전용으로 조회한 값이다. 일일 배치가 돌면 달라진다.

| 항목 | 값 |
| --- | --- |
| 일별 소매가 실측 `price_daily_actual` | 152,919행 |
| 가격 일자 | 2022-11-30 ~ 2026-12-18 |
| 지역 / 품목 / 지역·품목 조합 | 14 / 12 / 166 |
| 예측 배치 / 예측 결과 | 13개 / 8,632행 |
| 예측 모델 | `lgbm-price-v1` |

예측 배치와 결과는 `price_prediction_batch`·`price_prediction_result`에 적재한다. 위 건수에 도매·기상·검색 자료는 없다.

## 8. 모델 학습·평가에 쓴 범위

**운영 모델 `lgbm-price-v1`은 저장된 모델 파일 없이 실행할 때마다 정보 기준일(기준일 − 1일)까지의 전체 소매 이력으로 새로 학습한다**
([계약 3.1](service-forecast-contract.md#31-lgbm-price-v1--가격-전용-운영-모델-lgbm-spread-v1의-바탕)). 설정과 평가에 쓴 구간은 다음과 같다.

| 단계 | 자료 | 분할 | 문서 |
| --- | --- | --- | --- |
| 설정 선택·시험(SCRUM-115) | 14지역 × 양파·사과 | 학습 ~2024-11-29, 조정 2024-11-30 ~ 2025-11-29, 시험 2025-11-30 ~ 2026-11-29 | [scrum115-boosting-candidate.md](scrum115-boosting-candidate.md) |
| 모델·전처리 비교(SCRUM-115) | 같은 표본 | rolling-origin 9구간(2024-03-01 ~ 2026-05-31), 봉인 구간 2026-06-01 ~ 11-29 | [scrum115-model-search.md](scrum115-model-search.md) 2장 |
| 12품목 교차검증(SCRUM-121) | 166시리즈 | 9구간 rolling-origin, 2026-05-31에서 자름 | [scrum121-item-expansion.md](scrum121-item-expansion.md) 7장 |
| 개선 시험(SCRUM-127) | 166시리즈 | F1~F6으로 고르고 F7~F9로 확인한 뒤 봉인 구간을 한 번 확인 | [scrum127-forecast-improvements.md](scrum127-forecast-improvements.md) |

이 평가는 과거 구간의 결과이며 운영 정확도를 보증하지 않는다. 봉인 구간은 이미 열어 썼으므로 다음 독립 확인에는 새 자료가 필요하다.

## 9. 다시 수집하는 방법

아래 명령 중 `--send`가 없는 계획 출력 외에는 **실제 요청을 보낸다.** 설치와 종료 코드는 [README](../README.md#실행--점검-명령)를 본다.

### 9.1 인증 키

값은 저장소·문서·명령줄에 적지 않는다. 환경 변수나 저장소 루트의 `.env.local`(git 제외)에 넣는다
([README 인증 정보 입력](../README.md#인증-정보-입력)).

| 데이터셋 | 키 이름 | 넣는 위치 |
| --- | --- | --- |
| KAMIS 소매(관련 품목 포함) | `KAMIS_CERT_ID`, `KAMIS_CERT_KEY` | 환경 변수 또는 `.env.local`(`kamis-collect`는 `--env-file`도 가능) |
| 도매 정산, 기상 ASOS | `KMA_SERVICE_KEY`(공공데이터포털 서비스 키) | 환경 변수, `.env.local` 또는 `--env-file` |
| NAVER 검색 추이 | `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET` | 환경 변수 또는 `--env-file`(`.env.local`은 자동으로 읽지 않음) |

### 9.2 명령

```powershell
# KAMIS 서비스 조합 과거 이력: 먼저 계획만 출력(요청 없음)
uv run agrihungry-ml kamis-collect --catalog config/kamis_service_catalog.json --service --start 2022-11-30 --end 2026-12-22 --run-dir data/raw/kamis_runs/<run>
# 전송: 요청 예산 필수. 같은 인자로 다시 실행하면 이어 받는다
uv run agrihungry-ml kamis-collect --catalog config/kamis_service_catalog.json --service --start 2022-11-30 --end 2026-12-22 --run-dir data/raw/kamis_runs/<run> --send --max-requests 1000
uv run agrihungry-ml kamis-freeze-market --run-dir data/raw/kamis_runs/<run> --out data/processed/frozen/<표본>
# KAMIS 일일 수집(기본 어제 하루)
uv run agrihungry-ml kamis-daily --out-root data/raw/daily
# 관련 품목(실험)
uv run agrihungry-ml kamis-collect --catalog config/kamis_related_catalog.json --start <시작일> --end <끝일> --run-dir data/raw/kamis_runs/<run> --send --max-requests <상한>
# 도매 정산(인자 없이는 최근 14일 중 빠진 날)
uv run agrihungry-ml wholesale-collect --data-dir data/raw/kat_sale/<폴더>
# 기상(기본 기간 2019-09-01 ~ 2026-11-29)
uv run agrihungry-ml weather-collect --max-requests 200
# 검색 추이(연구 의존성 필요, 기간은 코드에 고정)
uv sync --locked --group research
uv run agrihungry-ml model-search --stage collect-trend --env-file <키 파일>
```

### 9.3 요청 예산과 주의

- KAMIS: 공식 쿼터는 확인하지 못했다. 수집기는 직렬, 요청 간격 2초(프로젝트 선택)이며 실행당 상한은 1,000건이다. 서비스 166조합의 하루치는 166건이고,
  위 2022-11-30 ~ 2026-12-22 계획은 996건이다. `000` 외의 인증·요청 오류나 알 수 없는 응답 구조를 만나면 멈춘다(`001` 값 없음은 정상 완료).
- 과거 값은 원천이 바뀌거나 보존되지 않을 수 있어 다시 받은 결과가 이전과 같다고 보장하지 않는다.
- `kamis-daily`는 이어받기가 없고 실행할 때마다 새로 받는다.
- 도매: 요청 간격 0.5초 이상, 실행당 기본 600건, 하루 상한 5,000건. 긴 과거 기간은 `--start`·`--end`·`--max-requests`를 지정하고 상한에 걸리면 다시 실행한다.
- 기상: 요청 간격 1초 이상, 수집 폴더당 상한 200건. 저장된 페이지는 다시 요청하지 않는다.
- NAVER: 수집 폴더당 상한 50건, 저장된 요청은 반복하지 않는다. 비율은 요청 기간에 따라 달라진다.
- 도매·기상·검색 연구 결과의 재현 조건은 해당 SCRUM 문서를 따른다.

## 10. 원값을 저장소에 두지 않는 이유, 출처, 한계

- 가격 원값 파일은 저장소에 올리지 않는다(2026-12-23 결정). 이 저장소는 공개 저장소이고 **KAMIS 이용·재배포 조건은 확인하지 못했다**
  ([price-data-contract.md](price-data-contract.md)의 미정 항목). 대신 이 문서의 출처, 범위, 열 정의, 품질 규칙, 수집 방법을 남긴다.
  다른 원천(aT, 기상청, NAVER)의 이용·재배포 조건도 이 저장소에서 확인하지 않았고 그 수집 파일도 올리지 않는다.
- 출처: 소매가격은 KAMIS, 도매 정산은 aT, 기상은 기상청(ASOS, 공공데이터포털), 검색 추이는 NAVER API HUB.
  원천이 요구하는 출처 표시 문구는 확인하지 못했다.
- 한계
  - 소매가는 조사일(관측한 범위에서는 대부분 평일)만 있고 계절 품목은 공백이 있다.
  - 지역 값은 그날 조사된 시장들의 중앙값이라 시장 구성이 바뀌면 값의 성격도 바뀐다. 특정 시장의 거래 가격이 아니다.
  - 지역·품목마다 이력 길이가 다르다.
  - 고정 표본과 원본은 수집을 실행한 환경에만 있어 GitHub에서 내려받을 수 없다.
  - 실험용 데이터셋은 문서에 적힌 날짜 이후 갱신하지 않았을 수 있으며, 운영에서 계속 수집되는지는 이 저장소에서 확인하지 못했다(KAMIS 일일 수집 제외).
