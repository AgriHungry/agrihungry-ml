# 운영용 가격 예측 산출물 계약 `service-forecast` (SCRUM-116)

> **상태: 운영 참고용(`SERVICE_REFERENCE`). 정확도를 보증하지 않습니다.** 사용자 결정(2026-12-09): 예측은 결과가 나쁘더라도 운영에 낸다.
> **운영 모델은 `lgbm-price-v1`(가격 전용)입니다.** 일일 배치는 `--model lgbm-price-v1`로 실행합니다. `--model`을 생략할 때의 코드 기본값은 `lgbm-spread-v1`(SCRUM-125, 2026-12-11 추가)이지만 스프레드 모델은 운영 전환을 보류했습니다(양파·사과만 쓰는 이득이 가격 전용과 통계적으로 구별되지 않음, [SCRUM-125](scrum125-wholesale-spread-model.md)). SCRUM-127의 개선 시험(예년 변화율 특징·예측 폭 줄이기·구간 보정)도 모두 채택하지 않아 서비스 모델은 바뀌지 않았습니다([SCRUM-127](scrum127-forecast-improvements.md)). 이 문서의 명령·입력·산출물·검사는 모델과 무관한 **바꿔 끼울 수 있는 경로**입니다.
> 표기: **[관측]** 잰 값 · **[선택]** 이 작업에서 정한 것과 이유 · **미확인**. 가격 원값은 적지 않습니다(집계 지표만). BE·FE·운영 배치 스크립트는 이 문서의 범위 밖입니다(배치 스크립트는 BE 저장소 `deploy/batch/`에 있습니다).

## 1. 한 줄 요약

가격 이력 CSV와 기준일을 받아, 모델을 **학습한 뒤** 서비스 카탈로그의 **서비스 조합**(SCRUM-121: 12품목, 166조합) × +1·7·14·28일의 점 예측(과 모델이 내면 10~90% 구간)을 만들고, **내보내기 전 검사를 모두 통과하면** 파일 두 개(`forecast_artifact.json` 본문, `forecast-batch.json` v2 머리)를 씁니다. 하나라도 어기면 파일 없이 종료 코드 4. 학습된 모델 파일은 보관하지 않고 매 실행마다 처음부터 학습합니다.

## 2. 실행

```powershell
# 운영과 같은 가격 전용 모델
uv run agrihungry-ml service-forecast --model lgbm-price-v1 `
  --history-csv price_history.csv --base-date 2026-12-10 --out-dir out/20261210
# 스프레드 모델(코드 기본값, 운영 전환 보류): 도매 일 집계를 함께 줍니다
uv run agrihungry-ml service-forecast `
  --history-csv price_history.csv --wholesale-csv wholesale/wholesale_daily.csv `
  --base-date 2026-12-10 --out-dir out/20261210
# 컨테이너 (네트워크·자격 증명 불필요, 읽기: CSV, 쓰기: out-dir)
docker run --rm --network none --memory 1g -v <호스트 폴더>:/data agrihungry-ml:<태그> `
  service-forecast --model lgbm-price-v1 --history-csv /data/price_history.csv `
  --base-date 2026-12-10 --out-dir /data/out
```

| 인자 | 기본 | 뜻 |
| --- | --- | --- |
| `--history-csv` | (필수) | 4장 입력 CSV |
| `--out-dir` | (필수) | 산출물 폴더. 검사에 실패하면 만들지 않습니다 |
| `--base-date` | 오늘(Asia/Seoul) | 예측을 만드는 날. 타깃일 = 기준일 + h |
| `--lag` | 1 | 가용 지연. **정보 기준일 = 기준일 − lag**, 이 날짜 이하의 가격만 씁니다(기존 규칙과 같음) |
| `--generated-at` | 지금(KST) | `YYYY-MM-DDTHH:MM:SS`, offset 없음. 테스트·재현 때 고정 |
| `--model` | `lgbm-spread-v1`(코드 기본값. 운영은 `lgbm-price-v1`로 지정) | 모델 구현(`lgbm-price-v1`·`lgbm-spread-v1`). 이름이 곧 `model_version`이고 `batch_key`의 앞부분(예외: `lgbm-spread-v1`이 전 시리즈 가격 전용이면 `lgbm-price-v1`로 기록, 3.2) |
| `--wholesale-csv` | (없음) | `wholesale-collect`의 `wholesale_daily.csv`([SCRUM-125](scrum125-wholesale-spread-model.md)). 없거나 못 쓰면 **가격 전용으로 산출물을 냅니다**. `lgbm-price-v1`은 읽지 않음 |
| `--wholesale-lag` | 1 | 도매 가용 지연(일). 도매 기준일 = min(기준일 − 이 값, 정보 기준일) |
| `--wholesale-mapping` | `config/wholesale_items.json` | 품목 대응과 모델 사용 품목 |
| `--catalog` | `config/kamis_service_catalog.json` | 지역·서비스 품목·서비스 조합의 출처(작업 폴더 기준 상대 경로). `items[].service`가 있는 품목이 서비스 품목이고 `service.excluded_regions`의 지역은 그 품목의 조합이 아닙니다 |

**종료 코드**(`kamis-daily`처럼 stdout은 한 줄 JSON이고 가격 값은 찍지 않습니다. 진단은 stderr에 고정 코드로):

| 코드 | 뜻 | `status` |
| --- | --- | --- |
| 0 | 파일을 썼음, 또는 같은 내용의 파일이 이미 있음 | `CREATED` / `UNCHANGED` |
| 2 | 사용 오류(인자) | `USAGE_ERROR` |
| 3 | 입력 CSV·카탈로그·`--generated-at` 불량, 기존 출력과 내용이 달라 충돌, 예상 못 한 오류 | `INPUT_ERROR` / `OUTPUT_CONFLICT` / `FAILED` |
| 4 | **내보내기 전 검사 실패 — 산출물 없음** | `CHECK_FAILED` |
| 6 | LightGBM·NumPy를 불러올 수 없음(예: OpenMP 라이브러리 없음) | `DEPENDENCY_MISSING` |

stdout 한 줄 JSON 키: `command, status, reason, model_version, requested_model_version, base_date, batch_key, series_total, series_with_predictions, series_missing, prediction_points, forecast_sha256, elapsed_seconds, peak_memory_mb, wholesale_status, series_by_route, exit_code`(해당 없는 값은 `null`). `requested_model_version`은 `--model`로 고른 이름이고, 산출물을 쓴 실행의 `model_version`·`batch_key`는 머리에 기록한 값입니다(3.2에 해당하면 두 이름이 다름. 산출물을 쓰지 못한 실행의 `model_version`은 `--model` 값). `reason`은 고정 코드(4·5장 목록)이며 입력 값을 인용하지 않습니다. 입력 오류는 stderr에 `error: <코드> (line N)`으로 줄 번호를 냅니다.

같은 `--out-dir`에 다시 실행하면 내용이 같을 때 `UNCHANGED`(파일 불변), 다르면 덮어쓰지 않고 `OUTPUT_CONFLICT`(3). 본문을 먼저, 머리를 **나중에** 씁니다(머리가 있으면 완성된 산출물).

## 3. 모델 인터페이스와 현재 구현

[`models/service_models.py`](../src/agrihungry_ml/models/service_models.py)의 `ServiceModel`: `name`(= `model_version`), `evaluation_id`(머리의 근거 문자열), `run(history, base_date=, lag=)` → 시리즈·horizon별 `Forecast(point, lower, upper)`와 "예측하지 못한 시리즈 → 사유 코드". 모델은 정보 기준일 이후 행을 **받지 못합니다**(러너가 먼저 자름). 모델이 돌려준 값은 모델과 무관한 같은 검사(7장)를 받으므로 새 모델이 검사를 약화시킬 수 없습니다. 모델을 더하려면 클래스를 만들어 `MODELS`에 등록하면 됩니다(지금은 `lgbm-price-v1`(운영)과 `lgbm-spread-v1`(코드 기본값)). 구간이 없는 모델은 `lower_bound`·`upper_bound`를 **둘 다 null**로 내고 본문의 `interval`이 `null`입니다(하나만 null이면 검사에서 거부).

### 3.1 `lgbm-price-v1` — 가격 전용 (운영 모델, `lgbm-spread-v1`의 바탕)

- LightGBM 가격 전용(날씨 없음) `BoostingLogRatio`([SCRUM-115](scrum115-boosting-candidate.md))의 점 모델 + 10%·90% 분위수 모델. 목표 `log(실측 / 마지막 관측)`, 특징 20개, 지평(h)별 모델 하나(전 시리즈 합동).
- **설정은 상수로 고정**: `num_leaves=7`, 트리 100, 목적함수 L1(`regression_l1`), 특징 집합 `full`(교차 지역 포함), 학습률 0.05, `min_child_samples=50`, 열·행 샘플링 0.8(bagging 주기 1), L2 정규화 1.0, 시드 115, `deterministic=True`, 행 단위(row-wise) 학습, **스레드 4 고정**. 출처: SCRUM-115 조정 구간(2024-11-30~2025-11-29)에서 사전 고정 격자 24개 중 고른 `leaves7_trees100_l1_full`(점수 0.9736). 이 작업에서 **새 튜닝·새 시험 구간 평가는 하지 않았습니다**(시험 구간을 다시 보지 않음). 코드: `service_models.LGBM_CONFIG_FIELDS`.
- **학습**: 정보 기준일까지의 전체 이력으로 한 번. 학습 표본 = 정보 기준일 이하의 관측일을 타깃으로, 각 h에 대해 기준일 `타깃 − h`·정보 시점 `타깃 − h − lag`의 특징(그 시점까지의 가격만 사용, 같은 품목 다른 지역도 같은 시점으로 자름). 타깃이 정보 기준일 이하이므로 라벨도 그 시점에 알 수 있는 것만 씁니다. 코드에 두 가지 단언이 있습니다(정보 기준일 이후 행이 모델에 들어오면 실패, 학습 라벨의 타깃이 정보 시점 이후면 실패).
- **예측**: 시리즈마다 정보 기준일 시점의 특징 + 타깃일 달력 특징. `예측가 = 마지막 관측 × exp(예측 로그 비율)`.
- **예측하지 못하는 시리즈**(예측 없이 사유 기록, 본문 `internal_no_result_reason`): `NO_OBSERVATION_BY_CUTOFF`(정보 기준일까지 관측 없음), `LAST_OBSERVATION_OLDER_THAN_LIMIT`(마지막 관측이 정보 기준일보다 7일 넘게 전), `TOO_FEW_OBSERVATIONS_IN_28D`(28일 창에 관측 3개 미만), `NO_MODEL_FOR_HORIZON`(어떤 h의 학습 표본이 100개 미만이라 모델이 없음). 앞 셋은 SCRUM-115의 기권 규칙(평균회귀와 동일)입니다. 한 시리즈는 4개 h를 모두 내거나 하나도 내지 않습니다.
- **구간 규칙 [선택]**: 점 모델과 두 분위수 모델은 따로 학습되어 점이 `[하한, 상한]` 밖에 놓일 수 있습니다. 이때 **구간을 점이 들어가도록 넓힙니다**(`하한 = min(하한, 점)`, `상한 = max(상한, 점)`; 점은 움직이지 않고 구간은 줄이지 않음). 이유: 점을 움직이면 평가한 예측값이 바뀌고, 분위수를 정렬해 맞추면 모델이 낸 값이 아닌 것이 됩니다. 넓히는 것은 포함률을 높이는 쪽(보수적)입니다. 넓힌 점의 수는 본문 `model.interval_points_widened_to_contain_point`에 남깁니다. 반면 **분위수가 교차**(`하한 > 상한`)한 경우는 모델 이상 신호로 보고 고치지 않고 **거부**합니다(`LOWER_BOUND_ABOVE_UPPER_BOUND`, 종료 4). [관측] 14지역 로컬 표본 한 번 실행에서 112개 중 1개가 넓혀졌고 교차는 없었습니다.
- `evaluation_id` = `scrum115-boosting-v1-test-20251130-20261129`: SCRUM-115 시험 평가(시험 구간 2025-11-30~2026-11-29)를 가리키는 고정 문자열입니다.

### 3.2 `lgbm-spread-v1` — 코드 기본값, 운영 전환 보류 (SCRUM-125)

- 3.1과 같은 설정·구조·학습 표본·기권 규칙·구간 규칙에 특징 2개(`wh_spread`, `wh_spread_dev`: 가락시장 소매·도매 가격 차)를 더합니다. 지금 스프레드를 쓰는 품목은 양파·사과이고 나머지는 결측입니다.
- 도매 자료의 지연·누락 규칙(마지막 도매가 재사용 7일, 품목·전체 가격 전용 전환)은 [SCRUM-125 5장](scrum125-wholesale-spread-model.md#5-수집-공백-규칙). **도매 문제로는 종료 3·4가 나지 않습니다.** 스프레드 결과가 7장 검사에 실패하면 가격 전용으로 다시 계산해 같은 검사를 받습니다.
- `evaluation_id` = `scrum125-spread-cv9-20240301-20260531`(교차검증 근거: [SCRUM-125 6장](scrum125-wholesale-spread-model.md#6-교차검증)).
- 본문 `model.wholesale`: `status`(`OK`, `NOT_PROVIDED`, `FILE_UNUSABLE`, `NO_USABLE_ITEM`, `MAPPING_…`, `UNEXPECTED_…`, `SPREAD_FAILED_CHECK_…`), `lag_days`, `cutoff`, `max_reuse_days`, `rows_used`, `lines_skipped`, `used_rows_sha256`, `items{품목: last_day, age_days, history_days, route}`, `series_by_route`. BE가 검사하는 머리 10개 키와 `series[]`의 모양은 그대로입니다(본문 `model`은 설명용). 같은 `--out-dir`에 다른 도매 값으로 다시 실행하면 `OUTPUT_CONFLICT`입니다.
- **기록하는 이름(SCRUM-175):** **모든 시리즈가 가격 전용**인 실행(`series_by_route`가 `PRICE_ONLY_ALL`뿐: 도매 CSV 없음, 도매 준비 실패·예외, 검사 실패 뒤 재계산)은 예측값이 같은 입력의 `lgbm-price-v1`과 같으므로 머리의 `model_version`·`evaluation_id`·`batch_key`와 본문 `model_version`을 `lgbm-price-v1`의 값으로 씁니다. 이때만 본문 `model.wholesale.requested_model_version` = `lgbm-spread-v1`이 생기고, stdout의 `requested_model_version`과 `model_version`이 다릅니다. 본문 `model.name`은 `lgbm_log_ratio_price_spread` 그대로입니다(요청한 모델의 설명). **일부 시리즈만** 가격 전용인 실행은 `lgbm-spread-v1`로 기록합니다.
  - 따라서 같은 기준일의 `lgbm-price-v1` 실행과 `batch_key`가 같아질 수 있습니다. 두 본문은 `model` 절이 달라 `forecast_sha256`이 다르고, 같은 `--out-dir`에 쓰면 `OUTPUT_CONFLICT`입니다. 서로 다른 폴더의 산출물을 둘 다 BE에 적재할 때 BE가 같은 `batch_key`를 어떻게 처리하는지는 이 계약이 정하지 않습니다(**미확인**).

### 3.3 `lgbm-price-v2` — 추가하지 않음 (SCRUM-127)

예년의 향후 변화율 특징·예측 폭 줄이기·구간 보정을 시험했지만 채택 기준을 통과하지 못해 `lgbm-price-v2`라는 모델은 **등록하지 않았습니다**. `--model`의 선택지, 산출물 모양, 구간 규칙은 위 그대로입니다. 근거: [SCRUM-127](scrum127-forecast-improvements.md).

## 4. 입력 CSV 계약

UTF-8(BOM 허용), 쉼표 구분, 헤더가 **정확히** 아래 4개 열(순서 포함, 열 추가 불가). 한 행 = 한 (지역, 품목, 날짜)의 일별 대표가(운영 DB `price_daily_actual`의 지역 중앙값 `REGION_MEDIAN_V1`을 내보낸 값).

| 열 | 형식 | 대응 |
| --- | --- | --- |
| `source_region_code` | 문자열 | 카탈로그 `regions[].country_code`(14개: 3111 3112 3138 3145 3211 3214 3311 3411 3511 3613 3711 3714 3814 3911). 산출물의 `source_region_code`와 같은 값 |
| `product_code` | 문자열 | 카탈로그의 **서비스 품목** `items[].item_code`: `245` 양파, `411` 사과, `418` 바나나, `232` 당근, `258` 깐마늘, `225` 토마토, `151` 고구마, `246` 대파, `213` 시금치, `242` 청양고추, `214` 상추, `316` 팽이버섯(배추 211·무 231 등 서비스 품목이 아닌 코드는 `UNKNOWN_PRODUCT_CODE`). 산출물의 `product_code`와 같은 값 |
| `price_date` | `YYYY-MM-DD` | 하이픈 형식만(`20261101`은 거부) |
| `price` | 양의 유한 십진수 | 0 초과 10^10 미만. 소수 허용 |

**품목 식별을 BE가 되찾는 방법**: CSV의 `product_code`(= 카탈로그 `item_code`)가 서비스 품목 안에서 유일하므로(카탈로그 로드 때 검사), 나머지 식별 필드 `category_code, variety_code, grade_code, unit`은 카탈로그에서 정해져 산출물에 그대로 실립니다(12품목의 값은 [SCRUM-121 9장](scrum121-item-expansion.md#9-be에-넘길-품목-식별-값)). CSV에는 이 값을 따로 싣지 않습니다(중복·불일치 여지를 없앰). 따라서 CSV를 만드는 쪽은 **단위까지 같은 품목의 값**만 담아야 합니다. BE가 이미 쓰는 `category_code, product_code, variety_code, grade_code, unit, source_region_code`와 이름·의미가 같습니다.

**서비스 조합이 아닌 행 [선택]**: 서비스 품목이지만 카탈로그에서 제외한 지역(`3112` 바나나, `3211` 시금치)의 행은 다른 행과 같은 형식·중복 검사를 받은 뒤 **읽고 버립니다**(학습·예측에 쓰지 않음, 산출물에 시리즈 없음). 개수는 `rows_total − rows_used − rows_ignored_after_cutoff`입니다. BE가 그 조합을 갖고 있어도 배치 전체가 실패하지 않게 하기 위해서입니다.

**이상 입력 처리 [선택]: 정리하지 않고 거부합니다.** 파일 전체를 엄격히 읽어, 아래 중 하나라도 있으면 산출물 없이 종료 3과 고정 코드·줄 번호:

| 코드 | 조건 |
| --- | --- |
| `HEADER_MISMATCH` | 헤더가 4개 열과 다름(열 추가·순서 바뀜 포함) |
| `WRONG_COLUMN_COUNT` / `CSV_SYNTAX` | 열 수가 다름 / CSV 문법 오류 |
| `EMPTY_VALUE` | 빈 값 |
| `UNKNOWN_REGION_CODE` / `UNKNOWN_PRODUCT_CODE` | 카탈로그 밖 코드(공백 등 보정 없음) |
| `INVALID_DATE` | 형식이 `YYYY-MM-DD`가 아니거나 없는 날짜 |
| `INVALID_PRICE` / `NONPOSITIVE_PRICE` / `PRICE_OUT_OF_RANGE` | 숫자 아님·NaN·무한 / 0 이하 / 10^10 이상. 수집기는 0 이하 시장 가격을 유효 관측으로 내지 않고 격리하므로(SCRUM-126) 정상 이력에는 나오지 않습니다 |
| `DUPLICATE_ROW` | 같은 (지역, 품목, 날짜)가 두 번(값이 같아도) |
| `HISTORY_CSV_HAS_NO_ROWS` / `HISTORY_CSV_NOT_UTF8` / `HISTORY_CSV_UNREADABLE` | 데이터 행 없음 / UTF-8 아님 / 읽을 수 없음 |

이유: 값을 조용히 고치거나 건너뛰면 어떤 이력으로 학습했는지 알 수 없게 되므로, 내보내는 쪽(운영 배치)이 문제를 보고받는 편이 낫습니다. 빈 줄은 건너뜁니다. 행 순서는 상관없습니다(내부에서 정렬, 순서가 달라도 같은 결과).

**기준일 이후 날짜 [선택]**: `price_date > 기준일 − lag`인 행은 **형식 검사는 받지만 읽고 나서 버립니다**(학습·특징·마지막 관측 어디에도 쓰지 않음). 본문 `input.rows_ignored_after_cutoff`에 개수만 남깁니다. 따라서 CSV에 기준일 당일 이후 값이 섞여 있어도 산출물은 같습니다. 단 `input.csv_sha256`은 파일 전체의 해시라 파일이 다르면 달라집니다. 사용한 행만의 해시 `input.used_rows_sha256`는 달라지지 않습니다.

## 5. 산출물

두 파일(UTF-8, 키 정렬, 들여쓰기 2, 마지막 개행). **같은 입력·같은 코드·같은 `--generated-at`이면 바이트 동일**합니다(같은 폴더·다른 폴더, Windows 호스트와 Linux 컨테이너에서 숫자가 같음을 확인 [관측]; 단 본문 `code.git_commit`은 이미지 빌드에 따라 다름).

### 5.1 머리 `forecast-batch.json` (기존 v2 머리, 키 10개 그대로)

| 키 | 값 |
| --- | --- |
| `artifact_schema` | `2` |
| `artifact_id` | `agrihungry-forecast-batch-v2` |
| `batch_key` | `<model_version>-<yyyymmdd(기준일)>` 예: `lgbm-price-v1-20261210`. 1~64자 `[A-Za-z0-9][A-Za-z0-9._-]*` |
| `model_version` | 예측을 만든 모델 이름. 예: `lgbm-price-v1`(같은 규칙, 예외는 3.2) |
| `generated_at` | KST, offset 없음, `YYYY-MM-DDTHH:MM:SS` |
| `base_date` | `YYYY-MM-DD` |
| `prediction_interval` | `D1_D7_D14_D28`(기존 배치 라벨 유지) |
| `forecast_file` | `forecast_artifact.json` |
| `forecast_sha256` | 본문 파일의 sha256(소문자 16진) |
| `evaluation_id` | 모델이 가리키는 평가 근거 문자열(`lgbm-price-v1`은 위 3.1) |

### 5.2 본문 `forecast_artifact.json`

| 키 | 값 |
| --- | --- |
| `artifact_schema` / `artifact_id` | `1` / `agrihungry-service-forecast-v1` |
| `status` | `SERVICE_REFERENCE`(6장). `status_meaning`은 설명 문장 |
| `model_version`, `generated_at`, `base_date` | 머리와 같은 값 |
| `availability_lag_days`, `information_cutoff` | lag, `기준일 − lag` |
| `horizons_days` | `[1, 7, 14, 28]` |
| `interval` | 구간이 있는 모델: `{lower_quantile: 0.1, upper_quantile: 0.9, nominal_coverage: 0.8, calibrated: false}`. 없는 모델: `null` |
| `model` | 모델이 채우는 설명: 이름(`lgbm_log_ratio_price_only`, 스프레드 모델은 `lgbm_log_ratio_price_spread`), 고정 설정 `config`와 출처, 특징 이름 `features`, h별 학습 표본 수 `train_samples_by_horizon`, 학습 라벨 구간 `train_label_window`(타깃일 처음·끝), 구간 확장 점 수, 라이브러리 버전 |
| `input` | `csv_sha256`, `used_rows_sha256`, `rows_total`, `rows_used`, `rows_ignored_after_cutoff`, `first_price_date`·`last_price_date`(사용한 행 기준) |
| `code` | `package_version`, `git_commit`(환경변수 `AGRIHUNGRY_ML_COMMIT`, 이미지는 빌드 인자 `GIT_COMMIT`; 없으면 `null`) |
| `summary` | `series`(서비스 조합 수, 현재 166), `series_with_predictions`, `series_without_predictions`, `prediction_points`, `no_result_reasons`(사유별 개수) |
| `series[]` | 서비스 조합 전부(현재 166, 예측이 없어도 항목은 있음). 아래 |

`series[]` 항목: 식별 `category_code, product_code, variety_code, grade_code, unit, source_region_code`(기존 본문과 같은 이름), 내부용 `item_key`(카탈로그 `key`, 예: `onion`·`apple`·`garlic`), `last_valid_observed_date`, `age_days_at_cutoff`(정보 기준일 − 마지막 관측일), `observations_used`, `internal_no_result_reason`(예측이 있으면 `null`), `predictions[]`.

`predictions[]` 항목: `target_date`(기준일 + h), `horizon_days`(1·7·14·28), `predicted_price`, `lower_bound`, `upper_bound`. **금액은 DECIMAL(14,4)에 맞춰 소수 4자리로 반올림(HALF_UP)한 JSON 숫자**(기존 본문처럼 숫자 그대로, 문자열 아님). 구간이 없는 모델은 `lower_bound`·`upper_bound`가 둘 다 `null`. 예측이 없는 시리즈는 `predictions: []`(BE는 이를 결과 행 없음으로 처리; 한 시리즈는 4개 h를 모두 내거나 하나도 안 냄).

## 6. 상태값 `SERVICE_REFERENCE`

"운영에서 사용자에게 참고용으로 보여 주는 예측"입니다. **정확도를 보증하지 않으며** 승인된 수용 기준(허용 WAPE 등)을 통과했다는 뜻이 아닙니다([S44](scrum44-selection-policy.md)에는 승인 기준이 없음). 기존 `OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`(오프라인 persistence 산출물)와 구별되는 새 값이며, 기존 persistence 산출물·명령·배치 형식은 바꾸지 않았습니다.

## 7. 내보내기 전 검사

모두 통과해야 파일을 씁니다(첫 위반에서 종료 4, `reason`에 코드). 금액 검사는 DECIMAL(14,4) 반올림 후의 값에 합니다.

| 코드 | 규칙 |
| --- | --- |
| `UNKNOWN_SERIES_IN_OUTPUT`, `SERIES_BOTH_FORECAST_AND_SKIPPED` | 카탈로그의 서비스 조합 밖이거나, 예측과 건너뜀이 겹침 |
| `HORIZON_SET_INVALID` | 예측이 있는 시리즈는 h 1·7·14·28을 모두 가져야 함 |
| `MISSING_SERIES_WITHOUT_REASON` / `UNKNOWN_SKIP_REASON` | 예측 없는 시리즈에는 3.1의 알려진 사유가 있어야 함 |
| `PREDICTION_NOT_FINITE` / `_NONPOSITIVE` / `_OUT_OF_RANGE` / `_ROUNDS_NONPOSITIVE` | 점 예측은 유한·양수(4자리 반올림 후에도 양수)이고 10^10 미만. 하한·상한은 `LOWER_BOUND_*`·`UPPER_BOUND_*` |
| `INTERVAL_ONLY_ONE_BOUND` | 하한·상한 중 하나만 null |
| `INTERVAL_DECLARATION_MISMATCH` | 모델이 `interval`을 내는지 여부와 경계값 유무가 다름 |
| `LOWER_BOUND_ABOVE_UPPER_BOUND` | 구간 역전(3.1) |
| `PREDICTION_OUTSIDE_INTERVAL` | `하한 ≤ 점 ≤ 상한` 위반 |
| `PREDICTION_RATIO_OUT_OF_RANGE` | 점 예측이 그 시리즈 **마지막 유효 관측의 0.5~2배**(경계 포함) 밖. 구간 경계에는 적용하지 않음 |
| `FORECAST_WITHOUT_OBSERVATION`, `HISTORY_AFTER_CUTOFF` | 관측 없는 시리즈에 예측이 있음 / 정보 기준일 이후 이력이 모델에 들어감 |
| `LAST_OBSERVATION_TOO_OLD` | 예측이 있는 시리즈의 마지막 유효 관측이 정보 기준일보다 **7일 넘게** 전 |
| `TOO_FEW_SERIES_WITH_FORECAST` | 예측이 있는 시리즈가 **서비스 조합 수 × 24/28(올림) 미만**(현재 166개 중 143개 미만) |

**[선택] 나이 기준 7일**: 기존 persistence 정책(`Persistence.max_age_days = 7`)과 SCRUM-115 기권 규칙(평균회귀와 동일)을 그대로 따랐습니다. 이 규칙을 넘는 시리즈는 모델이 사유 `LAST_OBSERVATION_OLDER_THAN_LIMIT`로 건너뛰고, 검사는 "건너뛰지 않았는데 오래된" 경우를 막는 이중 안전장치입니다.
**[선택] 누락 문턱은 조합 수에 비례(24/28)**: 필요한 최소 시리즈 수 = `ceil(서비스 조합 수 × 24 / 28)`(`service_forecast.min_series_with_forecast`). 2품목 28조합이면 24, 현재 166조합이면 143(최대 23시리즈 누락 허용)입니다. 비율은 SCRUM-116의 24/28 그대로이며 낮추지 않았습니다. 시리즈 단위로 "예측을 만들 수 없음"(알려진 사유)인 경우만 빠질 수 있고, 한 시리즈의 일부 h만 빠지는 것은 문턱과 무관하게 항상 실패입니다.

비율이 같아도 **성격은 달라집니다**: 28조합에서는 한 품목(14시리즈)이 통째로 빠지면 실패였지만 166조합에서는 한 품목 전체(최대 14)가 빠져도 통과합니다. 사과 후지는 여름에 조사가 끊기므로([SCRUM-121](scrum121-item-expansion.md)) 그 기간에는 사과 14시리즈가 `LAST_OBSERVATION_OLDER_THAN_LIMIT`로 빠진 채 산출물이 나갑니다(2품목 때는 같은 상황에서 배치 전체가 실패했을 것입니다). 대신 다른 사유로 9시리즈가 더 빠지면 전체가 실패합니다. 값은 운영해 보며 조정할 수 있습니다(**미확인**: 실제 운영에서 빠지는 시리즈 수).

## 8. 시험 구간 정확도 (SCRUM-115 인용, 이 작업에서 새로 평가하지 않음)

아래 표는 **2품목(양파·사과)** 로만 학습·평가한 값입니다. SCRUM-121 뒤의 12품목 합동 학습과 새 10품목의 교차검증 점수는 [SCRUM-121 7장](scrum121-item-expansion.md)에 있습니다(시험·봉인 구간은 새로 열지 않음).

14지역, lag 1, 시험 구간 2025-11-30~2026-11-29, `lgbm-price-v1`과 같은 설정(가격만, L1). 칸은 `MAE(원) / WAPE(%)`; 비 = persistence 대비 MAE 비(1 미만이 우세). 단위: 양파 1kg, 사과 10개. 출처 [S115 5.1·5.6](scrum115-boosting-candidate.md).

| 품목 | h | 공통 n | persistence | 평균회귀 | 부스팅(가격) | MAE 비 | 10~90% 구간 포함률 | 상대 너비 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 양파 | 1 | 3,319 | 109 / 5.65 | 127 / 6.54 | 109 / 5.65 | 1.00 | 78.2% | 0.15 |
| 양파 | 7 | 3,265 | 217 / 11.20 | 216 / 11.19 | 216 / 11.15 | 1.00 | 72.1% | 0.31 |
| 양파 | 14 | 3,194 | 269 / 13.94 | 251 / 12.99 | 262 / 13.58 | 0.97 | 70.1% | 0.37 |
| 양파 | 28 | 3,069 | 303 / 15.71 | 278 / 14.40 | 282 / 14.58 | 0.93 | 73.5% | 0.44 |
| 사과 | 1 | 2,699 | 1,045 / 3.98 | 1,177 / 4.48 | 1,045 / 3.98 | 1.00 | 79.3% | 0.12 |
| 사과 | 7 | 2,581 | 2,037 / 7.73 | 1,981 / 7.52 | 1,980 / 7.51 | 0.97 | 80.8% | 0.25 |
| 사과 | 14 | 2,436 | 2,316 / 8.72 | 2,237 / 8.43 | 2,183 / 8.22 | 0.94 | 84.3% | 0.31 |
| 사과 | 28 | 2,187 | 2,778 / 10.29 | 2,481 / 9.19 | 2,531 / 9.38 | 0.91 | 84.1% | 0.37 |

- h1은 persistence와 같은 값입니다(L1 목적함수가 로그 비율 0으로 수렴). 점 예측의 개선은 0~9%이며 평균회귀와 구별되지 않는 수준입니다.
- 지역별로 갈립니다: 14지역 중 persistence보다 나은 지역 수는 h7 8~10곳, h28 11~12곳. 춘천 3211 양파 h28(MAE 비 1.43)·사과 h14·h28(1.21·1.16), 성남 3112 사과 h28(1.36) 등은 persistence보다 **크게 나쁩니다.**
- 이 표의 모델은 조정 구간에서 고른 설정을 시험 구간에서 한 번 채점한 것입니다. 모델을 매일 새로 학습하는 운영 환경의 정확도는 **측정하지 않았습니다(미확인)**.

## 9. 한계

- **알려진 한계: `model_version`만으로는 일부 가격 전용 전환을 알 수 없습니다.** `lgbm-spread-v1`은 전 시리즈가 가격 전용이면 `lgbm-price-v1`로 기록하지만(3.2), 일부 품목만 가격 전용으로 바뀐 실행은 `lgbm-spread-v1`로 남습니다. 시리즈 구성은 산출물의 `model.wholesale.series_by_route`·`items`와 표준 출력의 `series_by_route`에서 확인합니다.
- **정확도 보증 없음.** 일부 지역(춘천 등)·품목·h에서 persistence보다 나쁩니다(8장). SCRUM-115의 권고는 "운영 기본은 persistence 유지"였고 이 산출물은 그와 별개로 사용자 결정에 따른 참고 제공입니다.
- **4지역(성남 3112·고양 3138·용인 3145·천안 3411)은 이력이 짧습니다**(KAMIS 값이 2023-07부터). 이 지역들의 지역 효과는 시리즈당 200~350일의 학습 라벨로 추정됩니다. 운영 DB는 2022-11-30(이 4지역은 2023-07)부터 어제까지 시리즈당 620~975행입니다.
- **구간은 보정되지 않았습니다**(`calibrated=false`). 명목 80%에 대해 양파 70~78%, 사과 79~84% 포함(8장). 구간이 점을 포함하도록 넓히는 규칙이 있어 실제 포함률은 약간 높을 수 있으나 측정하지 않았습니다.
- 시험 구간은 독립 검증이 아닙니다(SCRUM-115 7장). 지역 값은 잠정 규칙(`REGION_MEDIAN_V1`)이고 시장 구성 변화가 섞입니다. 가용성은 "관측일 d는 d+lag부터 쓸 수 있다"는 날짜 단위 가정입니다.
- 학습은 실행마다 새로 하므로 입력이 하루 바뀌면 예측도 바뀝니다. 모델 파일은 보관하지 않으며 재현은 입력 CSV·코드 커밋·`--generated-at`으로 합니다. LightGBM·NumPy 버전은 본문 `model.libraries`에 남깁니다(버전이 바뀌면 바이트가 달라질 수 있음; **미확인**: 다른 CPU에서의 바이트 일치. Windows 호스트와 Linux 컨테이너에서는 숫자가 일치).
- 정보 기준일 이후의 가격은 쓰지 않으므로 기준일 당일 값이 있어도(lag 1) 예측에 반영되지 않습니다.

## 10. 의존성·이미지·실측

- [관측] SCRUM-125(`lgbm-spread-v1`, 166시리즈, Windows 호스트): 81~104초, 최대 361~411MB([SCRUM-125 7장](scrum125-wholesale-spread-model.md#7-운영-비용-관측)). 새 의존성 없음. 컨테이너 실행은 하지 않았습니다.

- LightGBM·NumPy는 **일반 의존성**이 되었습니다(`pyproject.toml` `dependencies`). SCRUM-115의 선택 그룹 `experiment`는 없어졌고 기본 `uv sync --locked`·`--no-dev` 이미지에 포함됩니다. 두 라이브러리는 모델을 실제로 실행할 때만 import하므로 수집 명령(`kamis-daily` 등)의 동작은 변하지 않습니다. LightGBM은 SciPy를 끌고 옵니다.
- slim 이미지에는 OpenMP 런타임이 없어 `import lightgbm`이 `libgomp.so.1`을 찾지 못합니다(실제로 확인). `Dockerfile` 런타임 단계에 `apt-get install libgomp1`을 추가했습니다. 로드 실패는 종료 6.
- [관측] 이미지(Docker 28.0.1, Windows 10 호스트): 크기 **203 MB → 503 MB**(`docker images` 표시값; site-packages에서 SciPy 약 140 MB, NumPy 약 66 MB, LightGBM 약 10 MB). 컨테이너 안에서 `service-forecast` 실행 성공: `--network none --memory 1g --cpus 2`, OOM 없음.
- [관측] 14지역 로컬 표본(2022-11-30 이후 일별 대표가 23,097행, 28시리즈, 기준일 2026-11-30)으로 한 번씩: 시리즈 28/28, 예측 112건, 학습 표본 h별 21~23천 개, 검사 통과. 실행 시간 **약 15~17초**(Windows 호스트, 3회), **컨테이너 20초**(1GB·2 CPU 제한), 최대 메모리 **약 185 MiB(호스트)·190 MiB(컨테이너)** — 목표 1GB 이하 충족. 컨테이너 산출물과 호스트 산출물은 `code.git_commit`을 제외하고 같았습니다.
- [관측] SCRUM-121(166시리즈, 일별 대표가 151,699행, Windows 호스트, 기준일 3개): 시간 **76~88초**, 최대 메모리 **약 322~362 MB**(학습 표본을 horizon마다 만들도록 바꾼 뒤. 바꾸기 전 792~900 MB, 산출물 SHA-256은 같음). 위 190 MiB·20초는 2품목 때의 값입니다. **166시리즈의 컨테이너 실행은 하지 않았습니다**([SCRUM-121 6.3](scrum121-item-expansion.md)).

## 11. BE 작업자용 요약

1. 읽는 것: `forecast-batch.json`(머리, 키 10개)이 **있으면** 완성된 산출물. `forecast_file`·`forecast_sha256`으로 본문을 검증.
2. `batch_key`·`model_version`은 1~64자 `[A-Za-z0-9][A-Za-z0-9._-]*`, `generated_at`은 KST offset 없음.
3. 본문 `series[]`는 서비스 조합 수(현재 166)만큼이며 개수를 고정값으로 가정하지 마세요. `predictions`가 비어 있을 수 있습니다(사유 `internal_no_result_reason`). 한 시리즈는 4 h 전부 또는 0개.
4. `lower_bound`·`upper_bound`는 둘 다 숫자이거나 둘 다 `null`(구간 없는 모델). 숫자일 때 `lower ≤ predicted ≤ upper`가 보장됩니다.
5. `status`가 `SERVICE_REFERENCE`인 값을 "정확도 보증이 아닌 참고용"으로 취급하세요. 운영 배치의 `model_version`은 `lgbm-price-v1`이며(`batch_key`도 이 이름으로 시작), `--model`을 생략한 실행(코드 기본값)은 `lgbm-spread-v1`을 냅니다(전 시리즈가 가격 전용이면 `lgbm-price-v1`, 3.2). 기록하는 모델 이름이 다르면 `batch_key`가 다릅니다.
6. 종료 코드 4·3이면 산출물이 없습니다. 이전 날짜의 성공 배치를 쓸지는 BE·배치 정책에 속합니다(이 계약은 정하지 않음).
