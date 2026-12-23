# SCRUM-66 교차 검토 — 병합된 ML 어댑터 매핑(PR #16) × BE 가격 스키마(PR #15)

> 이후 변경 (2026-12-23): 본문의 시장 관측일 갱신 제안(LEAST/GREATEST)과 `-` 포함 여부(A2)는 BE 마이그레이션 `V202612231000__drop_price_source_market_observed_dates.sql`가 `price_source_market`의 두 관측일 컬럼을 삭제해 해당 없음입니다.
>
> 후속 결과 (2026-12-23 기준): 이 검토는 2026-12-02 시점 기록이며 SCRUM-66·SCRUM-40은 Jira에서 완료됐습니다. 5장의 미결 가운데 공통 `itemId`는 BE `price_item`이 ID 원본으로 정해졌고(D17), 제공 지역·품목은 BE 버전 목록 `service-actual-v3`(14지역 · 12품목 중 166조합, 승인 2026-12-11)로 관리합니다([BE 가격 조회 API 0.2](https://github.com/AgriHungry/agrihungry-back-spring/blob/ae4fe33/docs/price/price-read-api.md)). `model_version`은 모델 이름(`lgbm-price-v1`), `batch_key`는 `<model_version>-<yyyymmdd>`, 간격 라벨은 `D1_D7_D14_D28`로 정해져 운영에 적재됩니다([service-forecast-contract.md](service-forecast-contract.md) 5.1). F3이 지적한 0 이하 MARKET 가격은 SCRUM-126에서 정규화 단계의 `QUARANTINE_NONPOSITIVE_PRICE`로 격리되어 고정 표본에 들어가지 않습니다([ML PR #43](https://github.com/AgriHungry/agrihungry-ml/pull/43)).

> **이 문서가 하는 일:** 팀원이 병합한 ML PR #16의 `docs/price-db-adapter-mapping.md`(이하 **매핑 문서**)를 BE PR #15
> (`11ebe5c`)의 `docs/db/price.md`·마이그레이션, 이전에 병합한 [price-contract-reconciliation.md](price-contract-reconciliation.md)
> (ML PR #14, 이하 **대조 문서**), 현재 ML 코드, Notion 결정 행과 독립적으로 대조합니다. **새 정책을 정하지 않고**, 팀원 문서의
> 결정을 고쳐 쓰지 않으며, 팀 전체 합의가 있다고 주장하지 않습니다. 발견 사항은 작성자·BE가 받아들일지 정할 **검토 의견**입니다.
>
> 작성 2026-12-02 KST · Claude Code (Orca task_b56139c5090c). 기반 ML `dev` `7f06185`(PR #16 병합).
> KAMIS 호출 0, OAuth 0, DB·서버·Docker 0, 계정·GRANT 0, Notion·Jira 쓰기 0, push·PR 0. 매핑 문서(팀원 작성)는 고치지 않았습니다.
> 이 변경: 대조 문서의 낡은 "미병합" 서술 정정 + 이 보고서 추가. 코드·데이터 변경 없음.
> 범위 보정(2026-12-02, Orca task_3527ddab8eaa): 6장을 "완료를 막는 것"에서 출처가 명시한 요구 / 미확인 / 후속 작업으로 넘길 수 있어 보이는 것으로 나눴습니다.
> 실제 계정·GRANT 검증과 버전·간격 세부 정책을 SCRUM-66/40 설계 완료의 확정 차단 요소로 단정하던 서술을 거두고, Jira·Notion 원문(1장)을 근거로 붙였습니다.
> 대조 문서 [제안] 정의의 "Notion 결정 행에 없는 한 누구도 승인하지 않음"을 "검토한 근거로는 팀 전체 승인이 확인되지 않음"으로 좁혔습니다. 발견 사항 F1~F10은 바꾸지 않았습니다.

## 0. 분류

| 표기 | 뜻 |
| --- | --- |
| **[Notion 결정]** | Notion 가격 결정 DB 행의 상태가 `결정완료(변경 가능)`. 원문대로 팀 전체 합의·구현 완료가 아님 |
| **[논의 중]** | Notion 행 상태 `논의 중` |
| **[BE 제안]** | BE `price.md`가 스스로 "BE 제안"·"ML 확인 필요"로 적은 것(이름·권한 세부·쓰기 순서 등) |
| **[ML 제안]** | 매핑 문서의 작업 결정(W1~W4) 밖 서술. `dev` 병합은 팀 승인이 아님 |
| **[미결]** | 어느 문서도 정하지 않음. 결정 주체만 적음 |
| **[관측]** | 이 작업에서 명령으로 직접 확인(8장) |

## 1. 근거와 식별자

| 근거 | 식별자 | 확인 방법 |
| --- | --- | --- |
| ML `dev` | `7f06185` = Merge PR #16 (`d3bb416`). 그 앞 `c73de4c`(PR #15 SCRUM-68), `ad03d6f`(PR #14 대조 문서) | `git log` (원격 fetch 안 함, 배정된 worktree HEAD) |
| 매핑 문서 | `docs/price-db-adapter-mapping.md` blob `55f19b0767c5…` — `d3bb416`과 `7f06185`에서 **동일** | `git rev-parse <rev>:<path>` |
| 매핑 문서의 기반 | 머리말 "기반 ML commit `8dfaa88`". `8dfaa88..7f06185`의 `src/` 변경은 `models/backtest.py`·`validation_coverage.py`뿐 | `git diff --stat` |
| 대조 문서의 기반 | `683c812`. `683c812..7f06185`의 `src/`·`config/` 변경 **없음**(추가된 것은 `tools/scrum68_recompute/`) | `git diff --stat` |
| BE 병합 | `11ebe5c` (PR #15). BE 로컬 추적 ref `origin/dev` = `497c52e`(fetch 안 함), `11ebe5c`는 그 조상 | `git -C <BE> merge-base --is-ancestor` (읽기만) |
| BE 가격 파일 | `docs/db/price.md` blob `3b6b9fd…`, `V202612011700__create_price.sql` blob `661922a…` — `11ebe5c`와 `497c52e`에서 **동일**. 그 사이 BE 마이그레이션 추가 `V202612011800`(프로필)·`V202612021000`(게시글 이미지), 가격 무관 | `git rev-parse`, `git diff --name-only` |
| Notion 가격 결정 DB | `collection://428790e5-6418-81df-8ca2-000b1881698d`, 현재 30행 | 공식 Notion MCP, 읽기만 |
| └ D17 공통 숫자형 itemId | `429790e5…6c73` **논의 중**, 마지막 수정 2026-12-01T06:19:01Z. 팀 결정 칸: BE·ML 공동 검토·세부 계약 합의가 남았고 팀 합의·구현 완료가 아님 | 같음 |
| └ SCRUM-65 ① 단위 변경·재수집 쓰기 | `429790e5…844b` 결정완료(변경 가능), 2026-12-01T11:44:08Z | 같음 |
| └ SCRUM-65 ② 예측 정밀도·최신 배치 | `429790e5…3c69` 결정완료(변경 가능), 2026-12-01T11:48:28Z | 같음 |
| └ SCRUM-40 두 행 | [스키마 소유·계정 권한](https://app.notion.com/428790e56418817da88be77c6e16d60c)(2026-11-30T09:47Z, 근거·주의: "실제 테이블과 권한은 BE·ML 공동 검토 후 구현한다"), [가격 테이블·최소 권한](https://app.notion.com/428790e564188152bf66ed9c4abff5e2)(2026-11-30T12:43Z, 근거·주의: "실제 테이블명·컬럼·권한 목록과 실행 계정 생성은 BE·ML 통합 구현에서 검증한다. 스키마 생성이나 권한 부여를 완료한 것이 아니다"), 모두 결정완료(변경 가능). 두 행의 팀 결정 칸은 "사용자 요청: (우선) 권장안 적용 … 변경 가능"으로 시작함 | 같음 |
| Jira | SCRUM-65 완료 댓글(2026-12-02 10:28 KST): BE PR #15·ML PR #16 병합, "상위 SCRUM-40은 SCRUM-66 교차 확인이 남아 있습니다". SCRUM-66 **진행 중**, SCRUM-40 **해야 할 일** | Atlassian MCP, 읽기만 |
| └ [SCRUM-40](https://rhrudals312.atlassian.net/browse/SCRUM-40) 본문 | 제목 "가격 카탈로그·실측·예측 데이터 계약 **설계**". 완료 기준 4개(6장 표 첫 열에 원문). 일정 절: "계약·mock이 준비되면 AI 구현을 먼저 진행할 수 있으며, 실제 API·배치·권한 검증은 완료 선행 후 수행한다"(완료 선행 W01·W02·W25) | 같음, 2026-12-02 재조회 |
| └ [SCRUM-66](https://rhrudals312.atlassian.net/browse/SCRUM-66) 본문 | 수행 기준: 상위 인수 조건 검증, 근거 연결, 다른 담당자 결과와 통합·상위 완료 선행 확인. 상위 인수 조건 인용은 "…정의. 지원 지역·품목을 설정이나 DB 데이터로 관리". 12-02 진행 메모(담당자 작성): "공통 itemId, 지역별 품목 제공, 원천 추적 등 BE·ML 공동 검토와 실제 권한 검증은 남아 있어 완료가 아니다" | 같음 |

대조 문서 이후 Notion 세 행과 BE 가격 파일은 바뀌지 않았습니다. 바뀐 것은 매핑 문서의 ML `dev` 병합뿐입니다.

## 2. 결정과 제안의 구분

| 내용 | 분류 | 매핑 문서 | BE `price.md` |
| --- | --- | --- | --- |
| 새 단위는 BE 카탈로그 관리자가 승인해 새 itemId, ML은 격리·카탈로그 SELECT만 | [Notion 결정] SCRUM-65 ① | W1, §1 | W1, §3.2 |
| 같은 값 재실행 무변경, 실패 → 유효 허용, 유효를 실패로 덮지 않음 | [Notion 결정] ① | W2, §5.3 | W2, §5.4 |
| 승인된 정정: 감사 기록 후 실측+링크 원자 교체 | [Notion 결정] ① | W2, §5.4 | W3, §5.5 |
| ML DELETE는 `price_daily_actual_market`에만 | [Notion 결정] ① | W2, §5.4 | W4, §7 |
| 예측·구간 HALF_UP 소수 넷째 자리, 비유한·0 이하·범위 초과·순서 위반 거부, 롤백·`SUCCEEDED` 불가, 미생성은 행 없음 | [Notion 결정] ② | W3, §6.2 | W5·W6, §6.2 |
| 최신 배치 `SUCCEEDED` + 조건 결과, `base_date DESC, generated_at DESC, id DESC` | [Notion 결정] ② | W4, §6.4 | W7, §6.3 |
| BE Flyway 소유, ML 전용 쓰기 계정, DDL 없음 | [Notion 결정] SCRUM-40 | 전제 | §7 |
| 공통 숫자형 itemId | **[논의 중]** D17 | `price_item.id`를 5개 코드로 SELECT만(§1) | `id` = "API `itemId` **후보**"(§3.2) |
| 테이블·컬럼·상태 문자열·계정 이름, §7 권한 세부(컬럼 단위 UPDATE 등) | [BE 제안] (#1) | 그대로 사용 | "ML과 함께 검토하기 전" |
| 예측 쓰기 순서 `RUNNING` INSERT → 결과 → `SUCCEEDED` | [BE 제안] "ML 확인 필요" | §6.3 T1·T2로 수용 | §6.1 |
| 관측일 LEAST/GREATEST, 시장명 바뀐 CONFIRMED는 중단, 적재 단위 = 트랜잭션, 메모리 선검증, 스키마 가드, `SUCCEEDED` 되돌림 금지, 같은 `batch_key` 재시도 처리안, `Decimal(str(x))`·오류 코드 이름 | [ML 제안] | §2.2·2.3·5.1·5.2·6.3·8 | 없음 또는 미결(#16) |

**주의:** 매핑 문서 W1~W4와 BE W1~W7은 같은 Notion 두 행을 다른 번호로 나눈 것입니다(ML W2 = BE W2+W3+W4, ML W3 = BE W5(+W6), ML W4 = BE W7).
어느 쪽 W 번호도 Notion 행 번호가 아닙니다. 매핑 문서·BE 문서 모두 "사용자 승인 작업 결정, 팀 교차 확인 전"이라고 적고 있어 서로 모순되지 않습니다.

## 3. 항목별 대조 결과

| 영역 | 매핑 문서 ↔ BE 스키마·문서 | 매핑 문서 ↔ ML 코드 | 판정 |
| --- | --- | --- | --- |
| 카탈로그 키 | 5개 코드(`category/product/variety/grade/unit`) = BE 유일 키(`SQL:57`), as_cs 비교 | `SeriesKey` 필드 일치(`region_daily.py:62-69`) | 일치. 단 F5 |
| 지역 키 | `source_region_code` 조회 | `SeriesKey.country_code` = 요청 코드 | 일치 |
| 시장 상태 | `OFFICIAL_TABLE`→`CONFIRMED`, `UNKNOWN`+`""`→`NULL`(CHECK `SQL:93-95`) | 생산자 `kamis_quality.py:187-189`, `_market`은 `UNKNOWN`+코드만 거부(`region_daily.py:130`) | 일치 [관측] |
| 실측 상태·형태 | `TRADED`/`MISSING`/`COLLECTION_FAILED` CHECK(`SQL:132-136`) | TRADED/MISSING 생산, COLLECTION_FAILED 생산자 없음 | 일치. 실패 근거는 [미결] A10/#4·#5 |
| 정밀도(실측) | `DECIMAL(14,4)`, 정확해야 함 | 정수 중앙값 → 분모 1·2 [관측] | 일치 |
| 정밀도(예측) | BE W5 | 매핑 §6.2 표 12개 경계값 재현 [관측] | 일치. 단 F4 |
| 재수집·정정·감사 | BE §5.4·5.5와 비교 값 집합 동일 | 적재기 없음 | 일치. 단 F8 |
| 상태(배치) | `RUNNING`/`SUCCEEDED`/`FAILED`, `SUCCEEDED`면 `generated_at` | 생산자 없음 | 일치. `RUNNING` 정리 [미결] |
| 권한 | §7 표와 동일 | DB 쓰기 경로 없음 | 문서끼리 일치. 실제 계정·GRANT 없음(검토 근거 기준) |
| KST | `DATETIME(6)` KST 벽시계, ML이 채움 | 현재 시계는 호스트 로컬(`kamis_collector.py:111`, `kamis_probe.py:484`) | 매핑 §4가 KST 시계 추가를 적재기와 함께 하기로 함 — 미구현 |
| 지역 × 품목 제공 | 스키마에 조합 테이블 없음, `active`만 | `build_plan`은 데카르트 곱(`kamis_catalog.py:276`) | 매핑 문서는 A1(`active=false`)·W30만 다룸. **조합 제공 여부 표현은 어느 문서에도 없음** [미결] |

## 4. 발견 사항

심각도: **불일치** = 문서가 코드나 다른 문서와 사실관계가 다름, **열린 상호작용** = 각자 맞지만 함께 두면 정해지지 않은 경우가 생김, **정밀도** = 표현·인용의 작은 어긋남.

| # | 심각도 | 내용 | 근거 | 누가 처리하는가(제안) |
| --- | --- | --- | --- | --- |
| F1 | 불일치(해결) | 대조 문서가 매핑 문서를 "미병합·`dev`에 없음"이라고 적음(0·1·2.3·2.4·10·11장 R2) | `7f06185` 병합, blob 동일 | **이 변경에서 정정**(대조 문서 머리말·해당 행). 분류([제안])는 유지 |
| F2 | 불일치 | BE `price.md` 12행이 매핑 문서를 "이 문서의 이전 판을 해시로 고정해 작성됨"이라 하고 M3·M4·M8·A3~A5·A9를 인용하지만, 병합본은 "특정 리비전에 고정하지 않습니다"이고 그 식별자는 §9.1 "이전 …"으로만 남음 | `price.md:12`, 매핑 머리말·§9.1 | BE 문서 갱신 또는 매핑 문서에 이전 판 대응표 — BE·작성자 |
| F3 | 불일치 | BE §5.2 "ML 정규화는 양의 정수 가격만 유효(VALID)로 통과"(매핑 §3.1 인용). 실제 `parse_price`는 `"0"`·`"1,234.5"`를 VALID로 받고, 집계가 `NONPOSITIVE_PRICE`·`VALID_WITHOUT_INTEGER_PRICE`로 **실행 전체를 중단**함(격리 아님). 매핑 §3.1 괄호 "VALID는 양의 정수만 통과"도 같은 표현. 결과(0·소수 가격이 TRADED로 가지 않음)는 성립 | [관측] 8장 1·2, `kamis_quality.py:81-96`, `region_daily.py:163-169` | 문장 정정은 BE·작성자. 원천 0원 표현은 [미결](BE §5.2) |
| F4 | 정밀도 | 매핑 §6.2 1단계는 `int`·`float`(bool 제외) 외 타입을 `PREDICTION_NOT_FINITE`로 거부 → `Decimal` 입력도 거부. BE W5 2단계는 "이미 십진 수(Decimal 등)면 그대로 쓴다". Notion ②는 입력 타입을 정하지 않음. 현재 생산자는 `float \| None`만 내므로 실제 충돌은 없음 | [관측] 8장 6, 매핑 §6.2, `price.md` §6.2 | 적재기 구현 때 작성자·BE |
| F5 | 정밀도 | 매핑 §1은 단위를 "원문 그대로"라 하지만 `region_daily._key`는 `unit.strip()`(`region_daily.py:112`), 카탈로그 `_text`는 공백을 거부만 하고 자르지 않음(`kamis_catalog.py:113-116`). BE는 as_cs NO PAD. 현재 표본 카탈로그 4개 단위는 앞뒤 공백 없음 [관측] → 영향 없음. 공백 있는 단위가 생기면 `ITEM_NOT_IN_CATALOG`로 멈춤(잘못 쓰지는 않음) | [관측] 8장 4 | 작성자(적재기 구현 때) |
| F6 | 정밀도 | 매핑 §1의 `CONVERT_KG_NOT_N` 중단은 `DailyAggregate`·`SeriesKey`에 환산 여부 필드가 없어 그 입력만으로는 검사할 수 없음. 현재 보장은 카탈로그 로드 검증(`kamis_catalog.py:124-131`, `convert_kg_yn == "N"`)뿐 | 코드 | 작성자(적재기 입력 정의 때) |
| F7 | 정밀도 | 매핑 §9.3 M7의 `backtest.py:63`은 선언한 기반 `8dfaa88`에서는 맞지만 `dev`에서는 `:68`(`DEFAULT_HORIZONS`) | `git show 8dfaa88:…` | 선택. 기반을 명시했으므로 오류는 아님 |
| F8 | 열린 상호작용 | 비교 값 집합에 `collection_ref`가 들어감(BE §5.4, 매핑 §5.3). 실행마다 다른 `collection_ref`를 채우게 되면(A10/#5) **같은 값을 재수집해도 "다른 값"**이 되어 승인된 정정(`UNAPPROVED_ACTUAL_CHANGE`)을 요구하게 됨 — W2 "같은 입력 무변경"의 의도와 맞는지 정해지지 않음. 현재는 매핑 M5(`TRADED`/`MISSING`의 `collection_ref` = NULL)로 드러나지 않음 | `price.md` §5.4, 매핑 §5.3·§9.2 M5 | BE·ML [미결] — A10/#5와 함께 |
| F9 | 정밀도 | 스키마 가드 "`version` ≥ `202612011700`"(매핑 §5.1, BE §7). BE `dev`에는 이후 가격 무관 마이그레이션 2개가 있어 가드는 통과함(의도와 맞음). `flyway_schema_history.version`은 문자열이므로 구현 때 버전 비교(또는 해당 행 `success=1` 직접 확인)가 필요 | BE `git diff --name-only` | 작성자(구현 때) |
| F10 | 근거 범위 | Notion SCRUM-65 ① `근거·주의`의 "Docker MySQL 통합 검증은 스키마 제약을 확인", Jira의 "병합 CI 통과"는 **이 작업에서 재현하지 않음**(Docker·네트워크 금지). `PriceSchemaTest`가 있다는 사실만 확인 | 1장 | 필요하면 BE CI 로그로 확인 |

매핑 문서와 BE 문서가 **결정 내용**(W1~W7의 실체)에서 서로 어긋나는 곳은 찾지 못했습니다. 어긋남은 인용·서술(F2·F3)과 구현 세부(F4~F6·F9), 정해지지 않은 상호작용(F8)입니다.

## 5. 남은 미결 (어느 문서도 정하지 않음)

매핑 §9.3, BE §8, 대조 문서 11장을 합친 것입니다. 답을 고르지 않습니다.

| 미결 | 매핑 | BE | 결정 주체 |
| --- | --- | --- | --- |
| 공통 숫자형 itemId·`regionId` 공간, `item_key` 관계 | (가정 안 함) | §3 "후보" | BE·ML 공동 (D17 **논의 중**) |
| 지원 지역·품목·간격, 카탈로그 데이터·등록 수단, 지역 × 품목 제공 여부, `active=false` 의미 | A1, W30 | #2, #17 | W30·BE·ML |
| `calc_rule_version` 서비스 값(`COLLECTION_FAILED` 포함) | — | #4 | D18 |
| `collection_ref` 형식, `COLLECTION_FAILED` 생성 근거·날짜 펼침, 근거 재기록, F8 | A10, A11 | #5, #18 | BE·ML (D19·D23) |
| `model_version` 발급, `batch_key` 형식, `prediction_interval` 값과 horizon | M6, A6, M7 | #3 | D24, ML, D21·D22 |
| 같은 `batch_key` 재시도, 오래된 `RUNNING`, `SUCCEEDED` 되돌림 금지 | A7, A8 | #16 | BE·ML |
| 정보 마감 시점 저장, `target_date`·`base_date` 관계 | §9.3 | #9, #10 | D18·D20, ML·팀 |
| 시장 관측일의 `-` 포함, 이름 변경 검토 기록, L1 저장 | A2 | #7, #8, #17 | BE·ML (D17) |
| 정정 승인자 역할 | A11 | #19 | 팀 |
| 계정 이름·GRANT 실제 생성 | — | #1, §7 | BE |

## 6. SCRUM-40 완료 기준 대비 근거 (SCRUM-66 범위)

SCRUM-40 완료 기준(Jira 본문 원문)에 비추어 이 작업이 확인한 상태입니다. 열을 셋으로 나눕니다:
**출처가 명시한 요구**(Jira·Notion 원문에 적힌 것), **미확인**(이 작업이 확인하지 못했거나 어느 문서에도 없는 것), **후속 작업으로 넘길 수 있어 보이는 것**
(출처 문구가 설계·정의 범위 밖이나 통합 단계로 적은 것 — **이관하기로 한 팀 합의가 있다는 뜻이 아님**). 완료 판정·이관 결정은 담당자·팀 몫이며, 이 문서는 완료 기준이나 정책을 새로 정하지 않습니다.

| SCRUM-40 완료 기준(원문) | 출처가 명시한 요구와 현재 근거 | 미확인 | 후속 작업으로 넘길 수 있어 보이는 것 |
| --- | --- | --- | --- |
| "BE 읽기/ML 쓰기 역할 … 을 정의" | **정의**를 요구. Notion SCRUM-40 두 행 결정완료(변경 가능)가 역할·최소 권한 방향을 적었고, BE §7 권한 표·매핑 문서가 일치(3장) | 권한 세부(컬럼 단위 UPDATE 등)·계정 이름은 [BE 제안] (#1), 팀 검토 기록은 검토한 근거에 없음. 실제 DB의 계정·GRANT 존재 여부는 조회하지 않음 | 실제 계정 생성·GRANT 검증: Notion 행이 "BE·ML 통합 구현에서 검증", Jira 일정 절이 "실제 … 권한 검증은 완료 선행 후 수행"이라 적음. 단 SCRUM-66 12-02 진행 메모는 "실제 권한 검증은 남아 있어 완료가 아니다"라고 적어, 이를 SCRUM-66 완료 조건으로 볼지는 출처끼리 표현이 다르고 담당자가 정할 일 |
| "Flyway 키·단위·상태 … 를 정의" | BE `V202612011700` 병합, 매핑 문서와 키·단위·상태 일치(3장). **D17 공통 itemId는 Notion `논의 중`이며 "BE·ML 공동 검토 및 세부 계약 합의는 남아 있으며 팀 전체 합의나 구현 완료를 뜻하지 않는다"고 명시** | 테이블·컬럼·상태 문자열 이름은 [BE 제안], 팀 검토 기록은 검토한 근거에 없음 | 없음으로 봄 — D17은 출처가 스스로 남은 합의로 적은 **정의** 항목이라 이 문서가 이관 가능하다고 말할 근거가 없음 |
| "예측 기준일/대상일/버전/실패 표시를 정의" | 기준일·대상일 컬럼, `model_version` 컬럼, 배치 상태 3종(`FAILED` 포함), 최신 배치 규칙(Notion ②·BE W7). 버전·실패를 **표시하는 자리와 규칙**은 문서에 있음 | `model_version` 발급 방식(D24), `prediction_interval` 허용 값(#3), `batch_key` 형식, 오래된 `RUNNING`·같은 `batch_key` 재시도(#16) — 어느 문서도 정하지 않음 [미결] | 위 세부 정책 각각이 "정의"에 들어가는지, 적재기·배치 구현 작업에서 정해도 되는지는 출처에 적혀 있지 않음. 이 문서는 어느 쪽이라고 판정하지 않음 |
| "지원 지역·품목을 설정이나 DB 데이터로 관리" | 관리 **수단**: 카탈로그 테이블 + `active`(BE 스키마), ML 설정 `config/kamis_sample_catalog.json` | 운영 카탈로그 행은 마이그레이션이 넣지 않고 실제 DB는 조회하지 않음. 지원 범위(W30)·지역 × 품목 제공 표현(#17) 미정 | 실제 카탈로그 행 적재·확인은 통합 단계 작업일 수 있으나 출처에 명시된 이관 문구는 찾지 못함 |
| "담당자별 하위 작업을 모두 완료하고 결과를 통합 확인한다" | SCRUM-65 완료(Jira 댓글), **SCRUM-66 진행 중**. SCRUM-66 수행 기준은 "다른 담당자의 결과와 통합하고 상위 작업의 완료 선행 조건을 확인" | 이 보고서는 교차 확인의 **근거 자료**일 뿐이며 SCRUM-66 담당자의 확인·Jira 기록, F2·F3 처리(수정 또는 알려진 차이로 수용)는 아직 없음. 완료 선행 W01·W02·W25 상태는 이 작업에서 조회하지 않음 | — |
| "결정·실험 결과 문서 또는 로그를 연결한다 …" | 매핑·BE·대조 문서, Notion 행, 이 보고서 | 이 보고서와 대조 문서 정정의 리뷰·병합 | — |

**정리:** 문서 대 문서 대조에서는 결정 실체의 충돌을 찾지 못했습니다. 출처가 **명시적으로** 남은 것으로 적은 것은
(1) D17 공통 itemId의 BE·ML 공동 검토·세부 계약 합의(Notion `논의 중`), (2) SCRUM-66 자체의 통합 확인과 이 교차 확인 결과(F2·F3 포함)의 수용입니다.
(3) 예측 버전·간격·재시도 세부(D24·#3·#16)와 지원 범위(W30·#17)는 어느 문서도 정하지 않은 [미결]이지만, 그것이 "정의" 완료 기준에 포함되는지는 출처에 적혀 있지 않습니다.
(4) 실제 DB 계정·GRANT·카탈로그 행은 이 작업에서 **미확인**입니다. Notion SCRUM-40 행과 Jira 일정 절은 실제 권한 검증을 통합 구현·완료 선행 이후 단계로 적고, SCRUM-66 진행 메모는 남은 일로 적습니다.
(3)·(4)를 SCRUM-40 설계 완료 전에 끝낼지 후속 작업으로 넘길지는 담당자·팀이 정할 일이며, 이 문서는 어느 쪽으로도 팀 합의가 있다고 주장하지 않습니다.

## 7. 이 변경에서 고친 것 / 고치지 않은 것

- **고침:** [price-contract-reconciliation.md](price-contract-reconciliation.md) — 머리말에 2026-12-02 정정 주석, 0장 [제안] 정의("병합 여부와 무관, 병합은 승인 아님"), 1장 근거 행, 2.3·2.4, 10장 점검 행, 11장 R2. 근거 해시와 분류는 그대로 두었습니다.
- **범위 보정(task_3527ddab8eaa):** 이 보고서 머리말·1장(SCRUM-40·66 본문, Notion SCRUM-40 행 링크와 근거·주의 원문)·6장, 대조 문서 0장 [제안] 정의, [price-data-contract.md](price-data-contract.md) 링크 설명. Jira·Notion은 다시 읽기만 했습니다.
- **고치지 않음:** 매핑 문서(팀원 작성, F2~F7·F9는 검토 의견), BE 문서(다른 저장소), Notion·Jira, 저장소 밖 마스터 제안서.

## 8. 이 작업의 점검 [관측]

| 점검 | 명령 | 결과 |
| --- | --- | --- |
| 매핑 문서 동일성 | `git rev-parse d3bb416:docs/price-db-adapter-mapping.md HEAD:…` | 둘 다 `55f19b0767c5b9a36dfef6b026ca08e2c991290a` |
| 코드 변화 | `git diff --stat 683c812 HEAD -- src config tests tools pyproject.toml` | `tools/scrum68_recompute/` 2개 파일만(+517) |
| BE 가격 파일 | `git -C <BE> rev-parse 11ebe5c:<p> origin/dev:<p>` | `price.md` `3b6b9fd…`, SQL `661922a…` 각각 동일 |
| 코드 동작·변환 표 | `uv run --offline python -I <scratchpad>/check66.py` (네트워크·파일 쓰기 없음, 저장소 밖 스크립트) | **23/23 PASS**, 종료 코드 0: ① `parse_price('0')`=(0,VALID), `('1,234.5')`=(1234.5,VALID) ② 집계 `NONPOSITIVE_PRICE`·`VALID_WITHOUT_INTEGER_PRICE` ③ `OFFICIAL_TABLE`+`""` 집계 통과 ④ 단위 `strip` ⑤ 중앙값 2985.5 소수 넷째 자리 안 ⑥ 매핑 §6.2 경계표 12건 일치, float `str`==`repr`, `1e30` 직접 양자화는 `InvalidOperation`, `Decimal` 입력은 매핑 규칙에서 거부 |
| 표본 카탈로그 단위 공백 | `python -c` 로 `config/kamis_sample_catalog.json` 읽기 | 4개 단위 모두 `unit == unit.strip()` |
| 린트 | `uv run --offline ruff check .` / `ruff format --check .` | All checks passed / 29 files already formatted, 종료 0 |
| 테스트 | `uv run --offline pytest -q` | **332 passed**, 종료 0 |
| Notion | 공식 Notion MCP fetch 5행 + 행 목록 SQL(읽기만) | 1장 |
| Jira | Atlassian MCP 읽기(SCRUM-65 댓글, SCRUM-66·40) | 1장 |

**하지 않은 것(한계):** BE `PriceSchemaTest`·Docker MySQL 실행, 실제 DB·계정·GRANT·카탈로그 행 조회, 원격 `git fetch`(BE·ML 모두 로컬 ref 기준), GitHub PR 리뷰 기록 조회.
따라서 PR #16에 작성자 외 리뷰가 있었는지, BE CI가 통과했는지는 Jira 댓글의 진술로만 알고 직접 확인하지 않았습니다.
