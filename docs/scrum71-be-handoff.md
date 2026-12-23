# SCRUM-71 ML → BE 배치 산출물 인계 계약 v1 (`scrum71-be-handoff-v1`)

> 후속 결과 (2026-12-23 기준): 이 계약은 2026-12-05(v1)~12-07(v2) 시점의 "BE local/test 검증 전용" 기록이며 SCRUM-71·72는 Jira에서 완료됐습니다. 이후 운영에서는 매일 10:00(KST) 배치가 실측(`kamis-daily`)을 적재하고 이어서 예측(`service-forecast`)을 만들어 적재합니다. 예측 산출물은 이 문서 10장의 v2 머리(`agrihungry-forecast-batch-v2`, 키 10개)를 그대로 쓰고 본문은 `agrihungry-service-forecast-v1`(`SERVICE_REFERENCE`)입니다([service-forecast-contract.md](service-forecast-contract.md), [BE 예측 적재 기록](https://github.com/AgriHungry/agrihungry-back-spring/blob/ae4fe33/docs/verification/SCRUM-122-service-forecast-load.md)). 52주 후보는 계속 계약에 포함되지 않습니다. `be-handoff` 명령과 합성 입력 기본값은 검증용으로 남아 있습니다.

> **상태: BE local/test 검증 전용. 팀 승인 없음, 서비스 계약 아님.** 기본 입력(`--snapshot-dir` 없음)은 합성 자료입니다. 실제 KAMIS
> 장기 표본에서 파생한 1단계 부분 표본의 로컬 공동 검증(BE `origin/dev` `a6987dc`)은 9장에 있습니다.
> 운영 ID·운영 배치 키·서비스 실측 공급·DB 적재기를 만들지 않았고 BE 저장소를 바꾸지 않았습니다. 52주 후보(`NOT_ACCEPTED`)는 이 계약에
> 포함하지 않습니다.
>
> 요청: Notion "SCRUM-72·45 실제 적재를 위한 ML 배치 산출물 계약 확정 요청". 기준: ML `origin/dev` `7de80c4`, BE `origin/dev`
> `a082714`(`docs/verification/SCRUM-72-be-batch-load.md`, `ActualSnapshotReader`, `ForecastArtifact`, `PredictionLoadService`).
> 작성 2026-12-05 · Claude Code.

## 1. 재현

ML 저장소(네트워크·인증 정보·DB 불필요, 출력은 git 무시 폴더):

```powershell
uv sync --locked
uv run agrihungry-ml be-handoff --region-daily          # 기본 출력 artifacts/be-handoff
```

BE 저장소(`local` 프로필을 명령에서 명시, 로컬 MySQL·Redis, `DB_URL`·`DB_USERNAME`·`DB_PASSWORD`·`JWT_SECRET` 설정). `<ML>`은 ML 저장소의 절대 경로:

```powershell
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=local" "-Dspring-boot.run.arguments=--spring.config.additional-location=file:<ML>/artifacts/be-handoff/package/attempt-01/be-load.application.yml"
```

- BE 카탈로그에 `handoff.json`의 `catalog_requirements` 행(합성 표본: 지역 `3211`, 품목 `200/245/00/04`, 단위 `1kg`)이 **활성**으로 먼저 있어야
  합니다. 숫자 `itemId`·`regionId`는 ML이 정하지 않으며 BE가 원천 코드로 조회합니다. 일회용 DB에만 넣으십시오.
- 설정은 `data-origin: synthetic`입니다. 같은 앱에서 조회 API를 켜면 그 선언도 같아야 기동합니다.
- 적재는 기동할 때 한 번(실측 → 예측) 실행됩니다. 성공하면 앱은 계속 떠 있고 실패하면 기동이 실패합니다.

## 2. 산출물

```
artifacts/be-handoff/
  synthetic-input/                 합성 수집·정규화·동결 (--snapshot-dir를 쓰면 없음)
  ledger/                          ML 로컬 실행 기록 (forecast-batch)
  package/
    snapshot/                      manifest.json, market_rows.csv, market_observations.csv (동결 표본의 바이트 복사)
    forecast_artifact.json         기존 scrum70-offline-forecast-v1 그대로
    region_daily.json              --region-daily일 때만. 감사용, BE는 읽지 않음
    attempt-01/
      be-load.application.yml      BE 실행 설정 (절대 경로 포함: 폴더를 옮기면 새로 생성)
      handoff.json                 버전 있는 선언 메타데이터. 마지막에 게시
      be-reports/                  BE 실행이 남기는 기록
```

- 기존 형식은 바꾸지 않습니다. `forecast_artifact.json`의 `model_version`·`generated_at`·`interval`은 계속 `null`이고 상태는
  `OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`입니다. 추가 값은 `handoff.json`과 설정 파일에만 있습니다.
- **단일 작성자:** 한 `--out-dir`에는 한 번에 한 프로세스만 씁니다. 잠금은 없고, 파일 단위 배타 생성만 합니다.
- **완료 표식:** `attempt-NN/handoff.json`을 그 시도의 마지막 파일로 게시합니다. **`handoff.json`이 없으면 부분 출력이므로 적재하지 않습니다**
  (설정 파일이 먼저 보일 수 있음). 중단됐다면 같은 인자로 다시 실행해 완성합니다.
- 소비 전 `handoff.json`의 `files_sha256`(`package/` 기준 상대 경로)을 대조합니다. BE는 `handoff.json`을 읽지 않으므로, 적재 뒤 BE 기록의
  `manifestSha256`·`marketRowsSha256`·`artifactSha256`을 같은 값과 대조합니다.
- 기존 파일은 덮어쓰지 않습니다. 내용이 달라지면 `HANDOFF_CONFLICT`(종료 3)이며 `package/`에 아무 파일도 추가하지 않습니다.

## 3. 요청 항목별 형식과 값

| 요청 항목 | v1에서 내보내는 것 | 상태 |
| --- | --- | --- |
| 지역 대표 실측 파일 | `region_daily.json`(선택). `region_daily.aggregate` 재사용 | 감사·대조용. BE는 계속 `market_rows.csv`를 직접 집계 |
| `calc_rule_version` | `REGION_MEDIAN_V1_PROVISIONAL` | D18 권장안(유효 시장 중앙값, 산출 규칙 버전 기록. 결정완료(변경 가능))을 구현한 실험 규칙 이름. **서비스 규칙 버전 이름은 결정 대기** |
| `batch_key` | `verify-<baseDate yyyymmdd>-l<lag>-<digest12>-a<NN>`. digest = 산출물 sha256·`model_version`·`generated_at`·간격 대응. `--batch-key`로 명시 가능 | 테스트 값. 형식 미승인(A6) |
| `model_version` | `verify-persistence-<산출 코드 sha digest12>`. `--model-version`으로 명시 가능 | 테스트 값. 발급 규칙 미정(M6) |
| `generated_at` | KST 벽시계, offset 없음, 마이크로초까지. 합성 표본은 고정 테스트 값 `2026-11-07T09:30:00`(실제 생성 시각 아님, `generated_at_source`로 구분). 기존 표본은 `--generated-at` 필수 | 테스트 값 |
| 예측 간격 | horizon `1`·`7`·`14`·`28` → `VERIFY_H1D`·`VERIFY_H7D`·`VERIFY_H14D`·`VERIFY_H28D` | **BE local 테스트 라벨일 뿐 서비스 제공 주기·허용 값이 아님**(M7) |
| 재시도·남은 `RUNNING` | 4장 | 현재 BE 동작 기준 |
| `COLLECTION_FAILED`·`collectedAt` | 전달하지 않음. 5장 | BE에 `collectedAt` 저장 위치 없음 |

`region_daily.json` 의미: `price`는 유효 시장의 정확한 중앙값을 소수 4자리 문자열로 씁니다(예 `"2102.5000"`, 반올림·`float` 없음, 정확히
담을 수 없으면 실패). 원천 행이 모두 `-`인 날은 `MISSING`·`price: null`. 원천 행이 없는 날은 **항목이 없습니다**(휴장·미거래·실패 주장 아님).
`valid_market_count`·`missing_market_count`·`unknown_valid_count`·사용 시장을 함께 씁니다. 가격이 들어 있으므로 커밋하지 않습니다.

## 4. 재실행과 실패

| 상황 | 동작 |
| --- | --- |
| ML 같은 인자 재실행 | 검증된 no-op(`UNCHANGED`) |
| BE `SUCCEEDED` 키를 같은 바이트·같은 메타데이터로 재실행 | 실측 `unchanged`, 예측 `UNCHANGED`, DB 쓰기 없음. BE가 비교하는 것은 `base_date`·`model_version`·`generated_at`·결과 집합이며, ML 계약은 같은 패키지 파일을 그대로 다시 쓰는 것 |
| BE `SUCCEEDED` 키에 다른 내용 | `BATCH_KEY_CONTENT_CONFLICT` |
| BE `FAILED` 키 재사용 | `BATCH_KEY_NOT_RETRYABLE`. 원인 해결 뒤 `--attempt 2`(새 키, 나머지 값 동일). 이전 파일·배치 행은 남김 |
| 남은 `RUNNING` | **그 적재를 실행한 담당자가 조사**합니다: 프로세스 생존, `be-reports`의 `started`/`result`, DB 상태. 자동 회수·삭제·상태 변경 없음. 살아 있는 실행이 없음을 확인한 뒤에만 새 시도 번호 |
| 예측 실패 | 같은 기동의 실측 트랜잭션은 이미 커밋됐을 수 있음. 다음 시도에서 실측은 `unchanged` |
| 결과 불명(커밋 응답 유실 등) | BE 기록만 믿지 말고 DB의 배치 상태를 먼저 확인 |
| 실측 값·시장 집합·규칙 버전 변경 | `UNAPPROVED_ACTUAL_CHANGE`. 승인된 정정 경로는 BE에 없음 |

ML 코드가 바뀐 뒤 같은 `--out-dir`을 쓰면 `HANDOFF_CONFLICT`가 날 수 있습니다. 새 `--out-dir`을 사용합니다.

## 5. 수집 실패·정보 마감·수집 시각

- 정보 마감일 = `base_date − lag`(`information_cutoff`). 예측은 그날까지의 관측만 씁니다. 실측 적재는 표본의 모든 행을 대상으로 합니다.
- 완료되지 않은 수집은 동결되지 않으므로(`RUN_NOT_COMPLETE`) 패키지가 생기지 않습니다. 실패는 수집기 checkpoint·probe manifest에만
  남고 `COLLECTION_FAILED` 일자나 `MISSING`으로 바꾸지 않습니다(D19: 수집 실패는 배치 근거가 있을 때만).
- 배치 실패·신선도 초과(예측 점 0)는 패키지를 만들지 않습니다(`ML_BATCH_FAILED:*`, `NO_PREDICTION_POINTS`). BE는 점 없는 산출물을 거부합니다.
- `collected_at`·`collection_ref`는 `null`입니다. **현재 BE는 수집 시각을 저장하지 않으며** 조회 `collectedAt`도 `null`입니다.

## 6. 출처와 무결성

- `status`, `data_origin`, `team_approval: null`, 파일별 sha256, ML 산출 코드 sha256, 표본 ID, ML 로컬 기록 시도 번호를 남깁니다.
- 표본 `manifest.json`의 `source: KAMIS`는 BE가 요구하는 **형식 선언**입니다. 합성 표본의 가격은 지어낸 값이며 `data_origin`이 `synthetic`입니다.
- manifest는 생성 시점의 git revision·dirty를 기록하므로 다른 checkout에서 새로 만들면 해시와 `batch_key`가 달라집니다. 값은 이 문서가
  아니라 생성된 `handoff.json`에서 읽습니다.
- 기존 동결 표본으로 만들기(**로컬 읽기 전용 사용이 승인된 경우만**):
  `uv run agrihungry-ml be-handoff --snapshot-dir <표본> --base-date <날짜> --generated-at <KST> --data-origin kamis --out-dir artifacts/<새 폴더>`.
  표본은 바꾸지 않고 `package/`에 복사합니다. 원자료·가격은 커밋하지 않습니다. v1 작성 시점에는 실행하지 않았고, 2026-12-05 실제 KAMIS
  장기 표본으로 실행한 결과는 9장입니다. `be-handoff`는 표본을 거르지 않으므로 `catalog_requirements`에는 표본에 관측된 **모든** 조합이
  들어가며, BE 카탈로그에 없는 조합이 하나라도 있으면 적재 전체가 거부됩니다(9.2).
- `--data-origin kamis`는 **실측 행**의 출처 선언입니다. 같은 패키지의 예측은 ML이 로컬에서 만든 승인되지 않은 오프라인 값
  (`OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`)이며, 실제 자료로 적재했다는 사실이 예측 승인을 뜻하지 않습니다.

## 7. 검증 (2026-12-05, 로컬)

- ML: `tests/test_be_handoff.py` 16건, 전체 pytest 434건, `ruff check`·`ruff format --check` 통과.
- BE: `a082714`를 임시 폴더에 풀어 빌드한 jar를 `local` 프로필 + 생성된 설정 파일로 일회용 MySQL 8.4·Redis에서 기동했습니다. 카탈로그 2행은
  합성으로 넣었고, 실패는 임시 CHECK 제약으로 일으켰습니다.

| 순서 | 결과 |
| --- | --- |
| attempt-01, 예측 INSERT 실패 유도 | 실측 4일 INSERT(시장 2), 예측 `FAILED`/`DB_ERROR`, 기동 실패 |
| 제약 제거 후 attempt-01 재사용 | 실측 `unchanged` 4, 예측 `BATCH_KEY_NOT_RETRYABLE` |
| attempt-02 | 예측 `CREATED` 4건, `SUCCEEDED` |
| attempt-02 재실행 | `UNCHANGED`, 실측·배치·결과 조회값 동일 |

DB 실측은 `2000` / `2102.5` / `MISSING` / `2200`(11-04 행 없음)으로 `region_daily.json`과 같았습니다. 실행하지 않은 것: 실제 KAMIS 표본, 운영·공유
DB, 최소 권한 계정, 동시 적재, 남은 `RUNNING` 재현(BE 테스트 범위).

위 jar 확인과 별도로, 1장의 BE 명령(`mvnw.cmd spring-boot:run`, `local` 프로필 명시)을 같은 `a082714` 임시 사본과 새 일회용 DB에서 실행해
`local` 프로필 활성, 실측 4일 INSERT, 예측 `CREATED` 4건을 확인했습니다.

**별도 검토자(Codex)의 보고(이 ML 작업에서 재실행·재확인하지 않았고 로그·자료는 이 저장소에 없음):** 해시를 대조한 과거 실제 동결 표본에서
읽기 전용으로 잘라낸 양파 5일을 일회용 BE DB에 적재해, 같은 입력 재실행은 변화 없음, `calc_rule_version`을 바꾼 입력은 거부됨을 확인했다고
합니다. 원자료·가격 값은 옮기지 않습니다. **실제 자료는 이번에 새로 만든 `be-handoff` 패키지·합성 테스트를 거치지 않았습니다.**

이 장은 v1 작성 시점의 기록이며 그대로 둡니다. 실제 KAMIS 파생 표본을 `be-handoff` 패키지로 적재한 후속 검증은 9장입니다.

## 8. 팀 승인이 필요한 항목

| 항목 | 결정 상태(Notion, 모두 "변경 가능") | 필요한 결정 |
| --- | --- | --- |
| `calc_rule_version` 서비스 값 | D18: 유효 시장 중앙값 사용과 산출 규칙 버전 기록을 권장안으로 우선 적용 | 서비스 규칙 버전 이름·개정 방식 |
| `batch_key`(A6)·`RUNNING` 정리(A7·A8) | 배치별 고유 식별자(D18·D21) | 형식, 담당, 정리 절차 |
| `model_version`(M6, D24) | 결정 DB에서 D24 제목 항목을 찾지 못함 | 발급 규칙 |
| `generated_at` 실제 발급 | 생성 시각 보관(D18·D21) | 어느 시점의 시계를 기록할지 |
| `prediction_interval`(M7) | 검증된 간격만 노출, 주별은 검증·기준 확정 전 미제공(D21·D22) | 서비스 라벨·허용 값, BE I-4 노출 라벨 |
| 수집 실패 전달·`collectedAt`·`collection_ref` | D19: 근거가 있을 때만 실패 표시 | 형식·발급, BE 저장 위치(마이그레이션) |
| 지역 대표 실측 파일의 지위 | 없음 | BE 입력으로 승격할지, 감사용으로 둘지 |
| 예측 점 0인 실행 | 공개 API는 `available:false`(D21·D22) | 서비스 배치로 남길지 |
| 카탈로그·숫자 ID·제공 목록 | 요청 트래커에 고경민의 1단계 승인과 강릉 `C-유통`(`UNKNOWN`) 포함이 기록됨(9.6). BE `a6987dc`의 Flyway `V202612051000`이 1단계 10조합을 로컬 카탈로그로 넣음(9장) | BE `service-actual-v1` `approval_status: approved`, 운영 적재·게이트, 2단계 포함 여부 |
| 실제 표본의 `be-handoff` 패키지 검증 | **로컬 일회용 DB에서 1단계 파생 표본으로 완료(9장).** 서비스·공유 DB 검증 아님 | 공동 검토자 고경민(SCRUM-72)과의 공동 확인(sign-off) |
| 실패·남은 `RUNNING` 운영 절차 | 9장에서 `FAILED` → 새 시도 번호 경로만 확인. `RUNNING` 재현·회수 절차 없음 | 담당·정리 절차(A7·A8) |

## 9. 실제 KAMIS 1단계 부분 표본 공동 검증 (2026-12-05, 로컬)

> **로컬 일회용 환경의 검증 기록입니다. 서비스 적재·팀 승인·예측 승인이 아닙니다.** 실행과 측정은 별도 검토자(Codex)가 Windows에서
> 오프라인으로 했고, 이 장은 그 보고를 옮긴 것입니다(이 문서 작성자는 다시 실행하지 않음). 운영·공유 DB, KAMIS 호출 0. 원자료·가격·
> 생성 산출물은 커밋하지 않았고 이 저장소에 새 파일을 더하지 않았습니다. 2·7장의 합성·5일 실측 결과는 그대로 유효한 과거 기록입니다.

### 9.1 환경

| 항목 | 값 |
| --- | --- |
| ML | `origin/dev` `cf8f9fb` (`be-handoff` 병합 후) |
| BE | `origin/dev` `a6987dc`, Java 25로 빌드한 app jar, `local` 프로필 |
| BE 카탈로그 | Flyway `V202612051000`이 넣은 1단계 카탈로그 그대로: 양파 `200/245/00/04/1kg`·사과 후지 `400/411/05/04/10개` × `3211`·`3214`·`3311`·`3511`·`3711` = 10조합 |
| DB | 새 일회용 MySQL 8.4·Redis 7.4, loopback 전용. 기존 가격 조회 API는 꺼 둠 |

### 9.2 범위와 표본

부모 표본 `scrum39_20261130_market_v1`([SCRUM-39](scrum39-sample-findings.md) 4장)은 읽기 전용으로 쓰고, 실행 전에 세 파일의 SHA-256이
커밋된 값과 같음을 확인했습니다.

| 파일 | 부모 SHA-256 |
| --- | --- |
| `manifest.json` | `572db455d98764418c06876bd4554a105675cbd8611c3550fb41d593ab5d6ee1` |
| `market_rows.csv` | `c29097fd8702f820ec24cc488f5f5c5c45b71f244e8496c40f022ad6789a2a2d` |
| `market_observations.csv` | `4be722125474e8f1cd62d39e732699648b8d40e0f345c01b5496f59b14e2dad9` |

**부모 표본 전체는 1단계 카탈로그로 적재할 수 없습니다.** 전체 패키지(시장 행 17,427, 실측 20조합, 예측 점 40)는 BE에서
`ITEM_OR_UNIT_NOT_IN_CATALOG`로 거부됐고 실측 행·배치 행 모두 0이었습니다. 배추·무 가을 10조합은 2단계(승인 전, [SCRUM-69](scrum69-actual-catalog-handoff.md)
1장)이므로 카탈로그에 넣지 않았습니다.

그래서 1단계만 담은 **파생 표본** `local-scrum71-phase-one-20261128`을 만들었습니다.

| 항목 | 규칙·값 |
| --- | --- |
| 포함 | 파싱한 행의 `item_key`가 `onion`·`apple`이고 지역 코드(`market_rows.csv`는 `request_country_code`, `market_observations.csv`는 `country_code`)가 `3211`·`3214`·`3311`·`3511`·`3711`인 행. 날짜·`price_status`·`disposition`은 거르지 않음(전 기간, `DASH` 포함) |
| 식별 확인 | 걸러진 행의 원천 부류·품목·품종·등급 코드와 단위가 9.1 카탈로그 값(`200/245/00/04/1kg`, `400/411/05/04/10개`)과 정확히 같은지 필터와 별도로 검증 |
| 값 보존 | Python CSV로 읽은 필드 값을 바꾸지 않고 다시 씀. 두 CSV는 UTF-8·LF로 **새로 쓴 파일**이며 부모의 바이트 복사가 아님 |
| manifest | 새 `snapshot_id`, 부모 세 파일의 해시, 다시 센 수, 출력 해시, 걸러진 시리즈 목록. 부모 `snapshot_id`·수·시리즈를 그대로 옮기지 않음 |
| 행 수 | 15,240 (`VALID` 14,142 + `DASH` 1,098) |
| 시장 코드 | 부모 그대로. 강릉 `C-유통`은 코드 빈값 + `UNKNOWN` 유지(병합·추정 없음) |

| 파생 파일 | SHA-256 |
| --- | --- |
| `manifest.json` | `f85699959692ca1411fa0a9c616881e63008f5986d49f5b19b1c7c9939d9788f` |
| `market_rows.csv` | `b334539ee0f6cc7514037145f4e50abcae56db77f1831cd4fa2b898026a849fe` |
| `market_observations.csv` | `897da48d6adcca1c5bd0c06380842561f0a71e8f1925d149909cd2e4240637c3` |

- 파생 표본은 **원천 식별을 새로 만들지 않습니다.** 원천 행은 부모 KAMIS 표본의 것이고, 파생 사실은 manifest의 새 `snapshot_id`와 부모
  해시로 드러납니다. manifest의 `source: KAMIS` 선언은 6장과 같은 형식 선언입니다.
- 파생 표본을 만드는 스크립트는 저장소에 없습니다. 위 해시는 **이 파생 방식(필드 값 재작성, UTF-8·LF)**의 결과이므로, 다른 방식으로
  다시 만들면 값이 같아도 해시가 다를 수 있습니다. 그때는 다른 표본으로 보고 새 `snapshot_id`를 씁니다(9.5).

### 9.3 패키지

```powershell
uv run agrihungry-ml be-handoff --snapshot-dir <파생 표본> --data-origin kamis `
  --base-date 2026-11-28 --lag 1 --generated-at <실행 시각 KST> --region-daily --out-dir <새 출력 폴더>
# 실패 뒤 다음 시도: 같은 표본·같은 출력 폴더·처음 기록한 --generated-at 값 그대로, --attempt 2만 추가
```

- 새 검증에서는 `<실행 시각 KST>`에 그 실행의 실제 KST 벽시계 시각을 넣습니다(9.5). 이번 실행에서 기록된 값은 아래 표의 값입니다.
- **재시도는 시각·입력을 바꾸지 않습니다.** a01과 a02는 같은 파생 표본, 같은 `--generated-at`, 같은 나머지 인자이고 `--attempt`만 다릅니다.
  그래서 `batch_key`의 내용 digest(`ad12adca488a`)가 같고 접미사만 `a01`·`a02`로 다릅니다. 재시도 때 시각을 새로 넣으면 다른 산출물이 됩니다.

| 항목 | 값 |
| --- | --- |
| `catalog_requirements` | 10행. 구성원이 9.1의 1단계 10조합과 정확히 같음 |
| `base_date` / lag / `information_cutoff` | `2026-11-28`(테스트 기준일) / 1 / `2026-11-27` |
| `generated_at` | `2026-12-05T18:54:56`, 실행 시 KST 벽시계를 명시 인자로 줌(`EXPLICIT_ARGUMENT`) |
| `model_version` | `verify-persistence-c10dbf602e46`(로컬 생성 테스트 값) |
| `batch_key` | `verify-20261128-l1-ad12adca488a-a01`, `…-a02` |
| `forecast_artifact.json` SHA-256 | `4c2d26f5a06d8378b7363d23a2f0cf187439db0cc07d66d6808a488c4fcb9f9b` |
| 예측 | 점 40 = 양파 `SUPPORTED` 5시리즈 20점 + 사과 `CONDITIONAL` 5시리즈 20점. 그 밖에 점 0인 `HELD` 시리즈 10개가 파일에 있으나 적재 요구(`catalog_requirements`)가 되지 않음. `OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`, 간격 `VERIFY_H1D`·`VERIFY_H7D`·`VERIFY_H14D`·`VERIFY_H28D`. 공개 조회에 쓰지 않음 |
| ML 재실행 | 같은 인자로 `UNCHANGED` |

### 9.4 적재 순서와 결과

실패는 일회용 DB에 `VERIFY_H28D`를 막는 임시 CHECK 제약을 a01 전에 넣어 일으켰습니다.

| 순서 | 결과 |
| --- | --- |
| a01, 임시 CHECK 있음 | 실측 지역·일 8,707행 INSERT(모두 `TRADED`)가 먼저 커밋, 예측 `FAILED`/`DB_ERROR`, 결과 행 0 |
| CHECK 제거 후 a01 재사용 | 실측 `unchanged` 8,707, 예측 `BATCH_KEY_NOT_RETRYABLE` |
| a02 | 실측 `unchanged`, 예측 `CREATED` 40, `SUCCEEDED` |
| a02 재실행 | 실측·예측 모두 `UNCHANGED`. 실측·배치·결과·시장 연결 조회 결과의 SHA-256이 재실행 전후 동일(실측·배치의 시각 컬럼 포함) |

대조(검토자 확인):

- 실측 8,707일 전부: 날짜·식별·단위·중앙값·시장 수·상태가 ML `region_daily.json`과 일치. 이 수는 [SCRUM-69](scrum69-actual-catalog-handoff.md)
  3장 표의 1단계 `4년` 합(양파 4,805 + 사과 3,902)과도 같습니다.
- 시장 연결 14,142건(`VALID` 행 수와 같음). 그중 강릉 `C-유통` `UNKNOWN` 126건은 시장 코드 `NULL`로 저장.
- 예측 40건: 반올림된 가격·대상일·간격 라벨·배치 메타데이터가 ML 산출물과 일치.
- BE 기록의 `manifestSha256`·`marketRowsSha256`·`artifactSha256`이 패키지 값과 일치. 배치는 `FAILED` 1건, `SUCCEEDED` 1건.
- 이 실제 표본에는 `DASH` 행이 있어도 모든 시장이 `-`인 지역·일이 없어 `MISSING`이 0입니다. `MISSING` 처리 근거는 7장의 합성 검증입니다.

테스트: ML `cf8f9fb` pytest 434건·`ruff check`·`ruff format --check` 통과. BE 대상 테스트 78건(25 + 25 + 17 + 11)과 패키지 빌드 통과.

### 9.5 공동 검증 계약

다시 검증할 때 지킬 것입니다. 로컬 경로·가격 값은 기록하지 않습니다.

1. **입력:** 부모 세 파일의 해시가 9.2와 같지 않으면 중단합니다. 실행 뒤에도 같아야 합니다(읽기 전용).
2. **범위:** BE 카탈로그에 있는 조합만 담은 파생 표본을 씁니다. 행 수가 아니라 **구성원**을 대조합니다: `catalog_requirements`의
   (부류·품목·품종·등급·단위·지역) 집합이 BE 카탈로그의 활성 조합 집합(1단계 10)과 정확히 같아야 합니다. 예측 점은 양파 `SUPPORTED`
   5시리즈 20점과 사과 `CONDITIONAL` 5시리즈 20점에서만 나오고, 점 0인 `HELD` 시리즈 10개는 적재 요구가 되지 않습니다. 2단계 조합을
   넣으려면 카탈로그 승인이 먼저입니다.
3. **파생:** 새 `snapshot_id`, 부모 해시, 포함 규칙, 다시 센 수·출력 해시·시리즈를 manifest에 씁니다. 부모 `snapshot_id`를 재사용하거나
   원천·시장 코드를 바꾸지 않습니다. `UNKNOWN` 시장은 빈 코드 그대로 둡니다. 날짜·상태로 거르지 않습니다.
4. **식별 값:** 원천 코드는 정확 일치(공백·앞자리 `0` 유지), 단위는 `1kg`·`10개`(kg 환산 없음). 원천 행이 없는 날은 행이 없고, 모든
   시장이 `-`인 날만 `MISSING`. `COLLECTION_FAILED`·`collectedAt`은 전달하지 않습니다(5장).
5. **출처 구분:** `data_origin: kamis`는 실측 행에만 해당합니다. 예측·`model_version`·`batch_key`·간격 라벨은 로컬 테스트 값입니다.
   `generated_at`은 첫 시도 실행 시점의 실제 KST 시각을 쓰고, 같은 검증의 재시도에서는 그 값과 입력을 그대로 둡니다.
6. **해시:** 소비 전 `handoff.json`의 `files_sha256`, 적재 뒤 BE 기록의 세 해시를 대조합니다.
7. **실패·재시도:** 4장과 같습니다. 실측은 예측보다 먼저 커밋되므로 예측 실패 뒤 실측은 `unchanged`입니다. `FAILED` 키는 재사용하지 않고
   `--attempt`를 올립니다. 같은 패키지 재실행은 DB 쓰기 없이 `UNCHANGED`여야 합니다.
8. **환경:** 새 일회용 DB에서만 실행합니다. 5일 실측 검증 등 다른 적재가 들어간 DB를 재사용하지 않습니다. 운영·공유 DB, 인증 정보,
   KAMIS 호출을 쓰지 않습니다.

### 9.6 남은 팀 결정

**기록된 결정(검토자 보고):** Notion 요청 트래커 `42c790e5-6418-81e3-8d62-e759197b4cdd`에 고경민의 1단계 승인과, 공식 코드가 확인되지
않은 강릉 `C-유통`을 `UNKNOWN` 시장으로 포함한다는 결정이 기록돼 있습니다. 9장의 파생 표본·적재는 이 범위와 같습니다. 이 결정은
1단계 카탈로그 범위에 대한 것이며 아래 서비스 승인을 대신하지 않습니다.

이 검증으로 풀리지 않는 것입니다(8장 표와 같음).

- BE `service-actual-v1`의 `approval_status: approved` 반영, 운영 적재와 그 게이트
- 서비스용 라벨·메타데이터: `calc_rule_version`, `batch_key`, `model_version`, `generated_at`, 예측 간격
- 실패·남은 `RUNNING` 운영 절차
- 수집 식별(`collection_ref`·`collectedAt`)
- 공동 검토자 고경민(SCRUM-72)과의 공동 확인(sign-off)

## 10. v2 부가 출력 `agrihungry-forecast-batch-v2` (opt-in, 팀 계약 초안)

> **팀 계약 초안의 ML 측 로컬 구현입니다. 운영 예측 적재를 켜지 않고, 공개 I-4·정책 임계값·52주 수용을 바꾸지 않으며, 서비스 승인을
> 뜻하지 않습니다.** `--evaluation-id`가 없으면 1~9장의 v1 동작·바이트가 그대로입니다.

### 10.1 실행

```powershell
uv run agrihungry-ml be-handoff --region-daily --evaluation-id <평가 근거 라벨>
# 기존 표본: 9.3 명령에 --evaluation-id만 추가
uv run agrihungry-ml be-handoff --snapshot-dir <표본> --data-origin kamis --base-date <날짜> --lag 1 `
  --generated-at <KST> --region-daily --out-dir <출력 폴더> --evaluation-id <평가 근거 라벨>
```

- `--evaluation-id`는 평가 근거(예: 평가 보고서·실행 기록)를 가리키는 **참조 라벨**이며 기본값이 없습니다. 1~128자,
  `[A-Za-z0-9][A-Za-z0-9._-]*`, 앞뒤 공백을 자르지 않고 거부합니다. 이 값이 v2 출력을 켭니다.
- `batch_key`·`model_version`·`generated_at`은 **그 시도의 `handoff.json`에 있는 값 그대로**입니다(새 서비스 ID를 만들지 않음).
  v2에서는 `batch_key`·`model_version`도 1~64자 같은 문자 규칙을 지켜야 합니다. v1은 여전히 넓은 규칙을 받으므로, 예를 들어
  `--batch-key "key with space"`는 v1 단독으로는 통과하지만 `--evaluation-id`와 함께면 파일을 쓰기 전에 거부됩니다(종료 3).
- v2에서는 `generated_at`·`base_date`의 연도가 BE DATE·DATETIME 범위인 **1000~9999**여야 합니다(대상일은 `base_date` 뒤 1~28일).
  예: `--generated-at 0999-12-07T10:00:00`은 v1 단독으로는 지금처럼 통과하지만 `--evaluation-id`와 함께면 `INVALID_V2_GENERATED_AT`.
- `-`로 시작하는 값은 argparse가 옵션으로 읽으므로 `--evaluation-id=<값>` 형식으로 넘깁니다(그런 값은 어차피 규칙상 거부됨).

### 10.2 산출물

```
package/attempt-NN/
  handoff.json, be-load.application.yml   v1 그대로 (v2를 언급하지 않음)
  forecast-v2/
    forecast_artifact.json                package/forecast_artifact.json과 바이트가 같음
    forecast-batch.json                   v2 완료 표식. 이 디렉터리의 마지막 파일
```

`forecast-batch.json` 예(값은 합성 표본 실행 형태의 예시이며, 실제 값은 생성된 파일에서 읽습니다):

```json
{
  "artifact_id": "agrihungry-forecast-batch-v2",
  "artifact_schema": 2,
  "base_date": "2026-11-07",
  "batch_key": "verify-20261107-l1-<digest12>-a01",
  "evaluation_id": "<평가 근거 라벨>",
  "forecast_file": "forecast_artifact.json",
  "forecast_sha256": "<forecast_artifact.json 바이트의 소문자 sha256 64자>",
  "generated_at": "2026-11-07T09:30:00",
  "model_version": "verify-persistence-<digest12>",
  "prediction_interval": "D1_D7_D14_D28"
}
```

| 키 | 규칙 |
| --- | --- |
| 키 집합 | 위 10개 고정. `artifact_schema`는 정수 `2`, 나머지는 모두 문자열 |
| `batch_key`·`model_version` / `evaluation_id` | 1~64 / 1~128자, ASCII `[A-Za-z0-9][A-Za-z0-9._-]*`, 자르기 없음 |
| `generated_at` | KST 로컬 `YYYY-MM-DDTHH:mm:ss`, 소수 1~6자리 선택, offset·`Z` 없음, 연도 1000~9999 |
| `base_date` | 본문 `base_date` 그대로, 연도 1000~9999 |
| `prediction_interval` | `D1_D7_D14_D28`. 모든 점이 공유하는 라벨이며 서비스 제공 주기 승인이 아님 |
| `forecast_file` | 고정 `forecast_artifact.json`(같은 디렉터리) |
| `forecast_sha256` | 본문 UTF-8 바이트 그대로의 소문자 SHA-256 |
| 본문 | 기존 생성기(`forecast-batch`)가 만든 `scrum70-offline-forecast-v1` 바이트 그대로(`OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`, horizon 1·7·14·28, 가격·단위 의미 변경 없음), 점 1개 이상. ML은 같은 생성기의 출력을 복사할 뿐 중첩된 점을 다시 검증하지 않으며, 본문 검증은 BE의 기존 검증이 맡습니다 |

### 10.3 게시 규칙

- 명시 입력(`--evaluation-id`·`--batch-key`·`--model-version`)의 형식과 `generated_at`·`base_date` 연도는 원장(ledger)을 포함해 어떤
  파일도 쓰기 전에 검사합니다. 파생된 `batch_key`·`model_version`과 점 1개 이상은 원장 실행 뒤, 패키지 파일을 쓰기 전에 헤더를 만들 때
  검사합니다. 헤더는 생성기가 만든 산출물 dict와 바이트에서 만들고 기존 `_publish`의 바이트 사전 검사를 그대로 거칩니다.
- 표식 직전에 디스크의 `forecast-v2/forecast_artifact.json`이 해시한 바이트와 정확히 같은지 다시 확인하고, 다르면
  `FORECAST_V2_BODY_CHANGED`(종료 3)로 표식을 쓰지 않습니다.
- 같은 인자 재실행은 `UNCHANGED`. 다른 `--evaluation-id` 등 기존 v2 출력과 다르면 `HANDOFF_CONFLICT`(종료 3)이고 아무것도 덮어쓰지 않습니다.
- 중단돼 표식이 없는 시도는 같은 인자로 다시 실행하면 이어서 완성합니다. **표식이 없으면 v2를 소비하지 않습니다.**
- 이미 있는 v1 시도에 같은 v1 인자 + `--evaluation-id`로 실행하면 v1 파일은 그대로 두고 `forecast-v2/` 두 파일만 더합니다.
- 예측 점 0인 결과는 v1과 같이 `NO_PREDICTION_POINTS`로 패키지·표식을 만들지 않습니다.
- 기존 운영 가드를 우회하는 운영자 override는 없습니다.

### 10.4 BE에서의 사용 (`app.price.load.predictions.manifest`)

BE를 `local` 프로필과 검증용 DB로 실행합니다. `be-handoff` 출력의 `forecast v2 manifest:` 경로를
`app.price.load.predictions.manifest`에 지정합니다. BE가 표식과 같은 디렉터리에 있는 본문을 읽습니다.

```yaml
app:
  price:
    load:
      enabled: true
      data-origin: kamis
      report-dir: ./build/price-load-v2
      predictions:
        manifest: C:/path/to/package/attempt-01/forecast-v2/forecast-batch.json
```

이 설정을 별도 파일로 저장하고 BE의 `spring.config.additional-location`으로 넘깁니다.
`be-load.application.yml`의 v1 예측 설정을 함께 로드하면 `PREDICTION_INPUT_MIXED`로 거부됩니다.
합성 표본에는 `data-origin: synthetic`을 사용합니다.

2026-12-07 KAMIS 고정 표본의 오프라인 예측을 격리 MySQL·Redis에 적재했습니다. 1·7·14·28일
각 10건이 저장됐고, 동일 입력 재실행은 `UNCHANGED`였습니다. 해시를 바꾼 표식은 거부됐습니다.
서비스 적용에는 팀 검토와 독립 시간순 평가가 남아 있습니다.

필드별 기술 인계 검토와 상태 분류(송신 측 제안, 승인 아님): [scrum71-v2-acceptance.md](scrum71-v2-acceptance.md).
4·8장의 `RUNNING` 정리 담당(A7·A8) 대기 표기는 과거 기록입니다. 2026-12-06 고경민 결정(Notion `42c790e5-6418-8163-8b20-fdae2849a600`):
`FAILED`·중단된 `RUNNING`은 이력을 보존하고 새 키로 재시도하며, 중단된 `RUNNING` 정리는 그 배치를 실행한 사람이 맡습니다.
