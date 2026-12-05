# SCRUM-71 ML → BE 배치 산출물 인계 계약 v1 (`scrum71-be-handoff-v1`)

> **상태: BE local/test 검증 전용. 팀 승인 없음, 서비스 계약 아님.** 입력은 합성 자료입니다. 운영 ID·운영 배치 키·실측 공급·DB
> 적재기를 만들지 않았고 BE 저장소를 바꾸지 않았습니다. 52주 후보(`NOT_ACCEPTED`)는 이 계약에 포함하지 않습니다.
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
- 기존 동결 표본으로 만들기(**로컬 읽기 전용 사용이 승인된 경우만**, 이번 작업에서는 실행하지 않음):
  `uv run agrihungry-ml be-handoff --snapshot-dir <표본> --base-date <날짜> --generated-at <KST> --data-origin kamis --out-dir artifacts/<새 폴더>`.
  표본은 바꾸지 않고 `package/`에 복사합니다. 원자료·가격은 커밋하지 않습니다.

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
| 카탈로그·숫자 ID·제공 목록 | 별도 요청 진행 중 | BE 승인 |
| 실제 표본의 `be-handoff` 패키지 검증 | 미실행(7장의 별도 검토자 보고는 BE 적재 확인이며 이 패키지가 아님) | 로컬 읽기 전용 사용 승인 |
