# SCRUM-71 v2 기술 인계 수용 검토 (`agrihungry-forecast-batch-v2`)

> 후속 결과 (2026-12-23 기준): 이 검토는 2026-12-08 시점의 송신 측 기술 수용 제안입니다. 이후 `service-forecast`(SCRUM-116)가 같은 v2 머리를 그대로 써서 산출물을 만들고, BE가 운영 예측 적재(SCRUM-122, [BE PR #118](https://github.com/AgriHungry/agrihungry-back-spring/pull/118))에서 이를 읽어 운영 DB에 적재합니다. SCRUM-71·72는 Jira에서 완료됐습니다. 모델 품질 수용은 이 문서의 범위 밖이며, 운영 모델은 `lgbm-price-v1`입니다([SCRUM-115 보충](scrum115-boosting-candidate.md)).

> **송신 측(ML) 기술 수용 검토·제안서입니다.** 고경민(SCRUM-72) 확인(sign-off)·팀 승인·모델 품질 수용·운영 배포 판단이 아닙니다.
> Jira·Notion 상태를 바꾸지 않습니다. 계약 본문은 [scrum71-be-handoff.md](scrum71-be-handoff.md) 10장이며 이 문서는 계약을 바꾸지 않습니다.
>
> 기준: ML `origin/dev` `711562f`(ML PR #34 병합), BE `origin/dev` `f03ab148eeeb2ef8c60fc2b89e55a40440bc0992`(BE PR #86 병합).
> 공유 결정: Notion 15(`42d790e5-6418-8190-8457-f34a3c461da0`) — **기술적 산출물 전달·검증 소비**와 **모델 품질·운영 수용**을 분리.
> 작성 2026-12-08 · Claude Code.

## 1. 출처

| 근거 | 누가·어떻게 |
| --- | --- |
| ML 생산자 | Claude Code가 이 worktree(`711562f`)의 코드를 직접 읽음. 줄 번호는 이 기준이며 다음 수정 때 바뀔 수 있음 |
| BE 소비자 | **Codex 독립 소스 검토**(BE `f03ab14`, `git show`). Claude Code는 BE 저장소를 읽지 않았고 그 보고를 옮김. 클래스·메서드 이름으로 표시 |
| 실제 자료 적재 | **과거 기록**(v1 2026-12-05 9장, v2 2026-12-07 10.4장). 이번에 다시 실행하지 않음. 원자료·가격은 옮기지 않음 |
| 테스트 | 2026-12-08 Codex 실행(5장) |
| 결정 근거 | Notion 이영후→고경민 SCRUM-72 대응 페이지 `42c790e5-6418-8163-8b20-fdae2849a600`(해결됨). 2026-12-06 고경민 결정: `FAILED` 또는 중단된 `RUNNING`은 새 키로 재시도하고 이력은 보존, 중단된 `RUNNING` 정리는 그 배치를 실행한 사람이 맡음 |

ML 파일 약어: `bh` = `src/agrihungry_ml/models/be_handoff.py`, `fb` = `models/forecast_batch.py`, `cli` = `handoff_cli.py`.
BE 경로 접두어 `src/main/java/com/agrihungry/price/load/`(이하 생략).

## 2. 필드별 검토

### 2.1 헤더·해시 (BE: DB 쓰기 전)

BE `ForecastBatchManifest.read()`에서 검사하며, 이 단계 실패는 배치 행을 만들지 않습니다.

| 항목 | ML 생산자 | BE 소비자 (Codex) |
| --- | --- | --- |
| JSON 파싱 | `dump_json`: `sort_keys`·indent 2·끝 줄바꿈 (`backtest.py:737-738`) | `STRICT_DUPLICATE_DETECTION`·`FAIL_ON_TRAILING_TOKENS` |
| 키 10개 고정 | `_forecast_batch`가 정확히 10키 생성 (`bh:180-191`) | `KEYS` 집합(10개)과 `propertyNames` `HashSet`이 같아야 함 → 추가·누락 거부 |
| `artifact_schema`·`artifact_id` | 정수 `2`, `V2_ARTIFACT_ID` (`bh:73`, `bh:181-182`) | `isInt()` 이고 `== 2`, 나머지 필드는 모두 문자열이어야 함. `ARTIFACT_ID` 상수 정확 일치 |
| `batch_key`·`model_version`·`evaluation_id` | `[A-Za-z0-9][A-Za-z0-9._-]*`, 64/64/128 (`bh:75-76`, `_check_v2_label` `bh:154-156`) | 같은 패턴·길이 64/64/128, 자르기 없음 |
| `generated_at` | `_GENERATED_AT` fullmatch(`bh:67`, `bh:140`): 소수 **1~6자리 선택**, offset·`Z` 불가. `fromisoformat`(`bh:143`), 연도 1000~9999(`bh:169-170`). KST는 선언(`bh:299`)이며 시간대를 판정하지 않음 | `GENERATED_AT` 정규식(연도 1000~9999, 소수 1~6자리 선택, offset 없음) + `LocalDateTime.parse`. 시간대 판정 없음 |
| `base_date` | 헤더 = 본문 `artifact["base_date"]` (`bh:186`), 본문은 요청값과 일치(`fb.check_artifact` `fb:202-206`), 연도 1000~9999 (`bh:171-172`) | `PriceLoadInputs.date` 정규식(같은 연도 범위) + `LocalDate.parse`. 본문 파싱 뒤 헤더 `base_date` == 본문 `base_date` |
| `prediction_interval` | 상수 `D1_D7_D14_D28` (`bh:74`, `bh:187`) | `PREDICTION_INTERVAL` 상수 정확 일치. horizon 1·7·14·28 각 점이 이 라벨로 대응. **운영용 제공 주기 승인 아님** |
| `forecast_file` | 상수 `forecast_artifact.json`, 같은 디렉터리에 씀 (`bh:188`, `bh:427-428`). ML 쪽 경로 가드 없음(입력이 상수) | `FORECAST_FILE` 상수 정확 일치. 정규화한 표식 부모 디렉터리 기준으로 해석, `Files.isRegularFile(payload, NOFOLLOW_LINKS)`로 마지막 구성 요소가 심볼릭 링크이거나 일반 파일이 아니면 거부. **상위 디렉터리의 심볼릭 링크, 악의적인 동시 교체는 막지 않음** |
| `forecast_sha256` | 게시 바이트 그대로의 소문자 hex (`bh:107-108`, `bh:189`). 표식 직전 디스크 바이트 재확인 `FORECAST_V2_BODY_CHANGED` (`_exact_bytes_gate` `bh:199-206`, `bh:430-431`) | 본문을 한 번 읽어 소문자 64자 형식 확인 후 원시 바이트 해시 비교, **같은 바이트**로 `ForecastArtifact.parse` |
| `evaluation_id` 의미 | 형식만 검사, 조회 없음 (`bh:154-156`, `bh:190`) | 형식 검사 후 기록(log)만 함. 외부 평가 승인 조회 없음. **평가 근거의 존재·품질 통과 증거가 아님** |

### 2.2 본문 (BE: 일부 DB 쓰기 전, 일부 `RUNNING` 생성 뒤)

| 항목 | ML 생산자 | BE 소비자 (Codex) |
| --- | --- | --- |
| 본문 머리 | 생성기 `scrum70-offline-forecast-v1` 바이트 그대로 | `ForecastArtifact.parse`(**DB 쓰기 전**): schema 1, id `scrum70-offline-forecast-v1`, status `OFFLINE_PROVISIONAL_NOT_FOR_SERVICE`, `generated_at`·`interval`·`model_version` 명시적 `null`, `predictions` 배열, 점 1개 이상 |
| 점 1개 이상 | `prediction_points >= 1` (`bh:194-195`), 0이면 패키지 없음(`bh:227-229`) | 배치 생성 전 거부 |
| 식별·단위 | v2 헤더 작성기는 중첩 점을 다시 검증하지 않음. 생성기 검사도 단위·지역 값 자체는 보지 않음 | `points()` → `PriceLoadInputs.series`: 지역 숫자 2~4자리, 부류·품목·품종·등급 영숫자 1~10, 단위 비어 있지 않고 앞뒤 공백 없음·20자 이하·ISO 제어문자 없음 |
| 범위·중복 | 정책 범위 외 시리즈는 점 없음 (`fb.check_artifact` `fb:214-226`) | 생산 범위 `SUPPORTED`·`CONDITIONAL`만, 시리즈·horizon 중복 거부 |
| horizon·대상일·경계·가격 | 생성 단계에서 horizon `[1,7,14,28]`, `target_date = base_date + h`, 경계 `null`, 유한·양수·`DECIMAL(14,4)` 범위 (`fb:229-236`, `check_price` `fb:181-191`) | 정수 horizon 1·7·14·28, 대상일 = 기준일 + 일수, 경계 `null`, 양수 `DECIMAL(14,4)` `HALF_UP`·범위 임계값 |
| 카탈로그 | `catalog_requirements` 선언 (`bh:244-253`), BE는 읽지 않음 | `PriceCatalogResolver.resolve`: 활성 지역·품목 필요, 단위 정확 일치가 품목 키에 포함 |

**주의:** `points()`·카탈로그 검사는 `store`의 생성 트랜잭션 안, 즉 **`RUNNING` 배치 행을 만든 뒤**에 실행됩니다. 헤더·해시·본문 머리 검사만 DB 쓰기 전입니다.
따라서 점 단위·카탈로그 오류는 결과 행을 롤백하고, **정상적인 실패 상태 기록(`markFailed`)이 성공하면** 배치를 `FAILED`로 남깁니다(2.3).
그 기록 자체가 실패하거나 프로세스가 비정상 종료하면 배치는 `RUNNING`으로 남을 수 있습니다. 어느 경우든 그 키는 재사용할 수 없습니다.

### 2.3 게시·재실행·실패

| 항목 | ML 생산자 | BE 소비자 (Codex) |
| --- | --- | --- |
| v1 호환·혼합 입력 | `evaluation_id is None`이면 v1 경로만 (`bh:420-421`). v1 `handoff.json`·`be-load.application.yml`은 v2를 언급하지 않음 (`bh:256-350`) | `PriceLoadRunner.run`: v2 `manifest`와 v1 `artifact`·`batch-key`·`model-version`·`generated-at`·`intervals` 설정이 하나라도 함께 있으면 실측 쓰기 전 `PREDICTION_INPUT_MIXED`. 표식 파일 없으면 `MANIFEST_MISSING`. v1은 명시 설정으로 계속 사용 가능. 운영(prod) 프로필은 예측 입력 자체를 `PREDICTIONS_NOT_ALLOWED_IN_PRODUCTION`으로 거부 |
| 표식 마지막·재개 | 삽입 순서 v1 파일 → v2 본문 → 표식 (`bh:416-429`), `_publish`는 없는 파일만 순서대로 배타 생성 (`bh:372-386`, `fb.publish_exclusive` `fb:109-127`). 중단 시 같은 인자로 이어서 완성 | 디렉터리 감시·자동 발견 없음. 경로를 명시 설정해야 하며 표식이 없으면 적재할 수 없음. "표식이 마지막"은 ML 게시 절차이고 BE의 범용 디렉터리 수용 게이트는 없음 |
| 적재 경로 | — | `PredictionLoadService.loadManifest()`: `ForecastBatchManifest.read` → 검증 → `store(manifest.artifact, request, details)`. **v1 적재와 같은 `store`·재실행·생성 경로** |
| 같은 키 재실행 | 같은 인자 `UNCHANGED`, 기존 파일과 바이트가 다르면 쓰기 전 `HANDOFF_CONFLICT` (`bh:373-378`). 다른 시도의 같은 `batch_key`는 `BATCH_KEY_ALREADY_USED_BY_ANOTHER_ATTEMPT` (`bh:353-359`). 오류는 `EXIT_INPUT` (`cli:120-132`) | 기존 키가 `SUCCEEDED`가 아니면 `BATCH_KEY_NOT_RETRYABLE`. `SUCCEEDED`이고 `base_date`·`model_version`·`generated_at`·`Set<ResultRow>`가 같으면 `UNCHANGED`, 다르면 `BATCH_KEY_CONTENT_CONFLICT` |
| 동등성에 없는 값 | 같은 출력 폴더에서 다른 `--evaluation-id`는 ML이 `HANDOFF_CONFLICT` | `evaluation_id`·헤더 해시는 BE 동등성 비교에 **들어가지 않음**. 본문 결과·메타데이터가 같으면 다른 `evaluation_id`의 표식도 `UNCHANGED`가 될 수 있음. "헤더가 바뀌면 항상 충돌"이 아님 |
| `FAILED`·`RUNNING` | ML 원장: 결과 없는 claim이 슬롯을 막고 자동 정리 없음 (`fb:304-305`). `close_open_attempt` (`fb:296-303`)는 **ML 로컬 원장 전용**이며 BE 정리가 아님. 새 시도는 `--attempt N` → 새 `batch_key` (`bh:126`) | 생성: T1 `RUNNING` 커밋 → T2 결과 행 + `SUCCEEDED`(오류 시 롤백) → catch에서 T3 `markFailed`. `markFailed` 실패·프로세스 비정상 종료 등으로 `RUNNING`이 남을 수 있고 자동 정리 없음. **정리는 구현이 아닌 절차:** 실행 담당자가 잔여 `RUNNING`의 원인·상태를 확인하고, 이력을 보존한 뒤 새 키로 재시도(2026-12-06 고경민 결정, 1장 결정 근거). 이전 인계 문서의 A7·A8 대기 표기는 이 결정으로 대체됨 |

v2의 `FAILED`·`RUNNING` 처리는 v1과 같은 소스 경로임이 소스 검토로 확인됐습니다. BE 저장소의 `PriceLoadIntegrationTest`는 v2를 포함합니다(Codex 확인). v2 `FAILED` → 새 키의 실제 자료 재현은 이번에 실행하지 않았으며,
별도 실측 기록은 이 문서에 없습니다(v1 과거 기록은 9.4장).

## 3. 상태 분류

| 분류 | 내용 |
| --- | --- |
| **전달·검증됨** | ML 생산자 구현·테스트(PR #34), BE 소비자 병합·CI(PR #86), 2장 필드 대응의 양측 소스 검토(ML: Claude Code, BE: Codex). **과거 기록:** 2026-12-07 KAMIS 고정 표본 10조합 오프라인 예측 40건(1·7·14·28 각 10)을 격리 MySQL·Redis에 적재, 동일 입력 재실행 `UNCHANGED`, 해시 변조 표식 거부·DB 변화 없음(10.4장). v1 경로의 `FAILED` → 새 시도(9.4장) |
| **독립 품질·신규 관측 대기** | SCRUM-44/69 기준(독립 holdout n≥100, coverage 75%, WAPE 20%) 미충족, 신규 자료 부족. 52주 후보 `NOT_ACCEPTED`, 오프라인 유지. `evaluation_id`는 이를 대신하지 않음 |
| **운영 배포·소비자 최종 수령** | 운영 예측 적재·I-4 활성화 없음(BE prod는 예측 입력 거부). 검증용 `batch_key`·`model_version`·`generated_at`·`D1_D7_D14_D28` 계약은 구현·검증됨. 운영용 발급·활성화 정책과 책임 확정은 별도. 잔여 `RUNNING` 처리는 실행 담당자 책임으로 결정됨(2026-12-06, 자동 정리 구현 없음). BE 소유자(고경민) 최종 수령 확인 없음 |

## 4. 원 요청의 완료 조건 판단

원 차단 요청의 완료 조건: **실제 ML 산출물 → BE 적재, 재실행·실패 시험.**

**권고: 이 기술 인계 항목은 충족된 것으로 볼 수 있습니다.** 근거는 실제 KAMIS 파생 ML 산출물 40건의 v2 적재, 재실행 `UNCHANGED`, 해시 변조
거부(이상 과거 기록)와 2장의 현재 양측 소스 검토입니다.

한계:

- 실제 자료 결과는 과거 실행 보고이며 로그·자료는 저장소에 없습니다. 이번에 다시 실행하지 않았습니다.
- v2 `FAILED` → 새 키의 실제 자료 재현은 이번에 실행하지 않았으며 별도 실측 기록은 이 문서에 없습니다(v1 과거 기록 9.4장, BE
  `PriceLoadIntegrationTest`의 v2 시험은 Codex 소스 확인).
- BE 경로 가드는 마지막 구성 요소만 막습니다(상위 심볼릭 링크·동시 교체 제외). 로컬·신뢰 경로 전제입니다.

**SCRUM-71과 상위 SCRUM-45는 열린 상태로 둡니다.** 이 권고는 기술 인계 항목에 한정되며, 자동 상태 변경·소유자 수령·품질 승인·운영 준비
완료를 뜻하지 않습니다. 남은 기준:

- [ ] 독립 시간순 holdout에서 SCRUM-44/69 기준(n≥100, coverage 75%, WAPE 20%) 충족
- [ ] 라벨: 검증용 `batch_key`·`model_version`·`generated_at`·`D1_D7_D14_D28` 계약은 구현·검증됨. 운영용 발급·활성화 정책과 책임 확정은 별도
  (기존 표기 A6·M6·M7, [scrum71-be-handoff.md](scrum71-be-handoff.md) 8장)
- [x] 잔여 BE `RUNNING`·`FAILED` 처리 담당·절차: 실행 담당자가 원인·상태 확인, 이력 보존 후 새 키 재시도(2026-12-06 고경민 결정,
  Notion `42c790e5-6418-8163-8b20-fdae2849a600`). 자동 정리 구현은 없고 ML 원장 `close_open_attempt`는 별도
- [ ] 운영 예측 적재 게이트와 I-4 노출 결정
- [ ] BE 소유자(고경민)의 최종 수령 확인

## 5. 검증 (2026-12-08, Codex, 현재 worktree)

| 명령 | 결과 |
| --- | --- |
| `uv run --frozen pytest tests/test_be_handoff_v2.py tests/test_forecast_batch.py` | 64 passed, 8.65s (Python 3.13.9, pytest 8.4.2) |
| `uv run --frozen ruff check .` | All checks passed |
| `uv run --frozen ruff format --check .` | 51 files already formatted |

`uv`는 PATH에 없는 로컬 실행 파일을 전체 경로로 호출했고 실행 중 editable 패키지가 빌드됐습니다. 전체 테스트, wheel 빌드, BE 테스트,
실제 원자료 실행은 이번에 하지 않았습니다.

관련: [scrum71-be-handoff.md](scrum71-be-handoff.md) 9·10장, [scrum71-offline-batch-validation.md](scrum71-offline-batch-validation.md),
[scrum72-batch-foundation.md](scrum72-batch-foundation.md), ML PR #34, BE PR #86.
