# SCRUM-71 오프라인 배치 경계 검증: 고정 합성 fixture 통합 테스트

> 후속 결과 (2026-12-23 기준): 이 문서의 "운영 수집·DB 적재·스케줄러·운영 산출물은 없다"와 SCRUM-71·SCRUM-45 인수 "진행 중"은 2026-12-03 시점의 상태입니다. SCRUM-71은 Jira에서 완료됐고, 운영에서는 매일 10:00(KST) 배치가 수집·적재 후 예측(`lgbm-price-v1`)까지 적재합니다([SCRUM-122 적재 기록](https://github.com/AgriHungry/agrihungry-back-spring/blob/ae4fe33/docs/verification/SCRUM-122-service-forecast-load.md) · [service-forecast-contract.md](service-forecast-contract.md)). 아래 검증은 합성 fixture 기준 그대로입니다.

> **상태: 로컬 통합 검증 근거를 추가했습니다. SCRUM-71·SCRUM-45 운영 인수는 진행 중입니다.** 운영 수집·DB 적재·스케줄러·
> 운영 산출물(W30 SCRUM-44 대기)은 없고, 프로덕션 코드는 바꾸지 않았습니다. 작성 Claude Code · 브랜치
> `feat/SCRUM-71-offline-batch-validation`, 기준 origin/dev `62767dd`. 검증 중 외부 KAMIS 요청·DB 쓰기·배포 0.

## 1. 범위

[SCRUM-72 기록](scrum72-batch-foundation.md) 5장은 "휴장과 수집 실패: 없음", "재시도·재수집: 수집 연계 없음"으로 남겼습니다.
이번 작업은 기존 세 단계가 **이어졌을 때의 경계**를 고정 입력으로 재현합니다. 새 동작을 만들지 않고 기존 공개 진입점만 호출합니다.

```
kamis_collector.collect (가짜 전송·고정 시계)
  → kamis_quality.build_outputs → kamis_freeze.freeze (동결 표본)
  → forecast_batch.run_batch / `forecast-batch` CLI (로컬 기록 폴더)
```

테스트: [`tests/test_offline_batch_validation.py`](../tests/test_offline_batch_validation.py). fixture·헬퍼는
`test_kamis_collector.py`의 것(가짜 인증값, `FakeClock`, `Fetcher`, `body`, `_row`, `no_network`)을 그대로 가져다 씁니다.
모든 경로는 `tmp_path` 아래이며 소켓은 막혀 있습니다.

## 2. 고정 fixture

| 항목 | 값 (입력, 모두 합성) |
| --- | --- |
| 기간·품목·지역 | 2026-11-02(월)–11-06(금), `onion`(정책상 SUPPORTED), 3211 춘천·3311 청주 |
| 3211 응답 `000` | 11-02·11-03 가격, **11-04 행 없음**, 11-05 `중앙`만 있고 `-`, 11-06 `중앙` 가격 + `춘천` `-`, 평균·평년 각 1행 |
| 3311 응답 `001` | 수집 성공, 원천 행 없음 |
| 배치 | `baseDate` 2026-11-07, lag 1 (cutoff 11-06) |

`001` 응답 구조는 실제로 관측된 적이 없습니다([소스 계약](kamis-source-contract.md)). fixture는 프로브가 가정한 형태를 따릅니다.

## 3. 검증하는 경계

| 테스트 | 확인하는 것 |
| --- | --- |
| `test_no_source_rows_are_not_invented_and_only_dash_is_missing` | `001`은 `DONE_001`(실패·휴장 아님). 동결 표본에 3311 행·11-04 행이 **생기지 않음**. `-`는 `price_krw` 빈값·`NULL_PRICE`로 보존(0 아님). 지역 일별 집계에서 시장이 모두 `-`인 11-05만 `MISSING`, 일부만 `-`인 11-06은 `TRADED`. 배치는 3211에만 예측, 3311은 점 없이 `NO_OBSERVATION_BY_CUTOFF` |
| `test_duplicate_reruns_add_no_outputs` | 같은 입력으로 `freeze`·`run_batch`·CLI를 다시 실행해도 `tmp_path` 아래 모든 파일 해시가 같고 기록 폴더는 시도 1건(파일 3개) 그대로 |
| `test_resumed_collection_sends_nothing_and_existing_snapshot_is_not_rewritten` | 완료된 수집을 재개하면 요청 0. 재개가 `checkpoint.json`에 세션을 덧붙이므로 기존 동결 표본은 `SNAPSHOT_CONFLICT`로 거부되고, 표본·기록 폴더는 바뀌지 않음 |
| `test_same_fixture_reproduces_identical_snapshot_and_artifact` | 서로 다른 두 폴더에서 같은 fixture로 처음부터 실행하면 동결 표본 파일과 예측 산출물 sha256이 같음 |
| `test_collection_failure_stays_a_failure_and_output_appears_only_after_retry` | 3311 일시 오류가 `max_attempts`까지 반복되면 `FAILED`·`RETRY_EXHAUSTED`이고 시도마다 실패 코드가 담긴 probe manifest가 남음. 실패는 행·`MISSING`으로 바뀌지 않음. 미완료 수집은 동결 거부(`RUN_NOT_COMPLETE`) → 배치는 `SNAPSHOT_FILES_MISSING` 실패만 기록, 산출물 없음. `--retry-failed` 없이 재실행하면 요청 0. 명시 재시도 후에만 동결·배치가 성공하며 산출물은 시도 2의 1개뿐, 이전 실패 기록 파일은 그대로 |
| `test_batch_failure_on_frozen_sample_then_retry_yields_one_artifact` | 동결 표본 체크섬이 어긋나면 배치 시도마다 `FAILED`, 산출물 없음. 원상 복구 후에만 산출물 1개 |

테스트에 쓰인 재시도 횟수(`max_attempts=3`)와 대기(`backoff_base_s=0`)는 테스트를 빠르게 하려는 값일 뿐 계약이 아닙니다.

## 4. 판정을 보류한 것

| 항목 | 이유 |
| --- | --- |
| 원천 행 없는 날(주말·11-04·`001`)을 휴장/미거래로 볼지 | 운영 휴장 근거가 없음. 테스트는 "행을 만들지 않는다"만 확인 (D19) |
| 수집 실패를 `COLLECTION_FAILED` 일자로 표현 | 수집기 기록(checkpoint 시도·probe manifest)에 남는 것만 확인. 이를 날짜 상태로 바꾸는 코드는 없고 만들지 않음 (D19, SCRUM-45) |
| 재수집 후 새 동결 표본의 식별·교체 규칙 | 재개만 해도 기존 표본이 거부되므로 운영에서는 새 표본 ID가 필요해 보이나, 규칙은 정하지 않음 (SCRUM-45·72 분담 미정) |
| 실행 시각·재시도 횟수·지수 대기·SLA | D19·D23 미정. 새로 정하지 않음 |
| 원천 가격이 JSON `null`인 행 | 별도 합성 실행에서 `NULL_PRICE`·`price_status=NULL`로 보존됐고 배치는 `UNKNOWN_PRICE_STATUS:NULL`로 실패했으며 산출물은 0개였다. 실제 원천 응답의 의미는 미확인. [D19 팀 검토](https://app.notion.com/p/428790e5641881148eacd42ea9b7aad3) |
| 운영 산출물 기반 검증 | W30 SCRUM-44 운영 산출물 대기 |

## 5. 실행

```powershell
uv sync --locked
uv run pytest tests/test_offline_batch_validation.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

### Codex 독립 검증

- 집중 테스트 6건, 전체 pytest 409건, Ruff 검사와 새 테스트 파일의 포맷 검사 통과. 로컬 캐시의 프로젝트 빌드 백엔드로 wheel을 빌드했다.
- 기존 고정 표본 `scrum39_20261130_market_v1` 세 파일의 SHA-256을 대조했다. 기준일 2026-11-30에 입력이 없는 경우 먼저 `FAILED / SNAPSHOT_FILES_MISSING`를 기록했고 산출물은 없었다. 정상 표본으로 재실행하니 예측 40점이 든 산출물 1개가 생성됐다. 같은 표본으로 다시 실행한 경우 모든 기록과 입력 파일의 해시가 그대로였다.
- 같은 표본에서 기준일 2026-12-06은 마지막 관측이 정보 마감일보다 8일 전이라 예측 0점이었다. `COMPLETED_NO_PREDICTIONS`와 종료 코드 4가 기록됐고 같은 실행을 반복해도 결과 기록이 추가되지 않았다. 이 검증의 7일 기준은 관측 입력 신선도 기준이다.
