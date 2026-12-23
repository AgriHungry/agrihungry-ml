# SCRUM-67 시간순 검증 — SCRUM-68 기준 코드·버전 증거 독립 확인과 보완 (2026-12-01)

> 후속 결과 (2026-12-23 기준): 이 문서는 2026-12-01 시점 기록이며 SCRUM-67·SCRUM-43은 Jira에서 완료됐습니다. 학습 후보는 이후 [SCRUM-69](scrum69-model-selection.md)(릿지, 미채택)와 [SCRUM-115](scrum115-boosting-candidate.md)(LightGBM)에서 평가했고, 서비스에는 가격 전용 LightGBM `lgbm-price-v1`이 운영 중입니다(14지역 · 12품목 166조합, [SCRUM-121](scrum121-item-expansion.md)). 아래 수치와 서술은 5지역 × 4품목 고정 표본의 해당 시점 기록 그대로입니다. 지원 품목 선정(5장의 "아직 정의되지 않았습니다")은 [SCRUM-44 정책](scrum44-selection-policy.md)을 거쳐 SCRUM-121에서 정해졌습니다.

> **상태: 검증 기록 + 최소 보완. SCRUM-67·SCRUM-43 완료 판정이 아닙니다.** 학습 기반 후보 모델·후보별 점수는 이 변경에 없습니다.
> 작성 Claude Code (stock Claude, 아래 하네스 참고). 브랜치 `feat/SCRUM-67-time-series-validation`, 기준 커밋 `8dfaa88`.
> KAMIS 호출 0, 네트워크·공유 DB·인증 정보 0, 작업 트리 밖 쓰기 0, 커밋·푸시 0.
> 표기: **[관측]** 이번에 직접 확인 · **[해석]** 추론 · **[미검증]** 확인하지 못함.

## 0. 입력 데이터와 근거

- 처음 두 단계(2.1–2.4 구현)에서는 고정 표본 `scrum39_20261130_market_v1`이 이 작업 트리에 없어 합성 데이터 테스트와 버전 관리된 증거로만 검증했습니다.
- 이후 원래 공유된 SCRUM-39 표본을 구해 체크섬을 확인했고, **Codex가 최종 코드로 실데이터 `baseline-compare`를 실행했습니다.**
  출력 `reports/scrum67_validation/scrum39_20261130_market_v1/baseline_comparison.{json,md}`(git 무시, 커밋 안 함)를 이 문서 작성자가 읽고 4.1장에 정리했습니다.
- [관측] 출력 JSON `input.file_sha256`이 기존 문서에 적힌 표본 해시와 같습니다: `market_rows.csv` `c29097fd…a2a2d`, `manifest.json` `572db455…d6ee1`,
  `market_observations.csv` `4be72212…2dad9`. `market_rows` 17,427행, `unchanged_after_run: true`.
- 원본·표본 데이터는 저장소에 추가하지 않았습니다. 이 문서에는 집계 수치만 있습니다.

[관측] 버전 관리된 증거 해시가 문서에 적힌 값과 일치합니다(`sha256sum`):

| 파일 | sha256 | 문서 기재값과 |
| --- | --- | --- |
| `scrum68-baseline-v1/baseline_comparison.json` | `05a2d59a…186312eb` | 일치 (`scrum68-baseline-comparison.md` 3장) |
| `scrum68-baseline-v1/baseline_comparison.md` | `e5c2e5b2…8cf3d114` | 일치 |
| `scrum68-baseline-v1-wape1/baseline_comparison.json` | `f781f7a2…06981f73` | 일치 (해당 README) |
| `scrum68-baseline-v1-wape1/baseline_comparison.md` | `65081142…07397a0d` | 일치 |

## 1. 인수 조건별 판정

| 조건 | 근거 | 판정 |
| --- | --- | --- |
| 시간순 3년 학습·최근 1년 검증(가능한 조합에서) | `run_backtest`: 검증 타깃·기준일 모두 `[train_end+1, test_end]`, 기본 2025-11-29 / 2026-11-29. 증거 JSON `rules.split`, `data.first_date 2022-11-30`, `last_date 2026-11-27` | 분할 자체는 충족. **조합별 창 관측 여부가 출력에 없었음 → 보완(2.1)**. 적합이 3년보다 오래된 기록을 쓸 수 있었음 → **3년 창으로 제한(2.4)** |
| 조합별 실제 coverage·표본 수 | 증거 JSON은 품목·단위(5지역 합산) 단위뿐. 지역 코드가 JSON에 0회 등장. 조합별 표는 교차 검토 3.1에 커밋되지 않은 스크립트로만 존재 | **누락 → 보완(2.1, 2.2)** |
| 공통 채점 집합 | 칸별 `common`(다섯 모델 모두 예측), `wape_common.n = common.n`, 기존 테스트 | 충족. 조합별 `common_n` 추가(2.2) |
| MAE·WAPE·0 분모 | `wape()`: n=0 → `EMPTY_SAMPLE`, 분모 정확히 0 → `ZERO_DENOMINATOR`, epsilon 없음. 증거: 배추·무 h=28 `EMPTY_SAMPLE`. 실데이터는 양수 가격만 허용(`NONPOSITIVE_PRICE` 거부)이라 0 분모는 테스트로만 도달 | 충족 |
| as-of 게시 지연 | 날짜 단위 가정 d+lag(주 1, 민감도 3), `rules.availability_assumption`. 적합 라벨 ≤ `첫 검증 기준일 − lag` | 규칙 충족, **실제 게시·수정 시각은 [미검증]**(표본 1회 수집) |
| 폴드·특징 누수 없음 | 모든 모델은 `AvailableHistory.until(cutoff)`만 받음(`nearest`도 `min(hi, _n)`), 적합은 한 번·라벨 ≤ `fit_label_cutoff`, 런타임 단언 2개, 미래값 변경 불변 테스트. 전처리(대체·정규화) 없음 | 충족. **경계값이 기록되지 않고 단언만 있었음 → 보완(2.3)** |

[해석] 코드 정독에서 새 누수 경로나 지표 오류는 찾지 못했습니다(교차 검토 3.3·3.4와 같은 결론, 그 문서의 반올림 판정 수정 `8dfaa88` 반영 확인).

## 2. 보완한 것 (이영후 범위: 시간순 검증 보고)

2.1–2.3은 **추가 키**입니다(기존 키·값·지표 계산 불변, `experiment_schema` 1 그대로). 2.4만 적합 동작을 바꿉니다(적합 창 제한, `rules` 문구 갱신).

### 2.1 `series_coverage` (최상위, 새 모듈 `models/validation_coverage.py`)

조합 = 지역 + 품목 식별(부류/품목/품종/등급) + 단위. 조합마다:

- `train_traded_days_by_year`: 학습 3년을 `train_end`로 끝나는 **기념일 구간**으로 나눈 관측일 수(기본 2022-11-30~2023-11-29 / 2023-11-30~2024-11-29 / 2024-11-30~2025-11-29). 2월 29일은 28일로.
  교차 검토 3.1은 365일 단위로 나눴으므로 연차별 수치가 하루 차이로 다를 수 있습니다.
- `train_traded_days`, `test_traded_days`, `train_missing_days`, `test_missing_days`(모든 시장 `-`), `first_traded`/`last_traded`.
- `test_months_observed`, `train_max_gap_days`/`test_max_gap_days`(연속 관측일 간 최대 간격).
- `traded_days_before_train_window`: 선언한 3년 창보다 오래된 관측 수. **적합에는 쓰이지 않습니다**(2.4). 제외된 이력이 보이도록 보고만 합니다.
- `window_presence`(서술 라벨): 학습 3개 연차와 검증 구간에 각각 관측이 **1일이라도** 있으면 `OBSERVED_IN_EVERY_WINDOW`, 아니면
  `EMPTY_WINDOW_PRESENT` + `empty_windows`. **적격성·충분성·품질 판정이 아닙니다**(연차마다 1일만 있어도 앞 라벨). 같은 설명이 JSON
  `series_coverage.window_presence_note`와 Markdown 표 머리말에 들어갑니다. 밀도·적격 기준은 만들지 않았고 팀 결정 사항입니다.
  계절 품종(배추·무)은 이 라벨이어도 연 30일 안팎이라는 점을 월·간격 열로 판단해야 합니다.
  (리뷰 반영: 처음 이름 `split_support`/`FULL_3Y_TRAIN_1Y_TEST`/`PARTIAL`은 충분한 coverage로 읽힐 수 있어 바꿨습니다.)

### 2.2 `runs[].scored_by_series`

조합 × horizon마다 검증 타깃 수와 공통 채점 집합 n(`common_n`). 0도 명시합니다. 합계가 기존 칸의 `targets`·`common.n`과 일치함을 테스트로 확인합니다.

### 2.3 `runs[].leakage_checks`, `runs[].test_window_by_horizon`

- `leakage_checks`: `max_fit_label_date`, `min_test_information_cutoff`, `min_test_origin`, `all_information_cutoffs_before_target`, `ok`.
  기존 단언과 같은 경계를 결과 파일에 **증거로 남깁니다**.
- `test_window_by_horizon`: 가능한 타깃 범위 `[test_start + h, test_end]`와 실제 첫·마지막 채점 타깃, 채점 수(교차 검토 3.2 "h별 시작일 미기재" 해소).

Markdown에는 조합별 분할 coverage 표, lag별 누수 경계 한 줄, horizon 창 표, 조합별 타깃/공통 n 표가 추가됩니다.

### 2.4 적합 학습 창을 선언한 3년으로 제한 (리뷰 반영, **동작 변경**)

문제: 보고는 "3년 학습"인데 `fit_mean_reversion`은 표본의 첫 관측일부터 모든 타깃을 썼습니다. 더 오래된 기록이 있는 표본이면 보고와 실제 적합이 달랐습니다.

- 적합(평균회귀) 창 = `[train_window_start(train_end), fit_label_cutoff]`. 시작일은 `train_end`로 끝나는 3 달력년(기본 2022-11-30). 결과 `runs[].fit_train_window`.
- 창 이전 관측은 **라벨과 특징 이력 모두**에서 제외합니다. 라벨만 자르면 창 초반 타깃의 28일 이동 평균·persistence 특징에 오래된 값이 남아 적합이 바뀌기 때문입니다.
- **의도한 차이:** 창 첫 몇 주의 학습 타깃은 특징 이력이 짧아(persistence 7일 이내, 28일 창 관측 3개 이상) 표본이 되지 못할 수 있습니다.
- **바꾸지 않은 것:** 검증 시점 예측(모든 모델)은 그대로 각 정보 마감일(기준일 − lag)까지의 전체 이력을 읽습니다(as-of·이동 이력 동작 유지).
  이 창 설정에서는 검증 예측이 창 이전 값을 쓰지 않습니다(이동 창은 마감 직전 28일, 계절 naive는 타깃 − 364 ± 3일). 예외는 persistence가
  보는 오래된 마지막 값인데, 7일보다 오래돼 기권합니다. `rules.split` 문구에도 같은 설명을 넣었습니다.
- `leakage_checks`에 `min_fit_label_date`가 추가됐고 `ok`는 그 값이 창 시작 이상인지도 봅니다. 위반 시 런타임 단언 `TRAIN_LABEL_BEFORE_TRAIN_WINDOW`.
- [관측] 실데이터: 모든 조합의 `traded_days_before_train_window`가 0이고(첫 관측 2022-11-30 = 창 시작일), 적합 계수 32개(2 lag × 4품목 × 4 horizon의
  intercept·slope·n_train)와 학습 과제 수(lag 1 29,928 / lag 3 29,852)가 기존 `wape1` 증거와 **완전히 같습니다**(4.1).
  즉 이 표본에서 창 제한은 결과를 바꾸지 않았고, 더 오래된 기록이 있는 표본에서만 차이가 납니다.
  `fit_mean_reversion`의 `train_start`는 선택 인자(기본 `None` = 이전 동작)라 기존 경계 테스트 헬퍼는 그대로 동작합니다.

## 3. 테스트 (합성 데이터, 결정적, `tests/test_baseline_compare.py` 끝)

| 테스트 | 확인 |
| --- | --- |
| `test_train_year_windows_are_anniversaries_ending_at_train_end` | 기본 분할의 세 연차, 윤년 2월 29일 처리 |
| `test_series_coverage_per_combination_counts_and_support` | 연차별 관측, 창 이전 이력, MISSING 분리, 월, 최대 간격, `window_presence`(연차당 1일로도 `OBSERVED_IN_EVERY_WINDOW`)·비적격 설명·빈 창 목록, 조합 비병합 |
| `test_run_records_leakage_boundaries_windows_and_per_series_scoring[1,3]` | `leakage_checks.ok`, 경계 ≤/≥ `fit_label_cutoff`, h별 창, 조합 합계 = 칸 `targets`·`common.n` |
| `test_leakage_checks_flag_violations` | 늦은 적합 라벨, 창 시작 전 적합 라벨, 이른 검증 정보 마감, 학습 종료 전 기준일, 마감 = 타깃 각각 `ok=False` |
| `test_experiment_reports_series_coverage_in_json_and_markdown` | 전체 실행에 포함, 표본 해시 불변, Markdown 표·적합 창 줄·끝 줄바꿈 1개 |
| `test_fit_is_capped_to_declared_three_year_window[1,3]` | 창보다 4개월 오래된 행을 7배로 바꾸거나 지워도 반올림 전 계수 완전 동일, 최소 학습 타깃 = 창 시작. `run_backtest`로도 계수·학습 과제 수·**검증 결과 전체** 동일(as-of·이동 이력 유지). 대조: 제한 없이(`None`) 적합하면 계수가 달라짐 |
| `test_fit_cap_feature_history_also_excludes_older_rows` | 창 직전 28일(제한 적합에서 라벨이 아니고 특징 창에만 걸림)만 7배로 바꿔도 계수 동일 → 라벨만 자르는 구현이면 실패 |

## 4. 재현 명령

```powershell
cd <agrihungry-ml 작업 트리>
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build --wheel
# 실데이터(표본이 있는 PC에서만, 읽기 전용):
$env:PYTHONUTF8=1
uv run agrihungry-ml baseline-compare --snapshot-dir <...>\data\processed\frozen\scrum39_20261130_market_v1 --out-dir reports/scrum67_validation
```

실행 기록:

| 시점 | 실행자 | 결과 |
| --- | --- | --- |
| 1차 변경(2.1–2.3) | Claude 세션 | 실행 못 함 — `uv`·`python` 권한 승인 대기, 작업 트리에 `.venv` 없음 |
| 1차 변경(2.1–2.3) | **Codex** (이 작업 트리, `.venv` 사용) | **`uv run pytest` 329 passed, `ruff check` 통과, `ruff format --check` 통과** |
| 리뷰 반영(라벨 이름, 2.4 적합 창 제한) | Claude 세션 | 실행 못 함(같은 이유) |
| 리뷰 반영(라벨 이름, 2.4 적합 창 제한) | **Codex** (이 작업 트리, `.venv` 사용) | **`uv run pytest` 332 passed, `ruff check` 통과, `ruff format --check` 통과, `uv build --wheel` 성공** |
| 최종 코드, 실데이터 | **Codex** | 체크섬 확인한 SCRUM-39 표본으로 `baseline-compare --out-dir reports/scrum67_validation` 성공(기본 인자: train-end 2025-11-29, test-end 2026-11-29, h 1·7·14·28, lag 1·3). 결과 4.1 |

출력 파일 자체의 sha256은 이 문서 작성 세션에서 계산하지 못했습니다(해시 명령이 권한 승인 대기). 새 키 때문에 기존 증거와 해시가 다른 것은 정상입니다.

### 4.1 실데이터 결과 [관측]

출처: `reports/scrum67_validation/scrum39_20261130_market_v1/` (로컬, git 무시). 비교 대상: 버전 관리된 `docs/experiments/scrum68-baseline-v1-wape1/`.

**기존 증거와 비교.** 두 Markdown을 `diff`하면 새로 추가된 표·줄을 빼고 **바뀐 줄은 하나뿐**입니다: lag 1 품목 요약 h=28 `med28` `1/2 → 2/2`.
교차 검토 3.4(`8dfaa88`, 반올림 전 MAE로 판정)가 예측한 그 한 칸입니다. 그 외 품목별 MAE·rel·coverage·승패·시장 구성 분할·WAPE 표는 바이트 단위로 같습니다.
JSON의 적합 계수 32개와 lag별 `fit_label_cutoff`·학습 과제 수도 같습니다. 즉 2.1–2.4는 이 표본의 기존 지표와 결론(`scrum68-baseline-comparison.md` 1장)을 바꾸지 않았습니다.

**누수 경계(`leakage_checks`, 두 lag 모두 `ok: true`).**

| lag | 적합 창 (`fit_train_window`) | 적합 라벨 최소 / 최대 | 검증 정보 마감 최소 | 검증 기준일 최소 |
| --- | --- | --- | --- | --- |
| 1 | 2022-11-30 – 2025-11-29 | 2022-11-30 / 2025-11-28 | 2025-11-29 | 2025-11-30 |
| 3 | 2022-11-30 – 2025-11-27 | 2022-11-30 / 2025-11-27 | 2025-11-27 | 2025-11-30 |

lag 1의 최대 라벨이 2025-11-28인 것은 마감일 2025-11-29에 관측된 집계가 없기 때문입니다(라벨은 관측일만).

**horizon별 실제 검증 창**(두 lag 동일): h=1 첫 채점 2025-12-01, h=7 12-08, h=14 12-15, h=28 12-29, 마지막 채점은 모두 2026-11-27.
채점 타깃 수 h1 2,513 / h7 2,433 / h14 2,333 / h28 2,207.

**조합별 분할 coverage(`series_coverage`)** — 20개 조합 모두 `OBSERVED_IN_EVERY_WINDOW`이지만, 이 라벨은 적격성이 아닙니다(2.1). 실제 밀도:

| 품목(단위) | 지역 | 학습 관측일 (연차별) | 검증 관측일 | 검증 관측 월 | 최대 간격 학습 / 검증 | 창 이전 |
| --- | --- | --- | --- | --- | --- | --- |
| 양파 (1kg) | 5 | 718–728 (231–248/연) | 229–241 | 1–12월 전부 | 8–17 / 6–19 | 0 |
| 사과 (10개) | 5 | 548–603 (178–202/연) | 168–206 | 9월 없음(3214는 10월도 없음) | 75–99 / 60–84 | 0 |
| 배추 (1포기) | 5 | 98–114 (24–49/연) | 32–34 | 10–12월 | 323–330 / 316–318 | 0 |
| 무 (1개) | 5 | 68–90 (20–33/연) | 27–44 | 10–12월(3211·3311은 11–12월) | 328–332 / 301–325 | 0 |

모든 조합에서 `MISSING` 0일(학습·검증). 교차 검토 3.1의 외부 스크립트 값과 비교하면 학습·검증 관측일 총합 범위는 같고,
연차별 범위만 1일씩 다릅니다(양파 232→231, 사과 177–203→178–202, 배추 25→24). 연차 구분이 365일 단위 대 기념일 단위로 달라서입니다(2.1).

**조합별 공통 채점 집합 n(`scored_by_series`, lag 1)** — 검증 타깃 / 공통 n:

| 품목 | h=1 | h=14 | h=28 |
| --- | --- | --- | --- |
| 양파 | 229–241 / 224–241 | 220–232 / 210–232 | 211–223 / 202–223 |
| 사과 | 168–206 / 160–202 | 159–197 / 133–184 | 150–188 / 118–165 |
| 배추 | 32–34 / 26–31 | 23–25 / 10–12 | 21–23 / **0 (5개 지역 모두)** |
| 무 | 27–44 / 23–30 | 18–35 / 5–15 | 17–26 / **0 (5개 지역 모두)** |

조합 합계는 품목 칸의 `targets`·`common.n`과 같습니다(예: 사과 h=1 985 / 945). lag 3에서는 공통 n이 조금 줄어 무 3211 h=14가 3, 배추 h=14가 8–12입니다.
[해석] 배추·무 h≥14는 조합당 공통 n이 한 자릿수–15라 지역별 비교는 불가능에 가깝고, h=28은 모든 조합에서 비교 불가(`EMPTY_SAMPLE`)입니다.
`ZERO_DENOMINATOR`는 출력 전체에 0회(실측 가격이 모두 양수).

## 5. 한계

- 실데이터 검증은 표본 1개(5지역 × 4품목, 품종 1개), 검증 1년입니다. 이 표본에는 창 이전 기록이 없어 적합 창 제한(2.4)의 실데이터 효과는 0이며, 효과는 합성 회귀 테스트로만 확인했습니다.
- 실데이터 출력은 git 무시 경로에 있고 커밋하지 않았습니다. 버전 관리 증거로 남기려면 별도 폴더(`docs/experiments/…`)에 두는 결정이 필요합니다.
- 게시·수정 시각(as-of vintage)은 원천에 없어 재현 가정입니다. 수정이 있었다면 결과가 낙관적일 수 있습니다.
- 적합 창은 3년으로 제한했지만(2.4) 검증 시점 예측의 이력 읽기는 제한하지 않았습니다(의도). 현재 창 설정에서는 창 이전 값이 검증 예측에 쓰이지 않습니다.
- `window_presence`는 서술일 뿐이며 조합별 적격성(지원 품목 선정)은 아직 정의되지 않았습니다.
- 유의성 검정, 급등락 구간 오차, 실험 로그 형식, 학습 기반 후보 모델은 범위 밖입니다(교차 검토 3.5·3.6).
