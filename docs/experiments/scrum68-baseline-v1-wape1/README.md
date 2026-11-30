# scrum68-baseline-v1 + WAPE_V1 (보고용 재실행, 2026-11-30)

**기존 이력([`../scrum68-baseline-v1/`](../scrum68-baseline-v1/))을 덮지 않은 별도 산출물입니다.** 실험 설계·모델·분할·lag 가정은
v1과 같고, 지표 `WAPE_V1`만 추가했습니다. 해석·한계는 [`docs/scrum68-baseline-comparison.md`](../../scrum68-baseline-comparison.md) 11장.

| 항목 | 값 |
| --- | --- |
| 근거 | Notion 가격 결정 DB D20·D21 "기준 모델 평가와 지원 범위 선정" — 결정완료(변경 가능). MAE와 0 분모를 명시 처리한 WAPE 우선 보고 |
| 입력 | 고정 표본 `scrum39_20261130_market_v1` (git 무시, 읽기 전용). `market_rows.csv` sha256 `c29097fd…a2a2d`, `manifest.json` `572db455…d6ee1`, `market_observations.csv` `4be72212…2dad9` — 실행 전후 동일 |
| 코드 | 커밋 `c879b6428a2bcc082ecf26e615182e83816d0fe9` (기반 origin/dev `1ad608b`) |
| 명령 | `uv run agrihungry-ml baseline-compare --snapshot-dir <표본>` (기본값 그대로: train-end 2025-11-29, test-end 2026-11-29, h 1·7·14·28, lag 1·3) |
| 결과 해시 | JSON `9cdf62279dc6b27fba0755e45b89cca41ca0a5e31e12c72cdeb4b7fe5c16d381`, Markdown `650811423d563e8d0d933a19d6fed7dd4911a4638417b4863792d0db07397a0d` (다른 출력 폴더로 두 번 실행해 바이트 동일) |
| v1과의 관계 | 새 키 `metric_definitions`, `wape_own`, `wape_common`을 빼면 v1 JSON과 **완전히 같음**(MAE·coverage·계수·승패 모두 불변, 스크립트로 확인). `experiment_schema`(1)·`experiment_id`는 그대로 |
| 네트워크·DB | KAMIS 호출 0, 네트워크·DB·인증 정보 0 |

## WAPE_V1 정의

- `WAPE = sum(|predicted − actual|) / sum(|actual|)`, **품목·단위 × horizon × lag 한 칸 안에서만** 계산합니다. 품목(단위)을 섞은 전체 WAPE는 만들지 않습니다.
- 값은 **비율**(퍼센트 아님). 반올림하지 않은 예측·실측으로 계산한 뒤 Python `round()`로 소수 4자리. Markdown은 그 비율 × 100을 소수 2자리 %로 표시합니다.
- `wape_common`: 다섯 모델이 모두 예측한 공통 cohort. n = `common.n`, 모든 모델이 같은 표본·분모 → 모델 간 비교 가능.
- `wape_own`: 그 모델이 기권하지 않은 타깃. n = `predicted`, 모델마다 다름 → **모델 간 비교 불가**.
- 빈 표본(n=0) → `ratio: null`, `null_reason: "EMPTY_SAMPLE"`. 분모가 정확히 0(n>0) → `ratio: null`, `"ZERO_DENOMINATOR"`. epsilon·대체값 없음.
  이 표본은 실측 가격이 모두 양수라 `ZERO_DENOMINATOR`는 0칸이고, `EMPTY_SAMPLE`은 배추·무 h=28 공통 cohort(lag 1·3 모두)입니다.
- 같은 표본에서 두 모델의 WAPE 비율은 MAE 비율과 같습니다. WAPE는 순위 정보를 새로 주지 않고 척도 없는 수준을 더합니다.
