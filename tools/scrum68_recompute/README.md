# SCRUM-68 독립 재계산 검사기

`baseline-compare` 결과 JSON을 **프로젝트 코드와 무관하게** 다시 계산해 값 단위로 대조합니다.
[`docs/scrum68-evaluation-reconciliation.md`](../../docs/scrum68-evaluation-reconciliation.md) 2.2장 "1,057개 값 대조"를 저장소에서 재현하기 위한 것입니다.

- 표준 라이브러리만 사용, `agrihungry_ml`을 import하지 않음. 지역 중앙값·분할·5개 기준 모델(평균회귀 적합 포함)·공통 cohort·누수 경계를 규칙 문서대로 다시 구현합니다.
- 네트워크·DB·KAMIS 호출 없음. 저장소에 아무것도 쓰지 않습니다. 입력은 모두 명시 경로입니다.
- 원천 표본과 생성 JSON은 저장소에 넣지 않습니다(표본은 팀 공유 ZIP, JSON은 아래 명령으로 다시 생성).
- 2026-12-02 SCRUM-68 세션 임시 스크립트(sha256 `1756a243…f094c1`)를 정리한 것입니다. 비교 항목·순서·개수는 같고, 출력 표(`--table`)는 임시 스크립트 출력과 160행 모두 같습니다. 바뀐 점: 명시 인자, 입력 해시 확인, 기대 검사 수, 빈 cohort 키 누락 시 통과 대신 오류, 변조 사본 생성 옵션.

## 입력

| 입력 | 기대 sha256 |
| --- | --- |
| 고정 표본 ZIP `scrum39_20261130_market_v1.zip` (팀 공유본) | `ced8ca49525a0ed938aee23e055eb207bf1e0ada8e94c127206273b6c98c4e36` |
| 그 안의 `scrum39_20261130_market_v1/market_rows.csv` | `c29097fd8702f820ec24cc488f5f5c5c45b71f244e8496c40f022ad6789a2a2d` |
| 기준 커밋 `ad03d6f`(dev) 코드로 생성한 `baseline_comparison.json` | `c5d9059187afcd54422521a139129cfec647702a087e154f44fbf4c934ef9d87` |

JSON 해시는 기록용입니다. 검사기는 JSON의 `input.file_sha256["market_rows.csv"]`가 주어진 `--rows` 파일 해시와 같은지만 강제하고(다르면 종료 2), 그 다음 값을 다시 계산합니다. 코드가 바뀌어 JSON이 달라지면 해시가 아니라 재계산 대조로 판정됩니다.

## 명령

Python 3.12 이상. 저장소 루트에서, `<SAMPLE>`·`<OUT>`은 저장소 밖 임시 폴더입니다.

```sh
# 0) 표본 풀기 (ZIP 해시 확인 후)
python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" scrum39_20261130_market_v1.zip <SAMPLE>

# 1) 결과 JSON 생성 (프로젝트 코드, 기본 인자)
PYTHONUTF8=1 uv run agrihungry-ml baseline-compare \
  --snapshot-dir <SAMPLE>/scrum39_20261130_market_v1 --out-dir <OUT>

# 2) 독립 재계산 대조 — 기대: 종료 0
python -I tools/scrum68_recompute/check_baseline_comparison.py \
  --rows <SAMPLE>/scrum39_20261130_market_v1/market_rows.csv \
  --json <OUT>/scrum39_20261130_market_v1/baseline_comparison.json \
  --expect-checks 1057 --table

# 3) 변조 자기 검사 — 값 3개를 바꾼 사본을 만들고 대조. 기대: 종료 1, mismatches=3
python -I tools/scrum68_recompute/check_baseline_comparison.py \
  --json <OUT>/scrum39_20261130_market_v1/baseline_comparison.json --write-mutated <OUT>/mutated.json
python -I tools/scrum68_recompute/check_baseline_comparison.py \
  --rows <SAMPLE>/scrum39_20261130_market_v1/market_rows.csv \
  --json <OUT>/mutated.json --expect-checks 1057
```

## 기대 출력

2)
```
input market_rows.csv sha256=c29097fd…a2a2d
input json sha256=c5d90591…4c934ef9d87
rows=17427 series=20 runs=2 checks=1057 mismatches=0
T lag1|apple|h1|persistence|n=945|mae=720.7|wape=2.57|rel=1.0
… (--table: lag × 품목 × h × 모델 160행)
OK: every compared value matches
```

3) 변조 3건(사과 첫 조합 `test_traded_days` +1, lag 1 사과 h1 평균회귀 기울기 +0.0001, lag 1 사과 h1 공통 cohort `rolling_median_28d` MAE +1원)이 모두 `MISMATCH`로 나오고 `mismatches=3`, 종료 1.

종료 코드: 0 전부 일치 · 1 불일치 있음 · 2 입력/구조 오류(해시 불일치, 키 누락, `--expect-checks`와 검사 수 다름).

## 1,057개 구성

| 묶음 | 개수 |
| --- | --- |
| 조합 수 1 + 20개 조합 × 8항목(연차별·학습·검증 관측일, 검증 월, 최대 간격 2, 창 이전 관측, `MISSING`) | 161 |
| lag별: `fit_label_cutoff`, 학습 과제 수, 적합 라벨 최소·최대, 계수 16세트, 계수 수, 검증 과제 수, 최소 정보 마감·기준일, horizon 4개 창 | 2 × 26 = 52 |
| lag별: 조합 20 × horizon 4 `targets`·`common_n` | 2 × 80 = 160 |
| lag별: 품목 4 × horizon 4 칸마다 타깃 수, 공통 n, 모델 5 × (예측 수, 자체 MAE, 공통 MAE·WAPE 또는 빈 표본 사유); 빈 공통 cohort는 배추·무 h=28 2칸 | 2 × (14 × 22 + 2 × 17) = 2 × 342 = 684 |
| 합계 | 1,057 |

## 한계

- 같은 규칙 문서를 보고 다시 짠 구현이므로 **구현 일치**를 보일 뿐, 규칙 자체(지역 중앙값, persistence 7일 기한, 3년 창 등)의 타당성은 검증하지 않습니다.
- 분할 날짜·horizon은 `baseline-compare` 기본 인자에 맞춰 상수로 고정돼 있습니다. 다른 인자로 만든 JSON은 대조 대상이 아닙니다.
- 비교하지 않는 필드: `rel_mae_vs_persistence`, 지역별 승패(`wins`/`losses`/`regions_better`), `summary_groups_better_than_persistence`, Markdown 보고서.

## 보조 검사: 실표본 미래 불변성 (`check_future_invariance.py`)

위 검사기와 달리 **프로젝트 코드를 import**해(`uv run python`) 규칙 재구현이 아니라 구현 자체를 실표본에서 시험합니다.
기준일 D(기본 2026-02-28·05-31·08-31·10-31) 뒤 날짜 행을 ×50으로 바꾸거나 지운 사본으로 `run_backtest(test_end=D)`를 돌려
원본과 결과 전체가 같은지 봅니다(lag 1·3). 같아야 하며(종료 0), 다르면 결과가 D 이후 관측에 의존한 것입니다(종료 1). 저장소에 쓰지 않습니다.
`--cuts`는 1개 이상의 ISO 날짜(YYYY-MM-DD)여야 하고 검증 기간(`train_end`+1 ~ 2026-11-29) 안이어야 하며, 각 cut에 검증 과제가 있고 D 뒤에 변형 가능한 유효 행(VALID·양의 정수 가격)이 있어야 합니다. 빈 `--cuts`, 형식 오류, 기간 밖 날짜, 공허한 비교는 성공이 아니라 종료 2(`ERROR`)입니다.

```sh
PYTHONUTF8=1 uv run python tools/scrum68_recompute/check_future_invariance.py   --snapshot-dir <SAMPLE>/scrum39_20261130_market_v1
```

기대: 8줄(`identical=True`)과 `OK: 8 comparisons; ...`. 범위: 선택한 검증 종료일 D 이후 관측값·행을 바꿔도 `run_backtest(test_end=D)` 결과가 불변이라는 점만 보입니다. 각 예측 시점의 as-of 경계 전부나 날짜 d의 값이 실제로 d+lag에 게시됐는지(원천 게시·수정 이력)는 보증하지 않습니다.
