# agrihungry-ml

AgriHungry 농산물 가격 데이터 수집 준비 및 ML 기반 저장소입니다.

> **현재 범위 (SCRUM-39 준비 단계)**
> 이 저장소는 프로젝트 기반(패키지 구조, 설정 로딩, 검증 도구)과 **수집 계획 문서**만 포함합니다.
> - KAMIS 수집기(collector)는 **아직 구현되지 않았습니다.** 단건 소스 프로브(`kamis-probe`)만 있으며,
>   `--send`를 명시해야만 요청 1건을 보냅니다.
> - 모델·전처리 구현은 없습니다. 모델 학습은 이후 SCRUM-43, 데이터 계약은 SCRUM-40에서 다룹니다.
> - `check-config`는 환경변수 **존재 여부만** 확인하며 인증 정보가 유효한지 검증하지 않습니다.

수집 계획: [docs/collection-plan.md](docs/collection-plan.md) (잠정안)
KAMIS 원본 계약(프로브 확인 사실): [docs/kamis-source-contract.md](docs/kamis-source-contract.md)
개발·검증 흐름: [docs/development-workflow.md](docs/development-workflow.md)

## 요구 사항

| 도구 | 버전 |
| --- | --- |
| Python | 3.13 이상 (`.python-version`: 3.13, 로컬 확인 3.13.0, CI는 setup-uv로 3.13 고정) |
| uv | 0.8.22에서 확인 |

## 설치 (PowerShell)

```powershell
cd D:\path\to\agrihungry-ml
uv --version
uv sync --locked
```

uv는 `.python-version`(3.13)에 맞는 인터프리터로 `.venv`를 만듭니다. 3.13이 없으면 `uv python install 3.13`으로 설치합니다.
`uv sync --locked`는 `uv.lock`과 일치하는 `.venv`를 만듭니다. 의존성을 바꿀 때는 `uv add <패키지>` 후 `uv.lock`을 함께 커밋합니다.

## 인증 정보 입력

KAMIS Open API는 인증 ID(`KAMIS_CERT_ID`)와 인증 키(`KAMIS_CERT_KEY`)가 필요합니다. 현재 단계에서는 필수가 아닙니다.

```powershell
Copy-Item .env.example .env.local
notepad .env.local   # 값 입력 후 저장
```

- `.env.local`을 포함한 모든 `.env*` 파일은 git에서 무시되며 `.env.example`만 추적합니다.
- 키 값을 명령줄 인자, 채팅, 이슈, 커밋, 로그에 붙여넣지 마십시오.
- 프로세스 환경변수가 파일보다 **우선**합니다. 환경변수가 정의돼 있으면(빈 값이라도) 파일 값을 쓰지 않습니다.
- 값이 비어 있거나 공백뿐이면 누락으로 처리합니다.

## 실행 / 점검 명령

```powershell
uv run agrihungry-ml --help
uv run agrihungry-ml check-config                          # 기본: 현재 디렉터리의 .env.local
uv run agrihungry-ml check-config --env-file D:\path\to\.env.local
python -m agrihungry_ml --help                             # .venv 활성화 시
```

`check-config`는 저장소 루트에서 실행하는 것을 기준으로 합니다(기본 경로가 현재 작업 디렉터리 기준 `.env.local`). 다른 디렉터리에서 실행할 때는 `--env-file`을 지정하십시오.

| 종료 코드 | 의미 |
| --- | --- |
| 0 | 필수 변수 모두 설정됨 (네트워크 요청 없음, 유효성 미검증) |
| 1 | 누락된 변수 있음 (변수 **이름**만 출력) |
| 2 | 사용법 오류 또는 지정한 env 파일 없음 |

### KAMIS 소스 프로브

```powershell
# 계획만 출력 (기본, 네트워크 요청 없음)
uv run agrihungry-ml kamis-probe --country 3311 --category 200 --item 211 --kind 03 --rank 04 --start 2026-10-31 --end 2026-11-29
# 요청 1건 전송, sanitize된 응답·manifest를 data/raw/kamis_probe/에 저장
uv run agrihungry-ml kamis-probe ... --send
```

코드는 공식 코드표에서 확인한 값만 사용하십시오. 종료 코드·안전 규칙은 [docs/kamis-source-contract.md](docs/kamis-source-contract.md) 6장.

## 품질 점검 (CI와 동일)

```powershell
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv build --wheel
```

CI 정의: `.github/workflows/ci.yml` (위 명령 + CLI 스모크 테스트).

## 디렉터리

```
src/agrihungry_ml/
  config.py          # .env.local / 환경변수 로딩 (값은 출력하지 않음)
  cli.py             # agrihungry-ml 명령
  collection/        # KAMIS 단건 소스 프로브 (수집기 미구현)
  preprocessing/     # 정규화·품질·ML 전처리 (미구현)
  models/            # 예측 모델 (미구현, SCRUM-43)
tests/               # pytest
docs/                # 수집 계획, 개발 흐름
data/raw/            # 원본 JSON 응답 (로컬 전용, git 무시)
data/processed/      # 정규화 CSV 등 (로컬 전용, git 무시)
reports/             # 품질 리포트 (로컬 전용, git 무시)
artifacts/           # 모델 산출물 (로컬 전용, git 무시)
```

`data/`, `reports/`, `artifacts/`에는 `.gitkeep`만 추적됩니다. 원본 데이터는 ML 전처리 결과와 분리해 보관합니다.
