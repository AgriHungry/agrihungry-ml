# 개발·검증 흐름

## 역할

- **Codex**: 작업 조정자이자 **최종 검증자**입니다. 모든 변경은 Codex의 독립 리뷰를 거친 뒤 게시(push)됩니다.
- **Claude Code**: 구현 작업자입니다. **구현 또는 수정(correction) 한 건마다 새 Claude 세션**을 사용하며, 이전 세션의 맥락을 재사용하지 않습니다.
- Claude의 자체 검토(아래 ECC 도구)는 Codex의 최종 검증을 대체하지 않습니다.

## ECC 로컬 사본

`.claude/` 아래 파일은 [affaan-m/ECC](https://github.com/affaan-m/ECC) revision
`4adeee6732a12d1540f49a4d50a38ce8c97f9a53`에서 온 것으로, 이미 승인된
`agrihungry-front/.claude` 사본을 내용 변경 없이 복사했습니다. 자세한 출처와 체크섬은
[`.claude/ECC-PROVENANCE.md`](../.claude/ECC-PROVENANCE.md)를 보십시오.

- `skills/verification-loop/SKILL.md` — 자체 검증 절차
- `agents/code-reviewer.md` — 자체 코드 리뷰
- `agents/build-error-resolver.md` — 빌드 오류 최소 수정

외부 hook, 전역 agent, plugin은 설치하지 않습니다.

## Python 프로젝트용 verification-loop 적용

원본 스킬은 npm/TypeScript 예시를 포함합니다. 이 저장소에서는 각 단계를 다음 명령으로 대체합니다.

| 단계 | 명령 |
| --- | --- |
| 1. Build | `uv sync --locked` 후 `uv build --wheel` (CI는 추가로 `docker build`로 이미지가 빌드되는지 확인, push하지 않음) |
| 2. Type check | 현재 타입 검사기 미도입 (도입 시 이 표 갱신) |
| 3. Lint | `uv run ruff check .` 및 `uv run ruff format --check .` |
| 4. Tests | `uv run pytest` |
| 5. Security | 추적 파일에 실제 키/ID·개인 이메일이 없는지 확인 (`git grep`), `.env*`가 `.env.example` 외 추적되지 않는지 확인 (`git ls-files`) |
| 6. Diff review | `git status`, `git diff --stat`, code-reviewer 체크리스트 |

Target acceptance(배포 환경 검증): CI는 Docker 이미지 빌드와 자격 증명 없는 스모크 테스트까지만 합니다. 이 저장소에는 예약 실행·운영 서버 설정·DB 적재가 없고(일일 배치는 서버와 BE 저장소 쪽, [scrum80-collector-image.md](scrum80-collector-image.md) 1장) 그 검증은 BE 저장소 기록을 따르므로 이 저장소의 변경에서는 해당 없음으로 보고합니다.

## CI 수동 실행

`ci` 워크플로는 `main`/`dev` push와 pull request 외에 `workflow_dispatch`로 수동 실행할 수 있습니다.
push 트리거 실행이 없거나 진단이 필요할 때 사용합니다.

- GitHub 웹: **Actions** → **ci** → **Run workflow**에서 브랜치 선택
- CLI: `gh workflow run ci.yml --ref main` 후 `gh run list --workflow ci.yml`로 결과 확인
