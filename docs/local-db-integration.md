# 로컬 단일 MySQL 연동 준비 (SCRUM-66 / SCRUM-40 초안 기준)

> 상태: **준비 단계.** 이 저장소는 아직 DB에 연결하지 않습니다. 테이블·컬럼·계정 권한은 SCRUM-66 초안(개정 3)의
> **잠정안**이며 BE 담당과의 공동 검토 전에는 구현 기준이 아닙니다. 클라우드 자원은 만들지 않았습니다.

## 1. 정해진 방향 (사용자 선택, Notion 15·21 반영)

- 지금은 **각자 자기 PC의 localhost**에서 개발합니다. 한 사람의 `localhost:3306`은 다른 사람 PC에서 닿지 않습니다.
- 첫 통합 대상은 **BE와 ML이 함께 쓰는 단일 MySQL**입니다. 스키마는 **BE Flyway가 단독 소유**하고 ML은 쓰기, BE는 읽기입니다.
- 개발 이후 첫 배포 후보는 같은 EC2에 Spring + ML 배치 + MySQL(후보일 뿐, 프로비저닝하지 않음).
- KAMIS 원천 응답은 **ML 전처리 전에 보존**합니다.

## 2. 현재 있는 것 (2026-11-30 확인)

| 항목 | 위치 | 상태 |
| --- | --- | --- |
| 원천 보존(L0) | `kamis_probe`/`kamis_collector`: 시도마다 인증값 치환 응답 + manifest를 배타 생성(`open("x")`)으로 `data/raw/...`에 기록, 그 뒤에 `kamis-report`/`kamis-freeze-market`이 오프라인으로 L1 CSV·고정 표본을 재생성 | 이미 충족. 이 변경에서 손대지 않음 |
| 로컬 MySQL | BE 저장소 `compose.yaml`(`origin/dev` 470066d): MySQL 8.4, DB `agrihungry`, 호스트 포트 `${MYSQL_PORT:-3306}`, `+09:00`, utf8mb4 | BE 소유. 이 변경에서 손대지 않음 |
| Flyway | BE `src/main/resources/db/migration`: 회원·소셜·가입 동의 3개. 커뮤니티 스키마는 PR #6(열림) | **가격·수집·예측 테이블 없음** |
| ML DB 설정 | 이 변경의 `check-db-config`(`src/agrihungry_ml/db_config.py`) | 설정 검증만. 연결·드라이버·DDL 없음 |

## 3. 이 변경이 하는 것 / 하지 않는 것

하는 것:
- `ML_DB_HOST`(기본 `127.0.0.1`), `ML_DB_PORT`(`3306`), `ML_DB_NAME`(`agrihungry`), `ML_DB_USERNAME`, `ML_DB_PASSWORD`를
  환경변수 또는 `.env.local`에서 읽고 검증합니다. 기본값은 BE `compose.yaml`과 같습니다. 접속 정보가 환경변수에만 있으므로
  나중에 인스턴스가 바뀌어도 코드 변경이 없습니다(초안 7장).
- loopback이 아닌 호스트는 종료 3으로 거부합니다. 지금 단계는 "자기 PC의 DB" 하나만 범위이기 때문입니다.

하지 않는 것:
- DB 연결, 드라이버 의존성 추가, 테이블 이름 사용, DDL·마이그레이션 실행, 기존 DB 변경, 계정 생성.
- 원격·공유 인스턴스 접속(배포 단계에서 별도 결정 후 이 가드를 바꿉니다).

## 4. 로컬 연동 구현 계획 (선행 조건 충족 후, 순서대로)

1. **[BE] 가격 계열 Flyway 마이그레이션 PR** — 초안 6장의 테이블 묶음(카탈로그, `source_market`, `source_fetch`, L1, L3, L4)
   중 합의된 것만. ML은 필요한 변경을 BE 저장소 PR로 제안하고 양쪽이 리뷰합니다. ML 코드는 DDL을 실행하지 않습니다.
2. **[BE] 로컬 ML 계정 생성 방식 결정** — 초안 권장: `ah_ml_writer` 분리(ML 테이블 INSERT/UPDATE + 카탈로그 SELECT,
   DDL·DELETE 없음). Docker 초기화 스크립트인지 수동 SQL인지는 BE 결정. 정해지기 전에는 각자 로컬 compose 계정을 씁니다
   (권한 분리 미강제 — 검증 V-5 전까지 한계로 기록).
3. **[ML] 드라이버 선택과 연결 점검** — 순수 Python MySQL 드라이버 1개를 `uv add`로 추가하고 `check-db-config --connect`
   같은 **읽기 전용** 점검(서버 버전·세션 타임존·`flyway_schema_history` 최신 버전 조회)을 추가합니다. 쓰기 없음.
4. **[ML] 스키마 버전 가드** — 적재기 시작 시 `flyway_schema_history`의 기대 버전과 비교, 다르면 쓰지 않고 종료.
   기대 버전 값은 1번 PR이 병합된 뒤 정합니다.
5. **[ML] 적재기** — L0(`data/raw`) → L1 행 적재, 재적재 변화 0(초안 9장·검증 케이스 1·2). 끝날 때 테이블별 행 수·체크섬 출력(V-6).
   L3(지역 대표값)·L4(예측)는 D18/D19/D22 결정 이후.
6. **[양쪽] 두 PC 일관성 확인** — 같은 L0 번들(인증값 치환본 + manifest + 체크섬, GitHub 미게시)을 각자 자기 DB에 적재해
   체크섬 비교. 물리적으로 공유된 DB는 배포 단계 전까지 없습니다.

## 5. 정확한 차단 요소

| # | 차단 요소 | 막는 단계 | 결정 주체 |
| --- | --- | --- | --- |
| B1 | 가격·수집·예측 테이블 스키마(이름·컬럼·키)가 초안 상태, Flyway 마이그레이션 없음 | 4-1, 4-4, 4-5 | BE 담당(SCRUM-65) + ML 공동 검토 |
| B2 | 지역 대표값 규칙(D18), 결측 상태(D19), UNKNOWN 시장 처리 | L3 적재 | 팀 결정(초안 14장 #1·#2) |
| B3 | ML 계정·권한과 생성 위치 | 4-2, V-5 | BE |
| B4 | 드라이버·의존성 추가 승인 | 4-3 | ML(사용자) |
| B5 | 로컬 Docker 엔진 — 이 세션 PC에서 Docker Desktop 엔진이 응답하지 않아 MySQL 컨테이너 검증 불가 | 실제 연결 검증 | 각 개발자 |

## 6. 점검 방법

```powershell
uv run agrihungry-ml check-db-config    # 0 준비됨 / 1 누락 / 2 잘못된 값 / 3 loopback 아님
uv run pytest tests/test_db_config.py   # 소켓 사용 시 실패하도록 막은 오프라인 테스트
```
