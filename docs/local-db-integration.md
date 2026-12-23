# 로컬 단일 MySQL 연동 준비 (SCRUM-66 / SCRUM-40 초안 기준)

> 상태: **준비 단계.** 기본 점검은 DB에 연결하지 않습니다. 명시적으로 `--connect`를 줄 때만 자기 PC MySQL에 읽기 전용
> 연결 점검(`SELECT VERSION()` 하나)을 합니다. 테이블을 만들거나 읽지 않으며 데이터를 적재하지 않습니다. 테이블·컬럼·계정
> 권한은 SCRUM-66 초안(개정 3)의 **잠정안**이며 BE 담당과의 공동 검토 전에는 구현 기준이 아닙니다. 클라우드 자원은 만들지
> 않았습니다.
> 초안은 저장소 밖 로컬 파일이며, 2026-11-30 Notion 결정 상태(가격 결정 DB 22건 모두 결정완료(변경 가능), SCRUM-40 ML 전용 계정
> 최소 권한·DDL 없음, EC2·백업 후보 포함)와의 대조는 [price-data-contract.md](price-data-contract.md)에 있습니다. 상태가 다르면 Notion을 따릅니다.
>
> **2026-12-02 정정:** 아래 2·3·5장의 "가격·수집·예측 테이블 없음"은 2026-11-30 BE Flyway 마이그레이션 기준입니다(DB 인스턴스 조회 아님). BE `dev` commit `11ebe5c`에 가격 마이그레이션
> `V202612011700__create_price.sql`(7개 테이블)과 `docs/db/price.md`가 병합됐습니다. 그 스키마는 **팀 확정 계약이 아니며**(BE 문서 스스로 명시),
> 그 마이그레이션·문서는 ML 계정·GRANT를 만들지 않고, ML 저장소에는 적재기 구현이 없습니다(코드 검토 기준. 실제 DB의 계정·행은 확인하지 않음). ML 필드 대응과 열린 차이는 [price-contract-reconciliation.md](price-contract-reconciliation.md)를 보십시오.

> 후속 결과 (2026-12-23 기준): 운영에서는 ML이 DB에 직접 쓰지 않습니다. 운영 서버(EC2 1대, Docker)에서 ML 이미지가 수집·예측 산출물 파일(실측 고정 표본, `forecast-batch.json`·`forecast_artifact.json`)을 만들고
> BE의 일회성 적재 실행이 그 파일을 검증해 DB에 넣습니다([BE 실측 적재 SCRUM-72](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-72-be-batch-load.md),
> [BE 예측 적재 SCRUM-122](https://github.com/AgriHungry/agrihungry-back-spring/blob/main/docs/verification/SCRUM-122-service-forecast-load.md), ML 쪽 경계 [scrum80-collector-image.md](scrum80-collector-image.md) 1장).
> 그래서 아래 4장의 ML 적재기(4-4~6) 계획은 구현하지 않았고, 이 저장소의 DB 관련 코드는 `check-db-config`(`--connect` 포함)뿐입니다. ML 전용 DB 계정(4-2)의 실제 생성 여부는 확인하지 않았습니다.
> 아래 2·5장은 2026-11-30~12-02 시점 기록입니다.

## 1. 정해진 방향 (사용자 선택, Notion 15·21 반영)

- 지금은 **각자 자기 PC의 localhost**에서 개발합니다. 한 사람의 `localhost:3306`은 다른 사람 PC에서 닿지 않습니다.
- 첫 통합 대상은 **BE와 ML이 함께 쓰는 단일 MySQL**입니다. 스키마는 **BE Flyway가 단독 소유**하고 ML은 쓰기, BE는 읽기입니다.
  지금 단계의 "단일 MySQL"은 각 개발자 PC의 로컬 인스턴스를 뜻합니다. 다른 PC나 서버의 공유 인스턴스는 현재 코드가
  의도적으로 거부합니다(3장).
- 개발 이후 첫 통합 후보는 같은 EC2에 Spring + ML 배치 + MySQL(가격 결정 DB D28·D29 결정완료(변경 가능), 15 표는 "방향 미정").
  후보일 뿐 프로비저닝하지 않았고, 구체 사양·백업 주기·복구 책임은 미정입니다.
- KAMIS 원천 응답은 **ML 전처리 전에 보존**합니다.

## 2. 현재 있는 것 (2026-11-30 확인)

| 항목 | 위치 | 상태 |
| --- | --- | --- |
| 원천 보존(L0) | `kamis_probe`/`kamis_collector`: 시도마다 인증값 치환 응답 + manifest를 배타 생성(`open("x")`)으로 `data/raw/...`에 기록, 그 뒤에 `kamis-report`/`kamis-freeze-market`이 오프라인으로 L1 CSV·고정 표본을 재생성 | 이미 충족. 이 변경에서 손대지 않음 |
| 로컬 MySQL | BE 저장소 `compose.yaml`(`origin/dev` 470066d): MySQL 8.4, DB `agrihungry`, 호스트 포트 `${MYSQL_PORT:-3306}`, `+09:00`, utf8mb4 | BE 소유. 이 변경에서 손대지 않음 |
| Flyway | BE `src/main/resources/db/migration`: 회원·소셜·가입 동의 3개. 커뮤니티 스키마는 PR #6(열림) | **가격·수집·예측 테이블 없음** (2026-11-30 기준. 2026-12-02 확인한 BE `dev` `11ebe5c`(로컬 추적 ref)에 가격 7개 테이블 마이그레이션 병합, 그 마이그레이션에 수집 실행 기록 테이블은 없음 — [price-contract-reconciliation.md](price-contract-reconciliation.md)) |
| ML DB 설정 | `check-db-config`(`src/agrihungry_ml/db_config.py`, PR #5) | 오프라인 설정 검증. 연결·드라이버·DDL 없음 |
| ML 연결 점검 | `check-db-config --connect`(`src/agrihungry_ml/db_connect.py`, 이 변경) | 명시적 선택 시에만 loopback 1회 연결 + `SELECT VERSION()`. 쓰기·DDL·테이블 조회 없음 |

## 3. 설정 점검(PR #5)과 연결 점검(이 변경)이 하는 것 / 하지 않는 것

하는 것 — 설정 점검(기본):
- `ML_DB_HOST`(기본 `127.0.0.1`), `ML_DB_PORT`(`3306`), `ML_DB_NAME`(`agrihungry`), `ML_DB_USERNAME`, `ML_DB_PASSWORD`를
  환경변수 또는 `.env.local`에서 읽고 **오프라인으로** 형식만 검증합니다. 기본값은 BE `compose.yaml`과 같습니다. 이 점검은
  DB 연결이 아니므로 "준비됨"(종료 0)은 서버가 실행 중이거나 계정·비밀번호가 맞다는 뜻이 아닙니다.
- 호스트·포트·DB 이름은 앞뒤 공백을 제거하고 검증합니다. 사용자 이름·비밀번호는 **읽은 그대로**(앞뒤 공백 포함) 보존하며,
  비어 있거나 공백뿐이면 누락으로 봅니다. dotenv 파일에서 앞뒤 공백을 보존하려면 값을 따옴표로 감싸야 합니다
  (따옴표 없는 값의 끝 공백은 dotenv 파서가 제거). 자격 정보 값은 출력·`repr`에 나타나지 않습니다.
- loopback이 아닌 호스트는 종료 3으로 **의도적으로 거부**합니다. 지금 단계는 "자기 PC의 DB" 하나만 범위이기 때문입니다.
  따라서 원격·공유 인스턴스로 옮기는 것은 환경변수만 바꿔서는 되지 않으며, 그 통합 단계에서 이 loopback 가드를
  코드로 변경해야 합니다(원격 지원은 현재 없음).

하는 것 — 연결 점검(`--connect`, 명시적 선택):
- 위 설정 검증과 loopback 가드를 **먼저** 통과한 대상에만 TCP 연결을 1회 엽니다. 드라이버는 이때만 불러옵니다.
- 드라이버: **PyMySQL**(순수 Python, `pymysql[rsa]` — MySQL 8.4 기본 인증 `caching_sha2_password`를 TLS 없이 처음 인증할 때
  필요한 `cryptography` 포함). 이 선택은 B4의 구현 중 기술 결정입니다.
- 실행 문장: 드라이버의 세션 설정 `SET NAMES utf8mb4`와 **`SELECT VERSION()` 하나**뿐. `autocommit=None`으로 두어
  `SET AUTOCOMMIT`도 보내지 않고, `LOCAL INFILE`은 끕니다. 그 뒤 성공·실패와 관계없이 연결을 닫습니다.
- 제한 시간: 연결·읽기·쓰기 각 단계를 `--timeout`초(1~30, 기본 5)로 제한합니다. 전체 시간은 단계 수만큼 늘 수 있지만
  어떤 단계도 무한히 기다리지 않습니다.
- 출력: 대상 `host:port/db`, 결과 코드, 소요 ms, 서버 버전 문자열(형식 검사 후)만. 실패는 고정 코드로만 보고하며
  드라이버 메시지(사용자 이름·호스트가 들어갈 수 있음)는 출력·기록하지 않습니다.

  | 코드 | 뜻 |
  | --- | --- |
  | `DB_CONNECTED` | 인증 성공 + `SELECT VERSION()` 성공 (종료 0) |
  | `DB_AUTH_FAILED` | 사용자 이름·비밀번호 오류 또는 그 DB 접근 권한 없음(1044/1045/1698). 권한이 제한된 계정에는 **없는 DB도 1044로 보고**되므로 이 코드와 구별되지 않습니다 |
  | `DB_UNKNOWN_DATABASE` | 서버가 1049를 돌려준 경우(전역 권한이 있는 계정 등) |
  | `DB_CONNECT_FAILED` | 포트에 아무것도 없음(연결 거부) |
  | `DB_TIMEOUT` | 연결·핸드셰이크·응답이 제한 시간 초과 |
  | `DB_CONNECTION_LOST` | 상대가 연결을 끊음(MySQL이 아닌 서비스일 수 있음) |
  | `DB_AUTH_PLUGIN_ERROR`, `DB_ERROR_<번호>`, `DB_UNEXPECTED_<예외형>`, `DB_UNEXPECTED_VERSION_RESULT`, `DB_DRIVER_UNAVAILABLE` | 그 밖의 경우 (종료 5) |

- TLS: PyMySQL 기본값("preferred")대로 서버가 제공하면 TLS를 쓰되 **인증서는 검증하지 않습니다.** 대상이 자기 PC loopback이라
  허용하는 것이며, 원격 대상에는 맞지 않습니다(원격은 계속 거부).

하지 않는 것:
- 기본 실행에서의 DB 연결. `--connect` 없이는 소켓을 열지 않고 드라이버를 불러오지 않습니다.
- 테이블 이름 사용·조회, DDL·DML·마이그레이션 실행, 기존 DB 변경, 계정 생성·권한 변경, `flyway_schema_history` 조회.
  따라서 연결 성공은 **가격 스키마가 있다는 뜻이 아닙니다**(2026-11-30 기준 BE Flyway에 가격·수집·예측 마이그레이션이 없었음, 2장. BE 마이그레이션이 병합된 뒤에도
  이 점검은 그 테이블을 확인하지 않습니다).
- 세션 타임존 조회(4-3의 원래 계획 항목)는 "버전 외 쿼리 없음" 범위를 지키기 위해 넣지 않았습니다. 필요하면 4-4와 함께 추가합니다.
- 원격·공유 인스턴스 지원. 현재는 거부하며, 배포 단계에서 별도 결정 후 loopback 가드와 TLS 검증을 코드로 바꿔야 합니다.

## 4. 로컬 연동 구현 계획 (선행 조건 충족 후, 순서대로)

1. **[BE] 가격 계열 Flyway 마이그레이션 PR** — 초안 6장의 테이블 묶음(카탈로그, `source_market`, `source_fetch`, L1, L3, L4)
   중 합의된 것만. ML은 필요한 변경을 BE 저장소 PR로 제안하고 양쪽이 리뷰합니다. ML 코드는 DDL을 실행하지 않습니다.
2. **[BE] 로컬 ML 계정 생성 방식 결정** — Notion 방향(결정완료(변경 가능)): ML 전용 계정은 필요한 가격·수집·예측 테이블에만
   조회·쓰기, DDL 없음, BE 계정은 읽기 중심. 이름·세부 권한은 초안 제안(`ah_ml_writer`, ML 테이블 INSERT/UPDATE + 카탈로그 SELECT,
   DELETE 없음)일 뿐 결정되지 않았습니다. (2026-12-02 갱신: 작업 결정(변경 가능)으로 ML DELETE는 `price_daily_actual_market`에만 허용,
   카탈로그는 SELECT만. 세부 권한 표는 BE `docs/db/price.md` §7의 제안이며 그 마이그레이션·문서는 계정·GRANT를 만들지 않음. 실제 DB 계정은 확인하지 않음.) Docker 초기화 스크립트인지 수동 SQL인지는 BE 결정. 정해지기 전에는 각자 로컬 compose 계정을 씁니다
   (권한 분리 미강제 — 검증 V-5 전까지 한계로 기록).
3. **[ML] 드라이버 선택과 연결 점검** — **완료(이 변경)**: PyMySQL 추가, `check-db-config --connect`는 서버 버전만 조회.
   세션 타임존·`flyway_schema_history` 조회는 하지 않으며, 스키마 버전 확인은 4번에서 다룹니다. 쓰기 없음.
4. **[ML] 스키마 버전 가드** — 적재기 시작 시 `flyway_schema_history`의 기대 버전과 비교, 다르면 쓰지 않고 종료.
   기대 버전 값은 1번 PR이 병합된 뒤 정합니다.
5. **[ML] 적재기** — L0(`data/raw`) → L1 행 적재, 재적재 변화 0(초안 9장·검증 케이스 1·2). 끝날 때 테이블별 행 수·체크섬 출력(V-6).
   L3(지역 대표값)·L4(예측)는 D18/D19/D21/D22 방향이 결정완료(변경 가능)이므로 B1(테이블 스키마) 이후.
6. **[양쪽] 두 PC 일관성 확인** — 같은 L0 번들(인증값 치환본 + manifest + 체크섬, GitHub 미게시)을 각자 자기 DB에 적재해
   체크섬 비교. 물리적으로 공유된 DB는 배포 단계 전까지 없습니다.

## 5. 정확한 차단 요소

| # | 차단 요소 | 막는 단계 | 결정 주체 |
| --- | --- | --- | --- |
| B1 | 가격·수집·예측 테이블 스키마(이름·컬럼·키)가 초안 상태, Flyway 마이그레이션 없음. **2026-12-02 갱신:** BE `dev` `11ebe5c`에 가격 스키마(Flyway `202612011700`)가 병합됐으나 BE 제안 상태이며 ML 공동 검토 전. 그 마이그레이션에 수집 실행 기록·L1 테이블은 없음. 남은 차이는 [price-contract-reconciliation.md](price-contract-reconciliation.md) 11장 | 4-4, 4-5 | BE 담당(SCRUM-65) + ML 공동 검토 |
| B2 | 지역 대표값 규칙(D18), 결측 상태(D19), UNKNOWN 시장 처리 — 2026-11-30 Notion에서 권장안 우선 적용(**결정완료(변경 가능)**, 팀 최종 합의 아님). 원천 행 없는 날의 API 표현(미반환)·HALF_UP 표시·시장 이름 변경 처리도 추가 결정됨. 남은 것: 구현과 시장 마스터 테이블 키·제약([price-data-contract.md](price-data-contract.md) 5·9장) | L3 적재 | 세부는 팀·BE 공동 검토 |
| B3 | ML 계정·권한의 실제 생성과 생성 위치(방향은 결정완료(변경 가능): 필요한 테이블만 조회·쓰기, DDL 없음) | 4-2, V-5 | BE |
| B4 | ~~드라이버 선택~~ — **해결**: PyMySQL(`pymysql[rsa]`)로 정함(구현 중 기술 선택) | — | ML 구현 |
| B5 | ~~로컬 Docker 엔진~~ — **해결**: 2026-11-30 Docker 응답 확인 후 일회용 MySQL 8.4 컨테이너로 연결 점검 검증(7장). 각 개발자의 실제 BE compose DB에 대한 점검은 각자 실행 | — | 각 개발자 |

## 6. 점검 방법

```powershell
uv run agrihungry-ml check-db-config            # 오프라인: 0 준비됨 / 1 누락 / 2 잘못된 값 / 3 loopback 아님
uv run agrihungry-ml check-db-config --connect  # 읽기 전용 연결: 0 연결됨 / 1 / 2 / 3 (연결 전 거부) / 5 연결 실패
uv run pytest tests/test_db_config.py tests/test_db_connect.py
```

`tests/test_db_config.py`는 소켓 사용 시 실패하도록 막은 오프라인 테스트입니다. `tests/test_db_connect.py`는 가짜 드라이버로
성공·오류·정리·비밀값 미노출을 검사하고, 테스트 안에서 127.0.0.1에 띄운 작은 TCP 서버(응답 없음·즉시 끊음)와 닫힌 포트로
실제 PyMySQL의 제한 시간·오류 코드를 검사합니다. MySQL 서버나 외부 네트워크는 쓰지 않습니다.

## 7. 실제 MySQL 검증 기록 (2026-11-30, 이 PC)

- 대상: 새로 띄운 일회용 컨테이너(`mysql:8.4`, 서버 8.4.13, 이미지 `sha256:8c233bad33d5…`), 고유 이름·라벨, 합성 계정·비밀번호,
  포트는 **`127.0.0.1:<빈 포트>`에만** 매핑. 기존 컨테이너·볼륨·BE compose DB는 건드리지 않았습니다.
- 결과: 올바른 합성 계정 → 종료 0 `DB_CONNECTED`, 버전 8.4.13 / 틀린 비밀번호 → 종료 5 `DB_AUTH_FAILED` /
  없는 DB(제한 계정) → 종료 5 `DB_AUTH_FAILED`(서버가 1044 반환) / `--connect` 없음 → 종료 0, 연결 없음.
  모든 출력에 합성 사용자 이름·비밀번호 없음. 점검 후 `agrihungry` 스키마의 테이블 수 0(아무것도 만들지 않음).
- 정리: 정확한 컨테이너 ID와 이름·라벨을 확인한 뒤 그 컨테이너와 익명 볼륨만 삭제.
- 이 기록은 연결 경로 검증일 뿐이며 BE 스키마·권한(B1·B3)이나 다른 개발자 PC의 DB에 대해서는 아무것도 보여 주지 않습니다.
