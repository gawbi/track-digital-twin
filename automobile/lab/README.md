# AutoMobile 연구 기록

라즈베리파이 5·OV5647 단안 카메라와 엔코더/IMU 없는 4륜 차량으로 田자 트랙을 주행하는 프로젝트의 소스, 실험 결과와 개발 맥락이다. 2026-11-09 노트북 스냅샷을 정리했다.

다른 에이전트는 [프로젝트 맥락](docs/PROJECT_CONTEXT.md), [연구 과정](docs/RESEARCH_HISTORY.md), [증거와 한계](docs/EVIDENCE_AND_LIMITS.md)를 먼저 읽는다. 초기 문서는 [11월 9일 스냅샷](https://github.com/Edwin29/AutoMobile/tree/1870684ab31edfba481afc747468cbc8be60e9a3)에 보관했다.

## 11월 연구 기록

- **11월 13일: 데스크탑 실험 기록과 hyb4 사전 검증.** [체크포인트 색인](docs/RESEARCH_CHECKPOINT_20261113.md)에 복합 교란 비교·학습 실패·구조 감사·응답 식별·노트북 자료 복구를 정리했다. hyb4는 기초 구현 단계이며 새 CNN 학습은 하지 않았다. 최신 48회 검증에서 정확한 입력 24/24, 기존 영상 추정 21/24 무이탈로 영상 조건의 사전 기준에 미달했다. 원시 궤적·PWM과 검증 스크립트도 보관하며 학습 확대는 보류 중이다.
- **11월 11일: CNN 우선 주행과 교차로·미션, 첫 실차 통합 시험.**
  - [작업 기록](docs/DRIVE_V4_BENCH_20261111.md), [발표용 설계 개요](docs/DESIGN_OVERVIEW_20261111.md), [실차 시험 절차](docs/FIELD_PLAN_20261111.md), [실차 결과](drive_v4/field_runs/hyb2m_20261111/README.md), [CNN 미세조정 계획](cnn_finetune/README.md)
  - **주행 구조 hyb2m:** 팀 CNN A5b가 차선을 따라가고, v4 지도는 별도 프로세스에서 위치를 추정한다.
    - 교차로 도착은 지도로 스스로 감지하고, 오케스트레이터 방향 명령(큐) 또는 기본값을 따른다. 교차로에서는 제자리 회전이나 나눠 돌기로 돈다.
    - 정지·재개 인터럽트를 받는다(사유별).
  - **실차 결과(시뮬레이터 결과와 구분):** 외곽 시계·반시계 주행, 반시계 시나리오(남쪽 삼거리 진입 → 빨간불 정지 → 사거리 우회전 → 합류 → 두 바퀴째)를 통과했다.
    - 시계 방향 시나리오는 실패했다. 회전 완료 판정이 지도 좌우 치우침 때문에 취소된 것이 원인이었고, 수정했으나 실차에서는 아직 재시험하지 않았다.
    - 지도가 한 변 어긋나는 문제를 발견했다. 코너 세기로 바로잡는 기능을 넣었고, 이 역시 실차 재시험 전이다.
  - **실행:** Pi에서 `./run_mission.sh`, 명령은 `./send.sh`. 시나리오 자동 실행은 `--script`.
- **11월 10일 현장 후속:** [실차 시험·실험 모드·지도 수정 기록](docs/DRIVE_V3_FIELD_20261110.md). v3 실차 모터 시험을 수행했지만 완주하지 못했다. 이후 만든 `local_corridor` 모드는 전역 정합을 우회한 **별도 국소 주행 실험판**이며, 합의한 지도 형상·구간 추적·미션 통합의 완성판이 아니다. [당시 Pi 실행 어댑터](field_experiments/20261110/README.md)도 보존한다.
- [세 번째 주행 구조 설계](docs/DRIVE_V3_DESIGN_20261110.md)와 [drive_v3](drive_v3/README.md): 여섯 파트를 연결한 v0.2 오프라인 통합 실험판. 사진/영상 재생·합성 카메라 폐루프·미션/제어 시험을 제공한다. 실차 배포·완주 검증은 별개이며 [통합 검증 기록](drive_v3/VALIDATION_V02.md)에 한계를 기록한다.
- [실차 조건을 반영한 22개 환경 간섭 시험](research/real_stress_20261109/README.md): 시각 특징 오염과 누적 위치 오차가 서로 다른 정지 경로를 만드는 것을 재현했다. 실제 마지막 네 프레임과 96장 버퍼의 후보 탐색 결과도 포함한다.
- 팀원의 색 대비 C안, 독립 가상맵 외곽 제어기, 첫 합성학습 RoadNet은 서로 다른 코드다.
- 가상맵 제어기는 실차 코너를 부드럽게 통과한 사용자 관찰이 있고 이후 주행에서 정합 거부로 멈췄다. 양방향 완주 수치는 지정 조건의 시뮬레이션 결과다.
- RoadNet은 합성 480장으로 학습했다. 추가 실차 257장은 학습에 포함되지 않았다. 일부 경계 검출 개선과 횡단보도 오검출이 함께 관찰됐다.
- 국소 조향과 표식 기반 종방향 갱신은 다음 비교 후보다. 실차 검증된 통합 구조가 아니다.
- 초기 정리 이후 Pi의 별도 폴더에 실험판을 배포해 시험했다. 전체 미션 통합, 실제 순간 회전 중심과 실차 연속 자세 정답은 여전히 미확인이다.

## 문서

| 문서 | 내용 |
|---|---|
| [프로젝트 맥락](docs/PROJECT_CONTEXT.md) | 하드웨어·규칙·실측·다른 에이전트에 전달할 정정 설명 |
| [연구 과정](docs/RESEARCH_HISTORY.md) | 전원 진단부터 C안·가상맵·동적 보정·교차로·실차·CNN·재정의까지 |
| [증거와 한계](docs/EVIDENCE_AND_LIMITS.md) | 실차/재생/합성 구분, 정합 판정과 독립 정확도의 차이 |
| [예측 오류를 전제로 한 재설계 검토](docs/REDESIGN_REVIEW_20261109.md) | Claude 제안 검토, 국소 주행·구간 후보·미션·실행 판단 분리. 설계 단계 |
| [자료 목록](docs/DATA_CATALOG.md) | Drive, 입력 해시와 원본 영상의 접근 범위 |
| [재현 방법](docs/REPRODUCE.md) | 실행 환경, 스모크 검사, 시뮬레이션과 필요한 외부 자료 |
| [소스 목록](docs/source_manifest.json) | 원본·게시본 SHA-256과 경로 일반화 여부 |

## 코드 지도

| 경로 | 내용 |
|---|---|
| bench | 공통 시뮬레이터(실차 기록 기반 카메라 효과 포함), 비교 시험 묶음, hyb2·hyb2j·hyb2m 주행 코드, Pi 실행기(`pi_run.py`, `pi_cmd.py`, `pi_script.py`, `map_worker.py`) |
| drive_v4 | 지도 정합 주행기 v4, 교차로 판단 규칙(`junction_policy.py`), 실차 기록(`field_runs/`) |
| cnn_finetune | A5b 미세조정 계획(진행 예정) |
| run_mission.sh, send.sh | Pi의 `~/hybrid_mission`에서 쓰는 실행·명령 스크립트 |
| junction_logic/review_video, review_20261104, visibility_review/source | 팀원 코드와 당시 분석용 소스 스냅샷, 도면·렌더러 |
| map_localization/outer_driver | 지도 위치 보정·경로 추종·예측계수·출력 보상·Pi 실험판 |
| map_localization/c_drive_test, ideal_drive, corner_diagnosis | 기존 C안과 기준점 대조 |
| map_localization/junction_trial | 사거리·삼거리·진입로 횡단보도·가림·복구 실험 |
| map_localization/candidate_localizer | 자세 후보 탐색 |
| road_ai_v1 | 합성 데이터·Colab·RoadNet·실차 재생·원인 분리 |
| road_marks, collaborator, track_guard | 표식·미션·위상/차체 여유 설계 및 시험 |
| power_diagnostics, straight_bias_test | 모터·전원·직진 쏠림 시험 |
| camera_emulator, camera_diagnosis, line_tracer | 카메라 열화·보정·초기 분석 |
| pi_TEST_captures_20261105 | 수집한 과거 실행의 로그·설정 메타데이터 |

큰 실제 영상·사진은 [자료 목록](docs/DATA_CATALOG.md)에 접근 범위를 기록했다. Git에는 코드, 보정 배열, 합성 학습쌍, 수치 결과와 clean 체크포인트를 포함한다. 하위의 오래된 README는 당시 상태의 기록이다.

Git 날짜는 자료를 정리해 올린 날짜다. 채팅은 연구 주제별로 정리했으며 원문 덤프는 포함하지 않았다. 팀원 스냅샷과 이 채팅에서 만든 실험 코드가 혼재한다. 정밀한 저작·라이선스 이력이 확보되지 않아 새 오픈소스 라이선스를 일괄 부여하지 않았다.
