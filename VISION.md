# 표지판 탐지 연결 (2026-11-14)

## 구조

```
pi_run (기존 주행 프로세스)                 vision (새 프로세스)
  카메라 → upright 프레임 ──공유메모리──→  YOLO11n (ncnn, 2스레드, 최대 8fps)
                                            vision_rules: 표지판 판단·타이머·쿨다운
  UDP 8765 명령 수신  ←──── stop / resume / direction / speed
  감속(speed) 적용                           경적(horn)은 여기서 GPIO로 직접
```

- 카메라는 pi_run 하나만 연다. vision 프로세스는 자기가 쉬고 있을 때만 프레임을 한 장 받는다(복사 약 0.4ms). 주행 루프는 YOLO를 기다리지 않는다.
- vision은 `./send.sh`와 똑같은 UDP 명령을 보낸다. 정지·재개·방향 처리는 기존 코드를 그대로 쓴다.

## 파일

| 파일 | 내용 |
|---|---|
| `bench/vision_rules.py` (새 파일) | 규칙만 있음(카메라·모델 없음). 숫자는 파일 위쪽 상수에서 바꾼다 |
| `bench/vision.py` (새 파일) | 검출기(letterbox + 후처리), 프레임 전달, UDP 전송, 경적, 재생 모드 |
| `bench/pi_run.py` (수정) | `--vision` 옵션, 프레임 전달, `speed` 명령(감속) |
| `bench/pi_cmd.py` (수정) | `./send.sh slow`, `./send.sh normal` 추가 |

## 규칙

| 대상 | 동작 |
|---|---|
| stop | 확정 후 2초 뒤 정지(사유 stop_sign), 3초 뒤 재개 |
| slow | 확정 후 2초 뒤 차선 주행 duty ×0.8, 3초 뒤 ×1.0. 좌우 비율(곡률)은 그대로 두고, 느린 바퀴가 0.31 밑으로 내려가지 않는 만큼만 줄임. 급코너·교차로 회전은 줄이지 않음 |
| horn | 확정 후 2초 뒤 경적 켬, 3초 뒤 끔 (`--horn-pin`이 없으면 기록만) |
| left / right / straight | 촬영 당시 접근하던 삼거리와 진입로별로 화살표를 집계한다. 직진과 한쪽 회전만 가능한 삼거리에서 최근 8초간 좌·우회전 표가 합계 3표 이상이고 전체의 65% 이상이면 지도상 유일한 회전 출구를 선택한다. 그 밖에는 개별 방향의 기존 투표 규칙을 사용한다. 결정 거리는 34 cm다. 결정 이후 도착한 표는 다음 삼거리로 넘어가지 않는다. |
| 안길에서 외곽으로 합류 | 중앙 교차로에서 회전을 마치고 출구 방향을 향하면 해당 안길 끝의 삼거리에 대해서만 표를 받는다. 합류 결정 전 최근 8초 안에 좌 또는 우 한 방향이 3표 이상이고 전체의 65% 이상이면 그 방향으로 합류한다. 유효한 방향이 없으면 현재 주회 방향의 기본값(시계 우회전, 반시계 좌회전)을 사용한다. |
| 쿨다운 | stop·slow·horn은 발동 시각부터 10초 동안 무시하고, 그 뒤에도 화면에서 2초 이상 사라졌다가 다시 보여야 다시 발동한다. |
| 신호등과 횡단보도 | 지도 위치와 진행 방향이 중앙 사거리 횡단보도 접근 조건에 맞을 때, 빨강과 횡단보도가 2프레임 연속 검출되면 확정 시점의 4초 뒤 정지하고 5초 뒤 재개한다. 위치 추정이 불확실하면 같은 연속 검출 기준으로 판단한다. 일반 STOP 표지는 이 위치 조건을 사용하지 않는다. |
| 확정 | 같은 클래스가 연속 2프레임 검출돼야 인정 |

## 설치 (Pi)

```bash
cd ~/my_env/hybrid_mission
.venv/bin/pip install ncnn
mkdir -p models/signs
cp ~/yolo_real/new_model/model.ncnn.param ~/yolo_real/new_model/model.ncnn.bin models/signs/
```

## 실행

```bash
# 1) 저장 사진으로 먼저 확인 (모터 없음, 보낼 명령만 출력)
.venv/bin/python -m bench.vision --replay pi_runs/drive_hyb2m_20261111_175226 --fps 10

# 2) 드라이런: 카메라 + 판단 + 탐지, 모터 꺼짐. ms가 10 이하인지 본다
./run_mission.sh --vision --max-seconds 60

# 3) 탐지 화면 보기: 노트북 브라우저에서 http://<Pi 주소>:5000 (주소는 시작할 때 출력됨)
./run_mission.sh --vision --vision-view

# 4) 오른쪽 빨간 출발 구역에서 남쪽을 보는 시계 방향 출발. 북쪽을 보면 --direction ccw 사용.
./run_mission.sh --drive --direction cw --vision
./run_mission.sh --drive --direction cw --vision --horn-pin 18     # 부저가 GPIO18(BCM)에 있을 때

# 5) 빨간 출발 구역으로 돌아오면 정지 (반시계 방향)
./run_mission.sh --drive --direction ccw --vision --horn-pin 12 --stop-on-return

# direct_v2 차선 주행 + 동일한 표지판·삼거리·복귀 미션
./run_mission.sh --drive --controller hyb2m-direct-v2 --direction ccw --vision --horn-pin 12 --stop-on-return

# 서쪽 삼거리에서 안쪽 도로로부터 남쪽으로 좌회전할 때만 단일 제자리회전
./run_mission.sh --drive --controller hyb2m-direct-v2 --direction ccw --vision --horn-pin 12 --stop-on-return --west-early-pivot
```

- `--script`와 함께 쓰지 않는다(같은 표지판이 두 번 동작한다).
- 탐지 기록: `pi_runs/<실행>/vision.jsonl` (프레임마다 검출 결과, 보낸 명령)
- `--stop-on-return`은 출발 구역을 벗어난 뒤 적용 PWM 기반 추정 이동거리가 300 cm를 넘고, 현재 주회 방향으로 구역 안에서 신뢰 가능한 위치 추정이 0.3초 지속되면 모터 출력을 0으로 쓰고 종료한다. 합류로 주회 방향이 바뀌면 복귀 기준 방향도 갱신된다. 마지막 프레임에 `return_direction`, 종료 사유에 `returned_to_start`가 기록된다.
- `--controller hyb2m-direct-v2`는 일반 주행과 삼거리 진입·이탈의 차선 추종에 학습된 direct_v2를 사용한다. 삼거리 방향 결정, 제자리 회전, 표지판 정지, 출발점 복귀 조건은 hyb2m과 같다.
- `--west-early-pivot`은 서쪽 삼거리의 동쪽 안길에서 남쪽으로 나가는 좌회전에 적용한다. 반대 경로로 진입할 때 쓰는 회전점보다 2cm 앞에서 멈춰 출구 방향까지 한 번 제자리회전한다. 옵션을 생략하면 기존 회전 계획을 사용한다. `steps.jsonl`에서 이 구간의 `turn_plan`은 단일 회전이면 `pivot`, 분할 회전이면 `split`이다.
- 비교 주행은 기본 명령(A5b + team), 기본 명령에 `--cnn-mixer v4` 추가(A5b + v4), 위 direct_v2 명령 순서로 실행할 수 있다. direct_v2는 전용 출력 해석을 자동 선택한다. 각 실행의 `manifest.json`에 `lane_model`, `lane_model_sha256`, `cnn_mixer`가 기록된다.
- 손으로 시험: `./send.sh slow`, `./send.sh normal`, `./send.sh resume --reason red_light`
- `--vision-model none`: 모델 없이 프레임 전달만 시험한다.
