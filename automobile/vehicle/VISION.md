# 표지판 탐지 연결 (2026-11-14)

## 구조

```
pi_run (기존 주행 프로세스)                 vision (새 프로세스)
  카메라 → upright 프레임 ──공유메모리──→  YOLO11n (ncnn, 2스레드, 최대 8fps)
                                            vision_rules: 표지판 판단·타이머·쿨다운
  UDP 8765 명령 수신  ←──── stop / resume / arrow_vote(frame, move) / speed
  감속(speed) 적용                           경적(horn)은 여기서 GPIO로 직접
```

- 카메라는 pi_run 하나만 연다. vision 프로세스는 자기가 쉬고 있을 때만 프레임을 한 장 받는다(복사 약 0.4ms). 주행 루프는 YOLO를 기다리지 않는다.
- 비전은 프레임 번호와 방향을 함께 보낸다. 주행기는 촬영 시점의 접근로와 연결한다. 외부에서 직접 넣은 `direction` 명령은 별도 큐에 들어가 다음 삼거리에서 비전 표보다 먼저 처리된다.

## 파일

| 파일 | 내용 |
|---|---|
| `bench/vision_rules.py` (새 파일) | 규칙만 있음(카메라·모델 없음). 숫자는 파일 위쪽 상수에서 바꾼다 |
| `bench/vision.py` (새 파일) | 검출기(letterbox + 후처리), 프레임 전달, UDP 전송, 경적, 재생 모드 |
| `bench/arrow_shape.py` | 회전 표지의 파란 원 안에서 흰 화살표의 머리와 줄기 위치를 비교한다. 가장자리에 걸친 상자는 꺾임을 읽을 수 있어야 투표한다. |
| `bench/pi_run.py` (수정) | `--vision` 옵션, 프레임 전달, `speed` 명령(감속) |
| `bench/pi_cmd.py` (수정) | `./send.sh slow`, `./send.sh normal` 추가 |

## 규칙

| 대상 | 동작 |
|---|---|
| stop | 가까운 STOP을 2프레임 확인하고 4초 기억 구간 안에 전방 점선 조건이 2프레임 맞으면 2초 뒤 정지, 3초 뒤 재개 |
| slow | 확정 후 2초 뒤 차선 주행 duty ×0.8, 3초 뒤 ×1.0. 좌우 비율(곡률)은 그대로 두고, 느린 바퀴가 0.31 밑으로 내려가지 않는 만큼만 줄임. 급코너·교차로 회전은 줄이지 않음 |
| horn | 경적 표지가 확정되고 같은 프레임에 점선이 보이면 2초 뒤 경적을 1초간 울림 (`--horn-pin`이 없으면 기록만) |
| left / right / straight | 촬영 당시 접근하던 삼거리와 진입로별로 화살표를 집계한다. 직진과 한쪽 회전만 가능한 삼거리에서 최근 8초간 좌·우회전 표가 합계 3표 이상이고 전체의 65% 이상이면 지도상 유일한 회전 출구를 선택한다. 그 밖에는 개별 방향의 기존 투표 규칙을 사용한다. 결정 거리는 34 cm다. 결정 이후 도착한 표는 다음 삼거리로 넘어가지 않는다. |
| 안길에서 외곽으로 합류 | 중앙 교차로에서 회전을 마치고 출구 방향을 향하면 해당 안길 끝의 삼거리에 대해서만 표를 받는다. 합류 결정 전 최근 8초 안에 좌 또는 우 한 방향이 3표 이상이고 전체의 65% 이상이면 그 방향으로 합류한다. 유효한 방향이 없으면 현재 주회 방향의 기본값(시계 우회전, 반시계 좌회전)을 사용한다. |
| 쿨다운 | stop·slow·horn은 발동 시각부터 10초 동안 무시하고, 그 뒤에도 화면에서 2초 이상 사라졌다가 다시 보여야 다시 발동한다. |
| 신호등과 횡단보도 | 일반판에서는 중앙 사거리 횡단보도에 접근 중임을 지도에서 확인하고 빨강과 횡단보도가 2프레임 연속 검출되면 4초 뒤 정지하고 5초 뒤 재개한다. 일반 STOP 표지는 별도의 점선 조건을 사용한다. |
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

# 4) 실차 일반 주행. 빨간 출발 구역에서 남쪽을 보면 cw, 북쪽을 보면 ccw
./drive.sh --direction cw
./drive.sh --direction ccw

# 서쪽 안길 좌회전의 회전 위치를 앞당기는 경우
./drive.sh --west-early-pivot --direction ccw
```

- `./drive.sh`는 `./run_mission.sh --drive`의 단축 명령이다. 실차 일반 주행 기본값은 direct_v2, 표지판 비전, 경적 BCM 12, 출발점 복귀 정지다. `--no-vision`, `--no-horn`, `--no-stop-on-return` 또는 `--horn-pin 번호`를 방향 앞에 붙여 변경할 수 있다. 스크립트 주행에서는 비전을, 별도 출발 자세에서는 복귀 정지를 명시적으로 켤 수 있다.
- 탐지 기록: `pi_runs/<실행>/vision.jsonl` (프레임마다 검출 결과, 보낸 명령)
- `--stop-on-return`은 출발 구역을 벗어난 뒤 적용 PWM 기반 추정 이동거리가 300 cm를 넘고, 현재 주회 방향으로 구역 안에서 신뢰 가능한 위치 추정이 0.3초 지속되면 모터 출력을 0으로 쓰고 종료한다. 합류로 주회 방향이 바뀌면 복귀 기준 방향도 갱신된다. 마지막 프레임에 `return_direction`, 종료 사유에 `returned_to_start`가 기록된다.
- `--controller hyb2m-direct-v2`는 일반 주행과 삼거리 진입·이탈의 차선 추종에 학습된 direct_v2를 사용한다. 삼거리 방향 결정, 제자리 회전, 표지판 정지, 출발점 복귀 조건은 hyb2m과 같다.
- 삼거리 진입·합류와 중앙 사거리의 모든 좌우회전은 기본으로 표준 회전점에서 90도 제자리회전 한 번을 사용한다. `--merge-pivot-90`은 예전 명령과의 호환용이다. `--west-early-pivot`은 서쪽 안길 좌회전의 회전 위치만 앞당긴다. 외곽 도로의 일반 코너는 CNN으로 주행한다.
- `--south-demo-route`는 남쪽 우회전 진입 → 중앙 우회전 → 동쪽 좌회전 합류 → 외곽 주행을 유지한다. 일반판과 같은 결정 위치에서 먼저 실제 표를 판정한다. 남쪽 진입과 동쪽 합류에서 표가 부족하면 예정 방향의 시연용 표를 최대 3표까지 필요한 만큼 더한다(`demo_votes`). 실제 결정이 코스와 충돌하면 `demo_override`로 기록한다. 실제 표, 보충 표와 원래 결정은 `summary.json`의 `decisions`에서 확인한다. `--first-south-entry`는 별도의 첫 남쪽 강제 진입 옵션이다.
- 첫 중앙 적신호는 일반판과 같은 지도 조건과 빨강·횡단보도 2프레임 확인을 사용한다. 확인되면 4초 뒤 1초 정지하고, 그 전에 중앙 회전 결정에 도달하면 그 시점에 정지한다. 횡단보도 접근 지점까지 확인이 없으면 시연용 1초 정지를 한 번 실행한다. 접근 지점을 놓친 경우 중앙 결정에서 보충한다. 실제 신호와 대체 정지는 한 일정을 공유하며 `script.fired[].spec.source`에 각각 `vision` 또는 `demo_fallback`이 남는다.
- 결정 원인은 `summary.json`의 `decisions`에서 `arrow_evidence`(표 수와 채택·기각 사유), `source`(최종 결정 주체), `pivot_xy`(회전점)를 확인한다. 개별 표는 `vision.jsonl`과 `steps.jsonl`에서 같은 프레임 번호로 추적한다.
- A5b 비교 주행은 `./drive.sh --controller hyb2m --direction ccw`로 실행한다. v4 할당기는 방향 앞에 `--cnn-mixer v4`를 추가한다. 각 실행의 `manifest.json`에 `lane_model`, `lane_model_sha256`, `cnn_mixer`가 기록된다.
- 손으로 시험: `./send.sh slow`, `./send.sh normal`, `./send.sh resume --reason red_light`
- `--vision-model none`: 모델 없이 프레임 전달만 시험한다.
