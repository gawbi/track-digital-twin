# track-digital-twin

Isaac Sim 디지털 트윈에서 학습한 카메라 자율주행 모델을 라즈베리파이 실차에 올리고, 시연까지 간 수업 프로젝트입니다.

Raspberry Pi 5와 전방 단안 카메라(OV5647)를 단 4륜 차량이 田자 트랙에서 표지를 읽고 출발 구역으로 돌아옵니다.
바퀴 엔코더와 IMU는 없습니다. 차선 주행 CNN은 실습 트랙을 그대로 옮긴 NVIDIA Isaac Sim 디지털 트윈에서
학습했습니다. Isaac Sim은 5.1로 개발했고 2026-11-14부터 6.2를 씁니다. 실차에서는 이 CNN에 영상 지도 정합,
교차로 판단, 표지 인식을 붙여 달렸습니다.

![실제 트랙에서 차량이 교차로를 지나 외곽도로를 도는 모습](docs/real-car.gif)

실차 주행 영상(4배속으로 줄인 그림)입니다. 원본 영상 두 개는 [Releases](../../releases/tag/real-car-videos)에 있습니다.

![12월 4일 마지막 시연의 차량 추정 경로. 동쪽에서 출발해 남쪽 삼거리, 중앙 사거리, 동쪽 합류를 거쳐 외곽도로로 복귀한다.](automobile/records/final-demo.png)

그림은 12월 4일 12시 08분 실차 로그에서 복원한 차량 자신의 위치 추정치입니다. 이 주행은 3,922프레임에서
출발점 복귀 조건으로 종료됐습니다. 독립 측정 장비로 얻은 지상 궤적은 없습니다.
[이 주행의 결정과 종료 기록](automobile/records/field/20261204/drive_hyb2m-direct-v2_20261204_120832/run.json)

## 결과

이 저장소가 묻는 것은 하나입니다. 시뮬레이터에서 잘 달리는 모델이 왜 실차에서는 못 달리고, 그 차이를 어떻게 메우는가.

| | Isaac Sim | 실제 트랙 (Pi 5, 2026-10-31) |
|---|---|---|
| 합성 데이터만으로 학습한 모델 A | 바깥 경로 10/10 두 바퀴 완주 | 커브 4곳 모두 이탈 |
| 같은 모델, 가혹 조건 (밝기, 반사, 모터 차이) | 0/5 (1m 안에 이탈) | - |

가상에서 10/10이던 모델이 실차에서 0이 된 것이 출발점입니다. 1부는 Isaac Sim 안에서 그 간극을 하나씩 찾아
측정하고 고친 기록이고, 2부는 그 CNN을 실차 주행 시스템에 넣어 시연까지 간 기록입니다.

반사와 가혹 조건을 넣어 합성 데이터만으로 다시 학습한 A5b는 실제 커브 사진에서 곡률 0.64를 냈습니다.
기존 A는 0.35, 사람 운전은 0.60입니다. 최종 차량의 차선 모델 `direct_v2`는 이 A5b 가중치에서 출발했습니다.

실차 주행 기록은 116개 세션이 [automobile/records/field](automobile/records/field)에 있습니다. 차선 모델별로 세면 다음과 같습니다.

| 차선 모델 | 기간 | 주행 기록 | 출발점 복귀로 종료 | 사람이 중간에 멈춤 |
|---|---|---|---|---|
| A5b (제어기 `hyb2m`) | 11월 14일~12월 1일 | 67 | 5 | 48 |
| direct_v2 (A5b에서 DAgger 미세조정) | 11월 25일~12월 4일 | 42 | 11 | 24 |

A5b의 67개 가운데 표에 없는 14개는 바퀴를 돌리지 않은 시험 3개, 오류로 끝난 3개, 종료 사유가 남지 않은 8개입니다. direct_v2의 나머지 7개는 보드 버튼으로 멈춘 3개, SSH 연결이 끊겨 끝난 1개, 종료 사유가 남지 않은 3개입니다. 116개 가운데 두 줄 어디에도 들지 않은 7개는 제어기 정보가 남지 않은 기록입니다. 두 모델 모두 지도 정합과 교차로 판단을 함께 쓴
주행이라 CNN만의 성적은 아닙니다. 중간에 멈춘 주행이 실패인지 시험을 끊은 것인지는 기록만으로 가릴 수 없습니다.
세션별 종료 사유는 [주행 목록](automobile/records/field/runs.csv)에 있습니다. 실차 주행 시스템과 기록은 원철님이 만들었습니다.

## 누가 무엇을 했나

루트의 코드와 문서는 gawbi가 썼습니다. Isaac Sim 디지털 트윈, 합성 데이터 수집, 차선 CNN(A, B, C, A5b, A6c)의
학습과 평가, CNN 단독 실차 실행기, 원철님 시뮬레이터에서 우리 모델을 채점하는 도구가 여기에 들어 있습니다.

`automobile/`은 원철님(Edwin29)이 작성했습니다. 최종 시연에 쓴 실차 주행 시스템, bench 시뮬레이터, DAgger
미세조정, 실차 기록이 여기에 있습니다. `automobile/lab`에는 다른 팀원 코드의 스냅샷도 들어 있습니다.

`automobile/`은 [Edwin29/AutoMobile](https://github.com/Edwin29/AutoMobile) main(`d21e4f8`, 2026-12-11)을
커밋 이력째 옮겼고 내용은 고치지 않았습니다. 원 커밋은 해시와 작성자가 그대로 남아 있어 `git log d21e4f8`로 볼 수
있고, 원문 README는 [automobile/README.md](automobile/README.md)입니다. 원 저장소가 갱신되면 다음 명령으로 받습니다.

```bash
git fetch https://github.com/Edwin29/AutoMobile.git main
git merge -X subtree=automobile/ FETCH_HEAD
```

## 안 된 것과 재지 못한 것

- 맨 위 경로 그림은 차량이 스스로 추정한 위치입니다. 독립 측정 장비로 얻은 지상 궤적은 없습니다.
- Isaac Sim 가혹 조건 전체는 아직 통과하지 못합니다. A, A5, A5b, C5b는 0/5이고 C5는 1/5입니다.
- 아래 결과 표에서 A5와 C5는 실차 시험을 하지 않았습니다. A5b와 C5b의 CNN 단독 실차 시험은 표에 "다음 실차 시험"으로
  남아 있고 결과가 없습니다.
- 실제 데이터의 test 분할(어두운 조명 1세션)은 아직 쓰지 않았습니다.
- 실차 B는 한 바퀴 주행을 반사 구간에서 실패했고, C는 좁은 도로와 반사 구간에서 이탈했습니다.

2부 쪽의 측정 한계는 [증거 해석 기준](automobile/lab/docs/EVIDENCE_AND_LIMITS.md)에 따로 정리돼 있습니다.

## 전체 흐름

```mermaid
flowchart LR
    subgraph ROOT["1부 루트: Isaac Sim (gawbi)"]
        S["디지털 트윈<br/>교사 주행 + 무작위화"] --> L["차선 CNN<br/>A5b, A6c"]
    end
    subgraph AM["2부 automobile/ (원철님)"]
        B["lab/bench 시뮬레이터<br/>실차 기반 카메라, 차량 교란"] --> D["DAgger 미세조정<br/>direct_v2"]
        D --> V["vehicle/ 실차 주행기<br/>CNN + 지도 + 교차로 + 표지"]
        V --> REC["records/<br/>실차 기록"]
    end
    L -->|"A5b 가중치에서 출발"| D
    B -->|"교란 범위 → camera_fx, --disturb"| S
    L -.->|"tools/bench_gate.py 채점"| B
```

1. Isaac Sim 합성 데이터만으로 차선 CNN A5b를 학습했습니다.
2. 실차 기록으로 맞춘 bench 시뮬레이터에서 A5b를 출발점으로 DAgger 미세조정해 direct_v2를 만들고,
   지도 위치추정, 교차로 판단, 표지 판단과 묶어 12월 4일 시연을 했습니다.
3. bench의 실차 기반 카메라와 차량 교란 범위는 다시 Isaac Sim 학습 무작위화([dtwin/camera_fx.py](dtwin/camera_fx.py),
   `--disturb`)에 들어갔습니다.

## 1부. Isaac Sim에서 차선 CNN 학습

코드는 루트에 있습니다. 실습 트랙을 Isaac Sim 안에 그대로 만들고, 가상 트랙에서 카메라 영상만 보고 운전하는
CNN을 학습해 같은 ONNX 파일을 Pi 실차에서 돌립니다.

### 파이프라인

```mermaid
flowchart LR
    T["실측 트랙<br/>줄자, 원근 보정 사진"] --> S["Isaac Sim 6.2<br/>디지털 트윈"]
    S -->|"교사 주행 + 무작위화<br/>(조명, 반사, 카메라, 모터)"| SD["합성 데이터"]
    SD --> A["A: 합성만"]
    R["실차 키보드 주행<br/>세션 단위 고정 분할"] --> B["B: 실제만"]
    A -->|"실제 데이터로 미세조정"| C["C: 합성 → 실제"]
    R --> C
    A & B & C -->|"ONNX 1MB"| P["Raspberry Pi 5<br/>카메라 → CNN → 모터 50Hz"]
```

모든 모델은 같은 행동 규약(`normalized_linear_angular_v1`, 전진과 회전 두 값)을 쓰기 때문에,
모델 파일만 바꾸면 시뮬레이터와 실차에서 똑같이 실행됩니다. Pi는 Isaac Sim 없이 1MB짜리 ONNX와
카메라, 모터 코드만 돌립니다. 촬영에서 모터까지 지연은 p50 34–38ms입니다.

### Gap 진단과 대응

| Gap | 증거 | 대응 | 상태 |
|---|---|---|---|
| 외관: 조명 반사와 밝기 | 실제 데이터를 쓴 B와 C가 매트에 조명이 비치는 구간에서 이탈(C는 좁은 도로에서도). 모델 A는 가혹 조건 0/5 | 낮고 먼 광원(창문, 먼 조명) + 반짝이는 매트 + 밝기 0.5–1.6배 + 잡음을 학습 무작위화에 추가 (`--harsh`) | 진행 중. v5 적용: 합성만으로 실제 커브 곡률이 0.35에서 0.64로. 가혹 조건 전체는 아직 0/5 (아래 분해) |
| 구동: 속도 습관 | A는 항상 최대 전진(0.97–0.99)을 내서 실차에서 B의 약 2배 속도 | 가상 교사의 최고 속도를 사람 운전 수준(55%)으로 (`--teacher-speed-scale`) | 완료. v5 전진 오차가 0.52에서 0.38로 |
| 구동: 스키드 회전 | PhysX 강체 바퀴는 전진하면서 도는 회전을 명령의 3–9%만 재현(제자리 회전은 약 40%) | 실측 회전 효율 η≈0.43을 넣은 운동학 스키드 모델로 구동 | 완료 |
| 형상: 트랙 치수 | 줄자 실측에서 동쪽 바깥 도로만 24cm (도면 26cm) | 도면 재생성, 나머지 좌표는 그대로 | 완료 |
| 카메라: 렌즈와 각도 | 팀 체커보드 보정의 5계수 왜곡이 가장자리에서 역변환 불가 | 단조 2계수로 재적합, 실측 높이 7cm와 기울기 23°, 좌우 무작위화 | 완료 |
| 평가: 지표의 함정 | 세 모델의 전체 조향 오차는 비슷(0.17)한데 실차 결과는 다름. 회전 값만 보면 셋 다 사람의 절반이지만, 차가 그리는 곡률(회전÷전진)로 보면 B와 C는 사람과 비슷하고 A만 0.35로 덜 꺾음 (아래 그래프) | 직선과 커브 분리, 곡률 지표(`by_label`). 커브 오차로 회차를 고르면 덜 학습된 1회차가 뽑혀(A5) 합성 검증 기준으로 재학습 | 완료. 도구를 만들어 A5b에 적용 |
| 하드웨어: Pi 발열과 전원 | 다른 프로세스가 CPU를 쓰는 동안(84–86°C) 모터 시작 직후 Pi가 4번 꺼짐 | 출발 전 온도와 부하 확인, 전압과 온도 1초 기록 | 완료. 운영 규칙으로 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/curve_steering_dark.png">
  <img alt="실제 커브 사진에서 모델이 그리는 곡률(회전÷전진): A 0.35, B 0.78, C 0.57, A5 0.77, C5 1.17, A5b 0.64, C5b 0.78. 사람 운전 정답 0.60" src="docs/images/curve_steering_light.png">
</picture>

실제 검증 세션(반시계방향 2,966장 중 커브 581장)에서 모델이 커브에서 그리는 곡률입니다. 차가 그리는 길은
회전 값 하나가 아니라 회전÷전진으로 정해집니다. B와 C는 커브에서 속도를 줄이며 꺾어 사람과 비슷한 곡률을
그리고, 합성만으로 배운 A는 0.35로 덜 꺾습니다. A가 실차 커브에서 직진 이탈한 것과 맞습니다.
반사와 가혹 합성으로 다시 학습한 A5b는 0.64로 이 간극이 거의 사라졌습니다. 처음에는 회전 값만 비교해서
"세 모델 모두 절반만 꺾는다"고 잘못 판단했고, 그 뒤 곡률 지표로 바로잡았습니다.

#### 가상 카메라 장면

기존 학습 장면(v4b)입니다.

![깨끗한 합성 장면](docs/images/sim_clean.jpg)

반사와 가혹 무작위화(v5, `--harsh`)를 넣은 장면입니다. 도로에 비친 광원, 번들거리는 매트, 어둡거나 밝은 노출이 들어갑니다.

![반사가 있는 합성 장면](docs/images/sim_harsh.jpg)

차량 카메라는 바닥에서 7cm 높이에서 23° 아래를 봅니다. 그래서 천장 조명의 반사는 카메라에 들어오지 않고,
낮고 먼 광원의 반사만 도로 위에 보입니다. 처음에는 천장 조명을 넣었다가 반사가 보이지 않아,
광원 위치를 이렇게 바꿨습니다.

### 실차 A/B/C 결과 (2026-10-31)

| 모델 | 학습 데이터 | 실제 검증 조향 오차 (전체 / 직선 / 커브) | 커브 곡률 (정답 0.60) | Isaac Sim 가혹 조건 | 실차 |
|---|---|---|---|---|---|
| A `lane-v4b` | 합성만 | 0.177 / 0.123 / 0.399 | 0.35 | 0/5 | 커브 4곳 모두 직진 이탈 |
| B `lane-real-B` | 실제만 (6,393장) | 0.176 / 0.128 / 0.374 | 0.78 | - | 직선 20초와 큰길 커브 40초 이탈 0, 한 바퀴는 반사 구간에서 실패 |
| C `lane-real-C` | 합성으로 학습한 뒤 실제로 미세조정 | 0.172 / 0.113 / 0.414 | 0.57 | - | 큰길 커브 성공(A는 실패), 좁은 도로와 반사 구간 이탈 |
| A5 `lane-v5` | 반사, 가혹 합성(v5), 커브 오차로 1회차 선택 | 0.204 / 0.173 / 0.331 | 0.77 | 0/5 | 미시험 |
| C5 `lane-real-C5` | A5를 실제로 미세조정 | 0.263 / 0.252 / 0.310 | 1.17 (과함) | 1/5 (90초 이탈 0) | 미시험 |
| A5b `lane-v5b` | 반사, 가혹 합성(v5), 합성 검증으로 선택 | 0.204 / 0.161 / 0.384 | **0.64** | 0/5 (일반 두 바퀴 9/10) | 다음 실차 시험 |
| C5b `lane-real-C5b` | A5b를 실제로 미세조정 | 0.181 / 0.132 / 0.380 | 0.78 | 0/5 | 다음 실차 시험 |

A5는 커브 오차로 회차를 고르다 덜 학습된 1회차가 선택되어 직선이 나빠졌습니다. 같은 v5 데이터로 합성 검증
기준 회차를 고른 A5b는 합성 데이터만으로 실제 커브 곡률 0.64(기존 A 0.35, 사람 0.60)를 내고, Isaac Sim 일반
조건 두 바퀴 9/10입니다. 가혹 조건은 아직 통과하지 못합니다.

#### 가혹 조건 분해: 무엇이 카메라 정책을 무너뜨리나

위치 정답을 쓰는 교사는 가혹 조건에서도 5/5로 달립니다. 그래서 하나씩만 켜서 A5b를 다시 평가했습니다(`--stress-parts`, 2026-10-31).

| 켠 조건 | 지연 3프레임 | 밝기, 잡음 | 좌우 모터 1.6배 차이 | 반사 | 카메라 ±8° | 회전 효율 0.30, 모터 시정수 0.195초 | 모터 차이 뺀 5개 동시 |
|---|---|---|---|---|---|---|---|
| A5b 통과 | 5/5 | 4/5 | 4/5 | 3/5 | 3/5 | 1/5 | 0/5 |

실패는 거의 모두 출발 후 0.7–1.0m, 즉 첫 커브에서 일어납니다. 가장 많이 실패한 조건은 회전 효율을 학습 범위(0.33–0.55,
실측 0.43)보다 낮은 0.30으로 내리고 모터 시정수를 0.195초(기본 0.08초)로 늘린 경우입니다. 사진 한 장만 보는 정책은
차가 덜 돈다는 것을 알 수 없습니다. 다만 같은 조건을 11월 15일 Isaac Sim 6.2에서 다시 잰 기록에는 A5b가 5회 중 3회
통과로 적혀 있습니다([검증 기록](docs/validation.md)). 두 기록은 시뮬레이터 버전(5.1과 6.2)과 통과 기준(이탈 없이
3m 이상 주행, 이탈 없는 완주)이 달라 그대로 비교할 수 없고, 어느 쪽 때문에 달라졌는지는 확인하지 못했습니다. 실차와 직접 관련된 반사와 카메라
각도도 각각 5회 중 2회를 실패시킵니다.

실제 데이터는 세션 단위로 고정 분할했습니다. train 3세션, validation 반시계 1세션, test 어두운 조명 1세션입니다.
test는 최종 1회만 쓰기로 했고 아직 쓰지 않았습니다. 자세한 수치는 [검증 기록](docs/validation.md)에 있습니다.

## 2부. 실차 주행 시스템과 시연

코드는 `automobile/`에 있습니다. 일반 코너에서는 주행 CNN이 영상으로 곡률과 속도를 정합니다. 삼거리에서는 같은
표지도 어느 방향에서 접근했는지에 따라 의미가 달라지므로, 카메라에서 읽은 방향표를 지도상 가능한 출구와
대조합니다. 바퀴 엔코더와 IMU 없이 영상 정합과 실제로 보낸 모터 명령으로 차량의 자세를 추정합니다.

최종 차량의 차선 모델 `direct_v2`는 1부의 A5b 가중치에서 출발해 bench 시뮬레이터에서 DAgger로 다시 학습한
모델입니다. 출력은 1부의 [전진, 회전] 대신 [평균 출력, 곡률]입니다.

### 차량에서 어떤 판단을 하는가

1. 차선 추종. `direct_v2`가 영상 하단을 보고 평균 출력과 곡률을 제안합니다. 모터 할당기는 바퀴가 움직이기
   시작하는 최소 출력과 좌우 회전 효율을 고려해 PWM으로 변환합니다.
   [주행 모델과 출력 변환](automobile/vehicle/bench/controllers_mission.py)
2. 표지와 신호. 별도 프로세스에서 YOLO11n을 실행합니다. 화살표는 촬영한 프레임의 진입로에 귀속합니다.
   일반판에서 유효한 방향은 최소 3표, 65% 이상이 필요합니다. 적신호는 중앙 사거리 접근 여부와 횡단보도 검출을
   함께 확인합니다. [비전 처리](automobile/vehicle/bench/vision.py),
   [교차로 판단](automobile/vehicle/drive_v4/junction_policy.py)
3. 교차로 회전과 복귀. 회전 지점까지 접근한 뒤 양쪽 바퀴를 반대로 돌려 목표 방향에 맞춥니다. 외곽 합류 뒤에는
   차선 추종을 재개하고, 출발 구역, 누적 이동량, 진행 방향, 위치 신뢰도가 맞으면 정지합니다.
   [회전 상태 전이](automobile/vehicle/bench/controllers_junction.py),
   [복귀 판정](automobile/vehicle/bench/return_stop.py)

일반판은 유효한 표지와 해당 도로의 기본 규칙으로 경로를 결정합니다. 시연판은 남쪽 진입, 중앙 정지와 우회전,
동쪽 좌회전 합류, 외곽 복귀 순서의 코스를 유지합니다. 표가 부족하면 시연 방향을 보충하고 충돌하면 코스를 우선합니다.
중앙 정지에는 지도 기반 보완이 있으며, 최종 시연판의 경적은 동쪽 합류 후 지정 위치에서 한 번 작동합니다.
[두 버전의 실행 방법](automobile/vehicle/README.md)

### 검증 자료 읽기

- 학습과 폐루프 평가. DAgger로 학생 모델이 직접 방문한 상태에 교사 출력을 추가했습니다. 선정 모델은 개발용
  4차량 × 양방향에서 8회 모두 차체 경계 침범 없이 완주했고, 가장 작은 여유는 1.67cm였습니다. 적용 조건과 별도
  평가 결과는 [학습 보고서](automobile/lab/cnn_finetune/results/DAGGER_REPORT.md)에 있습니다.
- 실차 재생. 12월 4일 오전 두 주행에서 경적 표지와 점선은 각각 최소 0.399초, 0.533초 어긋났습니다. 변경 후 두
  주행에는 각각 약 1초의 경적 출력 명령이 기록됐습니다. [재현 코드와 수치](automobile/experiments/2026-12-04-horn/)
- 실차 종료 기록. 수동 종료, 부분 기록, 무구동 시험도 함께 보존했습니다. 세션별 종료 사유와 표본 수는
  [주행 목록](automobile/records/field/runs.csv)에서 확인할 수 있습니다.

연구의 출처와 측정 한계는 [연구 이력](automobile/lab/docs/RESEARCH_HISTORY.md)과
[증거 해석 기준](automobile/lab/docs/EVIDENCE_AND_LIMITS.md)에 정리돼 있습니다.

## 빠른 시작

### 1부: Isaac Sim 학습과 CNN 단독 실차 시험

```bash
# Isaac Sim (Ubuntu, RTX GPU) — 설치는 docs/rtx_ubuntu.md
export ISAAC_PY="$HOME/isaacsim62_env/bin/python"   # 6.2 (5.1은 현재 드라이버에서 시작 직후 종료)
"$ISAAC_PY" run_sim.py --check
python3 run_batch.py --python "$ISAAC_PY" --mode collect --count 30 --harsh \
    --teacher-speed-scale 0.55 --output outputs/train-v5          # 반사, 가혹 무작위화 수집

# 학습 (별도 venv, Isaac의 torch를 건드리지 않음)
python train_policy.py outputs/train-v5 --real-manifest outputs/real/manifest-1031.json \
    --train-on synthetic --select-on real --select-metric turning --output models/lane-v5
python evaluate_lane_offline.py --split validation --real-manifest outputs/real/manifest-1031.json \
    models/lane-v5/policy.onnx                                     # 직선, 커브 분리 점수

# CNN 단독 실차 시험 (모델: Release models-2026-11-15, 절차는 PI_TEST_PROMPT.md)
wget https://github.com/gawbi/track-digital-twin/releases/download/models-2026-11-15/pi_models_2026-11-15.zip && unzip pi_models_2026-11-15.zip && cp -r pi_models_2026-11-15/models pi_models_2026-11-15/configs .
.venv-pi/bin/python run_vehicle.py --policy models/lane-real-C5b/policy.onnx --motors gpio \
    --flip180 --calibration configs/real_car.json --speed-scale 0.5 --duration 180
```

### 2부: 실차 주행기

```bash
cd automobile/vehicle

# 데스크탑 검사: 모터, 카메라 연결 없이 실행 (Python 3.11, NumPy, SciPy, OpenCV)
python -m unittest discover -s bench -t . -p 'test*.py'

# Pi 실행 (Raspberry Pi OS의 Picamera2, gpiozero, OpenCV, NCNN, 절차는 automobile/vehicle/README.md)
.venv/bin/python -m bench.prepare_outer_routes                    # 최초 1회: 양방향 경로 사전 계산
./drive.sh --probe-dir ../hardware/straight30 --direction cw      # 일반판 (반시계는 ccw)
./run_demo_course.sh --drive --probe-dir ../hardware/straight30   # 지정 코스 시연판
```

## 저장소 구성

루트에는 1부가 있습니다.

- [dtwin](dtwin/), `run_sim.py`, `train_policy.py`, `run_vehicle.py` 등: Isaac Sim 디지털 트윈, 합성 데이터 수집, 차선 CNN(A, B, C, A5b, A6c) 학습과 평가, CNN 단독 실차 실행기
- [docs](docs/), [configs](configs/), [tests](tests/), [tools](tools/): 루트 부분의 문서, 차량과 카메라 설정, 테스트, 도구

`automobile/`에는 2부가 있습니다.

- [automobile/vehicle](automobile/vehicle/): 최종 Pi 주행 프로그램, 차선 주행 ONNX 모델, 표지와 신호 NCNN 모델, 지도와 회전 계획, 일반판과 시연판 실행기, 회귀 테스트
- [automobile/hardware](automobile/hardware/): 실차에서 사용한 모터 드라이버와 직진, 회전 시험, 카메라 보정 계수, 촬영과 왜곡 보정 도구
- [automobile/lab](automobile/lab/): 개발에 사용한 bench 시뮬레이터, 교사 주행기, CNN 학습과 평가 코드, 체크포인트, 시드별 결과 및 초기 주행기
- [automobile/experiments](automobile/experiments/): 실차 적용 과정의 코너, 삼거리, 표지, 경적 실험. 조건별 수치, 재생 입력과 비교 결과
- [automobile/records](automobile/records/): 116개 주행, 무구동 세션의 공개용 기록. 프레임별 추정 자세, 바퀴 출력, 검출, 이벤트 및 종료 조건

## 문서

1부 문서입니다.

- [검증 기록](docs/validation.md): RTX 실행, 폐루프 평가, Pi 지연, 실차 A/B/C 결과
- [실차 계획과 구현 상태](docs/real_vehicle_plan.md): 실제 데이터 분리와 미세조정, 실차 추론/제어 분리, Pi 측정
- [Ubuntu, RTX 실행 안내](docs/rtx_ubuntu.md): 설치부터 교사 주행, 수집, 학습, 평가까지
- [현장 체크리스트](docs/field_session.md): 카메라와 바퀴 실측, 운동 보정, 주행 녹화, Pi 측정
- [미션 규칙](docs/mission_rules.md): 표지판별 행동과 무시 표, 분홍선 이전 실행, 감점 규칙
- [미션 제어](docs/autonomy.md): 검출, 추적, 거리 추정, 교차로 제어
- [트랙 도면](docs/track.md): 치수와 출처, 좌표계, 대상 차량
- [차량과 카메라 설정](configs/rtx.json): 실측값과 추정값의 출처, 무작위화 범위
- [관문 2: 원철님 시뮬레이터 평가](tools/bench_gate.py): 우리 모델을 원철님 시뮬레이터(`automobile/lab`) 98조건에서 단독과 하이브리드로 채점
- [시작 프롬프트](START_HERE_PROMPT.md), [인계 프롬프트](RTX_HANDOFF_PROMPT.md): 새 RTX 노트북에서 코딩 에이전트로 clone부터 이어서 진행
- [실차 시험 프롬프트](PI_TEST_PROMPT.md): 다른 코딩 에이전트가 Pi에서 C5b, A5b, C를 같은 조건으로 실차 비교하고 결과를 정리

2부 문서입니다.

- [AutoMobile 원문 README](automobile/README.md): 원철님 저장소의 원래 소개. 2부의 출처
- [실차 주행기 실행](automobile/vehicle/README.md): 일반판과 시연판 실행, 데스크탑 검사
- [DAgger 학습 보고서](automobile/lab/cnn_finetune/results/DAGGER_REPORT.md): direct_v2 학습과 선정 과정, 평가 조건
- [연구 이력](automobile/lab/docs/RESEARCH_HISTORY.md), [증거와 한계](automobile/lab/docs/EVIDENCE_AND_LIMITS.md): 원철님 쪽 개발 과정과 결과 해석 기준

## 공개 범위

루트 부분에는 원본 녹음, 사람이 나온 사진, 실제 주행 영상과 사진, 교재 코드, 학습 데이터를 넣지 않습니다.
실차용 학습 모델(ONNX)은 저장소 안이 아니라 Release로 공개합니다. 최신은 [`models-2026-11-15`](https://github.com/gawbi/track-digital-twin/releases/tag/models-2026-11-15)(A6c, A5b)이고, 이전 A/B/C와 C5b는 [`models-2026-11-01`](https://github.com/gawbi/track-digital-twin/releases/tag/models-2026-11-01)에 있습니다.
README의 장면 이미지는 모두 Isaac Sim 합성 이미지입니다. 그래프는 평가 로그의 요약 수치이고
(`tools/make_sim2real_figures.py`), 맨 위의 경로 그림은 실차 로그에서 그린 위치 추정치입니다.

`automobile/`은 원철님이 공개한 저장소를 그대로 옮긴 것이므로 공개 범위도 원 저장소의 결정을 따릅니다.
실차 주행 기록과 학습한 모델, 체크포인트가 들어 있습니다. 원 저장소와 마찬가지로 일괄 라이선스는 없으며,
팀원 코드와 외부 모델의 이용 조건은 각 원출처를 따릅니다.
