# 실차 주행기

이 디렉터리의 실행 코드와 모델은 최종 시연판 스냅샷을 기반으로 한다. 반납 전 Pi 백업과 Git 배포 아카이브를 비교해 일반판의 추적 파일 132개, 시연판의 133개가 각각 동일함을 확인했다. 당시 실행 디렉터리 자체를 받으려면 [일반판 태그](https://github.com/Edwin29/AutoMobile/tree/pi-general-final) 또는 [시연판 태그](https://github.com/Edwin29/AutoMobile/tree/pi-demo-final)를 사용한다. 이 디렉터리에는 저장소 상대 경로로 실행할 수 있는 시연용 셸 스크립트도 포함한다.

### 데스크탑 검사

Python 3.11 환경에 NumPy, SciPy, OpenCV를 설치하고 다음 명령을 실행한다. 테스트는 모터나 카메라 연결 없이 수행한다.

```sh
cd vehicle
python -m unittest discover -s bench -t . -p 'test*.py'
```

### Pi 실행

원래 차량은 Raspberry Pi OS의 Picamera2, gpiozero, OpenCV와 NCNN Python 런타임을 사용했다. 실행기는 이 디렉터리의 `.venv/bin/python`을 사용하며, 모터 출력은 [차량용 probe.py](../hardware/straight30/probe.py)에 위임한다. GPIO 배선과 카메라 방향은 이 차량 기준이다. 원래 배포에서는 모터 모듈이 `/home/pi/straight30`에 있었다.

```sh
cd vehicle
# Pi에서 최초 1회 수행할 양방향 경로 사전 계산
.venv/bin/python -m bench.prepare_outer_routes

# 일반판. 출발 방향은 마지막 인자로 지정한다.
./drive.sh --probe-dir ../hardware/straight30 --direction cw
./drive.sh --probe-dir ../hardware/straight30 --direction ccw

# 지정 코스 시연판
./run_demo_course.sh --drive --probe-dir ../hardware/straight30
```

트랙 형상과 차량 제원이 달라지면 지도 좌표, 회전 위치, 경적 위치, 출발 구역도 함께 달라진다. 시연판은 같은 지도에서 조향과 90도 회전기를 공유하면서 지정 코스의 투표·정지·경적 조건을 추가한다. 모터 구동 없이 현장 카메라 입력과 결정만 확인하는 진입점은 `./run_mission.sh --direction cw --controller hyb2m-direct-v2 --vision --no-horn`이다.
