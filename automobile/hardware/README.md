# 실차 측정과 구동 도구

| 폴더 | 실물에서 맡았던 역할 |
|---|---|
| [straight30](straight30/) | Pi 주행기가 불러오는 모터 드라이버와 제한 시간 직진 시험 |
| [pivot_test](pivot_test/) | 좌·우 바퀴 출력을 분리하는 제자리 회전 시험 |
| [autodrive_calibration](autodrive_calibration/) | 640×480, 180도 회전 영상용 렌즈 보정 계수, 촬영 조건·결과와 왜곡 보정 프로그램 |
| [track_capture_v1](track_capture_v1/) | 트랙 및 표식 영상을 연속으로 수집하는 Pi 카메라 도구 |

보정 영상을 적용하려면 `python undistort.py INPUT.jpg OUTPUT.jpg`를 보정 폴더에서 실행한다. 주행기에 포함된 지도 정합용 보정과 이 별도 카메라 시험은 적용 대상과 파일 구성이 다르다.
