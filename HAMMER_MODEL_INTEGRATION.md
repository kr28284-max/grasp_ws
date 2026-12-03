# YOLOv8s-seg 통합 모델 적용 기록

## 적용 상태

- 새 모델은 기존 모델을 덮어쓰지 않고 별도 경로에 추가했다.
- ROS 2 소스, 설정, launch, 제어 및 시뮬레이션 코드는 변경하지 않았다.
- 빌드, 모델 로딩, OpenVINO compile, ROS 실행 및 실측 검증은 수행하지 않았다.
- 새 모델은 `duplo_blue`와 `hammer`를 함께 포함한 2-class segmentation 모델이다.

## 모델 경로

기존 모델(보존):

```text
/home/user/grasp_ws/weights/best.pt
/home/user/grasp_ws/weights/best_openvino_model/
```

새 통합 모델:

```text
/home/user/grasp_ws/weights/hammer_finetune_best.pt
/home/user/grasp_ws/weights/hammer_finetune_openvino_model/
  best.xml
  best.bin
  metadata.yaml
```

새 OpenVINO 모델 메타데이터:

- task: `segment`
- image size: `640 x 640`
- batch: `1`
- class 0: `duplo_blue`
- class 1: `hammer`
- export Ultralytics: `8.4.225`
- export OpenVINO: `2026.5.0`

현재 실행 환경에서 확인된 버전은 Ultralytics `8.4.208`, OpenVINO `2026.4.1`이다. 새 모델이 더 최신 OpenVINO에서 export되었으므로 실제 load/compile 호환성은 아래 실측 실행으로 확인해야 한다.

## 파일 무결성

```text
8e1308fbbeadccea49c120a74dcbd05a3af1982df5fec8a25ebff3adca7538d4  hammer_finetune_best.pt
c34db3d1331b127ccc9a73c0545868f0edb8d49a8ad6b911addc824f34589691  hammer_finetune_openvino_model/best.xml
41e5465a6a0630d56c82269e9fd0392ceb37563b4a8481cfbd9eff0f9750c269  hammer_finetune_openvino_model/best.bin
5d6cba7c0f38667caeeff2800ab8d88efbd7f3f03389325db48759fcab364435  hammer_finetune_openvino_model/metadata.yaml
```

## 새 모델 실행

기존 `build`/`install` 경로를 그대로 사용한다. 모델 파일만 추가했으므로 이 변경 자체에는 재빌드가 필요 없다.

```bash
cd /home/user/grasp_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=4
ros2 launch grasp_vision grasp_vision.launch.py \
  model_path:=/home/user/grasp_ws/weights/hammer_finetune_openvino_model
```

## 기존 모델로 원복 실행

파일 복사나 설정 변경 없이 launch 인자만 기존 경로로 되돌린다.

```bash
cd /home/user/grasp_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=4
ros2 launch grasp_vision grasp_vision.launch.py \
  model_path:=/home/user/grasp_ws/weights/best_openvino_model
```

## 사용자 실측 검증 항목

1. 시작 로그에서 새 OpenVINO 모델 경로가 로드되고 예외가 없는지 확인한다.
2. Duplo 단독 장면에서 class가 `duplo_blue`로 유지되는지 확인한다.
3. Hammer 단독 장면에서 손잡이와 머리를 포함한 mask가 안정적으로 생성되는지 확인한다.
4. 두 물체가 함께 보일 때 class별 detection/mask가 바뀌거나 합쳐지지 않는지 확인한다.
5. Hammer의 방향, 거리, 조명, 가림을 바꿔 confidence와 mask 누락을 확인한다.
6. `/grasp/target_class`, `/grasp/target_cloud_filtered`, `/grasp/object_pose`, `/grasp/target_grasp_pose`가 선택한 물체와 일치하는지 확인한다.
7. RViz의 point cloud와 pose marker가 실제 물체 위에 정렬되는지 확인한다.
8. 기존 모델과 새 모델을 같은 배치에서 번갈아 실행해 Duplo 성능 저하와 Hammer 개선 여부를 비교한다.

필요하면 다음 명령으로 주요 출력을 한 번씩 확인한다.

```bash
ros2 topic echo /grasp/target_class --once
ros2 topic echo /grasp/object_pose --once
ros2 topic echo /grasp/target_grasp_pose --once
```

## 판정 상태

모델 자산 배치 완료. 새 모델의 런타임 호환성, 인식 성능 및 grasp 연계는 사용자 실측 검증 대기 상태다.
