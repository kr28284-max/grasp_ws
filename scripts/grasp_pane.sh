#!/usr/bin/env bash
# Prepare each command and wait for the operator to press Enter.
readonly PANE="${1:-}"
if [[ ! "$PANE" =~ ^[1-8]$ ]]; then
    echo 'Usage: grasp_pane.sh <1-8>' >&2
    exit 2
fi

case "$PANE" in
    1)
        title='1. TURTLEBOT HARDWARE'
        hint='먼저 실행하고 controller 활성화를 기다리세요.'
        command="ssh -tt \"${TURTLEBOT_SSH_TARGET:-jd@192.168.50.97}\" \"bash -ic 'export ROS_DOMAIN_ID=4; ros2 launch turtlebot3_manipulation_bringup hardware.launch.py use_fake_hardware:=false start_rviz:=false'\""
        ;;
    2)
        title='2. TURTLEBOT MOVEIT'
        hint='1번 준비 후 실행하세요.'
        command='source /opt/ros/humble/setup.bash && source /home/user/turtlebot3_ws/install/setup.bash && export ROS_DOMAIN_ID=4 && ros2 launch turtlebot3_manipulation_moveit_config move_group.launch.py use_sim:=false'
        ;;
    3)
        title='3. REALSENSE + VISION'
        hint='카메라 연결을 확인한 후 실행하세요.'
        command='source /opt/ros/humble/setup.bash && source /home/user/grasp_ws/install/setup.bash && export ROS_DOMAIN_ID=4 && ros2 launch grasp_vision grasp_vision.launch.py'
        ;;
    4)
        title='4. GRASP CONTROL'
        hint='로봇 주변을 비운 후 실행하세요. 시작할 때 인식 자세로 움직일 수 있습니다.'
        command='source /opt/ros/humble/setup.bash && source /home/user/grasp_ws/install/setup.bash && export ROS_DOMAIN_ID=4 && ros2 launch grasp_control grasp_control.launch.py fallback_backend:=ur5'
        ;;
    5)
        title='5. UR5 SIMULATION'
        hint="Gazebo, MoveIt, executor 준비를 확인하세요. 실행 모드: ${GRASP_UR5_EXECUTION_ENABLED:-false}"
        command="source /usr/share/gazebo/setup.sh && export GAZEBO_MODEL_DATABASE_URI='' && export GAZEBO_MODEL_PATH=\"\${GAZEBO_MODEL_PATH:+\$GAZEBO_MODEL_PATH:}/home/user/ur5_sim_ws/install/robotiq_description/share\" && export GAZEBO_PLUGIN_PATH=\"\${GAZEBO_PLUGIN_PATH:+\$GAZEBO_PLUGIN_PATH:}/home/user/ur5_sim_ws/install/ros2_linkattacher/lib:/home/user/ur5_sim_ws/local_deps/opt/ros/humble/lib\" && export LD_LIBRARY_PATH=\"\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}/home/user/ur5_sim_ws/install/ros2_linkattacher/lib:/home/user/ur5_sim_ws/local_deps/opt/ros/humble/lib\" && source /opt/ros/humble/setup.bash && export AMENT_PREFIX_PATH=\"/home/user/ur5_sim_ws/local_deps/opt/ros/humble:\${AMENT_PREFIX_PATH:-}\" && source /home/user/grasp_ws/install/setup.bash && source /home/user/ur5_sim_ws/install/local_setup.bash && export ROS_DOMAIN_ID=44 && ros2 launch ur5_grasp ur5_grasp.launch.py object_class:=duplo gui:=true execution_enabled:=${GRASP_UR5_EXECUTION_ENABLED:-false}"
        ;;
    6)
        title='6. DOMAIN BRIDGE'
        hint='5번 준비 후 실행하세요. domain 4 ↔ 44.'
        command='source /opt/ros/humble/setup.bash && source /home/user/grasp_ws/install/setup.bash && source /home/user/ur5_sim_ws/install/local_setup.bash && export GRASP_PHYSICAL_DOMAIN_ID=4 GRASP_SIMULATION_DOMAIN_ID=44 && ros2 run ur5_grasp domain_bridge_node'
        ;;
    7)
        title='7. UR5 RESULT MONITOR'
        hint='domain 4의 반환 결과를 표시합니다.'
        command='source /opt/ros/humble/setup.bash && source /home/user/grasp_ws/install/setup.bash && export ROS_DOMAIN_ID=4 && ros2 topic echo /grasp/ur5/result'
        ;;
    8)
        title='8. EXPERIMENT LOGGER'
        hint='실행 후 메뉴 1번에서 조건을 설정하고, 4번 패널에서 1을 눌러 시작하세요.'
        command='source /opt/ros/humble/setup.bash && source /home/user/grasp_ws/install/setup.bash && export ROS_DOMAIN_ID=4 && ros2 run grasp_control experiment_logger_node --ros-args --params-file /home/user/grasp_ws/src/grasp_control/config/experiment_logger.yaml'
        ;;
esac

printf '\033]0;%s\007\n\033[1;36m[%s]\033[0m\n%s\n' "$title" "$title" "$hint"
printf '\033[1;33m명령은 아직 실행되지 않았습니다. 준비되면 Enter를 누르세요.\033[0m\n\n'
if [[ "${GRASP_PANE_DRY_RUN:-0}" == 1 ]]; then
    printf '%s\n' "$command"
    exit 0
fi
if ! IFS= read -er -i "$command" -p 'Enter 실행 > ' selected_command; then
    exec bash -i
fi
if [[ -n "${selected_command//[[:space:]]/}" ]]; then
    eval "$selected_command"
fi
printf '\n[%s] 명령이 종료되었습니다. 일반 셸로 전환합니다.\n' "$title"
exec bash -i
