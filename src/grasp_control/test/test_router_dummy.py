"""Integration test for the router's OpenMANIPULATOR NO branch."""

import math
import os
from io import StringIO
import threading
import time

import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from grasp_interfaces.msg import GraspCandidate, GraspExecutionResult
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from grasp_control.grasp_router_node import GraspRouterNode
from grasp_control.rb3_dummy_executor_node import Rb3DummyExecutorNode


def wait_for(predicate, timeout=3.0):
    """Wait until a ROS callback updates the expected test state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def ros_graph(tmp_path):
    os.environ['ROS_LOG_DIR'] = str(tmp_path)
    rclpy.init()
    router = GraspRouterNode()
    dummy = Rb3DummyExecutorNode()
    probe = Node('grasp_router_test_probe')
    executor = MultiThreadedExecutor(num_threads=3)
    for node in (router, dummy, probe):
        executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    yield router, dummy, probe
    executor.shutdown()
    spin_thread.join(timeout=1.0)
    for node in (probe, dummy, router):
        node.destroy_node()
    rclpy.shutdown()


def test_infeasible_openmanipulator_result_routes_to_dummy(ros_graph):
    router, _dummy, probe = ros_graph
    prepare_messages = []
    execute_messages = []
    dummy_results = []
    dummy_candidates = []
    probe.create_subscription(
        Bool,
        '/grasp/openmanipulator/prepare',
        prepare_messages.append,
        10,
    )
    probe.create_subscription(
        PoseStamped,
        '/grasp/openmanipulator/execute',
        execute_messages.append,
        10,
    )
    probe.create_subscription(
        GraspExecutionResult,
        '/grasp/rb3_dummy/result',
        dummy_results.append,
        10,
    )
    probe.create_subscription(
        GraspCandidate,
        '/grasp/rb3_dummy/candidate',
        dummy_candidates.append,
        10,
    )
    trigger_pub = probe.create_publisher(
        Bool, '/grasp/execute_trigger', 10
    )
    ready_pub = probe.create_publisher(
        Bool, '/grasp/openmanipulator/ready', 10
    )
    candidate_pub = probe.create_publisher(
        PoseStamped, '/grasp/base/desired_grasp_pose', 10
    )
    object_pub = probe.create_publisher(
        PoseStamped, '/grasp/base/object_pose', 10
    )
    result_pub = probe.create_publisher(
        GraspExecutionResult, '/grasp/openmanipulator/result', 10
    )

    time.sleep(0.2)
    trigger_pub.publish(Bool(data=True))
    assert wait_for(lambda: len(prepare_messages) == 1)

    ready_pub.publish(Bool(data=True))
    assert wait_for(lambda: router.state == router.WAITING_POSE)

    desired_pose = PoseStamped()
    desired_pose.header.frame_id = 'base_link'
    desired_pose.pose.orientation.w = 1.0
    object_pose = PoseStamped()
    object_pose.header.frame_id = 'base_link'
    object_pose.pose.position.x = 0.25
    object_pose.pose.orientation.w = 1.0
    object_pub.publish(object_pose)
    assert wait_for(lambda: router.latest_object_pose is not None)
    candidate_pub.publish(desired_pose)
    assert wait_for(lambda: len(execute_messages) == 1)

    result = GraspExecutionResult()
    result.robot_name = 'openmanipulator_x'
    result.feasible = False
    result.executed = False
    result.success = False
    result.desired_pose = desired_pose
    result.orientation_residual_rad = 0.5
    result.message = 'test infeasible pose'
    result_pub.publish(result)

    assert wait_for(lambda: len(dummy_results) == 1)
    assert wait_for(lambda: len(dummy_candidates) == 1)
    assert dummy_candidates[
        0
    ].object_pose.pose.position.x == pytest.approx(0.25)
    assert dummy_candidates[0].grasp_pose.header.frame_id == 'base_link'
    assert dummy_results[0].robot_name == 'rb3_730_dummy'
    assert not dummy_results[0].executed
    assert wait_for(lambda: router.state == router.IDLE)


def test_manual_control_triggers_are_forwarded(ros_graph):
    router, _dummy, probe = ros_graph
    opened = []
    homed = []
    paused = []
    probe.create_subscription(
        Bool, '/grasp/openmanipulator/open_gripper', opened.append, 10
    )
    probe.create_subscription(
        Bool, '/grasp/openmanipulator/home', homed.append, 10
    )
    probe.create_subscription(
        Bool, '/grasp/openmanipulator/pause', paused.append, 10
    )

    time.sleep(0.2)
    router.open_gripper_cb(Bool(data=True))
    router.home_trigger_cb(Bool(data=True))
    router.pause_trigger_cb(Bool(data=True))

    assert wait_for(lambda: len(opened) == 1)
    assert wait_for(lambda: len(homed) == 1)
    assert wait_for(lambda: len(paused) == 1)
    assert opened[0].data and homed[0].data and paused[0].data
    assert router.state == router.IDLE


def test_failed_ur5_reset_blocks_recognition(ros_graph):
    router, _dummy, probe = ros_graph
    prepare_messages = []
    probe.create_subscription(
        Bool,
        '/grasp/openmanipulator/prepare',
        prepare_messages.append,
        10,
    )
    time.sleep(0.2)

    router.state = router.RESETTING
    router.ur5_reset_done_cb(Bool(data=False))

    assert router.state == router.IDLE
    assert not prepare_messages


def test_ur5_backend_resets_before_recognition(ros_graph):
    router, _dummy, probe = ros_graph
    reset_requests = []
    prepare_messages = []
    probe.create_subscription(
        Bool, '/grasp/ur5/reset', reset_requests.append, 10
    )
    probe.create_subscription(
        Bool,
        '/grasp/openmanipulator/prepare',
        prepare_messages.append,
        10,
    )
    reset_done_pub = probe.create_publisher(
        Bool, '/grasp/ur5/reset_done', 10
    )
    time.sleep(0.2)
    router.fallback_backend = 'ur5'

    router.trigger_cb(Bool(data=True))

    assert wait_for(lambda: len(reset_requests) == 1)
    assert router.state == router.RESETTING
    assert not prepare_messages
    reset_done_pub.publish(Bool(data=True))
    assert wait_for(lambda: len(prepare_messages) == 1)
    assert router.state == router.PREPARING


def test_infeasible_result_can_route_to_ur5_without_dummy(ros_graph):
    router, _dummy, probe = ros_graph
    ur5_candidates = []
    probe.create_subscription(
        GraspCandidate,
        '/grasp/ur5/candidate',
        ur5_candidates.append,
        10,
    )
    time.sleep(0.2)

    candidate = GraspCandidate()
    candidate.object_class = 'duplo'
    candidate.object_pose.header.frame_id = 'base_link'
    candidate.object_pose.pose.orientation.w = 1.0
    candidate.grasp_pose.header.frame_id = 'base_link'
    candidate.grasp_pose.pose.orientation.w = 1.0
    router.fallback_backend = 'ur5'
    router.active_candidate = candidate
    router.state = router.EXECUTING_OMX

    result = GraspExecutionResult()
    result.feasible = False
    result.orientation_residual_rad = 0.5
    result.message = 'test infeasible pose'
    router.openmanipulator_result_cb(result)

    assert wait_for(lambda: len(ur5_candidates) == 1)
    assert ur5_candidates[0].object_class == 'duplo'
    assert router.state == router.ROUTED_UR5

    ur5_result = GraspExecutionResult()
    ur5_result.feasible = True
    ur5_result.message = 'candidate selected'
    router.ur5_result_cb(ur5_result)
    assert router.state == router.IDLE


def test_ungraspable_object_yaw_routes_directly_to_ur5(ros_graph):
    router, _dummy, probe = ros_graph
    openmanipulator_requests = []
    ur5_candidates = []
    probe.create_subscription(
        PoseStamped,
        '/grasp/openmanipulator/execute',
        openmanipulator_requests.append,
        10,
    )
    probe.create_subscription(
        GraspCandidate,
        '/grasp/ur5/candidate',
        ur5_candidates.append,
        10,
    )
    time.sleep(0.2)

    router.fallback_backend = 'ur5'
    router.current_class = 'duplo_blue'
    router.state = router.WAITING_POSE
    object_pose = PoseStamped()
    object_pose.header.stamp.sec = 21
    object_pose.pose.position.x = 0.25
    yaw = math.radians(60.0)
    object_pose.pose.orientation.z = math.sin(yaw / 2.0)
    object_pose.pose.orientation.w = math.cos(yaw / 2.0)
    grasp_pose = PoseStamped()
    grasp_pose.header.stamp.sec = 21
    grasp_pose.pose.orientation.w = 1.0

    router.object_pose_cb(object_pose)
    router.candidate_cb(grasp_pose)

    assert wait_for(lambda: len(ur5_candidates) == 1)
    assert router.state == router.ROUTED_UR5
    assert not openmanipulator_requests
    assert ur5_candidates[0].object_class == 'duplo_blue'


def test_graspable_object_yaw_keeps_openmanipulator_path(ros_graph):
    router, _dummy, probe = ros_graph
    openmanipulator_requests = []
    ur5_candidates = []
    probe.create_subscription(
        PoseStamped,
        '/grasp/openmanipulator/execute',
        openmanipulator_requests.append,
        10,
    )
    probe.create_subscription(
        GraspCandidate,
        '/grasp/ur5/candidate',
        ur5_candidates.append,
        10,
    )
    time.sleep(0.2)

    router.fallback_backend = 'ur5'
    router.current_class = 'duplo'
    router.state = router.WAITING_POSE
    object_pose = PoseStamped()
    object_pose.header.stamp.sec = 22
    object_pose.pose.position.x = 0.25
    yaw = math.radians(20.0)
    object_pose.pose.orientation.z = math.sin(yaw / 2.0)
    object_pose.pose.orientation.w = math.cos(yaw / 2.0)
    grasp_pose = PoseStamped()
    grasp_pose.header.stamp.sec = 22
    grasp_pose.pose.orientation.w = 1.0

    router.object_pose_cb(object_pose)
    router.candidate_cb(grasp_pose)

    assert wait_for(lambda: len(openmanipulator_requests) == 1)
    assert router.state == router.EXECUTING_OMX
    assert not ur5_candidates


@pytest.mark.parametrize(
    ('object_yaw_deg', 'bearing_deg', 'expected_deg'),
    [(60.0, 0.0, 60.0), (170.0, 0.0, 10.0), (-80.0, 20.0, 80.0)],
)
def test_direct_yaw_error_has_half_turn_symmetry(
    object_yaw_deg, bearing_deg, expected_deg
):
    error = GraspRouterNode._symmetric_yaw_error(
        math.radians(object_yaw_deg), math.radians(bearing_deg)
    )
    assert math.degrees(error) == pytest.approx(expected_deg)


def test_candidate_rejects_timestamp_mismatched_object_pose(ros_graph):
    router, _dummy, _probe = ros_graph
    object_pose = PoseStamped()
    object_pose.header.stamp.sec = 1
    object_pose.pose.orientation.w = 1.0
    grasp_pose = PoseStamped()
    grasp_pose.header.stamp.sec = 2
    grasp_pose.pose.orientation.w = 1.0

    router.object_pose_cb(object_pose)
    router.state = router.WAITING_POSE
    router.candidate_cb(grasp_pose)

    assert router.state == router.WAITING_POSE
    assert router.active_candidate is None
    assert router.pending_grasp_pose is grasp_pose


def test_candidate_waits_for_delayed_matching_object_pose(ros_graph):
    router, _dummy, probe = ros_graph
    execute_messages = []
    probe.create_subscription(
        PoseStamped,
        '/grasp/openmanipulator/execute',
        execute_messages.append,
        10,
    )
    time.sleep(0.2)

    grasp_pose = PoseStamped()
    grasp_pose.header.stamp.sec = 12
    grasp_pose.header.stamp.nanosec = 34
    grasp_pose.pose.orientation.w = 1.0
    object_pose = PoseStamped()
    object_pose.header.stamp.sec = 12
    object_pose.header.stamp.nanosec = 34
    object_pose.pose.position.x = 0.23
    object_pose.pose.orientation.w = 1.0

    router.state = router.WAITING_POSE
    router.candidate_cb(grasp_pose)
    assert router.state == router.WAITING_POSE
    assert router.pending_grasp_pose is grasp_pose

    router.object_pose_cb(object_pose)

    assert wait_for(lambda: len(execute_messages) == 1)
    assert router.state == router.EXECUTING_OMX
    assert router.pending_grasp_pose is None
    actual_x = router.active_candidate.object_pose.pose.position.x
    assert actual_x == pytest.approx(0.23)


def test_stable_pose_timeout_holds_recognition_without_home(ros_graph):
    router, _dummy, probe = ros_graph
    home_messages = []
    probe.create_subscription(
        Bool, '/grasp/openmanipulator/home', home_messages.append, 10
    )
    time.sleep(0.2)

    with router.lock:
        router.state = router.WAITING_POSE
        router.waiting_since = time.monotonic() - 2.0
        router.candidate_timeout = 1.0
    router.timeout_cb()

    time.sleep(0.1)
    assert router.state == router.IDLE
    assert not home_messages


def test_keyboard_menu_lists_manual_controls():
    terminal = StringIO()

    GraspRouterNode.write_keyboard_menu(terminal)

    menu = terminal.getvalue()
    assert 'o : Open the gripper only' in menu
    assert '0 : Cancel the current action and move HOME' in menu
    assert 'p : Pause at the current position' in menu
