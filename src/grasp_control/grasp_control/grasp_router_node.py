"""Route a grasp to OpenMANIPULATOR-X, UR5, or the RB3 dummy adapter."""

import math
import json
import threading
import time
import uuid
from collections import deque

import rclpy
from geometry_msgs.msg import PoseStamped
from grasp_interfaces.msg import GraspCandidate, GraspExecutionResult
from rclpy.node import Node
from std_msgs.msg import Bool, String


class GraspRouterNode(Node):
    """Coordinate preparation, feasibility routing, and fallback handling."""

    IDLE = 'IDLE'
    RESETTING = 'RESETTING'
    PREPARING = 'PREPARING'
    WAITING_POSE = 'WAITING_POSE'
    EXECUTING_OMX = 'EXECUTING_OPENMANIPULATOR'
    ROUTED_DUMMY = 'ROUTED_RB3_DUMMY'
    ROUTED_UR5 = 'ROUTED_UR5'

    def __init__(self) -> None:
        super().__init__('grasp_router_node')
        self.declare_parameter('candidate_timeout_sec', 10.0)
        self.declare_parameter('candidate_pair_timeout_sec', 1.0)
        self.declare_parameter('reset_timeout_sec', 120.0)
        self.declare_parameter('enable_keyboard_menu', False)
        self.declare_parameter('fallback_backend', 'rb3_dummy')
        self.declare_parameter('enable_direct_yaw_fallback', True)
        self.declare_parameter('direct_yaw_max_error_deg', 30.0)
        self.declare_parameter(
            'direct_yaw_object_classes', ['duplo', 'hammer']
        )
        self.declare_parameter('arm_base_xy_m', [-0.080, 0.0])
        self.candidate_timeout = float(
            self.get_parameter('candidate_timeout_sec').value
        )
        self.candidate_pair_timeout = float(
            self.get_parameter('candidate_pair_timeout_sec').value
        )
        self.reset_timeout = float(
            self.get_parameter('reset_timeout_sec').value
        )
        self.enable_keyboard_menu = bool(
            self.get_parameter('enable_keyboard_menu').value
        )
        self.fallback_backend = str(
            self.get_parameter('fallback_backend').value
        ).strip().lower()
        if self.fallback_backend not in ('rb3_dummy', 'ur5'):
            raise ValueError(
                'fallback_backend must be either rb3_dummy or ur5'
            )
        self.enable_direct_yaw_fallback = bool(
            self.get_parameter('enable_direct_yaw_fallback').value
        )
        self.direct_yaw_max_error = math.radians(float(
            self.get_parameter('direct_yaw_max_error_deg').value
        ))
        self.direct_yaw_object_classes = {
            str(name).strip().lower()
            for name in self.get_parameter(
                'direct_yaw_object_classes'
            ).value
        }
        arm_base_xy = list(self.get_parameter('arm_base_xy_m').value)
        if not 0.0 <= self.direct_yaw_max_error <= math.pi / 2.0:
            raise ValueError(
                'direct_yaw_max_error_deg must be between 0 and 90'
            )
        if len(arm_base_xy) != 2:
            raise ValueError('arm_base_xy_m must contain exactly two values')
        self.arm_base_xy = (float(arm_base_xy[0]), float(arm_base_xy[1]))
        self.lock = threading.Lock()
        self.state = self.IDLE
        self.waiting_since = 0.0
        self.reset_since = 0.0
        self.latest_object_pose = None
        self.object_pose_history = deque(maxlen=30)
        self.pending_grasp_pose = None
        self.pending_grasp_since = 0.0
        self.current_class = ''
        self.active_candidate = None
        self.experiment_id = None

        self.create_subscription(
            Bool, '/grasp/execute_trigger', self.trigger_cb, 10
        )
        self.create_subscription(
            Bool, '/grasp/open_gripper_trigger', self.open_gripper_cb, 10
        )
        self.create_subscription(
            Bool, '/grasp/home_trigger', self.home_trigger_cb, 10
        )
        self.create_subscription(
            Bool, '/grasp/pause_trigger', self.pause_trigger_cb, 10
        )
        self.create_subscription(
            Bool,
            '/grasp/openmanipulator/ready',
            self.openmanipulator_ready_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            '/grasp/base/desired_grasp_pose',
            self.candidate_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            '/grasp/base/object_pose',
            self.object_pose_cb,
            10,
        )
        self.create_subscription(
            String, '/grasp/target_class', self.class_cb, 10
        )
        self.create_subscription(
            GraspExecutionResult,
            '/grasp/openmanipulator/result',
            self.openmanipulator_result_cb,
            10,
        )
        self.create_subscription(
            GraspExecutionResult,
            '/grasp/rb3_dummy/result',
            self.dummy_result_cb,
            10,
        )
        self.create_subscription(
            GraspExecutionResult,
            '/grasp/ur5/result',
            self.ur5_result_cb,
            10,
        )
        self.create_subscription(
            Bool, '/grasp/ur5/reset_done', self.ur5_reset_done_cb, 10
        )

        self.prepare_pub = self.create_publisher(
            Bool, '/grasp/openmanipulator/prepare', 10
        )
        self.openmanipulator_execute_pub = self.create_publisher(
            PoseStamped, '/grasp/openmanipulator/execute', 10
        )
        self.dummy_execute_pub = self.create_publisher(
            PoseStamped, '/grasp/rb3_dummy/execute', 10
        )
        self.dummy_candidate_pub = self.create_publisher(
            GraspCandidate, '/grasp/rb3_dummy/candidate', 10
        )
        self.ur5_candidate_pub = self.create_publisher(
            GraspCandidate, '/grasp/ur5/candidate', 10
        )
        self.ur5_reset_pub = self.create_publisher(
            Bool, '/grasp/ur5/reset', 10
        )
        self.home_pub = self.create_publisher(
            Bool, '/grasp/openmanipulator/home', 10
        )
        self.open_gripper_pub = self.create_publisher(
            Bool, '/grasp/openmanipulator/open_gripper', 10
        )
        self.pause_pub = self.create_publisher(
            Bool, '/grasp/openmanipulator/pause', 10
        )
        self.status_pub = self.create_publisher(
            String, '/grasp/router_status', 10
        )
        self.experiment_pub = self.create_publisher(
            String, '/grasp/experiment/event', 10
        )
        self.timeout_timer = self.create_timer(0.1, self.timeout_cb)
        self.publish_status('IDLE: Waiting for execute trigger')
        if self.enable_keyboard_menu:
            self.keyboard_thread = threading.Thread(
                target=self.keyboard_loop,
                name='grasp-keyboard-menu',
                daemon=True,
            )
            self.keyboard_thread.start()

    @staticmethod
    def write_keyboard_menu(terminal) -> None:
        terminal.write(
            '\n=== Grasp keyboard menu ===\n'
            '1 : Start the complete grasp sequence\n'
            'o : Open the gripper only\n'
            '0 : Cancel the current action and move HOME\n'
            'p : Pause at the current position\n'
            's : Show the current router state\n'
            'h : Show this menu again\n'
            'Ctrl+C : Stop all launched grasp nodes\n'
        )

    def keyboard_loop(self) -> None:
        try:
            with open(
                '/dev/tty', 'r', encoding='utf-8', buffering=1
            ) as tty_input, open(
                '/dev/tty', 'w', encoding='utf-8', buffering=1
            ) as tty_output:
                self.write_keyboard_menu(tty_output)
                while rclpy.ok():
                    tty_output.write('grasp> ')
                    command = tty_input.readline()
                    if not command:
                        return
                    command = command.strip().lower()
                    if command == '1':
                        tty_output.write(
                            'Grasp trigger requested from keyboard.\n'
                        )
                        self.trigger_cb(Bool(data=True))
                    elif command == 'o':
                        tty_output.write('Gripper OPEN requested.\n')
                        self.open_gripper_cb(Bool(data=True))
                    elif command == '0':
                        tty_output.write('Immediate HOME requested.\n')
                        self.home_trigger_cb(Bool(data=True))
                    elif command == 'p':
                        tty_output.write('Pause requested.\n')
                        self.pause_trigger_cb(Bool(data=True))
                    elif command == 's':
                        with self.lock:
                            state = self.state
                        tty_output.write(f'Current router state: {state}\n')
                    elif command == 'h':
                        self.write_keyboard_menu(tty_output)
                    elif command:
                        tty_output.write(
                            f'Unknown command: {command!r}. '
                            'Enter h to show the menu.\n'
                        )
        except OSError as exc:
            self.get_logger().warn(
                'Keyboard menu disabled because /dev/tty is unavailable: '
                f'{exc}'
            )

    def publish_status(self, text: str) -> None:
        self.status_pub.publish(String(data=text))
        self.get_logger().info(f'[ROUTER] {text}')

    @staticmethod
    def _pose_data(msg):
        p, q = msg.pose.position, msg.pose.orientation
        return {'frame': msg.header.frame_id, 'stamp_sec': msg.header.stamp.sec,
                'stamp_nanosec': msg.header.stamp.nanosec,
                'x': p.x, 'y': p.y, 'z': p.z,
                'qx': q.x, 'qy': q.y, 'qz': q.z, 'qw': q.w}

    def _experiment_event(self, kind, **fields):
        if self.experiment_id is None:
            return
        try:
            self.experiment_pub.publish(String(data=json.dumps(
                {'id': self.experiment_id, 'kind': kind, **fields},
                allow_nan=False)))
        except Exception as exc:
            self.get_logger().error(f'Experiment event unavailable: {exc}')

    def _finish_experiment(self, result, stage='', reason=''):
        self._experiment_event('finish', result=result, stage=stage, reason=reason)
        self.experiment_id = None

    def _candidate_matches(self, msg):
        return (self.active_candidate is not None
                and msg.header.stamp.sec == self.active_candidate.header.stamp.sec
                and msg.header.stamp.nanosec == self.active_candidate.header.stamp.nanosec)

    def trigger_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        with self.lock:
            if self.state != self.IDLE:
                self.get_logger().warn(
                    f'Router is {self.state}; execute trigger ignored.'
                )
                return
            reset_ur5 = self.fallback_backend == 'ur5'
            self.state = self.RESETTING if reset_ur5 else self.PREPARING
            if reset_ur5:
                self.reset_since = time.monotonic()
            self.pending_grasp_pose = None
            self.pending_grasp_since = 0.0
            self.active_candidate = None
            self.experiment_id = uuid.uuid4().hex
        self._experiment_event('start')
        if reset_ur5:
            self.publish_status('RESETTING: Requesting UR5 safe initial state')
            self.ur5_reset_pub.publish(Bool(data=True))
            return
        self.publish_status('PREPARING: Requesting RECOGNITION pose')
        self.prepare_pub.publish(Bool(data=True))

    def ur5_reset_done_cb(self, msg: Bool) -> None:
        with self.lock:
            if self.state != self.RESETTING:
                return
            if msg.data:
                self.state = self.PREPARING
            else:
                self.state = self.IDLE
        if not msg.data:
            self.publish_status(
                'ERROR: UR5 reset failed; recognition remains blocked'
            )
            self._finish_experiment('FAIL', 'RESET', 'UR5 reset failed')
            return
        self._experiment_event('reset_done')
        self.publish_status(
            'PREPARING: UR5 reset complete; requesting RECOGNITION pose'
        )
        self.prepare_pub.publish(Bool(data=True))

    def open_gripper_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        self.publish_status('COMMAND: Requesting gripper OPEN')
        self.open_gripper_pub.publish(Bool(data=True))

    def home_trigger_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        with self.lock:
            self.state = self.IDLE
            self.pending_grasp_pose = None
            self.pending_grasp_since = 0.0
        self.publish_status(
            'COMMAND: Cancelling current action and going HOME'
        )
        self._finish_experiment('CANCELLED', reason='HOME requested')
        self.home_pub.publish(Bool(data=True))

    def pause_trigger_cb(self, msg: Bool) -> None:
        if not msg.data:
            return
        with self.lock:
            self.state = self.IDLE
            self.pending_grasp_pose = None
            self.pending_grasp_since = 0.0
        self.publish_status('COMMAND: Pausing at the current position')
        self._finish_experiment('CANCELLED', reason='Pause requested')
        self.pause_pub.publish(Bool(data=True))

    def openmanipulator_ready_cb(self, msg: Bool) -> None:
        with self.lock:
            if self.state != self.PREPARING:
                return
            if not msg.data:
                self.state = self.IDLE
                failed = True
            else:
                self.state = self.WAITING_POSE
                self.waiting_since = time.monotonic()
                self.pending_grasp_pose = None
                self.pending_grasp_since = 0.0
                failed = False
        if failed:
            self.publish_status(
                'ERROR: OpenMANIPULATOR-X could not enter RECOGNITION pose'
            )
            self._finish_experiment('FAIL', 'RECOGNITION', 'Recognition pose failed')
        else:
            self._experiment_event('recognition_ready')
            self.publish_status(
                'WAITING_POSE: Waiting for a fresh stable 6D grasp pose'
            )

    def candidate_cb(self, msg: PoseStamped) -> None:
        direct_route = None
        with self.lock:
            if self.state != self.WAITING_POSE:
                return
            object_pose = self._matching_object_pose(msg)
            if object_pose is None:
                self.pending_grasp_pose = msg
                self.pending_grasp_since = time.monotonic()
                self.get_logger().info(
                    'Desired grasp pose arrived before its timestamp-matched '
                    f'object pose; waiting up to '
                    f'{self.candidate_pair_timeout:.1f} s.'
                )
                return
            direct_route = self._activate_candidate_locked(msg, object_pose)
        if direct_route is None:
            self._publish_openmanipulator_candidate(msg)
        else:
            self._publish_direct_yaw_fallback(*direct_route)

    def _activate_candidate_locked(
        self, grasp_pose: PoseStamped, object_pose: PoseStamped
    ):
        """Pair one frame and return direct-fallback diagnostics if needed."""
        self.pending_grasp_pose = None
        self.pending_grasp_since = 0.0
        candidate = GraspCandidate()
        candidate.header = grasp_pose.header
        candidate.object_class = self.current_class
        candidate.object_pose = object_pose
        candidate.grasp_pose = grasp_pose
        self.active_candidate = candidate
        self._experiment_event('candidate', object_class=candidate.object_class,
                               object_pose=self._pose_data(object_pose),
                               grasp_pose=self._pose_data(grasp_pose))
        yaw_check = self._direct_yaw_fallback_check(candidate)
        if yaw_check is None:
            self.state = self.EXECUTING_OMX
            return None
        route_dummy = self.fallback_backend == 'rb3_dummy'
        self.state = self.ROUTED_DUMMY if route_dummy else self.ROUTED_UR5
        object_yaw, bearing, yaw_error = yaw_check
        return candidate, route_dummy, object_yaw, bearing, yaw_error

    @staticmethod
    def _quaternion_planar_x_yaw(orientation):
        """Return projected local-X yaw, or None when the axis is vertical."""
        x = float(orientation.x)
        y = float(orientation.y)
        z = float(orientation.z)
        w = float(orientation.w)
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-9:
            return None
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        axis_x = 1.0 - 2.0 * (y * y + z * z)
        axis_y = 2.0 * (x * y + z * w)
        if math.hypot(axis_x, axis_y) < 0.2:
            return None
        return math.atan2(axis_y, axis_x)

    @staticmethod
    def _symmetric_yaw_error(object_yaw: float, bearing: float) -> float:
        """Return an unsigned yaw error with 180-degree object symmetry."""
        delta = object_yaw - bearing
        return abs((delta + math.pi / 2.0) % math.pi - math.pi / 2.0)

    def _direct_yaw_fallback_check(self, candidate: GraspCandidate):
        if not self.enable_direct_yaw_fallback:
            return None
        class_name = candidate.object_class.strip().lower()
        if not any(
            configured in class_name
            for configured in self.direct_yaw_object_classes
        ):
            return None
        object_yaw = self._quaternion_planar_x_yaw(
            candidate.object_pose.pose.orientation
        )
        if object_yaw is None:
            return None
        position = candidate.object_pose.pose.position
        bearing = math.atan2(
            position.y - self.arm_base_xy[1],
            position.x - self.arm_base_xy[0],
        )
        yaw_error = self._symmetric_yaw_error(object_yaw, bearing)
        if yaw_error <= self.direct_yaw_max_error:
            return None
        return object_yaw, bearing, yaw_error

    def _publish_direct_yaw_fallback(
        self,
        candidate: GraspCandidate,
        route_dummy: bool,
        object_yaw: float,
        bearing: float,
        yaw_error: float,
    ) -> None:
        backend_label = (
            'RB3-730 dummy' if route_dummy else 'UR5e simulation'
        )
        self.publish_status(
            'DIRECT FALLBACK: Object yaw is outside the '
            'OpenMANIPULATOR-X graspable range; skipping tilt search '
            f'(object yaw={math.degrees(object_yaw):.1f} deg, '
            f'arm bearing={math.degrees(bearing):.1f} deg, '
            f'symmetric error={math.degrees(yaw_error):.1f} deg, '
            f'limit={math.degrees(self.direct_yaw_max_error):.1f} deg). '
            f'Routing to {backend_label}.'
        )
        self._experiment_event('route', backend='UR5' if not route_dummy else 'NONE',
                               reason='direct yaw fallback')
        if route_dummy:
            self.dummy_candidate_pub.publish(candidate)
            self.dummy_execute_pub.publish(candidate.grasp_pose)
        else:
            self.ur5_candidate_pub.publish(candidate)

    def _publish_openmanipulator_candidate(
        self, grasp_pose: PoseStamped
    ) -> None:
        self.publish_status(
            'CHECKING: Sending desired 6D pose to OpenMANIPULATOR-X'
        )
        self.openmanipulator_execute_pub.publish(grasp_pose)

    def object_pose_cb(self, msg: PoseStamped) -> None:
        matched_grasp = None
        direct_route = None
        with self.lock:
            self.latest_object_pose = msg
            self.object_pose_history.append(msg)
            if (
                self.state == self.WAITING_POSE
                and self.pending_grasp_pose is not None
                and self._stamps_match(self.pending_grasp_pose, msg)
            ):
                matched_grasp = self.pending_grasp_pose
                direct_route = self._activate_candidate_locked(
                    matched_grasp, msg
                )
        if matched_grasp is not None:
            self.get_logger().info(
                'Timestamp-matched object pose arrived; resuming the '
                'pending grasp candidate.'
            )
            if direct_route is None:
                self._publish_openmanipulator_candidate(matched_grasp)
            else:
                self._publish_direct_yaw_fallback(*direct_route)

    def class_cb(self, msg: String) -> None:
        with self.lock:
            self.current_class = msg.data.strip().lower()

    def _matching_object_pose(self, grasp_pose: PoseStamped):
        for object_pose in reversed(self.object_pose_history):
            if self._stamps_match(grasp_pose, object_pose):
                return object_pose
        return None

    @staticmethod
    def _stamps_match(first: PoseStamped, second: PoseStamped) -> bool:
        return (
            first.header.stamp.sec == second.header.stamp.sec
            and first.header.stamp.nanosec == second.header.stamp.nanosec
        )

    def openmanipulator_result_cb(
        self,
        msg: GraspExecutionResult,
    ) -> None:
        with self.lock:
            if self.state != self.EXECUTING_OMX:
                return
            if msg.feasible:
                self.state = self.IDLE
                route_dummy = False
            else:
                route_dummy = self.fallback_backend == 'rb3_dummy'
                self.state = (
                    self.ROUTED_DUMMY if route_dummy else self.ROUTED_UR5
                )

        residual_deg = msg.orientation_residual_rad * 180.0 / 3.141592653589793
        if self._candidate_matches(msg):
            self._experiment_event('omx_result', feasible=msg.feasible,
                               executed=msg.executed, success=msg.success,
                               reason=msg.message,
                               residual_deg=residual_deg if math.isfinite(residual_deg) else None,
                               command_pose=self._pose_data(msg.command_pose)
                               if msg.feasible and math.isfinite(residual_deg) else None)
        if not msg.feasible:
            backend_label = (
                'RB3-730 dummy' if route_dummy else 'UR5e simulation'
            )
            self.publish_status(
                'NO: OpenMANIPULATOR-X infeasible '
                f'({msg.message}; orientation residual='
                f'{residual_deg:.1f} deg). '
                f'Routing to {backend_label}.'
            )
            with self.lock:
                candidate = self.active_candidate
            if candidate is not None and route_dummy:
                self.dummy_candidate_pub.publish(candidate)
            elif candidate is not None:
                self.ur5_candidate_pub.publish(candidate)
                self._experiment_event('route', backend='UR5', reason=msg.message)
            if route_dummy:
                self.dummy_execute_pub.publish(msg.desired_pose)
            return

        if msg.success:
            self.publish_status('YES: OpenMANIPULATOR-X grasp succeeded')
            if self._candidate_matches(msg):
                self._finish_experiment('UNVERIFIED', reason='OMX motion completed; physical grasp unverified')
        else:
            self.publish_status(
                f'ERROR: OpenMANIPULATOR-X execution failed: {msg.message}'
            )
            if self._candidate_matches(msg):
                self._finish_experiment('FAIL', 'OMX_EXECUTION', msg.message)

    def dummy_result_cb(self, msg: GraspExecutionResult) -> None:
        with self.lock:
            if self.state != self.ROUTED_DUMMY:
                return
            self.state = self.IDLE
        if self._candidate_matches(msg):
            self._finish_experiment('UNVERIFIED', reason='RB3 dummy received request; no grasp executed')
        self.publish_status(
            'RB3_DUMMY: Desired 6D grasp pose received; '
            'no simulation or physical motion was executed.'
        )

    def ur5_result_cb(self, msg: GraspExecutionResult) -> None:
        """Finish a routed UR5 plan or execution without duplicate routing."""
        with self.lock:
            if self.state != self.ROUTED_UR5:
                return
            self.state = self.IDLE
        if self._candidate_matches(msg):
            self._experiment_event('ur5_result', feasible=msg.feasible,
                               executed=msg.executed, success=msg.success,
                               reason=msg.message,
                               command_pose=self._pose_data(msg.command_pose)
                               if msg.feasible else None)
        if self._candidate_matches(msg):
            self._finish_experiment(
                'SUCCESS' if msg.success and msg.executed else
                'UNVERIFIED' if msg.feasible and not msg.executed else 'FAIL',
                '' if msg.success else 'UR5_EXECUTION' if msg.executed else 'UR5_PLANNING',
                msg.message)
        if msg.success:
            self.publish_status(
                f'UR5: Grasp execution succeeded: {msg.message}'
            )
        elif msg.executed:
            self.publish_status(f'UR5: Grasp execution failed: {msg.message}')
        elif msg.feasible:
            self.publish_status(
                f'UR5: Feasible planning-only grasp selected: {msg.message}'
            )
        else:
            self.publish_status(f'UR5: No feasible grasp plan: {msg.message}')

    def timeout_cb(self) -> None:
        expired_pair = False
        with self.lock:
            now = time.monotonic()
            if self.state == self.RESETTING:
                if now - self.reset_since < self.reset_timeout:
                    return
                self.state = self.IDLE
                reset_timed_out = True
            else:
                reset_timed_out = False
            if reset_timed_out:
                timed_out = False
            elif self.state != self.WAITING_POSE:
                return
            elif (
                self.pending_grasp_pose is not None
                and now - self.pending_grasp_since
                >= self.candidate_pair_timeout
            ):
                self.pending_grasp_pose = None
                self.pending_grasp_since = 0.0
                expired_pair = True
            if reset_timed_out:
                pass
            elif now - self.waiting_since < self.candidate_timeout:
                timed_out = False
            else:
                self.state = self.IDLE
                timed_out = True
        if reset_timed_out:
            self.publish_status(
                'ERROR: UR5 reset timed out; recognition remains blocked'
            )
            self._finish_experiment('TIMEOUT', 'RESET', 'UR5 reset timed out')
            return
        if expired_pair:
            self.get_logger().warn(
                'Pending grasp pose expired without a timestamp-matched '
                'object pose; waiting for the next stable candidate.'
            )
        if not timed_out:
            return
        self.publish_status(
            'TIMEOUT: Stable grasp pose unavailable; holding RECOGNITION pose'
        )
        self._finish_experiment('TIMEOUT', 'POSE_ESTIMATION', 'Stable grasp pose unavailable')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspRouterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
