"""Append one correlated row per accepted router request."""

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


POSE_PREFIXES = ('Raw_Object', 'Raw_Grasp', 'Object', 'Grasp',
                 'OMX_Command', 'UR5_Object', 'UR5_Command')
POSE_FIELDS = ('Frame', 'X_m', 'Y_m', 'Z_m', 'Roll_deg', 'Pitch_deg',
               'Yaw_deg', 'Qx', 'Qy', 'Qz', 'Qw')
DETAIL_COLUMNS = (
    'Timestamp Trial_ID Expected_Object_Class Detected_Object_Class Scenario '
    'Reference_Roll_deg Reference_Pitch_deg Reference_Yaw_deg '
    'Detection_Success YOLO_Confidence_pct Point_Count Pose_Method '
    'Pose_Fallback_Reason Table_Height_m Table_Inlier_pct '
    'Dominant_Plane_Angle_deg Dominant_Plane_Inlier_pct Pose_Valid'
).split() + [f'{prefix}_{field}' for prefix in POSE_PREFIXES for field in POSE_FIELDS] + (
    'OMX_Planning_Success OMX_Residual_deg OMX_Residual_Limit_deg '
    'OMX_Selected_Tilt_deg OMX_Candidate_Count OMX_Feasible OMX_Decision_Reason '
    'OMX_PreGrasp_Success OMX_Pick_Success OMX_Gripper_Close_Success '
    'OMX_Lift_Success OMX_Physical_Success UR5_Reset_Success UR5_Routed '
    'UR5_Spawn_Success UR5_Planning_Success UR5_PreGrasp_Success '
    'UR5_Pick_Success UR5_Gripper_Close_Success UR5_Attach_Success '
    'UR5_Lift_Success UR5_Place_Success UR5_Execution_Mode UR5_Final_Success '
    'Reset_Time_s Recognition_Move_Time_s Detection_Time_s Pose_Wait_Time_s '
    'OMX_Planning_Time_s OMX_Execution_Time_s UR5_Spawn_Time_s '
    'UR5_Planning_Time_s UR5_Execution_Time_s Total_Time_s '
    'Backend Final_Result Failure_Stage Failure_Reason'
).split()

# One row remains one grasp attempt. Grouped cells are intended for reading
# in Excel; the detailed source CSV is backed up during the one-time migration.
COLUMNS = [
    'Timestamp', 'Trial_ID', 'Object', 'Scenario', 'Reference_RPY_deg',
    'Detection_Success', 'Pose_Valid', 'Object_XYZ_cm', 'Object_RPY_deg',
    'RPY_Error_deg', 'Backend', 'Total_Time_s', 'Final_Result',
]


def _number(value):
    if value in ('', None):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _group(values, scale=1.0):
    numbers = [_number(value) for value in values]
    return ' / '.join(
        f'{0.0 if round(number * scale, 2) == 0 else number * scale:.2f}'
        for number in numbers) \
        if all(number is not None for number in numbers) else ''


def _centisecond_timestamp(value):
    whole, separator, fraction = str(value or '').partition('.')
    return whole + separator + fraction[:2] if separator else whole


def compact_row(detail):
    reference = [_number(detail.get(f'Reference_{axis}_deg'))
                 for axis in ('Roll', 'Pitch', 'Yaw')]
    observed = [_number(detail.get(f'Object_{axis}_deg'))
                for axis in ('Roll', 'Pitch', 'Yaw')]
    error = [abs((actual - target + 180.0) % 360.0 - 180.0)
             for target, actual in zip(reference, observed)] \
        if all(value is not None for value in reference + observed) else []
    expected = str(detail.get('Expected_Object_Class') or '').strip()
    detected = str(detail.get('Detected_Object_Class') or '').strip()
    if detected and expected and detected.lower() != expected.lower():
        object_name = f'{expected} ({detected})'
    else:
        object_name = detected or expected
    elapsed = _number(detail.get('Total_Time_s'))
    return {
        'Timestamp': _centisecond_timestamp(detail.get('Timestamp', '')),
        'Trial_ID': detail.get('Trial_ID', ''),
        'Object': object_name,
        'Scenario': detail.get('Scenario', ''),
        'Reference_RPY_deg': _group(reference),
        'Detection_Success': detail.get('Detection_Success', ''),
        'Pose_Valid': detail.get('Pose_Valid', ''),
        'Object_XYZ_cm': _group(
            [detail.get(f'Object_{axis}_m') for axis in 'XYZ'], scale=100.0),
        'Object_RPY_deg': _group(observed),
        'RPY_Error_deg': _group(error),
        'Backend': detail.get('Backend', ''),
        'Total_Time_s': f'{elapsed:.2f}' if elapsed is not None else '',
        'Final_Result': detail.get('Final_Result', ''),
    }


def pose_columns(prefix, pose):
    if not pose or not pose.get('frame'):
        return {}
    x, y, z, w = (float(pose['q' + axis]) for axis in 'xyzw')
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm < 1e-9:
        angles = ('', '', '')
    else:
        x, y, z, w = (v / norm for v in (x, y, z, w))
        roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch = math.asin(max(-1.0, min(1.0, 2*(w*y-z*x))))
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        angles = tuple(math.degrees(v) for v in (roll, pitch, yaw))
    values = (pose['frame'], pose['x'], pose['y'], pose['z'], *angles,
              pose['qx'], pose['qy'], pose['qz'], pose['qw'])
    return {f'{prefix}_{field}': value for field, value in zip(POSE_FIELDS, values)}


class ExperimentLogger(Node):
    def __init__(self):
        super().__init__('experiment_logger_node')
        self.declare_parameter('csv_path', '/home/user/grasp_ws/results/grasp_experiment_results.csv')
        self.declare_parameter('columns', COLUMNS)
        self.declare_parameter('trial_timeout_sec', 240.0)
        self.path = Path(self.get_parameter('csv_path').value)
        self.columns = list(self.get_parameter('columns').value)
        if not self.columns or len(set(self.columns)) != len(self.columns) or any(
                column not in COLUMNS for column in self.columns):
            raise ValueError('Invalid experiment CSV columns')
        if 'Trial_ID' not in self.columns:
            raise ValueError('Trial_ID must be retained')
        self.timeout = float(self.get_parameter('trial_timeout_sec').value)
        self.file_lock = threading.RLock()
        self.next_id = self._next_id()
        self.active = None
        self.conditions = {'Expected_Object_Class': '', 'Scenario': '',
                           'Reference_Roll_deg': '', 'Reference_Pitch_deg': '',
                           'Reference_Yaw_deg': ''}
        self.create_subscription(String, '/grasp/experiment/event', self.event_cb, 100)
        self.create_timer(0.5, self.tick)
        self.get_logger().info(f'[EXPERIMENT LOGGER READY] CSV: {self.path}')
        threading.Thread(target=self.console, daemon=True).start()

    def _next_id(self):
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 1
        with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            header = reader.fieldnames
        if header == DETAIL_COLUMNS and self.columns == COLUMNS:
            self._migrate_detailed_csv()
        elif header != self.columns:
            raise ValueError(f'CSV header differs from configured columns: {self.path}')
        with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            maximum = 0
            for row in reader:
                if None in row or row.get('Trial_ID') is None:
                    raise ValueError('Malformed existing CSV row')
                maximum = max(maximum, int(row['Trial_ID']))
            return maximum + 1

    def _migrate_detailed_csv(self):
        with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            detailed_rows = list(reader)
        if any(None in row or row.get('Trial_ID') is None
               for row in detailed_rows):
            raise ValueError('Malformed detailed CSV; refusing migration')
        backup = self.path.with_name(
            self.path.stem + '_detailed_backup_'
            + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + self.path.suffix)
        if backup.exists():
            raise FileExistsError(f'Backup already exists: {backup}')
        shutil.copy2(self.path, backup)
        descriptor, temporary = tempfile.mkstemp(
            prefix='.grasp-compact-', suffix='.csv', dir=self.path.parent)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(compact_row(row) for row in detailed_rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.get_logger().warn(f'Detailed CSV backed up to {backup}; compact CSV created')

    def console(self):
        self._show_conditions()
        while rclpy.ok():
            try:
                print('\n[실험 기록] 1 조건 변경  |  2 실물 파지 결과  |  3 현재 조건', flush=True)
                choice = input('선택 (Enter: 대기) > ').strip()
                if choice == '1':
                    self._edit_conditions()
                elif choice == '2':
                    self._record_physical_result()
                elif choice == '3':
                    self._show_conditions()
                elif choice:
                    print('1, 2, 3 중에서 선택하세요.', flush=True)
            except EOFError:
                self.get_logger().warn('Console input unavailable; automatic CSV logging continues')
                return
            except (OSError, ValueError) as exc:
                print(f'입력 오류: {exc}', flush=True)

    def _show_conditions(self):
        current = self.conditions
        print('\n[EXPERIMENT LOGGER READY]', flush=True)
        print(f'CSV: {self.path}', flush=True)
        print(f'다음 Trial ID: {self.next_id}', flush=True)
        print(f'예상 물체: {current["Expected_Object_Class"] or "미입력"}', flush=True)
        print(f'배치: {current["Scenario"] or "미입력"}', flush=True)
        for axis in ('Roll', 'Pitch', 'Yaw'):
            value = current[f'Reference_{axis}_deg']
            print(f'기준 {axis}: {value + "°" if value else "미측정"}', flush=True)
        print('조건을 정한 뒤 4번 패널에서 1을 누르세요.', flush=True)

    @staticmethod
    def _choose(label, options, current):
        print(f'{label}: ' + '  '.join(
            f'{number} {name}' for number, name in options.items()), flush=True)
        answer = input(f'{label} [{current or "미입력"}] (Enter 유지, - 지우기) > ').strip()
        if answer == '-':
            return ''
        if not answer:
            return current
        if answer in options:
            selected = options[answer]
            return input(f'{label} 직접 입력 > ').strip() if selected == '직접 입력' else selected
        raise ValueError(f'{label}: 메뉴 번호를 입력하세요')

    @staticmethod
    def _angle(axis, current):
        answer = input(f'기준 {axis} (도) [{current or "미측정"}] '
                       '(Enter 유지, - 빈칸) > ').strip()
        if answer == '-':
            return ''
        if not answer:
            return current
        value = float(answer)
        if not math.isfinite(value):
            raise ValueError('각도는 유한한 숫자여야 합니다')
        return str(value)

    def _edit_conditions(self):
        # Publish all fields at once so a request cannot capture half of a menu edit.
        updated = dict(self.conditions)
        updated['Expected_Object_Class'] = self._choose(
            '예상 물체', {'1': 'Duplo', '2': 'Hammer', '3': '직접 입력'},
            updated['Expected_Object_Class'])
        updated['Scenario'] = self._choose(
            '배치', {'1': 'Flat', '2': 'Side', '3': 'End',
                   '4': 'Tilted', '5': '직접 입력'}, updated['Scenario'])
        for axis in ('Roll', 'Pitch', 'Yaw'):
            key = f'Reference_{axis}_deg'
            updated[key] = self._angle(axis, updated[key])
        self.conditions = updated
        print('조건을 저장했습니다. 다음 파지 요청부터 적용됩니다.', flush=True)
        self._show_conditions()

    def _unverified_physical_ids(self):
        if not self.path.exists():
            return []
        with self.file_lock:
            with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != self.columns:
                    raise ValueError('CSV 헤더가 설정과 다릅니다')
                return [int(row['Trial_ID']) for row in reader
                        if row['Backend'] == 'OMX'
                        and row['Final_Result'] == 'UNVERIFIED']

    def _record_physical_result(self):
        pending = self._unverified_physical_ids()
        if not pending:
            print('확인이 필요한 OM-X 실험이 없습니다.', flush=True)
            return
        print('확인 대기 Trial ID: ' + ', '.join(map(str, pending[-10:])), flush=True)
        answer = input(f'Trial ID [{pending[-1]}] (Enter: 최근 실험) > ').strip()
        trial_id = int(answer) if answer else pending[-1]
        verdict = input('실물 파지 성공? (1 성공 / 2 실패 / Enter 취소) > ').strip()
        if verdict not in ('1', '2'):
            print('취소했습니다.', flush=True)
            return
        self.set_physical_result(trial_id, 'success' if verdict == '1' else 'fail')

    def set_physical_result(self, trial_id, verdict):
        if verdict not in ('success', 'fail'):
            raise ValueError('physical verdict must be success or fail')
        with self.file_lock:
            with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != self.columns:
                    raise ValueError('CSV header changed; refusing update')
                rows = list(reader)
            matches = [row for row in rows if row['Trial_ID'] == str(trial_id)]
            if len(matches) != 1 or matches[0]['Backend'] != 'OMX' or matches[0]['Final_Result'] != 'UNVERIFIED':
                raise ValueError('Trial must be one unverified OMX row')
            matches[0]['Final_Result'] = 'SUCCESS' if verdict == 'success' else 'FAIL'
            descriptor, temporary = tempfile.mkstemp(prefix='.grasp-results-', suffix='.csv', dir=self.path.parent)
            try:
                with os.fdopen(descriptor, 'w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=self.columns)
                    writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        self.get_logger().info(f'[TRIAL {trial_id:03d}] Physical result: {verdict}')

    def event_cb(self, msg):
        try:
            event = json.loads(msg.data)
            kind, request_id = event['kind'], event['id']
            if kind == 'start':
                if self.active is not None:
                    self.get_logger().error('Overlapping request; previous trial timed out')
                    self.finish('TIMEOUT', 'LOGGER', 'New request arrived before previous finish')
                    if self.active is not None:
                        self.get_logger().error('Cannot start a new row until the previous CSV write succeeds')
                        return
                row = {'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-4],
                       'Trial_ID': self.next_id, 'Backend': 'NONE', **self.conditions}
                self.active = {'id': request_id, 'row': row, 'started': time.monotonic(),
                               'reset_started': time.monotonic(), 'pose_stamp': None}
                self.next_id += 1
                self.get_logger().info(f'[TRIAL {row["Trial_ID"]:03d}] START')
                return
            trial = self.active
            if trial is None or trial['id'] != request_id:
                return
            row = trial['row']
            if kind == 'reset_done':
                row['UR5_Reset_Success'] = True
                row['Reset_Time_s'] = round(time.monotonic() - trial['reset_started'], 3)
            elif kind == 'recognition_ready':
                trial['pose_started'] = time.monotonic()
                row['Recognition_Move_Time_s'] = round(
                    trial['pose_started'] - trial['started'] - float(row.get('Reset_Time_s', 0)), 3)
            elif kind == 'candidate':
                pose = event['grasp_pose']
                trial['pose_stamp'] = (pose['stamp_sec'], pose['stamp_nanosec'])
                row['Detected_Object_Class'] = event['object_class']
                row['Detection_Success'] = True
                row['Pose_Valid'] = True
                if 'pose_started' in trial:
                    row['Pose_Wait_Time_s'] = round(time.monotonic() - trial['pose_started'], 3)
                row.update(pose_columns('Object', event['object_pose']))
                row.update(pose_columns('Grasp', pose))
            elif kind == 'route':
                row['Backend'] = event['backend']
                row['UR5_Routed'] = event['backend'] == 'UR5'
                row['OMX_Decision_Reason'] = event.get('reason', '')
            elif kind == 'omx_result':
                row['OMX_Feasible'] = event['feasible']
                row['OMX_Planning_Success'] = event['feasible']
                row['OMX_Decision_Reason'] = event['reason']
                row['OMX_Residual_deg'] = event.get('residual_deg', '')
                if event['executed']:
                    row['Backend'] = 'OMX'
                    row['OMX_Pick_Success'] = event['success']
                if event['feasible']:
                    row.update(pose_columns('OMX_Command', event.get('command_pose')))
            elif kind == 'ur5_result':
                row['Backend'] = 'UR5'
                row['UR5_Planning_Success'] = event['feasible']
                row['UR5_Final_Success'] = event['success'] if event['executed'] else ''
                row['UR5_Execution_Mode'] = 'executed' if event['executed'] else 'planning_only'
                # In the current executor, result.command_pose is PRE-GRASP
                # for planning-only and PLACE for full pick/place success.
                # Only successful pick_only reports the actual PICK target.
                reason = event.get('reason', '')
                if event['executed'] and event['success']:
                    row['UR5_PreGrasp_Success'] = True
                    row['UR5_Pick_Success'] = True
                    row['UR5_Gripper_Close_Success'] = True
                    row['UR5_Attach_Success'] = True
                    row['UR5_Lift_Success'] = True
                    if 'pick/place completed' in reason:
                        row['UR5_Place_Success'] = True
                    if 'PICK/LIFT completed' in reason:
                        row.update(pose_columns('UR5_Command', event.get('command_pose')))
            elif kind == 'finish':
                self.finish(event['result'], event.get('stage', ''), event.get('reason', ''))
        except (KeyError, ValueError, TypeError) as exc:
            self.get_logger().error(f'Invalid experiment event: {exc}')

    def tick(self):
        if self.active and time.monotonic() - self.active['started'] > self.timeout:
            self.finish('TIMEOUT', 'LOGGER', 'Whole experiment timeout')

    def finish(self, result, stage='', reason=''):
        trial = self.active
        if trial is None:
            return
        row = trial['row']
        row.update(Final_Result=result, Failure_Stage=stage, Failure_Reason=reason,
                   Total_Time_s=round(time.monotonic() - trial['started'], 3))
        try:
            with self.file_lock:
                self._append_row(row)
            self.get_logger().info(f'[TRIAL {row["Trial_ID"]:03d}] {result}; CSV saved')
            self.active = None
        except (OSError, ValueError) as exc:
            self.get_logger().error(f'CSV SAVE FAILED for trial {row["Trial_ID"]}: {exc}')

    def _append_row(self, row):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size:
                with self.path.open('r', encoding='utf-8-sig', newline='') as stream:
                    if next(csv.reader(stream)) != self.columns:
                        raise ValueError('CSV header changed; refusing append')
            fresh = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open('a', encoding='utf-8-sig' if fresh else 'utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=self.columns, extrasaction='ignore')
                if fresh:
                    writer.writeheader()
                writer.writerow(compact_row(row))
                stream.flush()
                os.fsync(stream.fileno())
        except (OSError, ValueError) as exc:
            raise exc


def main(args=None):
    rclpy.init(args=args)
    node = ExperimentLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
