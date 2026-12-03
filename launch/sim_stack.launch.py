"""실기 인지 스택을 심 입력(/lidar1/points, /lidar2/points)으로 돌리는 launch.

실기 robokeeper.launch.py 에서 PTP·rslidar 드라이버·모터·UI 를 뺀 구성:
  active_lidar_tf_publisher (lidar_calibration_manager)  — base_link → airy1_link/airy2_link TF
  dual_lidar_transform_interleaver (rslidar_sdk)          — 두 점군을 base_link 로 바꿔 20 Hz 교차 발행 (+frame_info)
  lidar_timing_monitor (robokeeper_lidar_monitor)         — 10/10/20 Hz·교대 검사
  perception.launch.py (robokeeper_bringup)               — crop → 구조물 필터 → 클러스터 → 공 추적 → objects
  (선택) robokeeper_infer_mlp — MLP 노드 + 획득(레코더 GUI, Qt offscreen) shadow|active

사용:
  source Robokeeper_ws/install/setup.bash
  ros2 launch RoboKeeperSim/launch/sim_stack.launch.py                 # 인지만
  ros2 launch RoboKeeperSim/launch/sim_stack.launch.py infer:=true publish_mode:=shadow
인자: calibration_file (기본 RoboKeeperSim/config/sim_dual_lidar_calibration.yaml), rviz, timing_monitor, infer, publish_mode
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent
WS_SRC = Path(os.environ.get('ROBOKEEPER_WS_SRC', HERE.parent.parent / 'Robokeeper_ws' / 'src'))


def generate_launch_description():
    calib_default = str(HERE.parent / 'config/sim_dual_lidar_calibration.yaml')
    calibration_file = LaunchConfiguration('calibration_file')
    args = [
        DeclareLaunchArgument('calibration_file', default_value=calib_default),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('timing_monitor', default_value='true'),
        DeclareLaunchArgument('infer', default_value='false'),
        DeclareLaunchArgument('publish_mode', default_value='shadow'),
        DeclareLaunchArgument('ball_center_mode', default_value='legacy'),
        DeclareLaunchArgument('perception_report_dir', default_value=str(HERE.parent / 'results' / 'perception_reports')),
    ]
    tf_pub = Node(package='lidar_calibration_manager', executable='active_lidar_tf_publisher', name='active_lidar_tf_publisher',
                  output='screen', parameters=[{'calibration_file': calibration_file, 'parent_frame': 'base_link',
                                                'lidar1_frame': 'airy1_link', 'lidar2_frame': 'airy2_link', 'publish_hz': 20.0}])
    interleaver = Node(package='rslidar_sdk', executable='dual_lidar_transform_interleaver', name='dual_lidar_transform_interleaver',
                       output='screen', parameters=[{
                           'topic1': '/lidar1/points', 'topic2': '/lidar2/points', 'output_topic': '/dual_lidar/points_20hz',
                           'source_topic': '/dual_lidar/source', 'frame_info_topic': '/dual_lidar/frame_info',
                           'sensor_stamp_topic': '/dual_lidar/source_sensor_stamp', 'receipt_stamp_topic': '/dual_lidar/source_receipt_stamp',
                           'output_frame_id': 'base_link', 'calibration_file': calibration_file, 'calibration_reload_sec': 1.0,
                           'lidar1_xyz': [0.0, 0.19, 0.05], 'lidar1_rpy': [0.0, 0.0, 0.0],
                           'lidar2_xyz': [0.0, -0.19, 0.05], 'lidar2_rpy': [0.0, 0.0, 0.0],
                           'report_interval_sec': 2.0, 'stamp_with_now': True, 'use_point_timestamp': False,
                           'reorder_window_ms': 0.0, 'publish_viz': False}])
    monitor = Node(package='robokeeper_lidar_monitor', executable='lidar_timing_monitor', name='lidar_timing_monitor',
                   condition=IfCondition(LaunchConfiguration('timing_monitor')), output='screen')
    perception = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('robokeeper_bringup'), 'launch', 'perception.launch.py')),
        launch_arguments={'perception_monitor': 'true', 'report_dir': LaunchConfiguration('perception_report_dir'),
                          'ball_center_mode': LaunchConfiguration('ball_center_mode')}.items())
    infer = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('robokeeper_infer_mlp'), 'launch', 'robokeeper_infer_mlp.launch.py')),
        condition=IfCondition(LaunchConfiguration('infer')),
        # gui=true: 획득(레코더) 로직이 GUI 노드 안에 있으므로 켠다. 디스플레이 없이 돌도록 Qt offscreen.
        launch_arguments={'gui': 'true', 'dashboard': 'false', 'publish_mode': LaunchConfiguration('publish_mode'),
                          'base_result_path': str(HERE.parent / 'results' / 'ball_trajectories'),
                          'shot_log_dir': str(HERE.parent / 'results' / 'shot_summaries')}.items())
    qt_offscreen = SetEnvironmentVariable('QT_QPA_PLATFORM', 'offscreen')
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2_sim', condition=IfCondition(LaunchConfiguration('rviz')), output='screen',
                arguments=['-d', os.path.join(get_package_share_directory('robokeeper_bringup'), 'rviz', 'robokeeper.rviz')])
    return LaunchDescription(args + [qt_offscreen, tf_pub, interleaver, monitor, perception, infer, rviz])
