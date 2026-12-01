import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable, DeclareLaunchArgument, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

# Fallback spawn poses (x, y, z, yaw) for the AWS tracks.
SPAWN_POINTS = {
    # 2022 April Open (Original quaternion z=-0.258, w=0.966 -> Yaw approx -0.52 rad)
    '2022_april_open':   ['-0.55', '-3.06', '0.05', '-0.52'],
    
    # 2022 March Open (Original quaternion z=-0.05, w=0.99 -> Yaw approx -0.10 rad)
    '2022_march_open':   ['-2.42', '-5.89', '0.05', '-0.10'],
    
    # 2022 October Open (Original quaternion z=0.96, w=0.27 -> Yaw approx 2.60 rad)
    '2022_october_open': ['-7.24', '0.11', '0.05', '2.60'],
     
    # Procedural track - default spawn at origin, will be overridden if spawn_info.txt exists
    'procedural_track':  ['0.0', '0.0', '0.05', '0.0'],
}


def load_spawn_from_model(pkg_share: str, world_name: str) -> list:
    """
    Generic loader: read spawn_info.txt from any model directory.
    Works for any map that provides one.
    Returns [x, y, z, yaw] as strings, or None if not found.
    """
    spawn_file = os.path.join(pkg_share, 'models', world_name, 'spawn_info.txt')
    
    if not os.path.exists(spawn_file):
        return None
    
    try:
        spawn_data = {}
        with open(spawn_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    spawn_data[key.strip()] = value.strip()
        
        x = spawn_data.get('x', '0.0')
        y = spawn_data.get('y', '0.0')
        z = spawn_data.get('z', '0.05')
        yaw = spawn_data.get('yaw', '0.0')
        
        print(f"--- Loaded spawn for '{world_name}': x={x}, y={y}, z={z}, yaw={yaw} ---")
        return [x, y, z, yaw]
    
    except Exception as e:
        print(f"Warning: Could not load spawn info for '{world_name}': {e}")
        return None


def launch_gazebo(context, *args, **kwargs):
    """Launch Gazebo with or without the GUI, depending on the 'gui' argument."""
    pkg_share = get_package_share_directory('deepracer_simulation')
    world_name = LaunchConfiguration('world').perform(context)
    use_gui = LaunchConfiguration('gui').perform(context)
    
    # gz sim arguments
    # -r: start the simulation immediately
    gz_args_list = ['-r']
    
    # gui:=false adds -s (server only, headless)
    if use_gui.lower() == 'false':
        print("--- LAUNCHING GAZEBO IN HEADLESS MODE (Server Only) ---")
        gz_args_list.append('-s')
    else:
        print("--- LAUNCHING GAZEBO WITH GUI ---")
        
    # World file path
    world_file = os.path.join(pkg_share, 'worlds', world_name + '.world')
    gz_args_list.append(world_file)
    
    gz_args_str = ' '.join(gz_args_list)
    
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': gz_args_str}.items(),
    )]


def launch_spawn(context, *args, **kwargs):
    """
    This function runs at launch time. It reads the 'world' argument
    and returns the correct Spawn Node for that world.
    """
    pkg_share = get_package_share_directory('deepracer_simulation')
    
    # 1. Get the selected world name
    world_name = LaunchConfiguration('world').perform(context)
    
    # 2. Try the generic spawn_info.txt loader (generated maps)
    spawn = load_spawn_from_model(pkg_share, world_name)
    
    if spawn is None:
        # 3. Fallback to hardcoded SPAWN_POINTS dict
        spawn = SPAWN_POINTS.get(world_name, ['0.0', '0.0', '0.05', '0.0'])
    
    print(f"--- SPAWNING IN WORLD: {world_name} AT {spawn} ---")

    # 4. Create the spawn node
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description',
                   '-name', 'racecar',
                   '-x', spawn[0], '-y', spawn[1], '-z', spawn[2],
                   '-Y', spawn[3]],
        output='screen'
    )
    return [spawn_entity]


def generate_launch_description():
    pkg_name = 'deepracer_simulation'
    pkg_share = get_package_share_directory(pkg_name)

    # 1. Declare Arguments
    world_arg = DeclareLaunchArgument(
        'world',
        default_value='2022_april_open', 
        description='Name of the world to load (use procedural_track for generated tracks)'
    )
    
    gui_arg = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Run Gazebo GUI (true/false). Set to false for training.'
    )

    # camera_rate (Hz): default 30, used by all reported runs; lower rates
    # (e.g. 15 Hz, as in the ROS1 reference) can be set for PPO experiments
    # that skip the frame wait.
    camera_rate_arg = DeclareLaunchArgument(
        'camera_rate',
        default_value='30',
        description='Camera sensor update_rate Hz (15 = JJv03 ROS1; 30 = Dreamer default).'
    )

    # ppo_joint_actuators (experimental, default false): replace the
    # AckermannSteering plugin with six joint-level controllers (4 wheel
    # velocity + 2 steering position) mirroring the ROS1 reference PID setup.
    ppo_joint_actuators_arg = DeclareLaunchArgument(
        'ppo_joint_actuators',
        default_value='false',
        description=('PPO-only: use 6 joint-level PID controllers instead '
                     'of AckermannSteering plugin. "true"/"false".'),
    )

    # 2. URDF path (xacro is re-processed inside _make_rsp below so the
    # camera_rate launch arg can be substituted).
    xacro_file = os.path.join(pkg_share, 'urdf', 'racecar.xacro')

    # 3. Configure Resource Paths
    pkg_share_parent = os.path.dirname(pkg_share)
    gz_sim_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=pkg_share_parent
    )

    # 4. Launch Gazebo (Dynamic)
    gz_sim = OpaqueFunction(function=launch_gazebo)

    # 5. Robot State Publisher — wrapped in OpaqueFunction so the camera_rate
    # and ppo_joint_actuators launch args can be substituted into the xacro
    # before publishing.
    def _make_rsp(context, *args, **kwargs):
        camera_rate = LaunchConfiguration('camera_rate').perform(context)
        ppo_joint_actuators = LaunchConfiguration('ppo_joint_actuators').perform(context)
        doc_local = xacro.process_file(
            xacro_file, mappings={
                'camera_update_rate': camera_rate,
                'ppo_joint_actuators': ppo_joint_actuators,
            }
        )
        robot_desc_local = doc_local.toxml()
        return [Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='both',
            parameters=[{'robot_description': robot_desc_local,
                         'use_sim_time': True}]
        )]
    robot_state_publisher = OpaqueFunction(function=_make_rsp)

    # 6. Bridge: topics + the WorldControl service. Bridging
    # /world/<gz_world_name>/control as a ROS 2 service lets rclpy pause and
    # unpause physics in a few ms (vs. ~280 ms per call via a `gz service`
    # subprocess), which makes per-step pause/unpause feasible.
    #
    # ROS 2 service names cannot start a token with a digit, so worlds whose
    # internal <world name="..."> starts with one (e.g. "2022_april_open")
    # cannot be bridged directly. The .world files used in the experiments
    # declare <world name="racecar_world"> as their internal gz name (file
    # names are unchanged), so the bridge targets /world/racecar_world/control
    # and remaps it to /sim_control.
    # The six joint-actuator bridges are always declared; with
    # ppo_joint_actuators:=false nothing subscribes on the gz side, so they
    # are a no-op.
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/racecar/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/model/racecar/pose@geometry_msgs/msg/PoseArray[gz.msgs.Pose_V', # Ground Truth
            '/world/racecar_world/control@ros_gz_interfaces/srv/ControlWorld',
            # PPO joint-actuator command bridges (ROS2 → GZ). Used when
            # ppo_joint_actuators:=true; harmless when false (no subscribers).
            '/racecar/left_rear_wheel/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/racecar/right_rear_wheel/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/racecar/left_front_wheel/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/racecar/right_front_wheel/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double',
            '/racecar/left_steering_hinge/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
            '/racecar/right_steering_hinge/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double',
        ],
        remappings=[
            ('/model/racecar/odometry', '/odom'),
            ('/model/racecar/pose', '/ground_truth_poses'),
            ('/world/racecar_world/control', '/sim_control'),
        ],
        output='screen'
    )

    # 7. Dynamic Spawn Handler
    spawn_handler = OpaqueFunction(function=launch_spawn)

    return LaunchDescription([
        world_arg,
        gui_arg,
        camera_rate_arg,
        ppo_joint_actuators_arg,
        gz_sim_resource_path,
        gz_sim,
        robot_state_publisher,
        bridge,
        spawn_handler
    ])