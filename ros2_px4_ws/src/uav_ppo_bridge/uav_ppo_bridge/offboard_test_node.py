import rclpy
from rclpy.node import Node

from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
	
from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import VehicleOdometry
from px4_msgs.msg import VehicleStatus


class OffboardTestNode(Node):

    def __init__(self):
        super().__init__("offboard_test_node")

        # ---------------------------------------------------------
        # Publishers
        # ---------------------------------------------------------

        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            10
        )

        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10
        )

        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10
        )
	
	# PX4 uORB/DDS output topics use Best Effort reliability.
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # ---------------------------------------------------------
        # Subscribers
        # ---------------------------------------------------------

        self.vehicle_status_sub = self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v4",
            self.vehicle_status_callback,
            px4_qos
        )

        self.vehicle_odometry_sub = self.create_subscription(
            VehicleOdometry,
            "/fmu/out/vehicle_odometry",
            self.vehicle_odometry_callback,
            px4_qos
        )

        # ---------------------------------------------------------
        # State
        # ---------------------------------------------------------

        self.vehicle_status = None
        self.vehicle_odometry = None

        self.timer_counter = 0
        self.flight_time = 0.0

        self.offboard_started = False
        self.armed = False
        self.landing_started = False
        self.finished = False

        # Target in PX4 NED coordinates
        #
        # X = North
        # Y = East
        # Z = Down
        #
        # Therefore:
        # z = -2.0 means approximately 2 m above origin.
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_z = -2.0

        # 10 Hz control loop
        self.timer = self.create_timer(
            0.1,
            self.timer_callback
        )

        self.get_logger().info(
            "PX4 Offboard test node started."
        )

    # =============================================================
    # Callbacks
    # =============================================================

    def vehicle_status_callback(self, msg):
        self.vehicle_status = msg

    def vehicle_odometry_callback(self, msg):
        self.vehicle_odometry = msg

    # =============================================================
    # PX4 timestamp
    # =============================================================

    def timestamp(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    # =============================================================
    # Publish OffboardControlMode
    # =============================================================

    def publish_offboard_control_mode(self):

        msg = OffboardControlMode()

        msg.timestamp = self.timestamp()

        # We are controlling position through
        # TrajectorySetpoint.
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False

        self.offboard_control_mode_pub.publish(msg)

    # =============================================================
    # Publish position setpoint
    # =============================================================

    def publish_position_setpoint(self):

        msg = TrajectorySetpoint()

        msg.timestamp = self.timestamp()

        msg.position[0] = self.target_x
        msg.position[1] = self.target_y
        msg.position[2] = self.target_z

        # No velocity command
        msg.velocity[0] = float("nan")
        msg.velocity[1] = float("nan")
        msg.velocity[2] = float("nan")

        # No acceleration command
        msg.acceleration[0] = float("nan")
        msg.acceleration[1] = float("nan")
        msg.acceleration[2] = float("nan")

        # No yaw command for this test
        msg.yaw = float("nan")
        msg.yawspeed = float("nan")

        self.trajectory_setpoint_pub.publish(msg)

    # =============================================================
    # Vehicle command
    # =============================================================

    def publish_vehicle_command(
        self,
        command,
        param1=0.0,
        param2=0.0
    ):

        msg = VehicleCommand()

        msg.timestamp = self.timestamp()

        msg.param1 = param1
        msg.param2 = param2

        msg.command = command

        msg.target_system = 1
        msg.target_component = 1

        msg.source_system = 1
        msg.source_component = 1

        msg.from_external = True

        self.vehicle_command_pub.publish(msg)

    # =============================================================
    # Start Offboard mode
    # =============================================================

    def start_offboard_mode(self):

        # PX4 custom mode:
        # param1 = 1 -> custom mode
        # param2 = 6 -> Offboard
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            1.0,
            6.0
        )

        self.offboard_started = True

        self.get_logger().info(
            "Offboard mode command sent."
        )

    # =============================================================
    # Arm
    # =============================================================

    def arm(self):

        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            1.0
        )

        self.armed = True

        self.get_logger().info(
            "Arm command sent."
        )

    # =============================================================
    # Land
    # =============================================================

    def land(self):

        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_NAV_LAND
        )

        self.landing_started = True

        self.get_logger().info(
            "LAND command sent."
        )

    # =============================================================
    # Main control loop
    # =============================================================

    def timer_callback(self):

        if self.finished:
            return

        self.timer_counter += 1
        self.flight_time += 0.1

        # ---------------------------------------------------------
        # ALWAYS stream OffboardControlMode and setpoint
        # ---------------------------------------------------------

        self.publish_offboard_control_mode()
        self.publish_position_setpoint()

        # ---------------------------------------------------------
        # First ~2 seconds:
        # Send setpoints before requesting Offboard.
        # ---------------------------------------------------------

        if self.timer_counter == 20:

            self.get_logger().info(
                "20 setpoints streamed. Requesting Offboard."
            )

            self.start_offboard_mode()

        # ---------------------------------------------------------
        # Arm shortly after requesting Offboard.
        # ---------------------------------------------------------

        if self.timer_counter == 30:

            self.arm()

        # ---------------------------------------------------------
        # Print vehicle state periodically
        # ---------------------------------------------------------

        if self.timer_counter % 20 == 0:

            if self.vehicle_status is not None:

                self.get_logger().info(
                    f"PX4 state | "
                    f"arming_state={self.vehicle_status.arming_state} | "
                    f"nav_state={self.vehicle_status.nav_state}"
                )

            if self.vehicle_odometry is not None:

                pos = self.vehicle_odometry.position

                self.get_logger().info(
                    f"Position NED | "
                    f"x={pos[0]:.2f}, "
                    f"y={pos[1]:.2f}, "
                    f"z={pos[2]:.2f}"
                )

        # ---------------------------------------------------------
        # Hold approximately 10 seconds
        # ---------------------------------------------------------

        if (
            self.flight_time >= 12.0
            and not self.landing_started
        ):

            self.land()

        # ---------------------------------------------------------
        # Stop node after enough time for landing.
        # ---------------------------------------------------------

        if (
            self.flight_time >= 22.0
            and self.landing_started
        ):

            self.get_logger().info(
                "Offboard test finished."
            )

            self.finished = True

            self.destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = OffboardTestNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
