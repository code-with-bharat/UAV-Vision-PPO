import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand
from px4_msgs.msg import VehicleOdometry, VehicleStatus


class OffboardPositionTestNode(Node):

    def __init__(self):
        super().__init__("offboard_position_test_node")

        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            10,
        )

        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10,
        )

        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10,
        )

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v4",
            self.vehicle_status_callback,
            px4_qos,
        )

        self.create_subscription(
            VehicleOdometry,
            "/fmu/out/vehicle_odometry",
            self.vehicle_odometry_callback,
            px4_qos,
        )

        self.arming_state = None
        self.nav_state = None
        self.position_ned = None

        self.setpoint_count = 0
        self.phase = "PRESTREAM"
        self.phase_start_time = self.get_clock().now()
        self.finished = False

        self.timer = self.create_timer(0.1, self.timer_callback)

        self.get_logger().info(
            "PX4 horizontal movement test node started."
        )
        self.get_logger().info(
            "Mission: takeoff ~2 m -> move +3 m North -> hold -> land."
        )

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def vehicle_status_callback(self, msg):
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state

    def vehicle_odometry_callback(self, msg):
        self.position_ned = (
            float(msg.position[0]),
            float(msg.position[1]),
            float(msg.position[2]),
        )

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()

        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False

        self.offboard_control_mode_pub.publish(msg)

    def publish_position_setpoint(self, x, y, z):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()

        msg.position = [
            float(x),
            float(y),
            float(z),
        ]

        msg.velocity = [
            math.nan,
            math.nan,
            math.nan,
        ]

        msg.acceleration = [
            math.nan,
            math.nan,
            math.nan,
        ]

        msg.jerk = [
            math.nan,
            math.nan,
            math.nan,
        ]

        msg.yaw = math.nan
        msg.yawspeed = math.nan

        self.trajectory_setpoint_pub.publish(msg)

    def publish_vehicle_command(
        self,
        command,
        param1=0.0,
        param2=0.0,
    ):
        msg = VehicleCommand()

        msg.timestamp = self.now_us()
        msg.command = command

        msg.param1 = float(param1)
        msg.param2 = float(param2)

        msg.target_system = 1
        msg.target_component = 1

        msg.source_system = 1
        msg.source_component = 1

        msg.from_external = True

        self.vehicle_command_pub.publish(msg)

    def set_phase(self, phase):
        self.phase = phase
        self.phase_start_time = self.get_clock().now()

        self.get_logger().info(
            f"Phase: {phase}"
        )

    def phase_elapsed(self):
        return (
            self.get_clock().now() - self.phase_start_time
        ).nanoseconds / 1e9

    def log_state(self):

        if self.position_ned is None:
            self.get_logger().info(
                f"PX4 state | arming_state={self.arming_state} | "
                f"nav_state={self.nav_state} | "
                "Position NED unavailable"
            )
            return

        x, y, z = self.position_ned

        self.get_logger().info(
            f"PX4 state | arming_state={self.arming_state} | "
            f"nav_state={self.nav_state} | "
            f"Position NED | x={x:.2f}, y={y:.2f}, z={z:.2f}"
        )

    def timer_callback(self):

        if self.finished:
            return

        # PX4 requires continuous OffboardControlMode streaming.
        self.publish_offboard_control_mode()

        # ---------------------------------------------------------
        # 1. PRESTREAM
        # ---------------------------------------------------------

        if self.phase == "PRESTREAM":

            # Origin XY, 2 m above starting altitude.
            # PX4 uses NED, therefore z=-2 means UP ~2 m.
            self.publish_position_setpoint(
                0.0,
                0.0,
                -2.0,
            )

            self.setpoint_count += 1

            if self.setpoint_count == 20:

                self.get_logger().info(
                    "20 setpoints streamed. Requesting OFFBOARD."
                )

                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    1.0,
                    6.0,
                )

                self.set_phase("WAIT_OFFBOARD")

        # ---------------------------------------------------------
        # 2. WAIT FOR OFFBOARD
        # ---------------------------------------------------------

        elif self.phase == "WAIT_OFFBOARD":

            self.publish_position_setpoint(
                0.0,
                0.0,
                -2.0,
            )

            if self.nav_state == 14:

                self.get_logger().info(
                    "OFFBOARD confirmed. Sending ARM command."
                )

                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    1.0,
                )

                self.set_phase("WAIT_ARM")

        # ---------------------------------------------------------
        # 3. WAIT FOR ARM
        # ---------------------------------------------------------

        elif self.phase == "WAIT_ARM":

            self.publish_position_setpoint(
                0.0,
                0.0,
                -2.0,
            )

            if self.arming_state == 2:

                self.get_logger().info(
                    "ARM confirmed."
                )

                self.set_phase("TAKEOFF_HOLD")

            elif self.phase_elapsed() > 5.0:

                self.get_logger().error(
                    "ARM was not confirmed within 5 seconds."
                )

                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_NAV_LAND
                )

                self.set_phase("LANDING")

        # ---------------------------------------------------------
        # 4. TAKEOFF + HOLD
        # ---------------------------------------------------------

        elif self.phase == "TAKEOFF_HOLD":

            self.publish_position_setpoint(
                0.0,
                0.0,
                -2.0,
            )

            if self.phase_elapsed() >= 4.0:

                self.get_logger().info(
                    "Takeoff hold complete. "
                    "Commanding +3 m North."
                )

                self.set_phase("MOVE_NORTH")

        # ---------------------------------------------------------
        # 5. MOVE NORTH
        # ---------------------------------------------------------

        elif self.phase == "MOVE_NORTH":

            # PX4 NED:
            # +X = North
            self.publish_position_setpoint(
                3.0,
                0.0,
                -2.0,
            )

            if self.phase_elapsed() >= 8.0:

                self.get_logger().info(
                    "North movement command complete."
                )

                self.set_phase("HOLD_NORTH")

        # ---------------------------------------------------------
        # 6. HOLD AT NORTH POSITION
        # ---------------------------------------------------------

        elif self.phase == "HOLD_NORTH":

            self.publish_position_setpoint(
                3.0,
                0.0,
                -2.0,
            )

            if self.phase_elapsed() >= 3.0:

                self.get_logger().info(
                    "Sending LAND command."
                )

                self.publish_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_NAV_LAND
                )

                self.set_phase("LANDING")

        # ---------------------------------------------------------
        # 7. LAND
        # ---------------------------------------------------------

        elif self.phase == "LANDING":

            self.publish_position_setpoint(
                3.0,
                0.0,
                -2.0,
            )

            if self.phase_elapsed() >= 8.0:

                self.log_state()

                self.get_logger().info(
                    "Phase 10B test finished."
                )

                self.finished = True
                self.timer.cancel()


def main(args=None):

    rclpy.init(args=args)

    node = OffboardPositionTestNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
