import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import numpy as np
import time
import threading

class RandomCommander(Node):
    def __init__(self):
        super().__init__("random_xarm_leap_commander")
        
        # Publishers for xarm and leap_hand
        self.xarm_pub = self.create_publisher(
            Float64MultiArray, 
            "/xarm/joint_commands_safe", 
            10
        )
        self.leap_pub = self.create_publisher(
            Float64MultiArray, 
            "/leap_hand/joint_commands_safe", 
            10
        )

        # Set command rate (e.g., 2 Hz for distinct random targets)
        command_rate = 2.0 
        self.timer = self.create_timer(1.0 / command_rate, self.publish_random_targets)

        # Define nominal poses (Modify these to match your hardware's actual safe resting poses)
        self.xarm_nominal = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.leap_nominal = np.array([
            0.0, 1.0, 1.0, 1.0,
            0.0, 1.0, 1.0, 1.0,
            0.0, 1.0, 1.0, 1.0,
            0.0, 1.0, 1.0, 1.0
        ])

        # Define limits for randomization around the nominal poses
        self.xarm_noise_scale = 0.2  # +/- 0.2 radians
        self.leap_noise_scale = 0.1  # +/- 0.1 radians

        self.get_logger().info("Random Commander Node Started. Publishing commands...")

    def publish_random_targets(self):
        # 1. Generate random target for xArm (7 joints)
        xarm_target = self.xarm_nominal + np.random.uniform(
            -self.xarm_noise_scale, self.xarm_noise_scale, size=7
        )
        
        xarm_msg = Float64MultiArray()
        xarm_msg.data = xarm_target.tolist()

        # 2. Generate random target for LEAP Hand (16 joints)
        leap_target = self.leap_nominal + np.random.uniform(
            -self.leap_noise_scale, self.leap_noise_scale, size=16
        )
        
        leap_msg = Float64MultiArray()
        leap_msg.data = leap_target.tolist()

        # 3. Publish messages
        self.xarm_pub.publish(xarm_msg)
        self.leap_pub.publish(leap_msg)
        
        self.get_logger().info(f"Published xArm target: {np.round(xarm_target, 2)}")
        self.get_logger().info(f"Published LEAP target: {np.round(leap_target, 2)}")


def main(args=None):
    rclpy.init(args=args)
    random_commander = RandomCommander()
    
    try:
        rclpy.spin(random_commander)
    except KeyboardInterrupt:
        pass
    finally:
        random_commander.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()