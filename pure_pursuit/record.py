import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry

class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')
        self.last = None
        self.f = open('waypoints.csv', 'w')
        self.create_subscription(Odometry, '/ego_racecar/odom', self.on_odom, 10)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        if self.last is None or math.dist(self.last, (p.x, p.y)) >= 0.2:
            self.last = (p.x, p.y)
            self.f.write(f'{p.x},{p.y}\n')
            self.f.flush()
            self.get_logger().info(f'saved {p.x:.2f}, {p.y:.2f}')

rclpy.init()
rclpy.spin(Recorder())
