import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped

class PurePursuit(Node):
    def __init__(self):
        super().__init__('pure_pursuit')
        self.pts = np.loadtxt('waypoints.csv', delimiter=',')
        self.L, self.wheelbase, self.speed = 1.0, 0.33, 1.0
        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.create_subscription(Odometry, '/ego_racecar/odom', self.on_odom, 10)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        d = np.hypot(self.pts[:, 0] - p.x, self.pts[:, 1] - p.y)
        i = int(np.argmin(d))
        for _ in range(len(self.pts)):
            if d[i] >= self.L:
                break
            i = (i + 1) % len(self.pts)
        dx, dy = self.pts[i, 0] - p.x, self.pts[i, 1] - p.y
        y = -math.sin(yaw)*dx + math.cos(yaw)*dy
        curvature = 2*y / max(dx*dx + dy*dy, 1e-6)
        steer = math.atan(self.wheelbase * curvature)
        cmd = AckermannDriveStamped()
        cmd.drive.steering_angle = max(-0.41, min(0.41, steer))
        cmd.drive.speed = self.speed
        self.pub.publish(cmd)

rclpy.init()
rclpy.spin(PurePursuit())
