#!/usr/bin/env python3
"""
AprilTag GPS Bridge - Updated with fixed reference GPS coordinates
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import NavSatFix
import cv2
import numpy as np
from pupil_apriltags import Detector

class AprilTagGPSBridge(Node):
    def __init__(self):
        super().__init__('apriltag_gps_bridge')
        
        # Settings
        self.robot_name = 'robot1'
        self.burger_tag_id = 0  # Robot tag
        self.master_tag_id = 1  # Reference tag
        self.tag_size = 0.1875  # meters

        # Fixed reference GPS coordinates (Detroit reference you provided)
        self.ref_latitude = 42.355807
        self.ref_longitude = -83.070612
        self.ref_altitude = 183.0  # meters (default, adjust if needed)

        # Camera intrinsics
        self.camera_params = (514.8914923, 515.01073552, 320.13602236, 240.43150943)
        
        # Setup camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error('Camera not found! Check connection.')
            return
        
        # Setup AprilTag detector
        self.detector = Detector(families="tag36h11")
        
        # Publisher for robot position
        self.pose_publisher = self.create_publisher(
            PoseStamped,
            f'/{self.robot_name}/apriltag_pose',
            10
        )
        
        # Subscribe to GPS for overlay
        self.gps_sub = self.create_subscription(
            NavSatFix,
            f'/{self.robot_name}/gps_position',
            self.store_gps,
            10
        )
        
        self.latest_gps = None
        self.current_coords = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        
        # Timer
        self.timer = self.create_timer(0.033, self.process_frame)  # ~30 FPS
        
        self.get_logger().info('AprilTag Bridge started! Show tags to camera.')
    
    def store_gps(self, msg):
        """Store latest GPS for overlay"""
        self.latest_gps = msg
    
    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tags = self.detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=self.camera_params,
            tag_size=self.tag_size
        )
        
        robot_tag, master_tag = None, None
        for tag in tags:
            if tag.tag_id == self.burger_tag_id:
                robot_tag = tag
            elif tag.tag_id == self.master_tag_id:
                master_tag = tag
        
        if robot_tag and master_tag:
            robot_pos = robot_tag.pose_t
            master_pos = master_tag.pose_t
            
            # Relative position (meters)
            relative_x = robot_pos[0][0] - master_pos[0][0]
            relative_y = robot_pos[1][0] - master_pos[1][0]
            relative_z = robot_pos[2][0] - master_pos[2][0]
            
            self.current_coords = {'x': relative_x, 'y': relative_y, 'z': relative_z}
            
            msg = PoseStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x = relative_x
            msg.pose.position.y = relative_y
            msg.pose.position.z = relative_z
            msg.pose.orientation.w = 1.0
            self.pose_publisher.publish(msg)
            
            # --- NEW: Convert to approximate GPS offset ---
            # Very rough: 1 deg latitude ~ 111,320 m; 1 deg longitude ~ 111,320*cos(lat) m
            meters_per_deg_lat = 111320.0
            meters_per_deg_lon = 111320.0 * np.cos(np.radians(self.ref_latitude))
            
            est_lat = self.ref_latitude + (relative_y / meters_per_deg_lat)
            est_lon = self.ref_longitude + (relative_x / meters_per_deg_lon)
            est_alt = self.ref_altitude + relative_z
            
            # --- Display coordinates ---
            cv2.putText(frame, f"Est. Lat: {est_lat:.7f}", (10, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
            cv2.putText(frame, f"Est. Lon: {est_lon:.7f}", (10, 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
            cv2.putText(frame, f"Est. Alt: {est_alt:.2f} m", (10, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
        
        cv2.imshow("AprilTag GPS Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()
    
    def destroy_node(self):
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main():
    rclpy.init()
    node = AprilTagGPSBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
