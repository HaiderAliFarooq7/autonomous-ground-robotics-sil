import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
import tf2_ros

import common
from tb3mil.planning.astar import AStarPlanner
from tb3mil.planning.path_memory import PathMemory
from tb3mil.optimization.pruner import WaypointPruner


class IAStarPlannerNode(Node):
    def __init__(self):
        super().__init__('ia_star_planner')
        self.declare_parameter('planner', 'astar')
        self.declare_parameter('map_yaml', '~/turtlebot3_world_map.yaml')
        self.declare_parameter('cell', 0.1)
        self.declare_parameter('radius', 0.105)
        self.declare_parameter('margin', 0.03)
        self.gm = common.load_inflated_map(self.get_parameter('map_yaml').value,
                                           self.get_parameter('cell').value,
                                           self.get_parameter('radius').value,
                                           self.get_parameter('margin').value)
        self.mode = self.get_parameter('planner').value
        self.planner = PathMemory(self.gm) if self.mode == 'memory' else AStarPlanner(self.gm)
        self.pruner = WaypointPruner(self.gm)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.raw_pub = self.create_publisher(Path, '/raw_path', 10)
        self.plan_pub = self.create_publisher(Path, '/planned_path', 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.get_logger().info('planner ready (%s): map %dx%d cells' % (self.mode, self.gm.W, self.gm.H))

    def on_goal(self, msg):
        pose = common.robot_pose(self.tf_buffer)
        if pose is None:
            self.get_logger().warn('no map->base_footprint transform yet, set the initial pose first')
            return
        sx, sy, _ = pose
        gx, gy = msg.pose.position.x, msg.pose.position.y
        s0 = self.gm.world_to_cell(sx, sy)
        g0 = self.gm.world_to_cell(gx, gy)
        s = self.gm.snap_free(s0)
        g = self.gm.snap_free(g0)
        if s is None or g is None:
            self.get_logger().warn('start or goal is not near free space')
            return
        t0 = time.perf_counter()
        raw = self.planner.retrieve(s, g) if self.mode == 'memory' else self.planner.plan(s, g)
        if raw is None:
            self.get_logger().warn('Empty path: no route from (%.2f, %.2f) to (%.2f, %.2f)' % (sx, sy, gx, gy))
            return
        pruned = self.pruner.prune(raw)
        dt_ms = 1000 * (time.perf_counter() - t0)
        raw_pts = [self.gm.cell_to_world(*c) for c in raw]
        pr_pts = [self.gm.cell_to_world(*c) for c in pruned]
        raw_pts[0] = pr_pts[0] = (sx, sy) if s == s0 else raw_pts[0]
        if g == g0:
            raw_pts[-1] = pr_pts[-1] = (gx, gy)
        stamp = self.get_clock().now().to_msg()
        self.raw_pub.publish(common.make_path(raw_pts, stamp))
        self.plan_pub.publish(common.make_path(pr_pts, stamp))
        self.get_logger().info('Planning[%s] (%.2f, %.2f) -> (%.2f, %.2f): %d cells, %d waypoints, %.2f ms'
                               % (self.mode, sx, sy, gx, gy, len(raw), len(pruned), dt_ms))


def main():
    rclpy.init()
    node = IAStarPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


main()
