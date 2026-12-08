import rclpy,time,numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
rclpy.init(); n=Node('jp'); J=[];O=[]
names=[l+'_'+j for l in ('fl','fr','hl','hr') for j in ('hipx_joint','hipy_joint','knee_joint')]
n.create_subscription(JointState,'/joint_states',lambda m:J.append([dict(zip(m.name,m.position)).get(k,0) for k in names]),50)
n.create_subscription(Odometry,'/odom',lambda m:O.append(m.pose.pose.position.z),50)
t=time.time()
while time.time()-t<4: rclpy.spin_once(n,timeout_sec=0.02)
q=np.degrees(np.array(J).mean(0)).reshape(4,3).round(1)
print('knee/hipy (deg):',q[:,1:].tolist(),' z %.3f'%np.mean(O))
