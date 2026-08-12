#!/usr/bin/env python3
"""Genesis Sim Bridge – Realistic Martian Terrain Edition.

Terrain layout (concentric zones from spawn):
  Zone 0  Spawn Pad     0-2 m   flat sandy ground
  Zone 1  Pebble Field  2-6 m   fine gravel + small rigid rocks
  Zone 2  Rocky Terrain  6-12 m  medium boulders on rough ground
  Zone 3  Boulder Field  12+ m   large rough rocks

Hill:  rigid terrain ramp overlaid with MPM Sand (loose soil).
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster
import genesis as gs
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory


class GenesisSimNode(Node):
    def __init__(self):
        super().__init__('genesis_sim_node')

        # ── ROS 2 Parameters ────────────────────────────────────────
        self.declare_parameter('dt', 0.004)
        self.declare_parameter('substeps', 10)
        self.declare_parameter('gravity', [0.0, 0.0, -9.81])

        # Control gains
        self.declare_parameter('kp_steer', 15.0)
        self.declare_parameter('kv_steer', 2.0)
        self.declare_parameter('kp_drive', 8.0)
        self.declare_parameter('kv_drive', 1.0)

        # Terrain geometry
        self.declare_parameter('terrain_size', 20.0)
        self.declare_parameter('terrain_resolution', 0.1)

        # Hill / loose soil
        self.declare_parameter('hill_slope_deg', 25.0)
        self.declare_parameter('hill_width', 3.0)
        self.declare_parameter('hill_center_x', 6.0)
        self.declare_parameter('hill_center_y', 0.0)
        self.declare_parameter('mpm_max_particles', 150000)

        # Rock scatter counts
        self.declare_parameter('pebble_count', 60)
        self.declare_parameter('medium_rock_count', 30)
        self.declare_parameter('boulder_count', 12)

        # Colours (Martian palette)
        self.declare_parameter('sand_color', [0.76, 0.55, 0.35])
        self.declare_parameter('rock_color', [0.35, 0.30, 0.25])
        self.declare_parameter('pebble_color', [0.65, 0.50, 0.38])

        # Fetch values
        self.dt = self.get_parameter('dt').value
        self.substeps = self.get_parameter('substeps').value
        self.gravity = self.get_parameter('gravity').value

        # ── Genesis Init ────────────────────────────────────────────
        gs.init(backend=gs.gpu, precision='32')

        t_size = self.get_parameter('terrain_size').value

        # MPM volume bounds: covers the hill area only (saves VRAM)
        hc_x = self.get_parameter('hill_center_x').value
        hc_y = self.get_parameter('hill_center_y').value
        h_width = self.get_parameter('hill_width').value

        self.scene = gs.Scene(
            show_viewer=True,
            sim_options=gs.options.SimOptions(
                dt=self.dt,
                substeps=self.substeps,
                gravity=tuple(self.gravity),
            ),
            mpm_options=gs.options.MPMOptions(
                lower_bound=(
                    hc_x - h_width - 1.0,
                    hc_y - h_width - 1.0,
                    -0.5,
                ),
                upper_bound=(
                    hc_x + h_width + 1.0,
                    hc_y + h_width + 1.0,
                    5.0,
                ),
            ),
        )

        # ── Terrain Heightfield ─────────────────────────────────────
        t_res = self.get_parameter('terrain_resolution').value
        n_grid = int(t_size / t_res)

        x = np.linspace(-t_size / 2, t_size / 2, n_grid)
        y = np.linspace(-t_size / 2, t_size / 2, n_grid)
        X, Y = np.meshgrid(x, y)

        # Distance from centre (used for zone blending)
        R = np.sqrt(X**2 + Y**2)

        # ---- Base: Perlin-ish multi-octave noise for natural look ---
        np.random.seed(42)  # reproducible terrain
        Z = np.zeros_like(X)

        # Octave 1 – broad undulation
        Z += 0.04 * np.sin(0.3 * X + 0.7) * np.cos(0.4 * Y - 0.3)

        # Octave 2 – medium detail
        Z += 0.02 * np.sin(1.2 * X + 2.1) * np.cos(1.5 * Y + 0.8)

        # Octave 3 – fine grain (sand ripples)
        Z += 0.008 * np.sin(5.0 * X) * np.cos(4.5 * Y)

        # ---- Zone-based roughness overlay ---------------------------
        # Zone 1: Pebble noise (2-6 m from center)
        pebble_mask = np.clip((R - 2.0) / 2.0, 0, 1) * np.clip((6.0 - R) / 2.0, 0, 1)
        pebble_noise = np.random.uniform(-0.015, 0.015, (n_grid, n_grid))
        Z += pebble_mask * pebble_noise

        # Zone 2: Rocky bumps (6-12 m)
        rocky_mask = np.clip((R - 5.0) / 2.0, 0, 1) * np.clip((13.0 - R) / 2.0, 0, 1)
        rocky_noise = np.random.uniform(-0.06, 0.06, (n_grid, n_grid))
        # Smooth slightly for natural feel
        rocky_sm = rocky_noise.copy()
        rocky_sm[1:-1, 1:-1] = (
            rocky_noise[:-2, 1:-1] + rocky_noise[2:, 1:-1] +
            rocky_noise[1:-1, :-2] + rocky_noise[1:-1, 2:] +
            rocky_noise[1:-1, 1:-1]
        ) / 5.0
        Z += rocky_mask * rocky_sm

        # Zone 3: Boulder terrain (12+ m)
        boulder_mask = np.clip((R - 11.0) / 2.0, 0, 1)
        boulder_noise = np.random.uniform(-0.15, 0.15, (n_grid, n_grid))
        boulder_sm = boulder_noise.copy()
        for _ in range(2):  # double-smooth for rounded boulders
            tmp = boulder_sm.copy()
            boulder_sm[1:-1, 1:-1] = (
                tmp[:-2, 1:-1] + tmp[2:, 1:-1] +
                tmp[1:-1, :-2] + tmp[1:-1, 2:] +
                tmp[1:-1, 1:-1]
            ) / 5.0
        Z += boulder_mask * boulder_sm

        # ---- Hill (Gaussian ramp) -----------------------------------
        slope_deg = self.get_parameter('hill_slope_deg').value
        slope_tan = np.tan(np.radians(slope_deg))
        hill_height = slope_tan * h_width * np.sqrt(np.e)
        Z_hill = hill_height * np.exp(
            -((X - hc_x)**2 + (Y - hc_y)**2) / (2 * h_width**2)
        )
        Z += Z_hill

        # Ensure non-negative (terrain sits at Z=0 min)
        Z -= Z.min()

        # Convert to integer height-field (vertical_scale = 0.005 m)
        vertical_scale = 0.005
        height_field_int = (Z / vertical_scale).astype(np.int32)

        sand_color = tuple(self.get_parameter('sand_color').value)

        self.terrain = self.scene.add_entity(
            gs.morphs.Terrain(
                height_field=height_field_int,
                horizontal_scale=t_res,
                vertical_scale=vertical_scale,
            ),
            surface=gs.surfaces.Rough(color=sand_color),
        )

        # ── MPM Sand on the hill (loose soil) ────────────────────────
        max_particles = self.get_parameter('mpm_max_particles').value

        # Sand slab sitting on top of the hill
        sand_slab_size = (h_width * 1.6, h_width * 1.6, 0.25)
        sand_z = hill_height * 0.85 + 0.15  # slightly above hill surface

        self.sand = self.scene.add_entity(
            morph=gs.morphs.Box(
                pos=(hc_x, hc_y, sand_z),
                size=sand_slab_size,
            ),
            material=gs.materials.MPM.Sand(
                E=1e6,              # Young's modulus – compacted regolith
                nu=0.2,             # Poisson ratio
                friction_angle=35.0,  # Internal friction (Mars regolith ~30-40°)
                rho=1500.0,         # Density kg/m³ (Mars regolith)
            ),
            surface=gs.surfaces.Rough(
                color=(0.72, 0.50, 0.30),  # Slightly darker than terrain
                vis_mode='particle',
            ),
        )

        # ── Rigid Rock Scatter ──────────────────────────────────────
        pebble_count = self.get_parameter('pebble_count').value
        medium_count = self.get_parameter('medium_rock_count').value
        boulder_count = self.get_parameter('boulder_count').value
        pebble_color = tuple(self.get_parameter('pebble_color').value)
        rock_color = tuple(self.get_parameter('rock_color').value)

        self._scatter_rocks(
            n_grid, t_size, t_res, Z,
            pebble_count, medium_count, boulder_count,
            pebble_color, rock_color,
        )

        # ── URDF Rover ──────────────────────────────────────────────
        pkg_share = get_package_share_directory('genesis_sim')
        urdf_path = os.path.join(pkg_share, 'urdf', 'rover.urdf')
        resolved_urdf_path = '/tmp/resolved_rover.urdf'
        athena_share = get_package_share_directory('athena_description')
        with open(urdf_path, 'r') as f:
            urdf_content = f.read()
        urdf_content = urdf_content.replace(
            'package://athena_description', athena_share
        )
        with open(resolved_urdf_path, 'w') as f:
            f.write(urdf_content)

        self.rover = self.scene.add_entity(
            gs.morphs.URDF(file=resolved_urdf_path, pos=(0, 0, 1.0))
        )

        # ── Build Scene ─────────────────────────────────────────────
        self.scene.build()

        # ── Joint Identification ────────────────────────────────────
        self.steer_joints = [
            'steer_front_left', 'steer_front_right',
            'steer_rear_left', 'steer_rear_right',
        ]
        self.drive_joints = [
            'wheel_front_left_spin', 'wheel_front_right_spin',
            'wheel_rear_left_spin', 'wheel_rear_right_spin',
        ]

        self.steer_dofs = [
            self.rover.get_joint(n).dof_idx_local for n in self.steer_joints
        ]
        self.drive_dofs = [
            self.rover.get_joint(n).dof_idx_local for n in self.drive_joints
        ]

        # PID gains
        kp_s = self.get_parameter('kp_steer').value
        kv_s = self.get_parameter('kv_steer').value
        kp_d = self.get_parameter('kp_drive').value
        kv_d = self.get_parameter('kv_drive').value

        self.rover.set_dofs_kp(kp_s, self.steer_dofs)
        self.rover.set_dofs_kv(kv_s, self.steer_dofs)
        self.rover.set_dofs_kp(kp_d, self.drive_dofs)
        self.rover.set_dofs_kv(kv_d, self.drive_dofs)

        # ── ROS Interface ───────────────────────────────────────────
        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10
        )
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.target_vel = 0.0
        self.target_omega = 0.0

        self.timer = self.create_timer(self.dt, self.sim_step)

        self.get_logger().info(
            'Genesis Sim Bridge Initialized — Martian Terrain Active'
        )

    # ── Rock scatter helper ─────────────────────────────────────────
    def _scatter_rocks(
        self, n_grid, t_size, t_res, Z,
        pebble_count, medium_count, boulder_count,
        pebble_color, rock_color,
    ):
        """Place rigid-body rocks with sizes increasing outward."""
        half = t_size / 2.0

        def _terrain_height_at(px, py):
            """Sample heightfield Z at world coords (px, py)."""
            ix = int((px + half) / t_res)
            iy = int((py + half) / t_res)
            ix = np.clip(ix, 0, n_grid - 1)
            iy = np.clip(iy, 0, n_grid - 1)
            return float(Z[iy, ix])

        def _color_jitter(base, amount=0.06):
            return tuple(
                np.clip(c + np.random.uniform(-amount, amount), 0, 1)
                for c in base
            )

        # --- Zone 1: Pebbles (2-6 m from centre, 2-5 cm) -----------
        for _ in range(pebble_count):
            r = np.random.uniform(2.0, 6.0)
            theta = np.random.uniform(0, 2 * np.pi)
            px, py = r * np.cos(theta), r * np.sin(theta)
            pz = _terrain_height_at(px, py)
            sz = np.random.uniform(0.02, 0.05)

            self.scene.add_entity(
                gs.morphs.Box(
                    pos=(px, py, pz + sz / 2),
                    size=(sz, sz * np.random.uniform(0.6, 1.4), sz * 0.6),
                    fixed=True,
                ),
                surface=gs.surfaces.Rough(color=_color_jitter(pebble_color)),
            )

        # --- Zone 2: Medium rocks (6-12 m, 10-30 cm) ---------------
        for _ in range(medium_count):
            r = np.random.uniform(6.0, 12.0)
            theta = np.random.uniform(0, 2 * np.pi)
            px, py = r * np.cos(theta), r * np.sin(theta)
            pz = _terrain_height_at(px, py)
            sz = np.random.uniform(0.10, 0.30)

            # Alternate sphere / box for shape variety
            if np.random.random() < 0.5:
                morph = gs.morphs.Sphere(
                    pos=(px, py, pz + sz / 2),
                    radius=sz / 2,
                    fixed=True,
                )
            else:
                morph = gs.morphs.Box(
                    pos=(px, py, pz + sz / 2),
                    size=(
                        sz * np.random.uniform(0.7, 1.3),
                        sz * np.random.uniform(0.7, 1.3),
                        sz * np.random.uniform(0.5, 0.9),
                    ),
                    fixed=True,
                )

            self.scene.add_entity(
                morph,
                surface=gs.surfaces.Rough(
                    color=_color_jitter(rock_color, 0.08)
                ),
            )

        # --- Zone 3: Boulders (12+ m, 30-80 cm) --------------------
        for _ in range(boulder_count):
            r = np.random.uniform(12.0, half - 1.0)
            theta = np.random.uniform(0, 2 * np.pi)
            px, py = r * np.cos(theta), r * np.sin(theta)
            pz = _terrain_height_at(px, py)
            sz = np.random.uniform(0.30, 0.80)

            morph = gs.morphs.Sphere(
                pos=(px, py, pz + sz * 0.35),
                radius=sz / 2,
                fixed=True,
            )

            # Boulders are darker
            dark = tuple(np.clip(c - 0.08, 0, 1) for c in rock_color)
            self.scene.add_entity(
                morph,
                surface=gs.surfaces.Rough(
                    color=_color_jitter(dark, 0.05)
                ),
            )

    # ── Callbacks ───────────────────────────────────────────────────
    def cmd_vel_callback(self, msg: Twist):
        self.target_vel = msg.linear.x
        self.target_omega = msg.angular.z

    def sim_step(self):
        # Kinematic mapping — differential drive approximation
        v_left = self.target_vel - self.target_omega * 0.5
        v_right = self.target_vel + self.target_omega * 0.5

        steer_angle = self.target_omega * 0.5

        # Wheel radius
        r = 0.115
        w_left = v_left / r
        w_right = v_right / r

        steer_positions = [
            steer_angle, steer_angle, -steer_angle, -steer_angle
        ]
        drive_velocities = [w_left, w_right, w_left, w_right]

        self.rover.control_dofs_position(steer_positions, self.steer_dofs)
        self.rover.control_dofs_velocity(drive_velocities, self.drive_dofs)

        # Step simulation
        self.scene.step()

        # Publish TF and Odometry
        pos = self.rover.get_pos().cpu().numpy()
        quat = self.rover.get_quat().cpu().numpy()  # [w, x, y, z] Genesis

        # Genesis [w,x,y,z] → ROS [x,y,z,w]
        ros_quat = [quat[1], quat[2], quat[3], quat[0]]

        now = self.get_clock().now().to_msg()

        # TF Broadcast
        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = float(pos[0])
        t.transform.translation.y = float(pos[1])
        t.transform.translation.z = float(pos[2])
        t.transform.rotation.x = float(ros_quat[0])
        t.transform.rotation.y = float(ros_quat[1])
        t.transform.rotation.z = float(ros_quat[2])
        t.transform.rotation.w = float(ros_quat[3])
        self.tf_broadcaster.sendTransform(t)

        # Odometry
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(pos[0])
        odom.pose.pose.position.y = float(pos[1])
        odom.pose.pose.position.z = float(pos[2])
        odom.pose.pose.orientation.x = float(ros_quat[0])
        odom.pose.pose.orientation.y = float(ros_quat[1])
        odom.pose.pose.orientation.z = float(ros_quat[2])
        odom.pose.pose.orientation.w = float(ros_quat[3])
        self.odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = GenesisSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
