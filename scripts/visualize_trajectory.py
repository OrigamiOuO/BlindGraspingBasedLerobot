#!/usr/bin/env python3
"""
可视化单个 trial npz 轨迹文件（支持交互式浏览和视频导出）。

数据格式 (results/.../trial_XXXXX.npz):
  - qpos:        (T, 22)  关节位置
  - qvel:        (T, 22)  关节速度
  - tactile_44:  (T, 44)  触觉传感器 (4×11 布局)
  - cube_pose:   (T, 7)   物体位姿 (xyz + wxyz 四元数)
  - sparse_pc:   (T, 44, 4)  稀疏点云 (xyz + 强度值)
  - cube_init / cube_final:  初始/最终物体位姿

交互模式: 方向键 ← → 逐帧浏览, ↑ ↓ 跳10帧, 空格键 播放/暂停
视频导出: --save-video out.mp4

用法:
  python scripts/visualize_trajectory.py --npz results/cont_pretrain_dp_seen/hour/020000/trial_00000.npz --interactive
  python scripts/visualize_trajectory.py --npz ... --save-video out.mp4 --fps 30
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
# imageio is only needed for video export
try:
    import imageio.v2 as imageio
    _HAS_IMAGEIO = True
except ImportError:
    _HAS_IMAGEIO = False


# ── Tactile layout: 44 taxels → (4, 11) ─────────────────────────────
TACTILE_ROWS = 4
TACTILE_COLS = 11
assert TACTILE_ROWS * TACTILE_COLS == 44

# Joint names for Leap Hand (22 joints, approximate)
JOINT_NAMES = [
    "thumb_prox", "thumb_inter", "thumb_dist",
    "index_prox", "index_inter", "index_dist",
    "middle_prox", "middle_inter", "middle_dist",
    "ring_prox", "ring_inter", "ring_dist",
    "little_prox", "little_inter", "little_dist",
    "index_side", "middle_side", "ring_side", "little_side",
    "thumb_side1", "thumb_side2", "palm_curl",
]


def load_trajectory(npz_path: Path) -> dict:
    """加载 npz 轨迹文件并返回包含所有数据的字典。"""
    d = np.load(str(npz_path), allow_pickle=True)
    return {k: d[k] for k in d.keys()}


def quat_to_rotmat(q):
    """将四元数 (wxyz) 转换为 3x3 旋转矩阵。"""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),       2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),       1 - 2*(x*x + y*y)],
    ])


def cube_pose_to_xyz_axes(pose):
    """从 cube_pose (7,) 提取位置和旋转轴。"""
    pos = pose[:3]
    R = quat_to_rotmat(pose[3:7])
    return pos, R


# ── Main Visualizer ─────────────────────────────────────────────────

class TrajectoryVisualizer:
    """可视化 npz 轨迹数据的主类。"""

    def __init__(self, data: dict):
        self.data = data
        self.T = data['qpos'].shape[0]
        self.frame = 0
        self._playing = False
        self._play_timer = None

        # 提取数据
        self.cube_pose = data['cube_pose']        # (T, 7)
        self.tactile = data['tactile_44']          # (T, 44)
        self.qpos = data['qpos']                   # (T, 22)
        self.sparse_pc = data.get('sparse_pc')     # (T, 44, 4) or None

        # 元信息
        self.meta_lines = []
        if 'grid_ix' in data:
            self.meta_lines.append(f"Grid: ({int(data['grid_ix'])}, {int(data['grid_iy'])})")
        if 'rot1_angle_deg' in data:
            self.meta_lines.append(
                f"Rot1: {float(data['rot1_angle_deg']):.0f}° around {str(data['rot1_axis'])}"
            )
        if 'rot2_angle_deg' in data:
            self.meta_lines.append(
                f"Rot2: {float(data['rot2_angle_deg']):.0f}° around {str(data['rot2_axis'])}"
            )
        if 'offset_x' in data and 'offset_y' in data:
            self.meta_lines.append(f"Offset: ({float(data['offset_x']):.3f}, {float(data['offset_y']):.3f})")
        if 'random_rot' in data:
            self.meta_lines.append(f"Random rot: {bool(data['random_rot'])}")

        # 创建图形
        self._build_figure()

    def _build_figure(self):
        """构建所有子图。"""
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.canvas.manager.set_window_title("Trajectory Viewer")

        # ── (1) 3D 物体轨迹 ──
        self.ax_cube = self.fig.add_subplot(2, 3, 1, projection='3d')
        self._setup_3d_plot()

        # ── (2) 触觉热图 (4×11) ──
        self.ax_tactile = self.fig.add_subplot(2, 3, 2)
        self._setup_tactile_plot()

        # ── (3) 触觉随时间变化的热图 ──
        self.ax_tactile_hist = self.fig.add_subplot(2, 3, 3)
        self._setup_tactile_history()

        # ── (4) 关节位置柱状图 ──
        self.ax_joint = self.fig.add_subplot(2, 3, 4)
        self._setup_joint_plot()

        # ── (5) 稀疏点云 (3D) ──
        self.ax_pc = self.fig.add_subplot(2, 3, 5, projection='3d')
        self._setup_pointcloud_plot()

        # ── (6) 物体位姿与触觉统计 ──
        self.ax_stats = self.fig.add_subplot(2, 3, 6)
        self._setup_stats_plot()

        # 信息栏
        self.info_text = self.fig.text(
            0.5, 0.97, "", ha='center', va='top',
            fontsize=11, family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9)
        )

        # 绑定键盘事件
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self.fig.canvas.mpl_connect('close_event', self._on_close)

        # 初始渲染
        self.update_frame(0)

    def _setup_3d_plot(self):
        """设置 3D 物体轨迹子图。"""
        ax = self.ax_cube
        pos = self.cube_pose[:, :3]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 'gray', alpha=0.5, linewidth=1, label='轨迹')
        # 起点/终点标记
        ax.scatter(*pos[0], color='green', s=80, marker='o', label='起点', zorder=5)
        ax.scatter(*pos[-1], color='red', s=80, marker='x', label='终点', zorder=5)
        # 当前帧位置
        self.cube_point = ax.scatter(*pos[0], color='blue', s=120, zorder=10)
        # 物体坐标系
        self.cube_frame_quivers = None

        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.legend(loc='upper left', fontsize=8)
        ax.set_title('物体 3D 轨迹', fontsize=11)

        # 自动范围
        margin = 0.03
        xr = pos[:, 0].max() - pos[:, 0].min()
        yr = pos[:, 1].max() - pos[:, 1].min()
        zr = pos[:, 2].max() - pos[:, 2].min()
        cx, cy, cz = pos.mean(axis=0)
        r = max(xr, yr, zr) / 2 + margin
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
        ax.set_zlim(max(0, cz - r), cz + r)
        ax.view_init(elev=25, azim=-60)

    def _setup_tactile_plot(self):
        """设置当前帧触觉热力图 (4×11)。"""
        ax = self.ax_tactile
        self.tactile_im = ax.imshow(
            np.zeros((TACTILE_ROWS, TACTILE_COLS)),
            vmin=0, vmax=max(1.0, float(self.tactile.max())),
            cmap='viridis', aspect='equal', interpolation='nearest'
        )
        # 添加网格线
        for r in range(TACTILE_ROWS + 1):
            ax.axhline(r - 0.5, color='white', linewidth=0.5, alpha=0.5)
        for c in range(TACTILE_COLS + 1):
            ax.axvline(c - 0.5, color='white', linewidth=0.5, alpha=0.5)
        ax.set_xticks(range(TACTILE_COLS))
        ax.set_yticks(range(TACTILE_ROWS))
        ax.set_xlabel('列'); ax.set_ylabel('行')
        ax.set_title('触觉 (4×11)', fontsize=11)
        self.fig.colorbar(self.tactile_im, ax=ax, fraction=0.046, pad=0.04, label='触觉值')

    def _setup_tactile_history(self):
        """设置触觉历史热图 (所有时间步)."""
        ax = self.ax_tactile_hist
        self.tactile_hist_im = ax.imshow(
            self.tactile.T, aspect='auto', cmap='viridis',
            origin='lower', interpolation='nearest',
            extent=[0, self.T - 1, 0, 44]
        )
        # 当前帧位置线
        self.tactile_hline = ax.axvline(0, color='red', linewidth=1.5, linestyle='--')
        ax.set_xlabel('时间步'); ax.set_ylabel('触觉通道')
        ax.set_title('触觉历史 (44 通道)', fontsize=11)
        self.fig.colorbar(self.tactile_hist_im, ax=ax, fraction=0.046, pad=0.04, label='触觉值')

    def _setup_joint_plot(self):
        """设置关节位置柱状图。"""
        ax = self.ax_joint
        self.joint_bar = ax.bar(
            range(len(JOINT_NAMES)),
            self.qpos[0],
            color='steelblue', alpha=0.85
        )
        ax.set_xticks(range(len(JOINT_NAMES)))
        ax.set_xticklabels(JOINT_NAMES, rotation=45, ha='right', fontsize=6)
        ax.set_ylabel('关节位置 (rad)')
        ax.set_title('关节位置', fontsize=11)
        ax.grid(axis='y', alpha=0.3)

    def _setup_pointcloud_plot(self):
        """设置稀疏点云 3D 子图。"""
        ax = self.ax_pc
        # 初始化散点图
        if self.sparse_pc is not None:
            pts = self.sparse_pc[0]
            valid = pts[:, 3] > 0
            self.pc_scatter = ax.scatter(
                pts[valid, 0], pts[valid, 1], pts[valid, 2],
                c=pts[valid, 3], cmap='hot', s=30, vmin=0, vmax=1
            )
            self.fig.colorbar(self.pc_scatter, ax=ax, fraction=0.046, pad=0.04, label='强度')
        else:
            self.pc_scatter = None
            ax.text(0.5, 0.5, 0.5, 'No point cloud data', ha='center', va='center')
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title('稀疏点云', fontsize=11)

        # 设置范围
        if self.sparse_pc is not None:
            all_pts = self.sparse_pc.reshape(-1, 4)
            valid = all_pts[:, 3] > 0
            if valid.any():
                pts = all_pts[valid, :3]
                center = pts.mean(axis=0)
                r = np.ptp(pts, axis=0).max() / 2 + 0.02
                ax.set_xlim(center[0] - r, center[0] + r)
                ax.set_ylim(center[1] - r, center[1] + r)
                ax.set_zlim(max(0, center[2] - r), center[2] + r)
        ax.view_init(elev=20, azim=-45)

    def _setup_stats_plot(self):
        """设置统计信息子图。"""
        ax = self.ax_stats
        ax.axis('off')

        tactile = self.tactile
        mean_all = tactile.mean()
        max_all = tactile.max()

        time = np.arange(self.T)
        ax.plot(time, tactile.mean(axis=1), 'b-', alpha=0.7, label='均值')
        ax.plot(time, tactile.max(axis=1), 'r-', alpha=0.7, label='最大值')
        ax.fill_between(
            time,
            tactile.mean(axis=1) - tactile.std(axis=1),
            tactile.mean(axis=1) + tactile.std(axis=1),
            alpha=0.2, color='blue', label='±1σ'
        )
        ax.set_xlabel('时间步'); ax.set_ylabel('触觉值')
        ax.set_title(f'触觉统计 (总均值={mean_all:.3f}, 总最大={max_all:.3f})', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # 当前帧指示线
        self.stats_vline = ax.axvline(0, color='red', linewidth=1, linestyle='--', alpha=0.7)

    # ── 帧更新 ──────────────────────────────────────────────────────

    def update_frame(self, idx: int):
        """更新显示到指定帧。"""
        idx = int(np.clip(idx, 0, self.T - 1))
        self.frame = idx

        # (1) 更新 3D 轨迹 - 当前点
        pos = self.cube_pose[:, :3]
        self.cube_point.set_offsets([[pos[idx, 0], pos[idx, 1]]])
        self.cube_point.set_3d_properties(pos[idx, 2], zdir='z')

        # 更新物体坐标系
        if self.cube_frame_quivers is not None:
            for q in self.cube_frame_quivers:
                q.remove()
        p, R = cube_pose_to_xyz_axes(self.cube_pose[idx])
        scale = 0.025
        colors = ['red', 'green', 'blue']
        labels_axes = ['X', 'Y', 'Z']
        self.cube_frame_quivers = []
        for i in range(3):
            q = self.ax_cube.quiver(
                p[0], p[1], p[2],
                R[0, i], R[1, i], R[2, i],
                color=colors[i], length=scale, normalize=True,
                label=f'轴 {labels_axes[i]}' if idx == 0 else ''
            )
            self.cube_frame_quivers.append(q)

        self.ax_cube.set_title(f'物体 3D 轨迹 (帧 {idx}/{self.T - 1})', fontsize=11)

        # (2) 更新触觉 4x11
        t_map = self.tactile[idx].reshape(TACTILE_ROWS, TACTILE_COLS)
        self.tactile_im.set_data(t_map)

        # (3) 更新触觉历史
        self.tactile_hline.set_xdata([idx, idx])

        # (4) 更新关节
        for bar, val in zip(self.joint_bar, self.qpos[idx]):
            bar.set_height(val)

        # (5) 更新点云
        if self.sparse_pc is not None and self.pc_scatter is not None:
            pts = self.sparse_pc[idx]
            valid = pts[:, 3] > 0
            self.pc_scatter.set_offsets(pts[valid, :2])
            self.pc_scatter.set_3d_properties(pts[valid, 2], zdir='z')
            self.pc_scatter.set_array(pts[valid, 3])
            # 自动调整点云范围
            if valid.any():
                vpts = pts[valid, :3]
                center = vpts.mean(axis=0)
                r = np.ptp(vpts, axis=0).max() / 2 + 0.02
                ax = self.ax_pc
                ax.set_xlim(center[0] - r, center[0] + r)
                ax.set_ylim(center[1] - r, center[1] + r)
                ax.set_zlim(max(0, center[2] - r), center[2] + r)

        # (6) 更新统计
        self.stats_vline.set_xdata([idx, idx])

        # 更新标题和元信息
        self._update_info(idx)

        self.fig.canvas.draw_idle()

    def _update_info(self, idx: int):
        """更新信息栏。"""
        tactile_val = self.tactile[idx]
        active = (tactile_val > 0.1).sum()
        lines = [
            f"Frame: {idx:3d} / {self.T - 1}  |  "
            f"触觉激活: {active:2d}/44  |  "
            f"触觉均值: {tactile_val.mean():.3f}  |  "
            f"触觉最大: {tactile_val.max():.3f}  |  "
            f"物体位置: ({self.cube_pose[idx, 0]:.3f}, {self.cube_pose[idx, 1]:.3f}, {self.cube_pose[idx, 2]:.3f})"
        ]
        if self.meta_lines:
            lines.append(" | ".join(self.meta_lines))
        self.info_text.set_text(" | ".join(lines))

    # ── 键盘控制 ────────────────────────────────────────────────────

    def _on_key(self, event):
        if event.key == 'right':
            self.update_frame(self.frame + 1)
        elif event.key == 'left':
            self.update_frame(self.frame - 1)
        elif event.key == 'up':
            self.update_frame(self.frame + 10)
        elif event.key == 'down':
            self.update_frame(self.frame - 10)
        elif event.key == 'home':
            self.update_frame(0)
        elif event.key == 'end':
            self.update_frame(self.T - 1)
        elif event.key == ' ':
            self._toggle_play()
        elif event.key == 'escape':
            self._playing = False

    def _toggle_play(self):
        """切换自动播放。"""
        self._playing = not self._playing
        if self._playing:
            self._play()
        else:
            if self._play_timer:
                self._play_timer.stop()

    def _play(self):
        """自动播放循环。"""
        if not self._playing:
            return
        self.update_frame(self.frame + 1)
        if self.frame >= self.T - 1:
            self._playing = False
            return
        self._play_timer = self.fig.canvas.new_timer(interval=50)
        self._play_timer.add_callback(self._play)
        self._play_timer.start()

    def _on_close(self, event):
        self._playing = False

    # ── 交互模式 ────────────────────────────────────────────────────

    def show_interactive(self, start_frame=0):
        """打开交互式窗口。"""
        self.update_frame(start_frame)
        print("键盘控制: ← → 逐帧  |  ↑ ↓ 跳10帧  |  Home/End 首尾  |  空格 播放/暂停  |  Esc 停止播放")
        plt.show()

    # ── 视频导出 ────────────────────────────────────────────────────

    def render_frame_rgb(self, idx: int) -> np.ndarray:
        """渲染一帧为 RGB 数组。"""
        self.update_frame(idx)
        self.fig.canvas.draw()
        try:
            buf, (w, h) = self.fig.canvas.print_to_buffer()
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
            rgb = arr[:, :, [1, 2, 3]]  # ARGB → RGB
        except Exception:
            w, h = self.fig.canvas.get_width_height()
            buf = self.fig.canvas.tostring_argb()
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
            rgb = arr[:, :, [1, 2, 3]]
        return rgb

    def export_video(self, out_path: Path, fps=20):
        """导出所有帧为 MP4 视频。"""
        if not _HAS_IMAGEIO:
            raise ImportError(
                "需要 imageio 库来导出视频。请安装: pip install imageio[ffmpeg]"
            )
        writer = imageio.get_writer(str(out_path), fps=fps, codec='libx264', quality=8)
        try:
            for i in range(self.T):
                img = self.render_frame_rgb(i)
                writer.append_data(img)
                print(f"  渲染帧 {i + 1}/{self.T}", end='\r')
        finally:
            writer.close()
        print(f"\n✓ 视频已保存: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="可视化 npz 轨迹文件")
    parser.add_argument('--npz', type=str, required=True, help='trial_XXXXX.npz 文件路径')
    parser.add_argument('--interactive', action='store_true', help='打开交互式浏览器')
    parser.add_argument('--start-frame', type=int, default=0, help='起始帧')
    parser.add_argument('--save-video', type=str, default=None, help='导出视频文件路径 (如 out.mp4)')
    parser.add_argument('--fps', type=int, default=20, help='视频帧率')
    parser.add_argument('--backend', type=str, default='TkAgg', help='Matplotlib 后端 (默认 TkAgg)')
    args = parser.parse_args()

    npz_path = Path(args.npz)
    if not npz_path.exists():
        print(f"错误: 文件不存在: {npz_path}")
        return

    print(f"加载轨迹: {npz_path}")
    data = load_trajectory(npz_path)
    print(f"  时间步: {data['qpos'].shape[0]}")
    print(f"  关节数: {data['qpos'].shape[1]}")
    print(f"  触觉通道: {data['tactile_44'].shape[1]}")
    print(f"  物体位姿: {data['cube_pose'].shape}")

    if args.save_video:
        # 视频导出模式 (使用 Agg 后端)
        matplotlib.use('Agg')
        vis = TrajectoryVisualizer(data)
        out = Path(args.save_video)
        vis.export_video(out, fps=args.fps)
    else:
        # 交互模式
        matplotlib.use(args.backend)
        plt.close('all')
        vis = TrajectoryVisualizer(data)
        vis.show_interactive(start_frame=args.start_frame)


if __name__ == '__main__':
    main()
