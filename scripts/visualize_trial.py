#!/usr/bin/env python3
"""
Visualize a single trial npz (cube trajectory + tactile_44) interactively or export as video.

Features:
- Interactive mode: left/right arrow to step frames, shows 3D trajectory and tactile 4x11 map.
- Video export: render all frames and save MP4.

Usage examples:
  Interactive:
    python scripts/visualize_trial.py --npz xiyan_tac_sim/test_data/trial_00063.npz --interactive

  Export video:
    python scripts/visualize_trial.py --npz xiyan_tac_sim/test_data/trial_00063.npz --save-video out.mp4 --fps 20

"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio.v2 as imageio


def load_npz(npz_path: Path):
    d = np.load(str(npz_path))
    required = ['cube_pos', 'tactile_44']
    for r in required:
        if r not in d:
            raise KeyError(f"Missing required key '{r}' in {npz_path}")
    cube = d['cube_pos']  # (T,3)
    tactile = d['tactile_44']  # (T,44)
    return cube, tactile


class TrialVisualizer:
    def __init__(self, cube_pos: np.ndarray, tactile: np.ndarray):
        self.cube = cube_pos
        self.tactile = tactile
        self.T = self.cube.shape[0]
        self.frame = 0

        # prepare figure
        self.fig = plt.figure(figsize=(10, 5))
        self.ax3 = self.fig.add_subplot(1, 2, 1, projection='3d')
        self.ax2 = self.fig.add_subplot(1, 2, 2)

        # 3D plot initial
        self.line, = self.ax3.plot(self.cube[:, 0], self.cube[:, 1], self.cube[:, 2], color='gray', alpha=0.6)
        self.curr_point = self.ax3.scatter([self.cube[0, 0]], [self.cube[0, 1]], [self.cube[0, 2]], color='red', s=50)
        self.ax3.set_xlabel('x'); self.ax3.set_ylabel('y'); self.ax3.set_zlabel('z')
        self._autoscale_3d()

        # tactile image (reshape 44 -> 4x11)
        self.tactile_shape = (4, 11)
        self.im = self.ax2.imshow(self.tactile[0].reshape(self.tactile_shape), vmin=0.0, vmax=1.0, cmap='viridis')
        self.ax2.set_title(f'Frame 0 / {self.T-1}')
        plt.colorbar(self.im, ax=self.ax2, fraction=0.046, pad=0.04)

    def _autoscale_3d(self):
        # Set equal aspect and limits around data
        x, y, z = self.cube[:, 0], self.cube[:, 1], self.cube[:, 2]
        for ax, arr, name in ((self.ax3, x, 'x'), (self.ax3, y, 'y'), (self.ax3, z, 'z')):
            pass
        xmin, xmax = x.min(), x.max()
        ymin, ymax = y.min(), y.max()
        zmin, zmax = z.min(), z.max()
        mx = max(xmax - xmin, ymax - ymin, zmax - zmin)
        if mx == 0:
            mx = 1e-3
        xc = 0.5 * (xmin + xmax)
        yc = 0.5 * (ymin + ymax)
        zc = 0.5 * (zmin + zmax)

        # self.ax3.set_xlim(xc - mx/2, xc + mx/2)
        # self.ax3.set_ylim(yc - mx/2, yc + mx/2)
        # self.ax3.set_zlim(zc - mx/2, zc + mx/2)

        self.ax3.set_xlim(xc - 0.2, xc + 0.2)
        self.ax3.set_ylim(yc - 0.2, yc + 0.2)
        self.ax3.set_zlim(0.0, 0.4)        

    def update_frame(self, idx: int):
        idx = int(np.clip(idx, 0, self.T-1))
        self.frame = idx
        # update 3d current point
        self.curr_point.remove()
        self.curr_point = self.ax3.scatter([self.cube[idx, 0]], [self.cube[idx, 1]], [self.cube[idx, 2]], color='red', s=50)
        # update tactile
        t = self.tactile[idx]
        try:
            self.im.set_data(t.reshape(self.tactile_shape))
        except Exception:
            # fallback to 1D reshape
            self.im.set_data(t.reshape(self.tactile_shape))
        self.ax2.set_title(f'Frame {idx} / {self.T-1}')

    def on_key(self, event):
        if event.key == 'right':
            self.update_frame(self.frame + 1)
            self.fig.canvas.draw_idle()
        elif event.key == 'left':
            self.update_frame(self.frame - 1)
            self.fig.canvas.draw_idle()

    def show_interactive(self, start_frame=0):
        self.update_frame(start_frame)
        # switch backend for interactive viewing
        plt.ion()
        # connect key events
        cid = self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        plt.show()

    def render_frame_png(self, idx: int):
        self.update_frame(idx)
        # draw and get RGB buffer
        self.fig.canvas.draw()
        # Use print_to_buffer() which returns an ARGB buffer for Agg backend
        try:
            buf, (w, h) = self.fig.canvas.print_to_buffer()
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
            # buf format is ARGB -> convert to RGB
            rgb = arr[:, :, [1, 2, 3]]
            return rgb
        except Exception:
            # Fallback: try tostring_argb
            try:
                w, h = self.fig.canvas.get_width_height()
                buf = np.frombuffer(self.fig.canvas.tostring_argb(), dtype=np.uint8)
                arr = buf.reshape((h, w, 4))
                rgb = arr[:, :, [1, 2, 3]]
                return rgb
            except Exception as e:
                raise RuntimeError(f"Failed to capture figure buffer: {e}")


def export_video(cube, tactile, out_path: Path, fps=20):
    vis = TrialVisualizer(cube, tactile)
    writer = imageio.get_writer(str(out_path), fps=fps, codec='libx264', quality=8)
    try:
        for i in range(vis.T):
            img = vis.render_frame_png(i)
            writer.append_data(img)
            print(f"Rendered frame {i+1}/{vis.T}", end='\r')
    finally:
        writer.close()
    print('\nSaved video to', out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, required=True, help='Path to trial_XXXXX.npz')
    parser.add_argument('--interactive', action='store_true', help='Open interactive viewer (left/right keys)')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--save-video', type=str, default=None, help='If set, render all frames to MP4')
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()

    npz_path = Path(args.npz)
    cube, tactile = load_npz(npz_path)

    if args.save_video:
        out = Path(args.save_video)
        export_video(cube, tactile, out, fps=args.fps)
        return

    # Interactive mode
    vis = TrialVisualizer(cube, tactile)
    # For interactive backend, switch to default interactive backend
    # Recreate figure with interactive backend
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt_int
    plt_int.close('all')
    vis = TrialVisualizer(cube, tactile)
    vis.show_interactive(start_frame=args.start_frame)


if __name__ == '__main__':
    main()
