#!/usr/bin/env python3
"""
Compute per-channel activation counts for old vs re-simulated tactile.
Outputs a per-episode CSV and an aggregate summary.
"""
import argparse
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.tactile_sim.config import TactileSimConfig
from utils.tactile_sim.models import models

OBJECT_CONFIGS = {
    "Ball": ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_ball.xml",
             "_src/manipulation/xarm_leap_hand/xmls/meshes/ball.obj"),
    "Cube": ("_src/manipulation/xarm_leap_hand/xmls/scene_mjx_cube.xml",
             "_src/manipulation/xarm_leap_hand/xmls/meshes/0.07cube.obj"),
}

OPT_CFG = TactileSimConfig(
    contact_threshold=0.0006974755254900159,
    force_threshold=0.0026208669746344633,
    fsr_force_threshold=0.09456049585130728,
    fsr_force_mode="sum",
    rbf_alpha=426.40682343598684,
)

class Recomputer:
    def __init__(self, obj_name, device="cuda", cfg=None):
        xml_path, obj_mesh_path = OBJECT_CONFIGS[obj_name]
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.device = device
        tactile_cfg = cfg if cfg is not None else TactileSimConfig()
        self.hand_model = models(
            hand_file_path="urdf/leap_hand_right_tactile.urdf",
            hand_mesh_path="urdf/",
            object_root_path=obj_mesh_path,
            device=device,
            tactile_config=tactile_cfg,
        )
        self.hand_model.setup_models("_src/pts/leappts-4000.txt", "_src/pts/leaptaxel-4000.txt", "_src/pts/leapfsr-4000.txt")
        self.hand_model.set_object(obj_mesh_path)

        # get cube body id if exists
        try:
            self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        except Exception:
            self.cube_body_id = None

    def recompute(self, qpos, cube_pos):
        # set qpos and cube pos
        try:
            self.data.qpos[:len(qpos)] = qpos
        except Exception:
            self.data.qpos[:len(qpos)] = qpos[:len(self.data.qpos)]
        if self.cube_body_id is not None:
            # find cube qpos adr
            # best-effort: try to set block if named joint exists
            pass
        mujoco.mj_forward(self.model, self.data)

        # hand and object state vectors as in other script
        hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        hand_pos = self.data.xpos[hand_id]
        hand_quat = self.data.xquat[hand_id]
        hand_vel = self.data.cvel[hand_id]
        hand_state = np.concatenate([hand_pos, hand_quat, hand_vel[3:6], hand_vel[0:3]])

        if self.cube_body_id is not None:
            obj_pos = self.data.xpos[self.cube_body_id]
            obj_quat = self.data.xquat[self.cube_body_id]
            obj_vel = self.data.cvel[self.cube_body_id]
            obj_state = np.concatenate([obj_pos, obj_quat, obj_vel[3:6], obj_vel[0:3]])
        else:
            obj_state = np.zeros(13)

        hand_dof_pos = qpos[6:22] if len(qpos) >= 22 else np.zeros(16)
        link_states = np.zeros((len(self.hand_model.ind2link), 13))

        h_t = torch.tensor(hand_state, dtype=torch.float, device=self.device).unsqueeze(0)
        o_t = torch.tensor(obj_state, dtype=torch.float, device=self.device).unsqueeze(0)
        d_t = torch.tensor(hand_dof_pos, dtype=torch.float, device=self.device).unsqueeze(0)
        l_t = torch.tensor(link_states, dtype=torch.float, device=self.device).unsqueeze(0)

        with torch.no_grad():
            fsr, taxel_raw, taxel_bin = self.hand_model.cal_tactile_info(h_t, o_t, d_t, l_t)
        return fsr.squeeze(0).cpu().numpy(), taxel_bin.squeeze(0).cpu().numpy()


def extract_old_taxel(step, n_channels=44):
    # Try common keys
    if "tactile_taxel" in step and step["tactile_taxel"] is not None:
        arr = np.asarray(step["tactile_taxel"])
        if arr.size == n_channels:
            return arr.astype(float)
        # sometimes stored as nested or different shape
        try:
            return arr.reshape(-1)[:n_channels].astype(float)
        except Exception:
            pass
    if "tactile_taxel_sparse" in step and step["tactile_taxel_sparse"] is not None:
        sparse = step["tactile_taxel_sparse"]
        out = np.zeros(n_channels, dtype=float)
        sp = np.asarray(sparse)
        if sp.ndim == 2 and sp.shape[1] >= 2:
            # assume first col idx, last col val
            idx = sp[:, 0].astype(int)
            val = sp[:, -1].astype(float)
            for i, v in zip(idx, val):
                if 0 <= i < n_channels:
                    out[i] = v
            return out
        else:
            # try iterate items
            try:
                for it in sparse:
                    if isinstance(it, (list, tuple)) and len(it) >= 2:
                        idx = int(it[0]); val = float(it[-1])
                        if 0 <= idx < n_channels:
                            out[idx] = val
                return out
            except Exception:
                return out
    # fallback zeros
    return np.zeros(n_channels, dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", nargs="+", default=["Ball", "Cube"])
    parser.add_argument("--episodes", nargs="+", type=int, default=[1,5])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--old-channels", type=int, default=44)
    args = parser.parse_args()

    grand_old_counts = None
    grand_new_counts = None

    for obj in args.objects:
        rec = Recomputer(obj, device=args.device, cfg=OPT_CFG)
        for ep in args.episodes:
            pkl = Path(f"dataset/{obj}/episode_{ep:03d}.pkl")
            if not pkl.exists():
                print(f"[skip] {pkl} not found")
                continue
            with pkl.open("rb") as f:
                ep_data = pickle.load(f)
            old_counts = None
            new_counts = None
            for step in ep_data:
                old_tax = extract_old_taxel(step, n_channels=args.old_channels)
                # initialize per-episode old_counts based on detected length
                if old_counts is None:
                    old_counts = np.zeros(len(old_tax), dtype=int)
                old_activated = (old_tax > 0)
                # broadcast-safe add (ensure shapes match)
                if old_counts.size == old_activated.size:
                    old_counts += old_activated.astype(int)
                else:
                    # resize to max and add
                    mx = max(old_counts.size, old_activated.size)
                    tmp = np.zeros(mx, dtype=int)
                    tmp[:old_counts.size] = old_counts
                    tmp2 = np.zeros(mx, dtype=int)
                    tmp2[:old_activated.size] = old_activated.astype(int)
                    old_counts = tmp + tmp2

                qpos = step["qpos"]
                cube_pos = step.get("cube_pos", np.zeros(7))
                try:
                    new_fsr, new_tax_bin = rec.recompute(qpos, cube_pos)
                except Exception as e:
                    print(f"[error recompute] {obj} ep{ep:03d}: {e}")
                    new_tax_bin = np.zeros(0, dtype=int)
                if new_counts is None:
                    new_counts = np.zeros(len(new_tax_bin), dtype=int)
                if new_tax_bin.size > 0:
                    new_counts += (new_tax_bin > 0).astype(int)

            # print per-channel summary for this episode
            print(f"{obj} ep{ep:03d}: old_channels={len(old_counts)}, new_channels={len(new_counts)}")
            print("old_channel_index,old_count")
            for i, c in enumerate(old_counts.tolist()):
                print(f"old,{ep},{i},{c}")
            print("new_channel_index,new_count")
            for i, c in enumerate(new_counts.tolist()):
                print(f"new,{ep},{i},{c}")

            if grand_old_counts is None:
                grand_old_counts = old_counts.copy()
            else:
                grand_old_counts += old_counts
            if grand_new_counts is None:
                grand_new_counts = new_counts.copy()
            else:
                if grand_new_counts.size != new_counts.size:
                    # pad shorter
                    maxlen = max(grand_new_counts.size, new_counts.size)
                    tmp = np.zeros(maxlen, dtype=int)
                    tmp[:grand_new_counts.size] = grand_new_counts
                    tmp2 = np.zeros(maxlen, dtype=int)
                    tmp2[:new_counts.size] = new_counts
                    grand_new_counts = tmp + tmp2
                else:
                    grand_new_counts += new_counts

    # aggregate print
    print("\nAggregate across processed episodes:")
    if grand_old_counts is not None:
        print("OLD_COUNTS:")
        for i, c in enumerate(grand_old_counts.tolist()):
            print(f"old_all,{i},{c}")
    if grand_new_counts is not None:
        print("NEW_COUNTS:")
        for i, c in enumerate(grand_new_counts.tolist()):
            print(f"new_all,{i},{c}")

if __name__ == '__main__':
    main()
