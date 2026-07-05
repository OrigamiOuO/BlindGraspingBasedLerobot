"""
Last modified date: 2025.11.26
Author: Ruicheng Wang
Description: Class HandModelMJCFLite, for visualization only
"""

import os
import torch
from utils.tactile_sim.rot6d import robust_compute_rotation_matrix_from_ortho6d
import pytorch_kinematics as pk
import trimesh
import numpy as np

# import pytorch3d.structures
# import pytorch3d.ops
import pathlib


class HandModelMJCFLite:
    def __init__(self, mjcf_path, mesh_path=None, device='cpu', n_surface_points = 0):
        """
        Create a Lite Hand Model for a MJCF robot
        
        Parameters
        ----------
        mjcf_path: str
            path to mjcf file
        mesh_path: str
            path to mesh directory
        device: str | torch.Device
            device for torch tensors
        """

        self.device = device
        suffix = pathlib.Path(mjcf_path).suffix.lower()          
        is_urdf = suffix == '.urdf'
        is_mjcf = suffix == '.xml' 
            
        if is_urdf:
            self.chain = pk.build_chain_from_urdf(
                open(mjcf_path, 'rb').read()).to(dtype=torch.float, device=device)
        elif is_mjcf:
            self.chain = pk.build_chain_from_mjcf(
                open(mjcf_path).read()).to(dtype=torch.float, device=device)
        else:
            raise ValueError(f"Unknown model format: {suffix} (only .urdf/.xml supported)")
        self.n_dofs = len(self.chain.get_joint_parameter_names())

        self.mesh = {}
        areas = {}

        limits = {
            '0': [-1.047, 1.047],
            '1': [-0.314, 2.23],
            '2': [-0.506, 1.885],
            '3': [-0.366, 2.042],
            '4': [-1.047, 1.047],
            '5': [-0.314, 2.23],
            '6': [-0.506, 1.885],
            '7': [-0.366, 2.042],
            '8': [-1.047, 1.047],
            '9': [-0.314, 2.23],
            '10': [-0.506, 1.885],
            '11': [-0.366, 2.042],
            '12': [-0.349, 2.094],
            '13': [-0.47, 2.443],
            '14': [-1.20, 1.90],
            '15': [-1.34, 1.88],
        }

        def build_mesh_recurse(body):
            if (len(body.link.visuals) > 0):
                link_vertices = []
                link_faces = []
                n_link_vertices = 0
                for visual in body.link.visuals:
                    if visual.geom_param is None:
                        continue
                    # print(visual.geom_param[0])
                    link_mesh = trimesh.load_mesh(os.path.join(mesh_path, visual.geom_param[0]), process=False)
                    vertices = torch.tensor(
                        link_mesh.vertices, dtype=torch.float, device=device)
                    faces = torch.tensor(
                        link_mesh.faces, dtype=torch.float, device=device)
                    pos = visual.offset.to(dtype=torch.float, device=device)
                    vertices = pos.transform_points(vertices)
                    link_vertices.append(vertices)
                    link_faces.append(faces + n_link_vertices)
                    n_link_vertices += len(vertices)
                if len(link_vertices) != 0:
                    link_vertices = torch.cat(link_vertices, dim=0)
                    link_faces = torch.cat(link_faces, dim=0)
                    self.mesh[body.link.name] = {'vertices': link_vertices,
                                                'faces': link_faces,
                                                }
                    areas[body.link.name] = trimesh.Trimesh(link_vertices.cpu().numpy(), link_faces.cpu().numpy()).area.item()
            for children in body.children:
                build_mesh_recurse(children)
        build_mesh_recurse(self.chain._root)

        self.joints_names = []
        self.joints_lower = []
        self.joints_upper = []

        def set_joint_range_recurse(body):
            if body.joint.joint_type != "fixed":
                self.joints_names.append(body.joint.name)
                self.joints_lower.append(torch.tensor(limits[body.joint.name][0]))
                self.joints_upper.append(torch.tensor(limits[body.joint.name][1]))
            for children in body.children:
                set_joint_range_recurse(children)
        set_joint_range_recurse(self.chain._root)
        self.joints_lower = torch.stack(
            self.joints_lower).float().to(device)
        self.joints_upper = torch.stack(
            self.joints_upper).float().to(device)

        total_area = sum(areas.values())
        num_samples = dict([(link_name, int(areas[link_name] / total_area * n_surface_points)) for link_name in self.mesh])  
        num_samples[list(num_samples.keys())[0]] += n_surface_points - sum(num_samples.values())  #list(num_samples.keys())[0] --> palm?
        for link_name in self.mesh:
            if num_samples[link_name] == 0:  #there will not be sample points
                self.mesh[link_name]['surface_points'] = torch.tensor([], dtype=torch.float, device=device).reshape(0, 3)
                continue
            # potential option: directly sample surface points from object mesh
            samples_num = min(num_samples[link_name], len(self.mesh[link_name]['vertices']))
            vertices = self.mesh[link_name]['vertices'].cpu().numpy()
            faces = self.mesh[link_name]['faces'].cpu().numpy()
            mesh = trimesh.Trimesh(vertices, faces)
            surface_points, _ = trimesh.sample.sample_surface_even(mesh, samples_num)
            self.mesh[link_name]['surface_points'] = torch.tensor(surface_points).float().to(device)
            # sample points from a denser mesh
            # mesh = pytorch3d.structures.Meshes(self.mesh[link_name]['vertices'].unsqueeze(0), self.mesh[link_name]['faces'].unsqueeze(0))
            # dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh, num_samples=100 * num_samples[link_name])
            # surface_points = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=num_samples[link_name])[0][0]
            # surface_points.to(dtype=float, device=device)
            # self.mesh[link_name]['surface_points'] = surface_points

        self.hand_pose = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None

    def add_sensor_pts(self, pt_file=None):
        if pt_file is None:
            pt_file = os.path.join(os.path.dirname(__file__), 'tac-pts.npy')
        '''
        pt_file(.npy): file of sensor pts
        for each fingertip, add the position of eight taxels to the surface points, and record their indices
        self.taxel_ind: dict, indices of the taxel
        self.fsr_ind: indices of fsr
        '''
        # added
        self.current_status = self.chain.forward_kinematics(
            torch.zeros(1, 16).to(self.joints_lower.device))
        
        fingertips = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
        # collected points follow this order
        fsrs = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3", "thumb_fingertip", "thumb_dip", "palm_lower"]
        pt_dict = {}
        tac_pts = np.load(pt_file) # np.array(44, 3)
        num_taxels = 32
        radio = 0.02
        for i, name in enumerate(fingertips):
            mark = i*8
            pt_dict[name] = torch.tensor(tac_pts[mark: mark+8])
        self.fsr_ind = {}
        self.taxel_ind = {}
        for link_name in pt_dict.keys():
            self.taxel_ind[link_name] = []
            pts = pt_dict[link_name].float().to(self.mesh[link_name]['surface_points'].device) #tensor [8, 3]
            surface_pts = self.mesh[link_name]['surface_points']  #[n, 3]
            num_pts = surface_pts.shape[0]

            # +++ added, inverse kinematics
            inverse = self.current_status[link_name].inverse()
            # taxel pts before fk
            ori_pts = inverse.transform_points(pts)

            self.mesh[link_name]['surface_points'] = torch.cat((self.mesh[link_name]['surface_points'], ori_pts))
            self.taxel_ind[link_name].append(num_pts)
            self.taxel_ind[link_name].append(num_pts+8)
        
        for i, name in enumerate(fsrs):
            self.fsr_ind[name] = []
            surface_pts = self.mesh[name]['surface_points']  #[n, 3]
            if name == 'palm_lower':
                pts1 = self.current_status[name].transform_points(
                    surface_pts)
                fsr_pts = torch.tensor(tac_pts[num_taxels + i: ]).to(surface_pts.device)
                for j, fsr_pt in enumerate(fsr_pts):
                    dis = torch.norm(pts1 - fsr_pt.unsqueeze(0), p=2, dim=-1)
                    mask = dis <= radio  #[n]
                    ind = mask.nonzero(as_tuple=False).view(-1)
                    if ind.shape[0] == 0:
                        ind = torch.arange(surface_pts.shape[0], device=surface_pts.device)
                    self.fsr_ind[name].append(ind)
                    '''if j==0:
                        self.fsr_ind[name] = ind
                    else:
                        self.fsr_ind[name] = torch.cat((self.fsr_ind[name], ind))'''
            else:
                # get the points that are within the range of fsr
                fsr_pt = torch.tensor(tac_pts[num_taxels + i]).to(surface_pts.device)
                pts1 = self.current_status[name].transform_points(
                    surface_pts)
                dis = torch.norm(pts1 - fsr_pt.unsqueeze(0), p=2, dim=-1)
                mask = dis <= radio  #[n]
                ind = mask.nonzero(as_tuple=False).view(-1)
                if ind.shape[0] == 0:
                    ind = torch.arange(surface_pts.shape[0], device=surface_pts.device)
                self.fsr_ind[name].append(ind)
        # print(self.fsr_ind)
                

    def set_parameters(self, hand_pose):
        """
        Set translation, rotation, and joint angles of grasps
        
        Parameters
        ----------
        hand_pose: (B, 3+6+`n_dofs`) torch.FloatTensor
            translation, rotation in rot6d, and joint angles
        """
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad:
            self.hand_pose.retain_grad()
        self.global_translation = self.hand_pose[:, 0:3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(
            self.hand_pose[:, 3:9])
        self.current_status = self.chain.forward_kinematics(
            self.hand_pose[:, 9:])

    def get_trimesh_data(self, i):
        """
        Get full mesh
        
        Returns
        -------
        data: trimesh.Trimesh
        """
        data = trimesh.Trimesh()
        for link_name in self.mesh:
            v = self.current_status[link_name].transform_points(
                self.mesh[link_name]['vertices'])
            if len(v.shape) == 3:
                v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = self.mesh[link_name]['faces'].detach().cpu()
            data += trimesh.Trimesh(vertices=v, faces=f)
        return data
