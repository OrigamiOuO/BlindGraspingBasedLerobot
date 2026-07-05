"""
Last modified date: 2023.02.23
Author: Ruicheng Wang, Jialiang Zhang
Description: Class ObjectModel
"""

import os
import trimesh as tm
import torch

import numpy as np


#from torchsdf import index_vertices_by_faces, compute_sdf
from kaolin.metrics.trianglemesh import compute_sdf


def index_vertices_by_faces(vertices_features, faces):
    r"""Index vertex features to convert per vertex tensor to per vertex per face tensor.

    Args:
        vertices_features (torch.FloatTensor):
            vertices features, of shape
            :math:`(\text{batch_size}, \text{num_points}, \text{knum})`,
            ``knum`` is feature dimension, the features could be xyz position,
            rgb color, or even neural network features.
        faces (torch.LongTensor):
            face index, of shape :math:`(\text{num_faces}, \text{num_vertices})`.
    Returns:
        (torch.FloatTensor):
            the face features, of shape
            :math:`(\text{batch_size}, \text{num_faces}, \text{num_vertices}, \text{knum})`.
    """
    assert vertices_features.ndim == 2, \
        "vertices_features must have 2 dimensions of shape (batch_sizenum_points, knum)"
    assert faces.ndim == 2, "faces must have 2 dimensions of shape (num_faces, num_vertices)"
    # input = vertices_features.unsqueeze(2).expand(-1, -1, faces.shape[-1], -1)
    # indices = faces[None, ..., None].expand(
    #     vertices_features.shape[0], -1, -1, vertices_features.shape[-1])
    # return torch.gather(input=input, index=indices, dim=1)
    input = vertices_features.reshape(-1, 1, 3).expand(-1, faces.shape[-1], -1)
    indices = faces[..., None].expand(
        -1, -1, vertices_features.shape[-1])
    return torch.gather(input=input, index=indices, dim=0)


# def compute_sdf(pointclouds, face_vertices):
#     return _UnbatchedTriangleDistanceCuda.apply(pointclouds, face_vertices) # apply means call the forward method


# class _UnbatchedTriangleDistanceCuda(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, points, face_vertices):
#         '''
#         points: (num_points, 3)
#         face_vertices: (num_envs, num_faces, 3, 3) #for trimesh
#         '''
#         num_points = points.shape[0]
#         min_dist = torch.zeros(
#             (num_points), device=points.device, dtype=points.dtype)
#         dist_sign = torch.zeros(
#             (num_points), device=points.device, dtype=torch.int32)
#         normals = torch.zeros(
#             (num_points, 3), device=points.device, dtype=points.dtype)
#         clst_points = torch.zeros(
#             (num_points, 3), device=points.device, dtype=points.dtype)
#         _C.unbatched_triangle_distance_forward_cuda(
#             points, face_vertices, min_dist, dist_sign, normals, clst_points)
#         ctx.save_for_backward(points.contiguous(), clst_points)
#         ctx.mark_non_differentiable(dist_sign, normals, clst_points)
#         return min_dist, dist_sign, normals, clst_points

#     @staticmethod
#     def backward(ctx, grad_dist, grad_dist_sign, grad_normals, grad_clst_points):
#         points, clst_points = ctx.saved_tensors
#         grad_dist = grad_dist.contiguous()
#         grad_points = torch.zeros_like(points)
#         grad_face_vertices = None
#         _C.unbatched_triangle_distance_backward_cuda(
#             grad_dist, points, clst_points, grad_points)
#         return grad_points, grad_face_vertices



class ObjectModel:

    def __init__(self, data_root_path, batch_size_each, device="cuda"):
        """
        Create a Object Model
        
        Parameters
        ----------
        data_root_path: str
            directory to object meshes
        batch_size_each: int
            batch size for each objects
        num_samples: int
            numbers of object surface points, sampled with fps
        device: str | torch.Device
            device for torch tensors
        """

        self.device = device
        self.batch_size_each = batch_size_each
        self.data_root_path = data_root_path

        self.object_code_list = None
        self.object_scale_tensor = None
        self.object_mesh_list = None
        self.object_face_verts_list = None
        #self.scale_choice = torch.tensor([0.06, 0.08, 0.1, 0.12, 0.15], dtype=torch.float, device=self.device)
        # we do not apply scale to the object
        self.scale_choice = torch.tensor([1.0], dtype=torch.float, device=self.device) 

    def simplify(self, meshpath, mesh):
        name = 'decomposed_new1.obj'
        mesh.export(os.path.join(meshpath, name))

    def initialize(self, object_code_list, Selfpath=None):
        """
        Initialize Object Model with list of objects
        
        Choose scales, load meshes, sample surface points
        
        Parameters
        ----------
        object_code_list: list | str
            list of object codes
        """
        if not isinstance(object_code_list, list):
            object_code_list = [object_code_list]
        self.object_code_list = object_code_list
        #self.object_scale_tensor = []
        self.object_mesh_list = []
        self.object_face_verts_list = []
        self.surface_points_tensor = []
        for object_code in object_code_list:
            #self.scale_choice = torch.tensor([0.06, 0.08, 0.1, 0.12, 0.15], dtype=torch.float, device=self.device)
            #self.object_scale_tensor.append(self.scale_choice[torch.randint(0, self.scale_choice.shape[0], (self.batch_size_each, ), device=self.device)])
            if Selfpath==None:
                meshpath = os.path.join(self.data_root_path, object_code, "coacd")
                #temp_mesh = tm.load(os.path.join(self.data_root_path, object_code, "coacd", "decomposed.obj"), force="mesh", process=False)
                temp_mesh = tm.load(os.path.join(self.data_root_path, object_code, "coacd", "decomposed_new1.obj"), force="mesh", process=False)
                '''if len(temp_mesh.faces)>50:
                    temp_mesh = temp_mesh.simplify_quadratic_decimation(50)'''
                # apply scale for obj from ShapeNet
                #temp_mesh.apply_scale(0.07)
                #self.simplify(meshpath, temp_mesh)
                self.object_mesh_list.append(temp_mesh)
            else:
                origin_mesh = tm.load(Selfpath, force='mesh')
                if object_code == 'block':
                    # increase the vertices in block mesh
                    #self.object_mesh_list.append(expand_mesh(origin_mesh, 3)) #8 -> 396
                    self.object_mesh_list.append(origin_mesh)
                else:
                    self.object_mesh_list.append(origin_mesh)
            object_verts = torch.Tensor(self.object_mesh_list[-1].vertices).to(self.device)
            object_faces = torch.Tensor(self.object_mesh_list[-1].faces).long().to(self.device)
            for _ in range(self.batch_size_each):
                self.object_face_verts_list.append(index_vertices_by_faces(object_verts, object_faces))
        #self.object_scale_tensor = torch.stack(self.object_scale_tensor, dim=0)

    def cal_distance(self, x, with_closest_points=False):
        """
        Calculate signed distances from hand contact points to object meshes and return contact normals
        
        Interiors are positive, exteriors are negative
        
        Use our modified Kaolin package
        
        Parameters
        ----------
        x: (B, `n_contact`, 3) torch.Tensor
            hand contact points
        with_closest_points: bool
            whether to return closest points on object meshes
        
        Returns
        -------
        distance: (B, `n_contact`) torch.Tensor
            signed distances from hand contact points to object meshes, inside is positive
        normals: (B, `n_contact`, 3) torch.Tensor
            contact normal vectors defined by gradient
        closest_points: (B, `n_contact`, 3) torch.Tensor
            contact points on object meshes, returned only when `with_closest_points is True`
        """
        n_batches, n_points, _ = x.shape
        distance = []
        normals = []
        closest_points = []
        for i in range(n_batches): #for batch size?
            face_verts = self.object_face_verts_list[i]
            dis, dis_signs, normal, clst_points = compute_sdf(x[i], face_verts)
            if with_closest_points:
                closest_points.append(x[i] - dis.sqrt().unsqueeze(1) * normal)
            dis = torch.sqrt(dis + 1e-8)
            dis = dis * (-dis_signs)
            distance.append(dis)
            normals.append(normal * dis_signs.unsqueeze(1))
            closest_points.append(clst_points)
        distance = torch.stack(distance)
        normals = torch.stack(normals)
        closest_points = torch.stack(closest_points)
        #distance = distance.reshape(-1, n_points)
        #normals = normals.reshape(-1, n_points, 3)
        if with_closest_points:
            closest_points = (torch.stack(closest_points) * scale.unsqueeze(2)).reshape(-1, n_points, 3)
            return distance, normals, closest_points
        return distance, closest_points, normals

    # def get_plotly_data(self, i, color='lightgreen', opacity=0.5, pose=None):
    #     """
    #     Get visualization data for plotly.graph_objects
        
    #     Parameters
    #     ----------
    #     i: int
    #         index of data
    #     color: str
    #         color of mesh
    #     opacity: float
    #         opacity
    #     pose: (4, 4) matrix
    #         homogeneous transformation matrix
        
    #     Returns
    #     -------
    #     data: list
    #         list of plotly.graph_object visualization data
    #     """
    #     model_index = i // self.batch_size_each
    #     #model_scale = self.object_scale_tensor[model_index, i % self.batch_size_each].detach().cpu().numpy()
    #     mesh = self.object_mesh_list[model_index]
    #     #vertices = mesh.vertices * model_scale
    #     if pose is not None:
    #         pose = np.array(pose, dtype=np.float32)
    #         vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
    #     data = go.Mesh3d(x=vertices[:, 0],y=vertices[:, 1], z=vertices[:, 2], i=mesh.faces[:, 0], j=mesh.faces[:, 1], k=mesh.faces[:, 2], color=color, opacity=opacity)
    #     return [data]

    def contact(self, model, thre, candidate=False): #batch_size
        '''
        Judge whether there is a contact
        input:
        hand_model
        thre: float -> threshold of distance
        batch_size: int ?
        
        output:
        contact: bool -> whether there is a contact
        contact_point: tensor(torch.Size([3])) -> closest contact point (used for initialize) or something
        '''
        contact = False
        contact_point = None
        if candidate == True:
            contact_candidates=model
            distances, _ = self.cal_distance(
                    contact_candidates)
            nearest_point_index = distances.argmax(dim=1)
            nearest_distance = torch.gather(
                    distances, 1, nearest_point_index.unsqueeze(1)) 
            for item in nearest_distance:
                if -item<thre:
                    contact=True
                    contact_point=torch.gather(
                        contact_candidates, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))[0][0]
                    return contact, contact_point
        else:
            hand_model=model
            for link_name in hand_model.mesh:
                if len(hand_model.mesh[link_name]['surface_points'])==0:
                    continue
                #expand to execute matrix multiplation
                surface_points = hand_model.current_status[link_name].transform_points(
                    hand_model.mesh[link_name]['surface_points']).expand(1, -1, 3)
                #@: multiplation 4 matrix
                #kinmatics transform for mesh: surface points * translation * rotation
                surface_points = surface_points @ hand_model.global_rotation.transpose(
                    1, 2) + hand_model.global_translation.unsqueeze(1)
                #cal the distance
                distances, _ = self.cal_distance(
                    surface_points)
                #get the max value of distance(min distance) for each batch
                #just 1 index
                nearest_point_index = distances.argmax(dim=1)
                #torch.Size([1, 1])
                nearest_distance = torch.gather(
                    distances, 1, nearest_point_index.unsqueeze(1)) 
                for item in nearest_distance:
                    if -item<thre:
                        contact = True
                        contact_point=torch.gather(
                        surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))[0][0]
                        #earlier terminate
                        return contact, contact_point
        return contact, contact_point
    
    def contact_points(self, model, thre, candidates=False):  #batch_size
        '''
        get contact points
        input:
        model: can be hand model/contact candidates
        thre: float -> distance threshold

        output:
        contact_points: set of contact points
        contact_indexes: list of indexes of contact points -- GLOBAL INDEX

        set the contact vector as well?
        '''

        contact_points=[]
        contact_indexes=[]
        closest = []
        if candidates == True:
            contact_candidates=model
            distances, _ = self.cal_distance(
                    contact_candidates)
            for i in range(distances.shape[1]):
                    if -distances[0][i] < thre:
                        contact_points.append(contact_candidates[0][i])
                        contact_indexes.append(i)
        else:
            hand_model=model
            mark=0  #to mark the number of points
            for i, link_name in enumerate(hand_model.mesh):
                if len(hand_model.mesh[link_name]['surface_points'])==0:
                    continue
                #expand to execute matrix multiplation
                surface_points = hand_model.current_status[link_name].transform_points(
                    hand_model.mesh[link_name]['surface_points']).expand(1, -1, 3)
                #@: multiplation 4 matrix
                #kinmatics transform for mesh: surface points * translation * rotation
                surface_points = surface_points @ hand_model.global_rotation.transpose(
                    1, 2) + hand_model.global_translation.unsqueeze(1)
                #cal the distances -> [1, num_of_points]
                distances, clst_points = self.cal_distance(
                    surface_points)
                '''
                distances -> (num_envs, num_points)
                clst_points -> (num_envs, num_points, 3)
                '''
                for ind in range(distances.shape[0]):
                    mask = torch.norm(surface_points[ind] - clst_points[ind], p=2, dim=-1)<thre
                    if mask.any():
                        if i == 0: # initial situation
                            contact_indexes.append((torch.nonzero(mask).squeeze(1)+mark).cpu().numpy().tolist())
                            contact_points.append((surface_points[ind,mask]).cpu().numpy().tolist())
                            closest.append((clst_points[ind,mask]).cpu().numpy().tolist())
                        else:
                            contact_indexes[ind].extend((torch.nonzero(mask).squeeze(1)+mark).cpu().numpy().tolist())
                            contact_points[ind].extend(surface_points[ind,mask].clone().cpu().detach().numpy().tolist())
                            closest[ind].extend(clst_points[ind,mask].clone().cpu().detach().numpy().tolist())
                    else:
                        if i == 0:
                            contact_indexes.append([])
                            contact_points.append([])
                            closest.append([])
                    
        contact_points=torch.tensor(contact_points).to(self.device)
        contact_indexes=torch.tensor(contact_indexes).to(self.device)
        closest=torch.tensor(closest).to(self.device)
        return contact_points, contact_indexes, closest
    
    def distances(self, model, ft_contact = False, no_palm = False, init = False):
        '''
        return:
        surface points: the surface points of hand (after kinematics)
        dis: distances between these points and obj mesh, positive is inside -> penetration
        clst: their closest points on obj mesh
        '''
        fingertips = ["robot0:ffdistal_child", "robot0:mfdistal_child", "robot0:rfdistal_child", "robot0:lfdistal_child", "robot0:thdistal_child"] #for shadow
        #fingertips = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"] #for leap
        except_link=['robot0:ffknuckle_child',
                    'robot0:mfknuckle_child',
                    'robot0:rfknuckle_child',
                    'robot0:lfknuckle_child',
                    'robot0:thhub_child',
                    'robot0:thbase_child']
        hand_model=model
        dis = torch.tensor([]).to(self.device)
        clst = torch.tensor([]).to(self.device)
        norm = torch.tensor([]).to(self.device)
        surface = torch.tensor([]).to(self.device)
        cord = torch.tensor([]).to(self.device)
        cord_dict = {}
        mark = 0
        for i, link_name in enumerate(hand_model.mesh):
            if hand_model.mesh[link_name]['surface_points'].shape[0] == 0:
                continue
            if link_name in except_link:
                continue
            if ft_contact:
                if link_name not in fingertips:
                    continue
            surface_points = hand_model.current_status[link_name].transform_points(
                hand_model.mesh[link_name]['surface_points']).expand(self.batch_size_each, -1, 3)
                #@: multiplation 4 matrix
                #kinmatics transform for mesh: surface points * translation * rotation
            surface_points = surface_points @ hand_model.global_rotation.transpose(
                1, 2) + hand_model.global_translation.unsqueeze(1)
                #cal the distances -> [1, num_of_points]
            distances, clst_points, normals = self.cal_distance(
                surface_points)
            norm =torch.cat((norm, normals), dim = 1)
            dis = torch.cat((dis, distances), dim = 1)
            clst = torch.cat((clst, clst_points), dim = 1)
            surface = torch.cat((surface, surface_points), dim = 1)
            if init:
                temp_points = surface_points[0]
                # get the points on the side of palm
                cord_ind = temp_points[:, 2].topk(temp_points.shape[0]//2, largest = False).indices + mark
                cord_ind, _ = torch.sort(cord_ind)
                #cord_points = temp_points[cord_ind]
                cord = torch.cat((cord, cord_ind.float()), dim = 0)
                cord_list = cord_ind.cpu().numpy().tolist()
                cord_dict[link_name] = cord_list
                mark += surface_points.shape[1]
        
        if init:
            return dis, clst, surface, norm, cord.long(), cord_dict

        #return dis, clst, surface
        return dis, clst, surface, norm

    def kinematics(self, translation, rotation):
        '''
        maybe TODO: modify for batch case, now we still consider that the object model holds
        only one object mesh


        apply kinematics to the object mesh
        input:
        rotation: torch.Size([B, 3, 3])  // for batch cases replace '1' to 'batch_size'
        translation: torch.Size([B, 3])

        change the vertices and object_face_verts_list
        '''
        #translation.to(self.device)
        for index in range(len(self.object_mesh_list)): # len(self.object_mesh_list) = 0
            verts = torch.Tensor(self.object_mesh_list[index].vertices)
            faces = torch.Tensor(self.object_mesh_list[index].faces).long()

            verts = verts @ rotation.transpose(1, 2) + translation.unsqueeze(1)
            '''self.object_mesh_list[index] = tm.Trimesh(vertices = verts.detach()[0], 
                                                      faces = faces.cpu())'''
            for i in range(len(verts)):
                self.object_face_verts_list[i] = index_vertices_by_faces(verts[i].detach(), 
                                                    faces).to(self.device)
    

