import torch
import numpy as np
import math
# from pytorch3d.ops import sample_farthest_points
import torch.nn.functional as F


class RBF:
    def __init__(self, sigma, alpha = 1000):
        self.sigma = sigma
        self.alpha = alpha
        pass

    def kernal(self, distances):
        '''
        distances: distances between one center point and other points
        '''
        mid_d = distances **2
        mid_d /= (2*self.sigma**2)
        res = torch.exp(-mid_d)
        return res
    
    def kernal1(self, distances):
        mid_d = distances **2
        mid_d /= self.sigma**2
        mid_d = torch.exp(-mid_d)
        res = mid_d/(self.sigma * math.pi**(1/2))**3
        '''mid_res = torch.zeros_like(res)
        mask = distances==0
        mid_res[mask] = res[mask]'''
        return res 

    def kernal2(self, distances):
        #alpha = 1/(self.sigma * 2)
        #ell = self.sigma

        alpha = 250
        ell = 0.01

        mid_d = distances **2
        mid_d /= (2*ell**2)
        res = torch.exp(-mid_d) * torch.exp(-alpha*distances)
        return res
    
    def kernel(self, distances):
        return self.kernal(distances)

    def matern_kernal(self, distances, nu = 1.5):
        '''
        ell: related to stiffness
        alpha: related to damping
        '''

        ell = self.sigma
        alpha = 1/self.sigma


        matern_dist = math.sqrt(2 * nu) * distances / ell
        matern_term = torch.pow(matern_dist, nu) * torch.exp(-matern_dist)

        # damping term
        dampint_term = torch.exp(-alpha * distances)

        res = matern_term * dampint_term

        mid_res = torch.ones_like(res)
        mask = distances!=0
        mid_res[mask] = res[mask]

        return mid_res

    def set_sigma(self, sigma):
        self.sigma = sigma

    def forward(self, centers, points, forces):
        '''
        centers->tensor(B, num_centers, 3)
        points->tensor(B, num_points, 3)
        forces->tenspr(B, num_points)

        return: 
            res->tensor(B, num_centers)
        '''
        res = torch.zeros(forces.shape[0], centers.shape[1]) #(B, num_centers)
        for i in range(centers.shape[1]):
            distances = torch.norm(centers[:, i].unsqueeze(1) - points, p=2, dim=-1)
            weight = self.kernal(distances) #[B, num_points]
            mid = weight * forces 
            enc = torch.sum(mid, dim=-1)
            res[:, i] = enc
        return res
        pass

    def forward1(self, centers, points, forces):
        '''
        centers -> tensor(B, num_centers, 3)
        points -> tensor(B, num_points, 3)
        forces -> tensor(B, num_points)

        return: 
            res -> tensor(B, num_centers)
        '''
        # Calculate pairwise distances between all centers and points
        distances = torch.norm(
            centers.unsqueeze(2) - points.unsqueeze(1), p=2, dim=-1
        )  # Shape: (B, num_centers, num_points)

        # Apply kernel function to calculate weights
        weights = self.kernal2(distances)  # Shape: (B, num_centers, num_points)

        # Weighted sum of forces
        weighted_forces = weights * forces.unsqueeze(1)  # Shape: (B, num_centers, num_points)
        res = torch.sum(weighted_forces, dim=-1)  # Shape: (B, num_centers)

        return res

    def forward_strain(self, centers, points, forces_):
        '''
        centers->tensor(B, num_centers, 3)
        points->tensor(B, num_points, 3)
        forces_->tensor(B, num_points, 3)

        return: 
            res->tensor(B, num_centers, 3)
        '''
        res = torch.zeros(forces_.shape[0], centers.shape[1], 3) #(B, num_centers, 3)
        for i in range(centers.shape[1]):
            distances = torch.norm(centers[:, i].unsqueeze(1) - points, p=2, dim=-1)
            weight = self.kernal(distances) #(B, num_points)
            mid = weight.unsqueeze(-1) * forces_   # (B, num_points, 3)
            enc = torch.sum(mid, dim=1)
            res[:, i] = enc
        return res
        pass
    
    def forward_strain1(self, centers, points, forces_):
        '''
        centers->tensor(B, num_centers, 3)
        points->tensor(B, num_points, 3)
        forces_->tensor(B, num_points, 3)

        return: 
            res->tensor(B, num_centers, 3)
        '''
        # Calculate pairwise distances between all centers and points
        distances = torch.norm(
            centers.unsqueeze(2) - points.unsqueeze(1), p=2, dim=-1
        )  # Shape: (B, num_centers, num_points)

        # Apply kernel function to calculate weights
        weights = self.kernal(distances)  # Shape: (B, num_centers, num_points)

        # Weighted sum of forces
        weighted_forces = weights.unsqueeze(-1) * forces_.unsqueeze(1)  # (B, num_centers, num_points, 3)
        res = torch.sum(weighted_forces, dim=2)  # (B, num_centers, 3)

        return res

    def forward_strain2(self, centers, points, forces_):
        distances = torch.norm(
            centers.unsqueeze(2) - points.unsqueeze(1), p=2, dim=-1
        )  # Shape: (B, num_centers, num_points)
        #weights = self.matern_kernal(distances) 
        weights = self.kernal2(distances) 
        mid_res = weights.unsqueeze(-1) * forces_.unsqueeze(1)  # (B, num_centers, num_points, 3)
        #sum_weight = torch.sum(weights, dim=2).unsqueeze(-1)
        res = (torch.sum(mid_res, dim=2)) / torch.sum(weights, dim=2).unsqueeze(-1) #(B, num_centers, 3)
        #res = torch.sum(mid_res, dim=2)
        return res
    
    '''def forward_strain2(self, centers, points, forces_):
        distances = torch.norm(
            centers.unsqueeze(2) - points.unsqueeze(1), p=2, dim=-1
        )  # Shape: (B, num_centers, num_points)
        weights = self.kernal1(distances) 
        mid_res = weights.unsqueeze(-1) * forces_.unsqueeze(1)  # (B, num_centers, num_points, 3)
        #sum_weight = torch.sum(weights, dim=2).unsqueeze(-1)
        res = torch.sum(mid_res, dim=2) / torch.sum(weights, dim=2).unsqueeze(-1) #(B, num_centers, 3)
        return res'''


def uni_sample(a, b, n):
    uni_points = np.linspace(0, 1, n, endpoint=False)

    mapped_points = a + (b - a) * uni_points
    sampled_integers = np.round(mapped_points)

    return sampled_integers.tolist()

# def space_uni_sample(points, sample_num):
#     '''
#     points: tensor(n, 3)

#     '''
#     res = []

#     num_points = points.shape[0]
#     assert(num_points >= sample_num)

#     xy_coords = points[:, :2]
#     center = xy_coords.mean(dim=0)

#     distances = torch.norm(xy_coords - center, dim=1)
#     center_index_in_part = torch.argmin(distances)
#     first_point = center_index_in_part.item()

#     res += [first_point]
#     if sample_num == 1:
#         return res

#     mask = torch.ones_like(distances, dtype=torch.bool)
#     mask[first_point] = False
#     remain_points = points[mask]

#     remain_xy = remain_points[:, :2]
#     _, fps_indices_in_remaining = sample_farthest_points(remain_xy, K=sample_num-1)

#     remaining_indices_in_part = torch.arange(num_points)[mask]
#     fps_indices_in_part = remaining_indices_in_part[fps_indices_in_remaining]

#     res += fps_indices_in_part.cpu().detach().numpy().tolist()

#     return res
#     pass