# Copyright (c) 2018-2023, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import numpy as np
import os
import torch

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym import gymutil

from blindgrasp.utils.torch_jit_utils import scale, unscale, quat_mul, quat_conjugate, quat_from_angle_axis, \
    to_torch, get_axis_params, torch_rand_float, tensor_clamp  

from blindgrasp.tasks.base.vec_task import VecTask

'''#to import'''
'''import sys , os
sys.path.append(os.path.realpath('.'))'''
import transforms3d

#from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

from utils.hand_model_lite_leap_fsr import HandModelMJCFLite
#from utils.object_model_new import ObjectModel
from utils.object_model_multi import ObjectModel

#from utils.trajectory_collector import TrajectoryCollecror

#option: RBF
from utils.rbf import RBF

import math

#option: data collection
import json

#option: add tactile image
import cv2
import time
import random

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# deploy

class ShadowHand(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):

        #option: store success rate
        self.succ_rates = torch.tensor([], device=rl_device)
        self.succ_count = 0
        # count the finished step
        self.count = 0
        self.succ_count = 0
        self.episode_buffer = torch.tensor([], device=rl_device)
        self.stab_buffer = torch.tensor([], device=rl_device)
        self.grasp_buffer = torch.tensor([], device=rl_device)
        #self.force_buff = torch.tensor([], device=rl_device)


        #option: add tactile image
        self.step_count = 0

        self.cfg = cfg

        # use 4 test
        self.flag = False
        # test end

        self.randomize = self.cfg["task"]["randomize"]
        self.randomization_params = self.cfg["task"]["randomization_params"]
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]

        self.dist_reward_scale = self.cfg["env"]["distRewardScale"]
        self.rot_reward_scale = self.cfg["env"]["rotRewardScale"]
        self.action_penalty_scale = self.cfg["env"]["actionPenaltyScale"]
        self.success_tolerance = self.cfg["env"]["successTolerance"]
        self.reach_goal_bonus = self.cfg["env"]["reachGoalBonus"]
        self.fall_dist = self.cfg["env"]["fallDistance"]

        # added
        self.out_dist = self.cfg["env"]["outDistance"] #0.15

        self.fall_penalty = self.cfg["env"]["fallPenalty"]
        self.rot_eps = self.cfg["env"]["rotEps"]

        self.vel_obs_scale = 0.2  # scale factor of velocity based observations
        self.force_torque_obs_scale = 10.0  # scale factor of velocity based observations
        #position
        self.reset_position_noise = self.cfg["env"]["resetPositionNoise"]
        self.reset_rotation_noise = self.cfg["env"]["resetRotationNoise"]
        self.reset_dof_pos_noise = self.cfg["env"]["resetDofPosRandomInterval"]
        self.reset_dof_vel_noise = self.cfg["env"]["resetDofVelRandomInterval"]
        #force
        self.force_scale = self.cfg["env"].get("forceScale", 0.0)
        self.force_prob_range = self.cfg["env"].get("forceProbRange", [0.001, 0.1])
        self.force_decay = self.cfg["env"].get("forceDecay", 0.99)
        self.force_decay_interval = self.cfg["env"].get("forceDecayInterval", 0.08)
        # speed scale? 
        self.shadow_hand_dof_speed_scale = self.cfg["env"]["dofSpeedScale"]
        self.use_relative_control = self.cfg["env"]["useRelativeControl"]
        self.act_moving_average = self.cfg["env"]["actionsMovingAverage"]

        # add part: trans & orientation scale
        self.transition_scale = self.cfg["env"]["transition_scale"]
        self.orientation_scale = self.cfg["env"]["orientation_scale"]
        # add part -end

        self.debug_viz = self.cfg["env"]["enableDebugVis"]

        #exp setup: episode, reset time, etc.
        self.max_episode_length = self.cfg["env"]["episodeLength"]
        self.reset_time = self.cfg["env"].get("resetTime", -1.0)
        self.print_success_stat = self.cfg["env"]["printNumSuccesses"]
        self.max_consecutive_successes = self.cfg["env"]["maxConsecutiveSuccesses"]
        # averange factor or sth?
        self.av_factor = self.cfg["env"].get("averFactor", 0.1)

        self.object_type = self.cfg["env"]["objectType"]

        # added: sensor type
        self.sensor_type = self.cfg["env"].get("sensorType", "strain")

        #pointcloud
        self.pn_agent = self.cfg["env"].get("pnAgent", False)


        self.asset_codes = {
            'apple': "sem-Fruit-b095a1c41447e9da887d2d6e4a6617b3", 
            'orange': "sem-Fruit-cdaccd0978028eef6c80f6a5291c505",
            'banana': "sem-Fruit-5b102f0f4ceccf3aec8b4278552324cf",
            'clock': "sem-TableClock-8ac6b93f8d93c400923ef79fcb120ce8",
            'soap': "sem-SoapBar-8da3c818adf836fcf2c4595240954986",
            'radio': "sem-Radio-7d1f7561729128f41f8d5edb17ddb332",
            'rock': "sem-Rock-386c91ddd48b956f85b5e1f7eb9f2b9c",
            'bowl': "sem-Bowl-2eb4cfc59205bb3a147c505998f546dd",
            'sodacan': "sem-SodaCan-1b36df7ed7ddd974c538fbfc1e40dbe0",
            #'tank': "sem-Tank-9037fb8643165a0f543fc9b228fa4afd",
            'tank': "sem-Tank-cca0b9a74f1e341386459c315bdea98e", 
            #'teapot': "sem-Teapot-c7a70db33a8c900dab5b523beb03efcd",
            'teapot': "sem-Teapot-5a471458da447600fea9cf313bd7758b",
            'battery': "sem-Battery-7ecc6a361de0128ec8de11d571206924",
            'drinkingUtensil': "sem-DrinkingUtensil-1ea9ea99ac8ed233bf355ac8109b9988",
            'food': "sem-FoodItem-1a10ecfcaac04c882d17d82c03b66",
            'light': "sem-LightBulb-f16f59cbfaa7de05ff2eead8e091e281",
            'paper': "sem-ToiletPaper-44e96b3ccbfc0620bcf87cf50cf0a3e4",
            'tissuebox': "sem-TissueBox-670be347dc6411cd3504403c94a7689",
            'camera': "sem-Camera-7bff4fd4dc53de7496dece3f86cb5dd5", 
            'mouse': "sem-ComputerMouse-2a9343e04fa85d132109d639e99c4886",
            'flash': "sem-Flashlight-70cfc22ffe0e9835fc3223d52c1f21a9",
            'gun': "sem-Gun-4beaa2ddef83fdbb36d68c98a2069458",
            'hammer': "sem-Hammer-6a78ea13e605452c8ee45bd8e008284e",
            'ball': "sem-Ball-6e5293cc109eb6a3a06399e706688398",
            'egg1': 'egg',
            'cube': 'cube'
        }

        assert (self.object_type in ["block", "egg", "pen", "ball", "multi"]) or (self.object_type in self.asset_codes.keys())

        self.ignore_z = (self.object_type == "pen")

        ######################################################################
        #### ADD PART: get the thickness of the object, and use it in translation 
        ######################################################################
        self.iniflag=False  #when it is False, means the object is in initial state

        self.asset_files_dict = {
            "block": "urdf/objects/cube_multicolor.urdf",
            #"ball" : "urdf/objects/ball.urdf",
            "egg": "mjcf/open_ai_assets/hand/egg.xml",
            "pen": "mjcf/open_ai_assets/hand/pen.xml"
        }

        self.start_heights = {
            'block': 0.06,
            'sodacan': 0.05,
            'banana': 0.05,
            'teapot': 0.1,
            'tank': 0.08,
            'rock': 0.12,
            'egg1': 0.07,
            'food': 0.06,
            #'apple': 0.06,
            #'light': 0.07
        }

        self.asset_meshes_dict = {
            "block": "./data/meshdata/cube_multicube/meshes/dex_cube.obj",
            "ball": './data/meshdata/cube_multicube/meshes/ball.obj'
        }

        if "asset" in self.cfg["env"]:
            self.asset_files_dict["block"] = self.cfg["env"]["asset"].get("assetFileNameBlock", self.asset_files_dict["block"])
            self.asset_files_dict["egg"] = self.cfg["env"]["asset"].get("assetFileNameEgg", self.asset_files_dict["egg"])
            self.asset_files_dict["pen"] = self.cfg["env"]["asset"].get("assetFileNamePen", self.asset_files_dict["pen"])

        # can be "openai", "full_no_vel", "full", "full_state"
        self.obs_type = self.cfg["env"]["observationType"]

        if not (self.obs_type in ["openai", "full_no_vel", "full", "full_state", "blind"]):
            raise Exception(
                "Unknown type of observations!\nobservationType should be one of: [openai, full_no_vel, full, full_state n blind]")

        print("Obs type:", self.obs_type)

        #try to add new obs, contact vector or num of contact points?
        self.num_obs_dict = {
            "openai": 42,
            "full_no_vel": 77,
            "full": 157,
            "full_state": 209,
            "blind": 56  # 22 dof + 12 fsr + 22 action, taxel readings add later
            #"blind": 198
        }

        self.up_axis = 'z'
        
        self.fingertips = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
        self.root = ["palm_lower"]

        self.fts = self.fingertips
        except_link = []


        # except_link=['robot0:ffknuckle_child',
        #             'robot0:mfknuckle_child',
        #             'robot0:rfknuckle_child',
        #             'robot0:lfknuckle_child',
        #             'robot0:thhub_child',
        #             'robot0:thbase_child']
        # POTENTIAL MODIFY: change finger pos
        #self.fingertips = ["robot0:ffmiddle", "robot0:mfmiddle", "robot0:rfmiddle", "robot0:lfmiddle", "robot0:thmiddle"]
        #self.fts = ["robot0:ffmiddle_child", "robot0:mfmiddle_child", "robot0:rfmiddle_child", "robot0:lfmiddle_child", "robot0:thmiddle_child"]

        self.num_fingertips = len(self.fingertips)

        self.use_vel_obs = False
        self.fingertip_obs = True
        self.asymmetric_obs = self.cfg["env"]["asymmetric_observations"]
        self.contact_obs = self.cfg["env"]["contact_observations"]
        self.num_surface_points = self.cfg["env"]["numSurfacePoints"]
        self.is_testing = self.cfg["env"]["isTesting"]
        self.ft_contact = self.cfg["env"]["fingerTips"]
        self.no_palm = self.cfg["env"]["noPalm"]
        self.blind = self.cfg["env"]["blind"]

        # added: use PCA/RBF
        self.num_force_features = self.cfg["env"]["subFeatures"]
        self.feature_factor = self.num_surface_points/2000
        print(self.feature_factor)
        # added: end

        '''if self.ft_contact:
            #only implement one sensor for each ft
            self.num_force_features = 5 # checked
        elif self.no_palm:
            self.num_force_features = 15'''

        num_states = 0
        if self.asymmetric_obs:
            #num_states = 211
            num_states = 164 
            if self.ft_contact: # checked
                num_states = 159 #17 links, 4 fingertips
            if self.no_palm:
                num_states = 194
            

        self.cfg["env"]["numObservations"] = self.num_obs_dict[self.obs_type]
        if self.obs_type == "blind" and self.contact_obs == False:
            self.cfg["env"]["numObservations"] = 198
        if self.contact_obs == True and self.ft_contact==True: # checked
            self.cfg["env"]["numObservations"] = 124
        if self.contact_obs == True and self.no_palm==True:
            self.cfg["env"]["numObservations"] = 184
        # added force 


        # added diffusion
        #self.collector = TrajectoryCollecror(self.device, self.num_envs, self.cfg["env"]["numObservations"])
        # added end

        if self.blind:
            #self.cfg["env"]["numObservations"] -= 1
            pass
        self.cfg["env"]["numStates"] = num_states
        # To apply the kinematics of the whole hand (i.e., hand root), do we need to add number of actions?  maybe 6? a force and torque?
        # 18 acurators
        #self.cfg["env"]["numActions"] = 24
        self.cfg["env"]["numActions"] = 22   # xarm + leap: 22 dofs total
    

        # setup a hand model to avoid re sampling
        self.hand_model = HandModelMJCFLite(
                mjcf_path='mjcf/leap/leap_hand_right_tactile.urdf',
                mesh_path='mjcf/leap',
                n_surface_points=self.num_surface_points,
                device=rl_device # may change to rl_device
            )
        self.hand_model.add_sensor_pts()

        self.last_dofs = None
        self.max_dofs = None
        self.last_time = None
        
        

        '''with open('./leappoints-4000-2.txt', 'r') as f:
            crap = json.loads(f.read())
            for link in crap.keys():
                self.hand_model.mesh[link]['surface_points'] = torch.tensor(crap[link]).to(rl_device)

        with open('./leap-4000-fsrs.txt', 'r') as f:
            fsr_dict = json.loads(f.read())
            for link in fsr_dict.keys():
                fsrs = fsr_dict[link]
                for i in range(len(fsrs)):
                    fsrs[i] = torch.tensor(fsrs[i]).to(rl_device)
            self.hand_model.fsr_ind = fsr_dict

        with open('./leap-4000-taxel.txt', 'r') as f:
            taxel_dict = json.loads(f.read())
            self.hand_model.taxel_ind = taxel_dict'''


        # add 4 different tac density
        pdict = {}
        fsr_dict = {}
        taxel_dict = {}
        for link in self.hand_model.mesh:
            if self.hand_model.mesh[link]['surface_points'].shape[0] == 0:
                continue
            if link in self.hand_model.fsr_ind.keys():
                fsr_dict[link] = []
                for i in range(len(self.hand_model.fsr_ind[link])):
                    fsr_dict[link].append(self.hand_model.fsr_ind[link][i].clone().detach().cpu().numpy().tolist())
            if link in self.hand_model.taxel_ind.keys():
                taxel_dict[link] = [self.hand_model.taxel_ind[link][0], self.hand_model.taxel_ind[link][1]]

            pdict[link] = self.hand_model.mesh[link]['surface_points'].clone().detach().cpu().numpy().tolist()
        '''with open('pts/leappts-4000.txt', 'w') as f:
            f.write(json.dumps(pdict))
        with open('pts/leapfsr-4000.txt', 'w') as f:
            f.write(json.dumps(fsr_dict))
        with open('pts/leaptaxel-4000.txt', 'w') as f:
            f.write(json.dumps(taxel_dict))'''
        # add 4 different tac density - end

        with open('pts/leappts-4000.txt', 'r') as f:
            crap = json.loads(f.read())
            for link in crap.keys():
                self.hand_model.mesh[link]['surface_points'] = torch.tensor(crap[link]).to(rl_device)
        with open('pts/leapfsr-4000.txt', 'r') as f:
            crap = json.loads(f.read())
            for link in crap.keys():
                for i in range(len(crap[link])):
                    self.hand_model.fsr_ind[link][i] = torch.tensor(crap[link][i]).to(rl_device)
                #self.hand_model.mesh[link]['surface_points'] = torch.tensor(crap[link]).to(rl_device)
        with open('pts/leaptaxel-4000.txt', 'r') as f:
            crap = json.loads(f.read())
            for link in crap.keys():
                self.hand_model.taxel_ind[link] = [int(crap[link][0]), int(crap[link][1])]


        self.rbf = RBF(0.005)
        if self.ft_contact: # checked, calculate the number of points/particles
            temp=0
            for link in self.hand_model.mesh:
                if link not in self.fts:
                    continue
                temp+=len(self.hand_model.mesh[link]['surface_points'])
            assert(temp <= self.num_surface_points)
            self.num_surface_points = temp
        elif self.no_palm:
            temp=0
            for link in self.hand_model.mesh:
                if link in except_link:
                    continue
                if link == 'robot0:palm' or link == 'robot0:lfmetacarpal_child':
                    continue
                temp+=len(self.hand_model.mesh[link]['surface_points'])
            assert(temp <= self.num_surface_points)
            self.num_surface_points = temp
        else: # added, we donnot consider the points on knuckles
            temp=0
            for link in self.hand_model.mesh:
                if link in except_link:
                    continue
                temp+=len(self.hand_model.mesh[link]['surface_points'])
            '''print(temp)
            assert(temp <= self.num_surface_points)'''
            if self.num_force_features == self.num_surface_points:
                self.num_force_features = temp
            self.num_surface_points = temp
        print(self.num_surface_points)
        print('===============++++++++++===========================')

        '''
        +++++ add 4 fsr
        '''
        self.fsrlinks = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3", "thumb_fingertip", "thumb_dip", "palm_lower"]
        self.fsrlinkind = {}  # key-link name, values-indices of points in fsr range
        self.num_fsrs = 12

        self.ind2link = {}
        self.num_links = 0
        mark=0
        for link in self.hand_model.mesh:
            self.ind2link[link] = [mark, mark + self.hand_model.mesh[link]['surface_points'].shape[0]]
            mark+=self.hand_model.mesh[link]['surface_points'].shape[0]
            self.num_links+=1 # if only use fingertip tactile info, num_link = 5
            if link in self.fsrlinks:
                self.fsrlinkind[link] = []
                if link == 'palm_lower':
                    lower = self.ind2link[link][0]
                    for j in range(len(self.hand_model.fsr_ind[link])):
                        self.fsrlinkind[link].append(self.hand_model.fsr_ind[link][j] + lower)  # 4 fsrs at palm
                else:
                    lower = self.ind2link[link][0]
                    self.fsrlinkind[link].append(self.hand_model.fsr_ind[link][0] + lower)
        '''
        +++++ add 4 fsr end
        '''

        self.cfg["env"]["numObservations"] += self.num_force_features 
        self.cfg["env"]["numStates"] += self.num_force_features
        if self.sensor_type == 'strain': # strain sensor: 3-d displacement
            self.cfg["env"]["numObservations"] += 2*self.num_force_features 
            self.cfg["env"]["numStates"] += 2*self.num_force_features


        ## multi objects
        self.objects = ['block', 'rock', 'egg1', 'sodacan']
        self.indices = {}
        self.object_model_list = []
    
        ## multi objects
        for key in self.objects:
            self.indices[key] = []
            object_model = ObjectModel(
                data_root_path = "./data/meshdata", #to be modeified
                #batch_size_each = self.num_envs,
                device = rl_device
            )
            
            if key in self.asset_files_dict.keys():
                object_model.initialize(key,self.asset_meshes_dict[key])
            else:
                object_model.initialize(self.asset_codes[key])
            
            self.object_model_list.append(object_model)
        ### multi objects

        super().__init__(config=self.cfg, rl_device=rl_device, sim_device=sim_device, graphics_device_id=graphics_device_id, headless=headless, virtual_screen_capture=virtual_screen_capture, force_render=force_render)

        # add for grasp
        self.last_diff = torch.zeros(self.num_envs).to(rl_device)
        self.grasp_buf = torch.zeros(self.num_envs).to(rl_device)

        self.reach_flag = torch.zeros(self.num_envs, device=rl_device)
        # add end

        # add for log
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "ft_dist",
                "hand_dist",
                "goal_hand_rew",
                "lift_rew",
                "con_rew",
                "link_rew",
            ]
        }
    

        self.con_rew_scale = 1.0

        self.dt = self.sim_params.dt
        control_freq_inv = self.cfg["env"].get("controlFrequencyInv", 1)
        if self.reset_time > 0.0:
            self.max_episode_length = int(round(self.reset_time/(control_freq_inv * self.dt)))
            print("Reset time: ", self.reset_time)
            print("New episode length: ", self.max_episode_length)

        if self.viewer != None:
            cam_pos = gymapi.Vec3(10.0, 5.0, 1.0)
            cam_target = gymapi.Vec3(6.0, 5.0, 0.0)
            self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

        # ablation: which part are most used
        self.env_dict = torch.zeros(self.num_envs).to(self.device)
        self.link_ind = {}
        self.part_dict = {}
        temp_count = 0
        for link in self.hand_model.mesh:
            if link in except_link:
                pass
                #continue
            else:
                self.link_ind[temp_count] = link
                self.part_dict[link] = 0
                temp_count+=1
        # ablation: end


        # get gym GPU state tensors: root, dofs and each links(rigid body)
        # get hands and objs root states 4 all envs  3 actor each env, 1 hand & 2 objs (obj_handle, goal_handel)
        actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        # dof state contains pos and vel
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        # same as root_state 4 rigid body
        rigid_body_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        #full_state/asymmetric_obs: sensor for detailed force info
        # add part / change part
        if (self.obs_type == "full_state" or self.asymmetric_obs) or self.obs_type == "blind":
            '''sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
            # the sensors are added in a certain order
            self.vec_sensor_tensor = gymtorch.wrap_tensor(sensor_tensor).view(self.num_envs, self.num_fingertips * 6)

            dof_force_tensor = self.gym.acquire_dof_force_tensor(self.sim)
            self.dof_force_tensor = gymtorch.wrap_tensor(dof_force_tensor).view(self.num_envs, self.num_shadow_hand_dofs)'''
            pass

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.shadow_hand_default_dof_pos = torch.zeros(self.num_shadow_hand_dofs, dtype=torch.float, device=self.device)


        self.shadow_hand_default_dof_pos[2] = -0.49
        self.shadow_hand_default_dof_pos[4] = 0.51
        self.last_goal_dist = torch.zeros(self.num_envs).to(self.device)
        self.last_hand_dist = torch.zeros_like(self.last_goal_dist)

        # self.shadow_hand_default_dof_pos[2] = -0.79
        # self.shadow_hand_default_dof_pos[4] = 0.79
	


        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.shadow_hand_dof_state = self.dof_state.view(self.num_envs, -1, 2)[:, :self.num_shadow_hand_dofs]
        self.shadow_hand_dof_pos = self.shadow_hand_dof_state[..., 0]
        self.shadow_hand_dof_vel = self.shadow_hand_dof_state[..., 1]

        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_tensor).view(self.num_envs, -1, 13)
        self.num_bodies = self.rigid_body_states.shape[1]

        self.root_state_tensor = gymtorch.wrap_tensor(actor_root_state_tensor).view(-1, 13)

        # add part, save the init state 4 reset
        self.init_root_tensor = self.root_state_tensor.clone()

        self.num_dofs = self.gym.get_sim_dof_count(self.sim) // self.num_envs
        # target pose 4 previous step & current step
        self.prev_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)

        self.global_indices = torch.arange(self.num_envs * 3, dtype=torch.int32, device=self.device).view(self.num_envs, -1)
        self.x_unit_tensor = to_torch([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = to_torch([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = to_torch([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))

        self.reset_goal_buf = self.reset_buf.clone()
        self.pose_diff = torch.zeros_like(self.reset_buf).to(self.device)
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        # add part: what is current successes?
        self.current_successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)
        #average factor or something?
        self.av_factor = to_torch(self.av_factor, dtype=torch.float, device=self.device)

        self.total_successes = 0
        self.total_resets = 0

        # add part: apply force and torque to hand
        self.apply_forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float)
        self.apply_torque = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float)
        # add part -end

        # object apply random forces parameters
        self.force_decay = to_torch(self.force_decay, dtype=torch.float, device=self.device)
        self.force_prob_range = to_torch(self.force_prob_range, dtype=torch.float, device=self.device)
        self.random_force_prob = torch.exp((torch.log(self.force_prob_range[0]) - torch.log(self.force_prob_range[1]))
                                           * torch.rand(self.num_envs, device=self.device) + torch.log(self.force_prob_range[1]))

        self.rb_forces = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float, device=self.device)


        # parameters for force sensors
        '''
        According to Efficient Tactile Simulation with Differentiability for Robotic Manipulation, each parameter belongs a different range:

            k_n: [50, 450]
            k_t: [0.2, 2.3]
            mu: [0.5, 2.5]
            k_d: [0, 100]
        
        share we perform a randomization on it, or pick a certain value set that is closest to the reality?
        '''

        self.k_n = 150
        self.k_d = 37
        self.k_t = 1.1
        self.mu = 1.3


        # --- deploy
        # self.ckpt_deploy = RLDeploymentUtils(observation_space_shape=88, action_space_dim=22, checkpoint_path='/home/origami/Coding/IsaacGymEnvs/isaacgymenvs/runs/ShadowHand_23-22-48-02/nn/ShadowHand.pth',device='cuda')
        # self.ckpt_deploy.initialize_agent()
        # print("!!!!!!!!!! init success !!!!!!!!!!!!!!!!!!!")

    def create_sim(self):
        self.dt = self.cfg["sim"]["dt"]
        #y for 2-D panel and z for 3-D
        self.up_axis_idx = 2 if self.up_axis == 'z' else 1 # index of up axis: Y=1, Z=2
        '''print('fack')
        print(self.sim_params.physx.num_velocity_iterations)'''
        self.sim_params.physx.contact_offset = 0.005
        #self.sim_params.physx.max_depenetration_velocity = 2.0
        #self.sim_params.physx.num_position_iterations = 20
        #self.sim_params.physx.num_velocity_iterations = 10
        self.sim = super().create_sim(self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._create_envs(self.num_envs, self.cfg["env"]['envSpacing'], int(np.sqrt(self.num_envs)))

        # If randomizing, apply once immediately on startup before the fist sim step
        if self.randomize:
            #we donnot consider DR in this task.
            self.apply_randomizations(self.randomization_params)
            #pass

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self, num_envs, spacing, num_per_row):
        # range of exp region?
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        asset_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/meshdata'))
        shadow_hand_asset_file = os.path.normpath("leap/witharm1/xarm_leaphand_tactile.urdf") # plus 6 dofs

        '''if "asset" in self.cfg["env"]:
            # asset_root = self.cfg["env"]["asset"].get("assetRoot", asset_root)
            shadow_hand_asset_file = os.path.normpath(self.cfg["env"]["asset"].get("assetFileName", shadow_hand_asset_file))'''

        # load shadow hand_ asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = False
        #asset_options.fix_base_link = False
        asset_options.fix_base_link = True
        asset_options.collapse_fixed_joints = False
        asset_options.disable_gravity = False
        asset_options.thickness = 0.001
        #asset_options.angular_damping = 0.01
        # asset_options.angular_damping = 100
        # asset_options.linear_damping = 100
        asset_options.angular_damping = 0.01

        if self.physics_engine == gymapi.SIM_PHYSX:
            asset_options.use_physx_armature = True
        # Note - DOF mode is set in the MJCF file and loaded by Isaac Gym
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS

        shadow_hand_asset = self.gym.load_asset(self.sim, asset_root, shadow_hand_asset_file, asset_options)

        # create a table
        table_dims = gymapi.Vec3(1.2, 1.5, 0.12)
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        table_asset = self.gym.create_box(self.sim, table_dims.x, table_dims.y, table_dims.z, asset_options)



        self.num_shadow_hand_bodies = self.gym.get_asset_rigid_body_count(shadow_hand_asset)
        self.num_shadow_hand_shapes = self.gym.get_asset_rigid_shape_count(shadow_hand_asset)
        self.num_shadow_hand_dofs = self.gym.get_asset_dof_count(shadow_hand_asset)

        # get dof names
        self.arm_link_names = (self.gym.get_asset_rigid_body_names(shadow_hand_asset))[ :7] # get the names of arm links, collision detection


        self.num_shadow_hand_actuators = self.gym.get_asset_actuator_count(shadow_hand_asset)
        self.num_shadow_hand_tendons = self.gym.get_asset_tendon_count(shadow_hand_asset)
        # tendon set up
        # limit_stiffness = 30
        # t_damping = 0.1
        # relevant_tendons = ["robot0:T_FFJ1c", "robot0:T_MFJ1c", "robot0:T_RFJ1c", "robot0:T_LFJ1c"]
        # tendon_props = self.gym.get_asset_tendon_properties(shadow_hand_asset)

        # for i in range(self.num_shadow_hand_tendons):
        #     for rt in relevant_tendons:
        #         if self.gym.get_asset_tendon_name(shadow_hand_asset, i) == rt:
        #             tendon_props[i].limit_stiffness = limit_stiffness
        #             #    Damping to be used on attraction solver.
        #             tendon_props[i].damping = t_damping
        # self.gym.set_asset_tendon_properties(shadow_hand_asset, tendon_props)

    
        actuated_dof_names = [self.gym.get_asset_joint_name(shadow_hand_asset, i) for i in range(self.num_shadow_hand_dofs+1)]  # leap has a extra fixed joint between arm and the hand
        actuated_dof_names.remove('xarm6_hand_joint')
        print(actuated_dof_names)

        #actuated_dof_names = [self.gym.get_asset_actuator_joint_name(shadow_hand_asset, i) for i in range(self.num_shadow_hand_actuators)]
        self.actuated_dof_indices = [self.gym.find_asset_dof_index(shadow_hand_asset, name) for name in actuated_dof_names]

        # get shadow_hand dof properties, loaded by Isaac Gym from the MJCF file
        shadow_hand_dof_props = self.gym.get_asset_dof_properties(shadow_hand_asset)
        # for key in shadow_hand_dof_props.keys():
        #     print(key)
        #     print(shadow_hand_dof_props[key])
        
        '''shadow_hand_dof_props['damping'][10] = 0
        shadow_hand_dof_props['stiffness'][10] = 180'''
        
        for i in range(self.num_shadow_hand_dofs):
            if i<6:
                # shadow_hand_dof_props['damping'][i] = 200
                # shadow_hand_dof_props['stiffness'][i] = 800
                pass
            else:
                #shadow_hand_dof_props['damping'][i] = 0.1
                shadow_hand_dof_props['stiffness'][i] = 800
                #shadow_hand_dof_props['friction'][i] = 0.01
                shadow_hand_dof_props['effort'][i] = 50
                shadow_hand_dof_props['armature'][i] = 0.001
                pass
            #shadow_hand_dof_props['effort'][i] = 10
        print(shadow_hand_dof_props['lower'][10])
        print(shadow_hand_dof_props['upper'][10])
        print(shadow_hand_dof_props['damping'])
        print(shadow_hand_dof_props['stiffness'])
        print(shadow_hand_dof_props['effort'])
        self.shadow_hand_dof_lower_limits = []
        self.shadow_hand_dof_upper_limits = []
        self.shadow_hand_dof_default_pos = []
        self.shadow_hand_dof_default_vel = []


        for i in range(self.num_shadow_hand_dofs):
            self.shadow_hand_dof_lower_limits.append(shadow_hand_dof_props['lower'][i])
            self.shadow_hand_dof_upper_limits.append(shadow_hand_dof_props['upper'][i])
            self.shadow_hand_dof_default_pos.append(0.0)
            self.shadow_hand_dof_default_vel.append(0.0)

        #change dof properties to torch
        self.actuated_dof_indices = to_torch(self.actuated_dof_indices, dtype=torch.long, device=self.device)
        # print(f"!!! limit lower: {self.shadow_hand_dof_lower_limits}")
        # print(f"!!! limit upper: {self.shadow_hand_dof_upper_limits}")
        self.shadow_hand_dof_lower_limits = to_torch(self.shadow_hand_dof_lower_limits, device=self.device)
        self.shadow_hand_dof_upper_limits = to_torch(self.shadow_hand_dof_upper_limits, device=self.device)
        self.shadow_hand_dof_default_pos = to_torch(self.shadow_hand_dof_default_pos, device=self.device)
        self.shadow_hand_dof_default_vel = to_torch(self.shadow_hand_dof_default_vel, device=self.device)

        #get figer tip handles
        self.fingertip_handles = [self.gym.find_asset_rigid_body_index(shadow_hand_asset, name) for name in self.fingertips]
        self.root_handle = [self.gym.find_asset_rigid_body_index(shadow_hand_asset, name) for name in self.root]


        #added get all link handles
        except_link=['robot0:ffknuckle_child',
                    'robot0:mfknuckle_child',
                    'robot0:rfknuckle_child',
                    'robot0:lfknuckle_child',
                    'robot0:thhub_child',
                    'robot0:thbase_child']

        links = []
        for link in self.hand_model.mesh:
            if link in except_link:
                pass
                #continue
            if link == 'robot0:palm':
                links.append(link)
            else:
                links.append(link)
        self.link_handles = [self.gym.find_asset_rigid_body_index(shadow_hand_asset, name) for name in links]
        # added end


        # create fingertip force sensors, if needed
        if self.obs_type == "full_state" or self.asymmetric_obs:
            sensor_pose = gymapi.Transform()
            for ft_handle in self.fingertip_handles:
                self.gym.create_asset_force_sensor(shadow_hand_asset, ft_handle, sensor_pose)

        # load manipulated object and goal assets
        # object_asset_options = gymapi.AssetOptions()
        # object_asset_options.fix_base_link = False
        # object_asset_options.density=567.0
        # object_asset = self.gym.load_asset(self.sim, asset_root, object_asset_file, object_asset_options)

        ## multi object
        object_assets = []
        goal_assets = []
        for key in self.objects:
            if key in self.asset_files_dict.keys():
                object_asset_file = self.asset_files_dict[key]
            else: 
                object_asset_file = self.asset_codes[key] + "/coacd/coacd1.urdf"
            object_asset_options = gymapi.AssetOptions()
            object_asset_options.fix_base_link = False
            object_asset_options.density=567.0
            object_asset = self.gym.load_asset(self.sim, asset_root, object_asset_file, object_asset_options)

            object_assets.append(object_asset)

            object_asset_options.disable_gravity = True
            goal_asset = self.gym.load_asset(self.sim, asset_root, object_asset_file, object_asset_options)

            goal_assets.append(goal_asset)

        ### multi object


        shadow_hand_start_pose = gymapi.Transform()
        #initial position
        #up_axis_idx = 2 when creating a 3-d panel
        init_hei = 0.06
        shadow_hand_start_pose.p = gymapi.Vec3(*get_axis_params(init_hei, self.up_axis_idx))
        #shadow_hand_start_pose.p = gymapi.Vec3(*get_axis_params(0.7, self.up_axis_idx))
        #return [0,0,0.5] in this case?


        object_start_pose = gymapi.Transform()
        object_start_pose.p = gymapi.Vec3()
        object_start_pose.p.x = shadow_hand_start_pose.p.x
        #to let the initial position be in the center of the palm?
        # we set the dy range to [-0.2, 0.0]
        # we set the dx range to [-0.06, 0.06]
        obj_pose_dx, obj_pose_dy = 0.42, -0.00
        pose_dy, pose_dz = -0.20, 0.20
        pose_dx = 0.35
        #pose_dy, pose_dz = -0.12, -0.4


        # add 4 table
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3()
        table_start_pose.p.x = shadow_hand_start_pose.p.x + pose_dx
        table_start_pose.p.y = shadow_hand_start_pose.p.y + pose_dy

        object_start_pose.p.x = shadow_hand_start_pose.p.x + obj_pose_dx
        object_start_pose.p.y = shadow_hand_start_pose.p.y + obj_pose_dy
        object_start_pose.p.z = table_start_pose.p.z + 0.1
        #object_start_pose.r.z = pose_dy

        self.object_init_pose = object_start_pose

        #?
        self.goal_displacement = gymapi.Vec3(-0.2, -0.06, 0.23)
        #self.goal_displacement = gymapi.Vec3(-0.2, -0.06, 0.15)
        self.goal_displacement_tensor = to_torch(
            [self.goal_displacement.x, self.goal_displacement.y, self.goal_displacement.z], device=self.device)

        goal_start_pose = gymapi.Transform()
        goal_start_pose.p = object_start_pose.p + self.goal_displacement

        #goal_start_pose.p.z -= 0.04 #why not directly set goal_displacement to (-0.2, -0.06, 0.08)?

        # compute aggregate size
        max_agg_bodies = self.num_shadow_hand_bodies + 2  #asset_rigid_body_count
        max_agg_shapes = self.num_shadow_hand_shapes + 2  #asset_rigid_shape_count

        self.shadow_hands = []
        self.envs = []

        self.object_init_state = []
        self.hand_start_states = []
        self.goal_states = []
        # add part
        #self.goal_hand_init_state = []
        # add part end

        self.hand_indices = []
        self.fingertip_indices = []
        self.object_indices = []
        self.goal_object_indices = []



        #############################################################3
        #  MODIFIED
        #############################################################3

        self.fingertip_handles = [self.gym.find_asset_rigid_body_index(shadow_hand_asset, name) for name in self.fingertips]
        

        shadow_hand_rb_count = self.gym.get_asset_rigid_body_count(shadow_hand_asset)
        object_rb_count = self.gym.get_asset_rigid_body_count(object_asset)
        #get the index of the object rigid bodys
        self.object_rb_handles = list(range(shadow_hand_rb_count, shadow_hand_rb_count + object_rb_count))

        for i in range(self.num_envs):
            # create env instance
            env_ptr = self.gym.create_env(
                self.sim, lower, upper, num_per_row
            )

            if self.aggregate_mode >= 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)
            # add hand - collision filter = -1 to use asset collision filters set in mjcf loader
            shadow_hand_actor = self.gym.create_actor(env_ptr, shadow_hand_asset, shadow_hand_start_pose, "hand", i, -1, 0)
            self.hand_start_states.append([shadow_hand_start_pose.p.x, shadow_hand_start_pose.p.y, shadow_hand_start_pose.p.z,
                                           shadow_hand_start_pose.r.x, shadow_hand_start_pose.r.y, shadow_hand_start_pose.r.z, shadow_hand_start_pose.r.w,
                                           0, 0, 0, 0, 0, 0])
            self.gym.set_actor_dof_properties(env_ptr, shadow_hand_actor, shadow_hand_dof_props)
            hand_idx = self.gym.get_actor_index(env_ptr, shadow_hand_actor, gymapi.DOMAIN_SIM) #get hand id
            # get the index of hands with respect to the whole simulation
            self.hand_indices.append(hand_idx)

            #add 4 table
            table_actor = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, -1, 0)

            # enable DOF force sensors, if needed
            if self.obs_type == "full_state" or self.asymmetric_obs or self.obs_type == "blind":
                self.gym.enable_actor_dof_force_sensors(env_ptr, shadow_hand_actor) 
            # add object
            ## multi objects
            obj_idx = random.randint(0, 3)
            selected_obj = self.objects[obj_idx]
            self.indices[selected_obj].append(i)
            object_asset = object_assets[obj_idx]
            goal_asset = object_assets[obj_idx]

            object_handle = self.gym.create_actor(env_ptr, object_asset, object_start_pose, "object", i, 0, 0)

            object_rb_props = self.gym.get_actor_rigid_body_properties(env_ptr, object_handle)
            
            
            self.object_init_state.append([object_start_pose.p.x, object_start_pose.p.y, object_start_pose.p.z,
                                           object_start_pose.r.x, object_start_pose.r.y, object_start_pose.r.z, object_start_pose.r.w,
                                           0, 0, 0, 0, 0, 0])
            '''self.goal_hand_init_state.append([goal_hand_start_pose.p.x, goal_hand_start_pose.p.y, goal_hand_start_pose.p.z,
                                              goal_hand_start_pose.r.x, goal_hand_start_pose.r.y, goal_hand_start_pose.r.z,goal_hand_start_pose.r.w,
                                              0, 0, 0, 0, 0, 0])'''
            object_idx = self.gym.get_actor_index(env_ptr, object_handle, gymapi.DOMAIN_SIM)
            self.object_indices.append(object_idx)

            # add goal object
            goal_handle = self.gym.create_actor(env_ptr, goal_asset, goal_start_pose, "goal_object", i + self.num_envs, 0, 0)
            goal_object_idx = self.gym.get_actor_index(env_ptr, goal_handle, gymapi.DOMAIN_SIM)
            self.goal_states.append([goal_start_pose.p.x, goal_start_pose.p.y, goal_start_pose.p.z,
                                     goal_start_pose.r.x, goal_start_pose.r.y, goal_start_pose.r.z, goal_start_pose.r.w,
                                     0, 0, 0, 0, 0, 0])
            self.goal_object_indices.append(goal_object_idx)
            # apply scale for object from ShapeNet, not sure
            self.gym.set_actor_scale(env_ptr, goal_handle, 0.001)

            if selected_obj != "block":
                self.gym.set_rigid_body_color(
                    env_ptr, object_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(0.6, 0.72, 0.98))

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            self.envs.append(env_ptr)
            self.shadow_hands.append(shadow_hand_actor)

            ### multi object

        for key in self.objects:
            self.indices[key] = torch.tensor(self.indices[key]).to(self.device)

        # we are not using new mass values after DR (domain randomization?) when calculating random forces applied to an object,
        # which should be ok as long as the randomization range is not too big
        object_rb_props = self.gym.get_actor_rigid_body_properties(env_ptr, object_handle)
        self.object_rb_masses = [prop.mass for prop in object_rb_props]

        self.object_init_state = to_torch(self.object_init_state, device=self.device, dtype=torch.float).view(self.num_envs, 13)
        self.goal_states = to_torch(self.goal_states, device=self.device, dtype=torch.float).view(self.num_envs, 13)
        ################################################################################
        #### TODO: modify goal state
        ###################################################################################
        #self.goal_hand_init_state = to_torch(self.goal_hand_init_state, device=self.device, dtype=torch.float).view(self.num_envs, 13)
        #self.goal_hand_state = self.goal_hand_init_state.clone()
        #self.goal_states = self.object_init_state.clone()
        #self.goal_states[:, self.up_axis_idx] -= 0.04
        #move 0.04m along the oppsite of up direction?
        self.goal_init_state = self.goal_states.clone()
        self.hand_start_states = to_torch(self.hand_start_states, device=self.device).view(self.num_envs, 13)
        #13 = 3*pos + 4*rot + 3*linear velocity + 3*angular velocity?
        self.fingertip_handles = to_torch(self.fingertip_handles, dtype=torch.long, device=self.device)
        self.root_handle = to_torch(self.root_handle, dtype=torch.long, device=self.device)
        self.object_rb_handles = to_torch(self.object_rb_handles, dtype=torch.long, device=self.device)
        self.object_rb_masses = to_torch(self.object_rb_masses, dtype=torch.float, device=self.device)

        self.hand_indices = to_torch(self.hand_indices, dtype=torch.long, device=self.device)
        self.object_indices = to_torch(self.object_indices, dtype=torch.long, device=self.device)
        self.goal_object_indices = to_torch(self.goal_object_indices, dtype=torch.long, device=self.device)

    def compute_reward(self, actions):
        self.dof_pos = self.shadow_hand_dof_pos
        
        if self.is_testing:
            pass
        else:
            self.rewards, self.rew_buf[:], self.reset_buf[:], self.reset_goal_buf[:], self.progress_buf[:], self.successes[:], self.current_successes[:], self.consecutive_successes[:], self.grasp_buf[:], self.last_goal_dist, self.last_hand_dist = compute_grasp_reward(
                self.hand_pos, self.hand_rot, self.object_pos, self.object_rot, torch.tensor(self.num_surface_points), self.cps, self.front_cps, self.cl, self.fingertip_pos, self.ft_dist, self.rt_dist,
                self.reset_buf, self.reset_goal_buf, self.progress_buf, self.grasp_buf,self.successes, self.current_successes, self.consecutive_successes, self.last_goal_dist, self.last_hand_dist,
                self.max_episode_length, self.goal_pos, self.goal_rot, self.dist_reward_scale, 
                self.actions, self.action_penalty_scale, self.con_rew_scale, 
                self.success_tolerance, self.reach_goal_bonus, self.out_dist, self.fall_penalty,
                self.max_consecutive_successes, self.av_factor, (self.object_type == "pen")
            )
        
        for key, value in self.rewards.items():
            self._episode_sums[key] += value

        self.extras['consecutive_successes'] = self.consecutive_successes.mean()

        if self.print_success_stat:
            self.total_resets = self.total_resets + self.reset_buf.sum()
            direct_average_successes = self.total_successes + self.successes.sum()
            self.total_successes = self.total_successes + (self.successes * self.reset_buf).sum()

            # The direct average shows the overall result more quickly, but slightly undershoots long term
            # policy performance.
            print("Direct average consecutive successes = {:.1f}".format(direct_average_successes/(self.total_resets + self.num_envs)))
            if self.total_resets > 0:
                print("Post-Reset average consecutive successes = {:.1f}".format(self.total_successes/self.total_resets))
    # used for the input of rl
    def compute_observations(self):
        # cur_time = time.time()
        # if self.last_time is None:
        #     self.last_time = cur_time
        # print(cur_time - self.last_time)
        # self.last_time = cur_time
        #basic: dof state(pos, rot), root state, rigid body state
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        # dofs = self.shadow_hand_dof_pos[28].clone().cpu().detach()
        # if self.last_dofs is None:
        #     self.last_dofs = torch.zeros_like(dofs)
        #     self.max_dofs = torch.zeros_like(dofs)

        # if self.count>=20:

        #     delta = torch.abs(dofs - self.last_dofs) #[B, 22]
        #     # delta[self.resets] = torch.zeros_like(delta[self.resets])
        #     # self.last_dofs[self.resets] = self.shadow_hand_dof_default_pos.clone().cpu().detach()
        #     # max_delta = (torch.max(delta, dim=0)).values #[22]
        #     self.max_dofs = torch.where(delta>self.max_dofs, delta, self.max_dofs)
            
        #     print(self.last_dofs)
        #     print(dofs)
        #     print(delta)
        #     print(self.max_dofs)
        #     print('===================================================')        

        #     self.last_dofs = dofs
        
        # else:
        #     self.count+=1
        #     self.last_dofs = dofs

        if (self.obs_type == "full_state" or self.asymmetric_obs) and self.obs_type!= "blind":
            self.gym.refresh_force_sensor_tensor(self.sim)
            self.gym.refresh_dof_force_tensor(self.sim)

        self.object_pose = self.root_state_tensor[self.object_indices, 0:7]
        self.object_pos = self.root_state_tensor[self.object_indices, 0:3]
        self.object_rot = self.root_state_tensor[self.object_indices, 3:7]
        self.object_linvel = self.root_state_tensor[self.object_indices, 7:10]
        self.object_angvel = self.root_state_tensor[self.object_indices, 10:13]

        self.goal_pose = self.goal_states[:, 0:7]
        self.goal_pos = self.goal_states[:, 0:3]
        self.goal_rot = self.goal_states[:, 3:7]

        '''self.hand_pose = self.root_state_tensor[self.hand_indices, 0:7]
        self.hand_pos = self.root_state_tensor[self.hand_indices, 0:3]
        self.hand_rot = self.root_state_tensor[self.hand_indices, 3:7]'''

        self.hand_pose = self.rigid_body_states[:, self.root_handle][:, :, 0:7].squeeze()
        self.hand_pos = self.hand_pose[:, 0:3]
        self.hand_rot = self.hand_pose[:, 3:7]
        

        #state and pos 4 all 5 finger tips
        self.fingertip_state = self.rigid_body_states[:, self.fingertip_handles][:, :, 0:13]
        self.fingertip_pos = self.rigid_body_states[:, self.fingertip_handles][:, :, 0:3]

        self.ft_dist, self.cps, self.front_cps,self.cl, self.rt_dist, self.force_features  = self.setup_model()

        if self.obs_type == "openai":
            self.compute_fingertip_observations(True)
        elif self.obs_type == "full_no_vel":
            self.compute_full_observations(True)
        elif self.obs_type == "full":
            self.compute_full_observations()
        #now we r talking about full_state
        elif self.obs_type == "full_state":
            self.cps = torch.zeros(self.num_envs,1).to(self.device)
            self.cl = torch.zeros(self.num_envs,19).to(self.device)
            self.compute_full_state()
        elif self.obs_type == "blind":
            self.compute_blind(w_contact=self.contact_obs)
        else:
            print("Unknown observations type!")

        if self.asymmetric_obs:
            if self.obs_type == "full_state":
                self.compute_full_state(True)
            else:
                self.compute_blind(asymm_obs=True)

    def compute_fingertip_observations(self, no_vel=False):
        if no_vel:  #i.e., no velocities?
            # Per https://arxiv.org/pdf/1808.00177.pdf Table 2
            #   Fingertip positions
            #   Object Position, but not orientation
            #   Relative target orientation

            # 3*self.num_fingertips = 15
            self.obs_buf[:, 0:15] = self.fingertip_pos.reshape(self.num_envs, 15)
            self.obs_buf[:, 15:18] = self.object_pose[:, 0:3]
            self.obs_buf[:, 18:22] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            self.obs_buf[:, 22:42] = self.actions
        else:
            # 13 (pos + rot + vel + angvel) * self.num_fingertips = 65  -> 4 policy & value
            self.obs_buf[:, 0:65] = self.fingertip_state.reshape(self.num_envs, 65)
            # object pos + rot -> policy & value
            self.obs_buf[:, 65:72] = self.object_pose
            # object vel -> value
            self.obs_buf[:, 72:75] = self.object_linvel
            #object ang_vel -> value
            self.obs_buf[:, 75:78] = self.vel_obs_scale * self.object_angvel
            #goal pose: pos + rot -> policy & value?
            self.obs_buf[:, 78:85] = self.goal_pose
            '''
            @torch.jit.script
            def quat_conjugate(a):
                shape = a.shape
                a = a.reshape(-1, 4)
                return torch.cat((-a[:, :3], a[:, -1:]), dim=-1).view(shape)
            '''
            self.obs_buf[:, 85:89] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            self.obs_buf[:, 89:109] = self.actions

    def compute_full_observations(self, no_vel=False):
        if no_vel:
            self.obs_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                   self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits)

            self.obs_buf[:, 24:31] = self.object_pose
            self.obs_buf[:, 31:38] = self.goal_pose
            self.obs_buf[:, 38:42] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            # 3*self.num_fingertips = 15
            self.obs_buf[:, 42:57] = self.fingertip_pos.reshape(self.num_envs, 15)

            self.obs_buf[:, 57:77] = self.actions
        else:
            self.obs_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                   self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits)
            self.obs_buf[:, self.num_shadow_hand_dofs:2*self.num_shadow_hand_dofs] = self.vel_obs_scale * self.shadow_hand_dof_vel

            self.obs_buf[:, 48:55] = self.object_pose
            self.obs_buf[:, 55:58] = self.object_linvel
            self.obs_buf[:, 58:61] = self.vel_obs_scale * self.object_angvel

            self.obs_buf[:, 61:68] = self.goal_pose
            self.obs_buf[:, 68:72] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            # 13*self.num_fingertips = 65
            self.obs_buf[:, 72:137] = self.fingertip_state.reshape(self.num_envs, 65)

            self.obs_buf[:, 137:157] = self.actions
    #watch this
    def compute_full_state(self, asymm_obs=False):
        #######################################################################
        ############TODO: add contact info, try to add contact vector & num of contact points into the obs
        ######################################################################
        if asymm_obs:  # for Asymmetric Actor-Critic, get the privileged state 4 value network
            self.states_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                      self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits)
            self.states_buf[:, self.num_shadow_hand_dofs:2*self.num_shadow_hand_dofs] = self.vel_obs_scale * self.shadow_hand_dof_vel
            self.states_buf[:, 2*self.num_shadow_hand_dofs:3*self.num_shadow_hand_dofs] = self.force_torque_obs_scale * self.dof_force_tensor

            obj_obs_start = 3*self.num_shadow_hand_dofs  # 66
            self.states_buf[:, obj_obs_start:obj_obs_start + 7] = self.object_pose
            self.states_buf[:, obj_obs_start + 7:obj_obs_start + 10] = self.object_linvel
            self.states_buf[:, obj_obs_start + 10:obj_obs_start + 13] = self.vel_obs_scale * self.object_angvel

            goal_obs_start = obj_obs_start + 13  # 79
            self.states_buf[:, goal_obs_start:goal_obs_start + 7] = self.goal_pose
            self.states_buf[:, goal_obs_start + 7:goal_obs_start + 11] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            # fingertip observations, state(pose and vel) + force-torque sensors
            num_ft_states = 13 * self.num_fingertips  # 65
            num_ft_force_torques = 6 * self.num_fingertips  # 30

            fingertip_obs_start = goal_obs_start + 11  # 90
            self.states_buf[:, fingertip_obs_start:fingertip_obs_start + num_ft_states] = self.fingertip_state.reshape(self.num_envs, num_ft_states)
            self.states_buf[:, fingertip_obs_start + num_ft_states:fingertip_obs_start + num_ft_states +
                            num_ft_force_torques] = self.force_torque_obs_scale * self.vec_sensor_tensor

            # obs_end = 90 + 65 + 30 = 185
            # obs_total = obs_end + num_actions = 209
            states_end = fingertip_obs_start + num_ft_states + num_ft_force_torques
            self.states_buf[:, states_end:states_end + self.num_actions] = self.actions
        else:  #False in default case
            '''
            def scale(x, lower, upper):
                return (0.5 * (x + 1.0) * (upper - lower) + lower)
            def unscale(x, lower, upper):
                return (2.0 * x - upper - lower) / (upper - lower)
            '''
            #initial pos?
            self.obs_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                   self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits)
            # record dof vel
            self.obs_buf[:, self.num_shadow_hand_dofs:2*self.num_shadow_hand_dofs] = self.vel_obs_scale * self.shadow_hand_dof_vel
            # force on each dof
            self.obs_buf[:, 2*self.num_shadow_hand_dofs:3*self.num_shadow_hand_dofs] = self.force_torque_obs_scale * self.dof_force_tensor

            obj_obs_start = 3*self.num_shadow_hand_dofs  # 22 dofs 66
            #object pose: pos + rot
            self.obs_buf[:, obj_obs_start:obj_obs_start + 7] = self.object_pose
            #object linvel & angvel
            self.obs_buf[:, obj_obs_start + 7:obj_obs_start + 10] = self.object_linvel
            self.obs_buf[:, obj_obs_start + 10:obj_obs_start + 13] = self.vel_obs_scale * self.object_angvel

            goal_obs_start = obj_obs_start + 13  # 79
            #goal pose
            self.obs_buf[:, goal_obs_start:goal_obs_start + 7] = self.goal_pose
            #goal orentation
            self.obs_buf[:, goal_obs_start + 7:goal_obs_start + 11] = quat_mul(self.object_rot, quat_conjugate(self.goal_rot))

            # fingertip observations, state(pose and vel) + force-torque sensors
            num_ft_states = 13 * self.num_fingertips  # 65
            #force & torque?
            num_ft_force_torques = 6 * self.num_fingertips  # 30

            fingertip_obs_start = goal_obs_start + 11  # 90
            self.obs_buf[:, fingertip_obs_start:fingertip_obs_start + num_ft_states] = self.fingertip_state.reshape(self.num_envs, num_ft_states)
            self.obs_buf[:, fingertip_obs_start + num_ft_states:fingertip_obs_start + num_ft_states +
                         num_ft_force_torques] = self.force_torque_obs_scale * self.vec_sensor_tensor

            # obs_end = 90 + 65 + 30 = 185
            # obs_total = obs_end + num_actions = 209
            obs_end = fingertip_obs_start + num_ft_states + num_ft_force_torques
            self.obs_buf[:, obs_end:obs_end + self.num_actions] = self.actions
            

    def compute_blind(self, asymm_obs=False, w_contact=True):  # The value net may get the priviliged info
        if asymm_obs:  # we gonna use this 
            #dof pos
            self.states_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                   self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits) # 22 dofs
            # record dof vel
            self.states_buf[:, self.num_shadow_hand_dofs:2*self.num_shadow_hand_dofs] = self.vel_obs_scale * self.shadow_hand_dof_vel 
            
            # force and torque ?

            hand_pose_start = 2*self.num_shadow_hand_dofs  # 44
            self.states_buf[:, hand_pose_start: hand_pose_start + 3] = self.hand_pos
            self.states_buf[:, hand_pose_start + 3: hand_pose_start + 7] = self.hand_rot

            obj_states_start = 2*self.num_shadow_hand_dofs + 7  # 51

            self.states_buf[:, obj_states_start:obj_states_start + 7] = self.object_pose  


            #object linvel & angvel
            self.states_buf[:, obj_states_start + 7:obj_states_start + 10] = self.object_linvel
            self.states_buf[:, obj_states_start + 10:obj_states_start + 13] = self.vel_obs_scale * self.object_angvel

            # add part: goal pos & finger tips obs
            self.states_buf[:, obj_states_start + 13:obj_states_start + 16] = self.goal_pos

            ft_states_start = obj_states_start + 16  # 67

            num_ft_states = 13 * self.num_fingertips  # 52

            self.states_buf[:, ft_states_start:ft_states_start + num_ft_states] = self.fingertip_state.reshape(self.num_envs, num_ft_states)



            contact_start = ft_states_start + num_ft_states #+ num_ft_force_torques   # 119

            self.states_buf[:, contact_start: contact_start + 1] = self.cps / self.num_surface_points #120

            # contact links vector: one-hot, 1 for contact and 0 for no contact   17 links?
            force_start = contact_start + 1 # 120
            if not self.ft_contact:
                self.states_buf[:, contact_start + 1: contact_start + self.cl.shape[1] + 1] = self.cl #132
                force_start = contact_start + 1 # 132
            
            states_end = force_start + self.num_force_features # 164 for leap
            if self.sensor_type == 'binary':
                    self.states_buf[:, force_start: force_start + self.num_force_features] = self.force_features
            elif self.sensor_type == 'pressure':
                # normalize
                #sums = torch.sum(self.force_features, dim = 1).to(self.device)
                #mask = sums!=0
                self.states_buf[:, force_start: force_start + self.num_force_features] = self.force_features
                self.states_buf[:, force_start: force_start + self.num_force_features] /= 2.0
            elif self.sensor_type == 'pressure1':
                self.states_buf[:, force_start: force_start + self.num_force_features] = self.force_features
                #self.states_buf[:, force_start: force_start + self.num_force_features] /= 2.0
            else:  # strain, calculate displacements
                # force_features -> (B, n, 3) -> (B, n*3)
                self.states_buf[:, force_start: force_start + 3*self.num_force_features] = self.force_features.reshape(self.num_envs, self.num_force_features * 3)
                states_end = force_start + 3*self.num_force_features #234

            # num_actions = 20 or 26? 24 FOR NOW
            self.states_buf[:, states_end: states_end + self.num_actions] = self.actions # 186 for leap, 164 without force_features
            

        else:
            # what can be observed: root & dof states of the hand, contact info, action

            #initial pos?
            #dof pos
            self.obs_buf[:, 0:self.num_shadow_hand_dofs] = unscale(self.shadow_hand_dof_pos,
                                                                   self.shadow_hand_dof_lower_limits, self.shadow_hand_dof_upper_limits) #22

            hand_pose_start = 1*self.num_shadow_hand_dofs  # 22
            obj_obs_start = 1*self.num_shadow_hand_dofs  # 22

            # option: only observe object position
            if self.blind:
                pass
            else:
                self.obs_buf[:, obj_obs_start:obj_obs_start + 3] = self.object_pose[:, 0:3]
                self.obs_buf[:, obj_obs_start + 3:obj_obs_start + 6] = self.goal_pos

            ft_obs_start = obj_obs_start + 6  # 85
            if self.blind:
                ft_obs_start = obj_obs_start   #22

            
            contact_start = ft_obs_start # 22

            obs_end = contact_start # 84
            if w_contact:
                # contact info 4 now: contact points, contact links vector
                self.obs_buf[:, contact_start: contact_start + self.cl.shape[1]] = self.cl  # 22+12 = 34
                #self.obs_buf[:, contact_start: contact_start + self.cl.shape[1]] = torch.zeros_like(self.cl)

                force_obs = contact_start + self.cl.shape[1] #34
                obs_end = force_obs
                obs_end = force_obs + self.num_force_features # +32

                if self.sensor_type == 'binary':
                    force_features = self.force_features.clone()
                    # masks = torch.rand_like(force_features)
                    # force_features = torch.where(masks<=0.01, torch.ones_like(force_features)-force_features, force_features)
                    self.obs_buf[:, force_obs: force_obs + self.num_force_features] = force_features # +32
                    #self.obs_buf[:, force_obs: force_obs + self.num_force_features] = torch.zeros_like(force_features)
                elif self.sensor_type == 'pressure':
                    # normalize
                    #sums = torch.sum(self.force_features, dim = 1).to(self.device)
                    #mask = sums!=0
                    self.obs_buf[:, force_obs: force_obs + self.num_force_features] = self.force_features
                    self.obs_buf[:, force_obs: force_obs + self.num_force_features] /= 2.0
                elif self.sensor_type == 'pressure1':
                    self.obs_buf[:, force_obs: force_obs + self.num_force_features] = self.force_features
                else:  # strain, calculate displacements
                    # force_features -> (B, n, 3)
                    self.force_features[:, :, 0] /= (2.0 * self.feature_factor)
                    self.force_features[:, :, 1] /= (2.0 * self.feature_factor)
                    self.force_features[:, :, 2] /= (2.0 * self.feature_factor)

                    self.obs_buf[:, force_obs: force_obs + self.num_force_features*3] = self.force_features.reshape(self.num_envs, self.num_force_features*3)

                    obs_end = force_obs + 3 * self.num_force_features #122 + num_force_features
                    pass
                
                #obs_end = contact_start + self.cl.shape[1] + 1  #194

                #
            self.obs_buf[:, obs_end: obs_end + self.num_actions] = self.actions  #+22

            #print(self.obs_buf[30])
    # ignore for now
    def reset_target_pose(self, env_ids, apply_reset=False):
        rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids), 4), device=self.device)
        '''
        def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
            return quat_mul(quat_from_angle_axis(rand0 * np.pi, x_unit_tensor),
                            quat_from_angle_axis(rand1 * np.pi, y_unit_tensor))
        '''
        new_rot = randomize_rotation(rand_floats[:, 0], rand_floats[:, 1], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])

        self.goal_states[env_ids, 0:3] = self.goal_init_state[env_ids, 0:3]
        self.goal_states[env_ids, 3:7] = new_rot
        #self.root_state_tensor[self.goal_object_indices[env_ids], 0:3] = self.goal_states[env_ids, 0:3] + self.goal_displacement_tensor
        #goal_displacement = gymapi.Vec3(-0.2, -0.06, 0.12) 
        self.root_state_tensor[self.goal_object_indices[env_ids], 3:7] = self.goal_states[env_ids, 3:7]
        self.root_state_tensor[self.goal_object_indices[env_ids], 7:13] = torch.zeros_like(self.root_state_tensor[self.goal_object_indices[env_ids], 7:13])

        if apply_reset:
            goal_object_indices = self.goal_object_indices[env_ids].to(torch.int32)
            self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                         gymtorch.unwrap_tensor(self.root_state_tensor),
                                                         gymtorch.unwrap_tensor(goal_object_indices), len(env_ids))
        self.reset_goal_buf[env_ids] = 0

    # ignore？ use 4 DR?    
    def reset_idx(self, env_ids, goal_env_ids):
        # randomization can happen only at reset time, since it can reset actor positions on GPU
        if self.randomize:
            #we don't consider domain randomizations in this task
            self.apply_randomizations(self.randomization_params)
            pass

        # generate random values
        rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids), self.num_shadow_hand_dofs * 2 + 5), device=self.device)  #why plus 5? 3 for pos and 2 for rot

        # randomize start object poses
        self.reset_target_pose(env_ids)

        # reset rigid body forces
        self.rb_forces[env_ids, :, :] = 0.0

        # reset object
        self.root_state_tensor[self.object_indices[env_ids]] = self.object_init_state[env_ids].clone() # not necessary?
        highs = torch.tensor([0.04, 0.04])
        lows = torch.tensor([-0.04, -0.04])
        size = (self.hand_indices[env_ids].shape[0], 2)
        delta = ((highs - lows) * torch.rand(size) + lows).to(self.device)
        
        hei_high = torch.tensor([0.085])
        hei_low = torch.tensor([0.065])
        size = (self.hand_indices[env_ids].shape[0])
        hei_delta = ((hei_high - hei_low) * torch.rand(size) + hei_low).to(self.device)

        '''self.root_state_tensor[self.object_indices[env_ids], 0:2] = self.object_init_state[env_ids, 0:2] + \
            self.reset_position_noise * rand_floats[:, 0:2]  #just reset x and y axis? Yep, when fail, reset'''
        init_hand_pos = torch.tensor([self.object_init_pose.p.x, self.object_init_pose.p.y]).to(self.device)
        self.root_state_tensor[self.object_indices[env_ids], 0:2] = (init_hand_pos.unsqueeze(0)).expand(len(env_ids), -1) + delta
        self.reset_position_noise = 0.01
        self.root_state_tensor[self.object_indices[env_ids], self.up_axis_idx] = self.object_init_state[env_ids, self.up_axis_idx] + \
            self.reset_position_noise * rand_floats[:, self.up_axis_idx]
        self.root_state_tensor[self.object_indices[env_ids], self.up_axis_idx] = torch.zeros_like(self.object_init_state[env_ids, self.up_axis_idx]) #- 0.02
    
        

        '''
        self.x_unit_tensor = to_torch([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = to_torch([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = to_torch([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        '''
        #random rotat in x and y axis
        '''
        def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
            return quat_mul(quat_from_angle_axis(rand0 * np.pi, x_unit_tensor),
                            quat_from_angle_axis(rand1 * np.pi, y_unit_tensor))
        '''
        new_object_rot = randomize_rotation(rand_floats[:, 3], rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids]) #[num_resets, ...]
        ## multi objects
        for key in self.objects:
            indices = self.indices[key]
            #mask = env_ids in indices
            mask = torch.isin(env_ids, indices)
            if not mask.any():
                continue
            if key == 'sodacan' or key == 'tank':
                new_object_rot[mask] = randomize_rotation(0.5*torch.ones_like(rand_floats[:, 3]), rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])[mask]
            elif key == 'light':
                #new_object_rot = randomize_rotation(torch.ones_like(rand_floats[:, 3]), rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
                #new_object_rot = randomize_rotation(0.5*torch.zeros_like(rand_floats[:, 3]), 0.5*torch.zeros_like(rand_floats[:, 4]), self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
                new_object_rot[mask] = randomize_rotation(0.2*rand_floats[:, 3], 0.2*rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])[mask]
            elif key == 'food':
                new_object_rot[mask] = randomize_rotation(0.2*rand_floats[:, 3], 0.2*rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])[mask]
                pass
        ### multi objects


        # if self.object_type == 'sodacan' or self.object_type == 'tank':
        #     new_object_rot = randomize_rotation(0.5*torch.ones_like(rand_floats[:, 3]), rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        #     pass
        #     #new_object_rot = randomize_rotation(0.5*torch.ones_like(rand_floats[:, 3]), 0.0*torch.ones_like(rand_floats[:, 4]), self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        # #new_object_rot = self.object_init_state[env_ids, 3:7]
        # elif self.object_type == 'light':
        #     #new_object_rot = randomize_rotation(torch.ones_like(rand_floats[:, 3]), rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        #     #new_object_rot = randomize_rotation(0.5*torch.zeros_like(rand_floats[:, 3]), 0.5*torch.zeros_like(rand_floats[:, 4]), self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        #     new_object_rot = randomize_rotation(0.2*rand_floats[:, 3], 0.2*rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        # elif self.object_type == 'food':
        #     new_object_rot = randomize_rotation(0.2*rand_floats[:, 3], 0.2*rand_floats[:, 4], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids])
        #     pass
        # if self.object_type == "pen":
        #     rand_angle_y = torch.tensor(0.3)
        #     new_object_rot = randomize_rotation_pen(rand_floats[:, 3], rand_floats[:, 4], rand_angle_y,
        #                                             self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids], self.z_unit_tensor[env_ids])
        #reset orientation and v a 
        self.root_state_tensor[self.object_indices[env_ids], 3:7] = new_object_rot*0.1
        self.root_state_tensor[self.object_indices[env_ids], 7:13] = torch.zeros_like(self.root_state_tensor[self.object_indices[env_ids], 7:13])


        # get all object indices  att: NOT self.object_indices
        object_indices = torch.unique(torch.cat([self.object_indices[env_ids],
                                                 self.goal_object_indices[env_ids],
                                                 self.goal_object_indices[goal_env_ids]]).to(torch.int32))
        '''
        Sets actor root state buffer to values provided for given actor indices. Full actor root states buffer should be provided for all actors.
        param2 (isaacgym.gymapi.Tensor) – Buffer containing actor root states
        param3 (isaacgym.gymapi.Tensor) – Buffer containing actor indices
        size
        '''
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_state_tensor),
                                                     gymtorch.unwrap_tensor(object_indices), len(object_indices))

        # reset random force probabilities
        self.random_force_prob[env_ids] = torch.exp((torch.log(self.force_prob_range[0]) - torch.log(self.force_prob_range[1]))
                                                    * torch.rand(len(env_ids), device=self.device) + torch.log(self.force_prob_range[1]))

        # reset shadow hand  random set?
        # delta_max = self.shadow_hand_dof_upper_limits - self.shadow_hand_dof_default_pos
        # delta_min = self.shadow_hand_dof_lower_limits - self.shadow_hand_dof_default_pos
        # rand_delta = delta_min + (delta_max - delta_min) * 0.5 * (rand_floats[:, 5:5+self.num_shadow_hand_dofs] + 1)

        #mini change of (default) dof pos
        pos = self.shadow_hand_default_dof_pos #+ self.reset_dof_pos_noise * rand_delta
        
        self.shadow_hand_dof_pos[env_ids, :] = pos
        self.shadow_hand_dof_vel[env_ids, :] = self.shadow_hand_dof_default_vel + \
            self.reset_dof_vel_noise * rand_floats[:, 5+self.num_shadow_hand_dofs:5+self.num_shadow_hand_dofs*2]
        #reset the target pos for dofs
        # prev and cur targets are for kinematics
        self.prev_targets[env_ids, :self.num_shadow_hand_dofs] = pos
        self.cur_targets[env_ids, :self.num_shadow_hand_dofs] = pos

        hand_indices = self.hand_indices[env_ids].to(torch.int32)

        self.gym.set_dof_position_target_tensor_indexed(self.sim,
                                                        gymtorch.unwrap_tensor(self.prev_targets),
                                                        gymtorch.unwrap_tensor(hand_indices), len(env_ids))
        #reset the dof states
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(hand_indices), len(env_ids))
        # reset hand pose add part
        # TODO: randomization

        #self.root_state_tensor[self.hand_indices[env_ids], 0:2] = self.init_root_tensor[self.hand_indices[env_ids], 0:2] + delta
        self.root_state_tensor[self.hand_indices[env_ids], 0:7] = self.init_root_tensor[self.hand_indices[env_ids], 0:7]
        
        
        self.root_state_tensor[self.hand_indices[env_ids], 7:13] = torch.zeros_like(self.init_root_tensor[self.hand_indices[env_ids], 7:13])
        
        # self.last_goal_dist[env_ids] = self.goal_states[env_ids, 2] - self.root_state_tensor[self.object_indices[env_ids], 2]
        # self.last_hand_dist[env_ids] = self.goal_states[env_ids, 2] - self.root_state_tensor[self.hand_indices[env_ids], self.up_axis_idx]
        self.last_goal_dist[env_ids] = self.root_state_tensor[self.object_indices[env_ids], 2]
        self.last_hand_dist[env_ids] = self.root_state_tensor[self.hand_indices[env_ids], self.up_axis_idx]

        #rot_delta = (torch.rand(object_indices[env_ids].shape[0]) * 2 * math.pi).to(self.device)
        #self.root_state_tensor[self.object_indices[env_ids], 5] =rot_delta

        #hand_indices = hand_indices.to(torch.int32)

        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_state_tensor), 
                                                     gymtorch.unwrap_tensor(hand_indices), len(env_ids))
        # add part end

        # add 4 log
        extras = dict()
        for key in self._episode_sums.keys():
            temp_sum = self._episode_sums[key][env_ids]/self.progress_buf[env_ids]
            episodic_sum_avg = torch.mean(temp_sum)
            extras["Detailed_Reward/" + key] = episodic_sum_avg
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        # add end

        #add part
        self.last_diff[env_ids] = 0.
        self.grasp_buf[env_ids] = 0.

        self.reach_flag[env_ids] = 0

        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.successes[env_ids] = 0

    #
    def pre_physics_step(self, actions):
        '''
            --- read here for deploy the dof to real world
        '''
        #Apply the actions to the environment (eg by setting torques, position targets).

        # actions1=torch.zeros_like(actions)
        # #actions1[:, 2] = -1
        # #actions1[:, 2] = self.shadow_hand_default_dof_pos[2]
        # #actions1[:, 4] = self.shadow_hand_default_dof_pos[4]
        # actions = actions1
        #actions[:, 10] = 1.0
        # if self.collector.n==0:
            
        #     self.compute_observations()
        #     temp_obs = self.obs_buf.clone() #[B, dim_obs]
        #     temp_act = self.actions.clone() #[B, dim_act]
        #     temp_data = torch.cat((temp_obs, temp_act), dim=1)
        #     self.collector.save(temp_data, self.progress_buf.clone(), self.reset_buf.clone(), self.current_successes.clone())
        # else:
        #     temp_obs = self.obs_buf.clone() #[B, dim_obs]
        #     temp_act = self.actions.clone() #[B, dim_act]
        #     temp_data = torch.cat((temp_obs, temp_act), dim=1)
        #     self.collector.save(temp_data, self.progress_buf.clone(), self.reset_buf.clone(), self.current_successes.clone())
        
        

        #to judge whether there are envs in the buffer to be reset?
        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        goal_env_ids = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)

        # if only goals need reset, then call set API
        if len(goal_env_ids) > 0 and len(env_ids) == 0:
            self.reset_target_pose(goal_env_ids, apply_reset=True)
        # if goals need reset in addition to other envs, call set API in reset_idx()
        elif len(goal_env_ids) > 0:
            self.reset_target_pose(goal_env_ids)

        if len(env_ids) > 0:
            # test - success rate & execution time
            '''if self.count < 1500 and self.count>=0:
                print(self.count)
                self.succ_rates = torch.cat((self.succ_rates, self.consecutive_successes), dim=-1)
                succs = self.successes[env_ids]
                self.succ_count += torch.sum(succs, dim=-1).cpu().detach().numpy().tolist()
                self.count += len(env_ids)
                self.episode_buffer = torch.cat((self.episode_buffer, self.progress_buf[env_ids]), dim=-1)
                mid = self.consecutive_successes * torch.mean(self.progress_buf[env_ids].clone().float(), dim=-1)
                self.stab_buffer = torch.cat((self.stab_buffer, mid), dim=-1)
                self.grasp_buffer = torch.cat((self.grasp_buffer, self.grasp_buf[env_ids]), dim = -1)
            elif self.count >= 1500:
                res = {}
                res['succ_mean'] = torch.mean(self.succ_rates, dim=-1).cpu().numpy().tolist()
                res['succ'] = (self.succ_count)/(self.count-64)
                self.count=-1
                res['succ_std'] = torch.std(self.succ_rates, dim=-1).cpu().numpy().tolist()
                res['leng_mean'] = torch.mean(self.episode_buffer, dim=-1).cpu().numpy().tolist()
                res['leng_std'] = torch.std(self.episode_buffer, dim=-1).cpu().numpy().tolist()
                res['stab_mean'] = torch.mean(self.stab_buffer, dim=-1).cpu().numpy().tolist()
                res['lstab_std'] = torch.std(self.stab_buffer, dim=-1).cpu().numpy().tolist()
                res['grasp_len'] = torch.mean(self.grasp_buffer, dim=-1).cpu().numpy().tolist()
                with open('./exp1/new-grasp1/cube-newrbf2.txt', 'w') as f:
                    f.write(json.dumps(res))
                print('done')
            else:
                pass'''

            self.reset_idx(env_ids, goal_env_ids)

        # num_actions: equal to the num of dofs?
        self.actions = actions.clone().to(self.device)
        if self.use_relative_control:


            #dt: time gap
            targets = self.prev_targets[:, self.actuated_dof_indices] #+ self.shadow_hand_dof_speed_scale * self.dt * self.actions  #[B, 22]
            #print(self.actuated_dof_indices)
            '''print(self.actions[30, 10])
            print(targets[30, 10])
            print(self.shadow_hand_dof_pos[30, 10])
            print('================================================')'''
            #targets[:, :6] += 0.5 * self.shadow_hand_dof_speed_scale * self.dt * self.actions[:, :6]  #[B, 6]  1/6 here / modified to 1/12
            targets[:, :6] += 0.15 * self.shadow_hand_dof_speed_scale * self.dt * self.actions[:, :6]  # 1/20
            targets[:, 6:] += 0.3 * self.shadow_hand_dof_speed_scale * self.dt * self.actions[:, 6:]  #[B, 16], 1/3 give the hand joint larger action.
            #targets[:, 6:] += 2 * self.shadow_hand_dof_speed_scale * self.dt * self.actions[:, 6:]  #[B, 16], 2/3 give the hand joint larger action.


            self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(targets,
                                                                          self.shadow_hand_dof_lower_limits[self.actuated_dof_indices], self.shadow_hand_dof_upper_limits[self.actuated_dof_indices])
            # print(self.prev_targets[30])
            # print(self.cur_targets[30])
            # print(self.shadow_hand_dof_pos[30])
            # print('=========================================')
            #print(f"cur target : {self.cur_targets[0, :]}")
        else:
            '''
            @torch.jit.script
            def scale(x, lower, upper):
                return (0.5 * (x + 1.0) * (upper - lower) + lower)
            '''
            # so in this case, the action is used to set the state of each dof
            # 20 dofs as acurator in ShadowHand
            self.cur_targets[:, self.actuated_dof_indices] = scale(self.actions[:],
                                                                   self.shadow_hand_dof_lower_limits[self.actuated_dof_indices], self.shadow_hand_dof_upper_limits[self.actuated_dof_indices])
            self.cur_targets[:, self.actuated_dof_indices] = self.act_moving_average * self.cur_targets[:,  #so act_moving_ave is a random weight? a weighted sum
                                                                                                        self.actuated_dof_indices] + (1.0 - self.act_moving_average) * self.prev_targets[:, self.actuated_dof_indices]
            self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(self.cur_targets[:, self.actuated_dof_indices],
                                                                          self.shadow_hand_dof_lower_limits[self.actuated_dof_indices], self.shadow_hand_dof_upper_limits[self.actuated_dof_indices])
            #print(f"!!cur target : {self.cur_targets[0, :]}")
            #self.cur_targets[:, self.actuated_dof_indices] = self.actions[:] # delete later, 4 fig

        self.prev_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]
        ## TODO: modify this part, not only dof pos, the vel / angvel of hand need to be set as well
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.cur_targets))



        if self.force_scale > 0.0: #forceDecay: 0.99  force_decay_interval: 0.08, dt: 0.0167
            self.rb_forces *= torch.pow(self.force_decay, self.dt / self.force_decay_interval)

            # apply new forces
            force_indices = (torch.rand(self.num_envs, device=self.device) < self.random_force_prob).nonzero()
            #init: self.rb_forces = torch.zeros((self.num_envs, self.num_bodies, 3), dtype=torch.float, device=self.device)
            self.rb_forces[force_indices, self.object_rb_handles, :] = torch.randn(
                self.rb_forces[force_indices, self.object_rb_handles, :].shape, device=self.device) * self.object_rb_masses * self.force_scale

            self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(self.rb_forces), None, gymapi.LOCAL_SPACE)
            '''
            apply_rigid_body_force_tensors: Applies forces and/or torques to rigid bodies for the immediate timestep, in Newtons.
            para:
                sim (Sim) – Simulation Handle

                forceTensor (isaacgym.gymapi.Tensor) – Buffer containing forces, can be None

                torqueTensor (isaacgym.gymapi.Tensor) – Buffer containing torques, can be None

                space (isaacgym.gymapi.CoordinateSpace) – Coordinate space of force and torque vectors
            '''

    def post_physics_step(self):
        # after action, get the reward and observation
        self.progress_buf += 1
        self.randomize_buf += 1

        # --- real policy

        compute_buf = self.obs_buf.clone().cpu().detach().numpy()
        #print(compute_buf[0][:22])
        # compute_actions = self.ckpt_deploy.get_action(compute_buf)[0].tolist()
        # compute_actions = [round(x, 3) for x in compute_actions]
        #print(f"ckpt actions:{compute_actions}")

        actual_actions = self.actions.clone().cpu().detach().numpy()[0].tolist()
        actual_actions = [round(x, 3) for x in actual_actions]
        # print(f"actual actions:{actual_actions}\n")

        # print(f"observation: {self.obs_buf[0]}")

        # ---


        self.compute_observations()  # get computed obs_buf

        # temp = self.shadow_hand_dof_pos[30].clone()
        # temp = torch.where(torch.abs(temp)>=0.01, temp, torch.zeros_like(temp))
        # print(temp)

        # print(self.cl[30])
        # print(self.force_features[30])
        # print('=====================================================')

        self.compute_reward(self.actions)
        # print(f"actions: {self.actions[0]}")
        #ablation: force data collection
        '''if self.count<1000 and self.count>=0:
            pass
            print(self.count)
            
            #mask = (self.env_dict == 0) & (self.cps.squeeze(1)>0)  # counting starts when the hand makes first contact with the object
            # here 4 force_buff in shape(num_envs, num_cords)
            mask1 = (self.cps.squeeze(1)>0)
            self.mid_force_buff[mask1, :] += self.forces[:, self.cord4force][mask1, ]
            reset_mask = (self.reset_buf == 1)
            
            # ablation
            mask = (self.successes == 1)
            self.mid_succ_force_buff[mask, :] += self.forces[:, self.cord4force][mask, :]
            self.succ_count += torch.sum(mask.int(), dim=-1)
            if mask.any():
                self.mid_succ_force_buff[mask, :] += self.forces[mask, self.cord4force]
                self.env_dict[mask] = 1
                for ind in range(self.cl.shape[1]):
                    self.part_dict[self.link_ind[ind]] += torch.sum(self.cl[mask, ind], dim=-1).cpu().detach().numpy().tolist()
                if self.count == 0:
                    self.succ_force_buff += torch.mean(self.palm_forces[mask, :], dim=0)
                else:
                    self.succ_force_buff += torch.mean(self.palm_forces[mask, :], dim=0)
                    self.succ_force_buff/=2.0
            if reset_mask.any():
                self.count += torch.sum(reset_mask.int(), dim=-1).cpu().numpy().tolist()
                self.mid_force_buff[reset_mask, :] /= self.progress_buf[reset_mask].unsqueeze(1)
                self.force_buff += torch.sum(self.mid_force_buff[reset_mask, :], dim = 0) # (m, n)
                self.mid_force_buff[reset_mask, :] = torch.zeros_like(self.mid_force_buff[reset_mask, :])
                self.mid_succ_force_buff[reset_mask, :] /= self.grasp_buf[reset_mask].unsqueeze(1)
                self.succ_force_buff += torch.sum(self.mid_succ_force_buff[reset_mask, :], dim = 0) # (m, n)
                self.mid_succ_force_buff[reset_mask, :] = torch.zeros_like(self.mid_succ_force_buff[reset_mask, :])
            #self.env_dict[self.reset_buf==1] = 0
            #self.count += torch.sum(mask.int(), dim=-1).cpu().numpy().tolist()
            # ablation  end
        elif self.count>=1000:
            # collect 5000 success grasping, collect the force on them
            res={}
            res['succ_forces'] = (self.succ_force_buff/self.succ_count).cpu().detach().numpy().tolist()
            res['forces'] = (self.force_buff/self.count).cpu().detach().numpy().tolist()
            res['pos'] = (self.points4force).cpu().detach().numpy().tolist()
            with open('./exp1/new-grasp1/forces/forces_rock2.txt', 'w') as f:
                f.write(json.dumps(res))
            map1 = {}
            # split points into different group based on the links they belong
            for link in self.hand_model.mesh:
                lower = self.ind2link[link][0]
                upper = self.ind2link[link][1]
                con1 = self.cord4force >= lower
                con2 = self.cord4force < upper
                map1[link] = self.points4force[(con1 & con2)].clone().cpu().detach().numpy().tolist()
                if len(self.hand_model.mesh[link]['surface_points']) != 0:
                    map1[link] = self.hand_model.mesh[link]['surface_points']
            with open('./exp1/new-grasp1/forces/point_map_sodacan.txt', 'w') as f:
                f.write(json.dumps(map1))
            # contact count
            with open('./exp1/force_part_cube1.txt', 'w') as f:
                f.write(json.dumps(self.part_dict))
            self.count = -1'''
            
        # option: end

        
        if self.viewer and self.debug_viz:
            # draw axes on target object
            self.gym.clear_lines(self.viewer)
            self.gym.refresh_rigid_body_state_tensor(self.sim)

            for i in range(self.num_envs):
                targetx = (self.goal_pos[i] + quat_apply(self.goal_rot[i], to_torch([1, 0, 0], device=self.device) * 0.2)).cpu().numpy()
                targety = (self.goal_pos[i] + quat_apply(self.goal_rot[i], to_torch([0, 1, 0], device=self.device) * 0.2)).cpu().numpy()
                targetz = (self.goal_pos[i] + quat_apply(self.goal_rot[i], to_torch([0, 0, 1], device=self.device) * 0.2)).cpu().numpy()

                #p0 = self.goal_pos[i].cpu().numpy() + self.goal_displacement_tensor.cpu().numpy()
                #self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], targetx[0], targetx[1], targetx[2]], [0.85, 0.1, 0.1])
                #self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], targety[0], targety[1], targety[2]], [0.1, 0.85, 0.1])
                #self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], targetz[0], targetz[1], targetz[2]], [0.1, 0.1, 0.85])

                objectx = (self.object_pos[i] + quat_apply(self.object_rot[i], to_torch([1, 0, 0], device=self.device) * 0.2)).cpu().numpy()
                objecty = (self.object_pos[i] + quat_apply(self.object_rot[i], to_torch([0, 1, 0], device=self.device) * 0.2)).cpu().numpy()
                objectz = (self.object_pos[i] + quat_apply(self.object_rot[i], to_torch([0, 0, 1], device=self.device) * 0.2)).cpu().numpy()

                p0 = self.object_pos[i].cpu().numpy()
                self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], objectx[0], objectx[1], objectx[2]], [0.85, 0.1, 0.1])
                self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], objecty[0], objecty[1], objecty[2]], [0.1, 0.85, 0.1])
                self.gym.add_lines(self.viewer, self.envs[i], 1, [p0[0], p0[1], p0[2], objectz[0], objectz[1], objectz[2]], [0.1, 0.1, 0.85])

    '''
    TODO: calculate the velcity of each point
    '''
    def cal_vel(self, root_trans, points, vel, angvel):
        '''
        input:
            root_trans-> (B, 3): the position of the link root
            points-> (B, num_points, 3): the position of the points to be calculated
            vel-> (B, 3): velocity of the link
            angvel-> (B, 3): angle velocity of the link
        return:
            velocity -> (B, num_points), velocity of the points
        '''
        pos_delta = points - root_trans.unsqueeze(1) # (B, num_points, 3), relative pos
        velocity = vel.unsqueeze(1) + torch.cross(pos_delta, angvel.unsqueeze(1), dim = -1)

        return velocity
    
    '''TODO: calculate force according to the relative velocity'''
    def cal_force(self, depths, normal_direction, vel_delta):
        '''
        depth->(B, num_points): the penetration depth of each point, the point that does not contact with the obj, its depth is 0
        normal_direction->(B, num_points, 3): the direction vector of the normals
        vel_delta->(B, num_points, 3): the relative vel of each point (w.r.t. the clst points of each of them)

        return:
            the value of force -> (B, num_points)
        '''
        if (depths!=0).any() == False:
            return torch.zeros_like(depths), torch.zeros_like(normal_direction)
        v_n = torch.sum(normal_direction * vel_delta, dim = -1).unsqueeze(-1) * normal_direction # get the velocity at normal direction
        temp = (-self.k_n + torch.norm(v_n, p = 2, dim = -1) * self.k_d) # tensor(B, num_points)
        #temp = (-self.k_n + v_n * self.k_d)
        #temp = (-self.k_n)
        f_n = temp.unsqueeze(-1) * normal_direction * depths.unsqueeze(-1) # (B, num_points, 3)

        v_t = vel_delta - v_n
        v_t_ = torch.norm(v_t, p = 2, dim = -1)  # (B, num_points)
        v_n_ = torch.norm(v_n, p = 2, dim = -1)
        #v_t_ = v_t/(torch.norm(v_t, p = 2, dim = -1).unsqueeze(-1))
        
        temp_vt = self.k_t * v_t_ # (B, num_points)
        temp_fn = self.mu * torch.norm(f_n, p = 2, dim = -1) # (B, num_points)
        
        f_t = -v_t/(v_t_.unsqueeze(-1)) * torch.min(temp_vt, temp_fn).unsqueeze(-1) # (B, num_points, 3)

        force_  = f_n + f_t

        # we just need to get the value of the force?
        sign = torch.sign(torch.sum(normal_direction * force_, dim = -1)) # (B, num_points)
        
        # ablation: pressure
        if self.sensor_type != "strain":
            sign = torch.sign(torch.sum(normal_direction * f_n, dim = -1)) # (B, num_points)
            force = torch.norm(f_n, p = 2, dim = -1) * (-sign)
        elif self.sensor_type == "binary":
            sign = torch.sign(torch.sum(normal_direction * f_n, dim = -1)) # (B, num_points)
            force = torch.norm(force_, p = 2, dim = -1) * (-sign)
        else:
            force = torch.norm(force_, p = 2, dim = -1) * (-sign)
        #force = torch.norm(f_n, p = 2, dim = -1) * (-sign)



        # use absolute value or not?
        return torch.abs(force), force_
        pass

    #option: add tactile image
    def draw_tac_image(self, surface_points, forces, env_id, cord, delta_hand_trans):
        '''
        draw the force image of the hand
        input:
            surface_points: (B, num_points, 3)
            forces: (B, num_points, 3)
            env_id: int, choose a certain environmet to draw the img
            cord: (B, num_cords), contact cordidates
            delta_hand_trans: to recover the translation
        '''
        scale_factor = 1000

        #num_points = surface_points.shape[1]

        points = surface_points[env_id, cord].clone()
        points -= delta_hand_trans  # fix the hand translation
        mins = []
        maxs = []

        points = points * scale_factor

        for i in range(3):
            mins.append(torch.min(points[:, i], dim = -1).values.cpu().detach().numpy().tolist())
            maxs.append(torch.max(points[:, i], dim = -1).values.cpu().detach().numpy().tolist())
        
        if min(mins) < 0:
            points += abs(min(mins)) + 1
        #wid = torch.max(points[:, 0]) - torch.min(points[:, 0])
        #hei = torch.max(points[:, 1]) - torch.min(points[:, 1])
        points = points.cpu().detach().numpy().tolist()

        force_temp = forces[env_id, cord].clone()
        force_val = torch.norm(force_temp, p=2, dim=-1)
        forces_ = force_temp.cpu().numpy().tolist()

        leng = int(max(maxs[0:2]) * 3)

        image = np.zeros((1000, 1000, 3), dtype=np.uint8)
        # gray background
        #image = np.full((1000, 1000, 3), 128, dtype=np.uint8)

        # draw hand points
        for point in points:
            cv2.circle(image, (int(point[0]*3), int(point[1]*3)), radius = 1, color = (0, 255, 255), thickness = -1)
        
        for i, fo in enumerate(forces_):
            if force_val[i]==0:
                continue
            #print("=================================================================")
            if i == len(points):
                break
            '''if force_val[i] == 0:
                continue'''
            start_point = (int(points[i][0] * 3), int(points[i][1] * 3))
            #end_point = (int(points[i][0] + fo[0] * scale_factor), int(points[i][1] + fo[1] * scale_factor))
            end_point = (int(points[i][0] * 3 + fo[0] * 50), int(points[i][1] * 3 + fo[1] * 50))

            #color = (0., max(0., 1. + fo[2] / 0.0008), min(1., -fo[2] / 0.0008)) # distinguish the poing with force = 0 and force not equal to 0

            color = (0., max(0., 1. + fo[2] * 50), min(1., -fo[2] * 50))
            cv2.arrowedLine(image, start_point, end_point, color=(0, 0, 255), thickness=2, tipLength=0.3)
        
        return image

    def draw_tactile_heatmap(self, surface_points, forces, env_id, cord, delta_hand_trans):
        scale_factor = 1000

        #num_points = surface_points.shape[1]

        points = surface_points[env_id, cord].clone()
        points -= delta_hand_trans  # fix the hand translation
        mins = []
        maxs = []

        points = points * scale_factor

        for i in range(2):
            mins.append(torch.min(points[:, i], dim = -1).values.cpu().detach().numpy().tolist())
            maxs.append(torch.max(points[:, i], dim = -1).values.cpu().detach().numpy().tolist())
        

        if min(mins) < 0:
            points += abs(min(mins)) + 1

        points = points.cpu().numpy().tolist()

        force_temp = forces[env_id, cord].clone()
        force_val = torch.norm(force_temp, p=2, dim=-1).cpu().numpy().tolist()
        forces_ = force_temp.cpu().numpy().tolist()

        #leng = int(max(maxs[0:2]) * 3)

        heatmap = np.zeros((1000, 1000), dtype=np.uint8)

        for point, force in zip(points, force_val):
            heatmap[int(point[1] * 3), int(point[0] * 3)] += force*5000
        
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=3, sigmaY=3)

        heatmap = cv2.normalize(heatmap, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        heatmap = np.uint8(heatmap)

        colormap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        for point in points:
            cv2.circle(colormap, (int(point[0]*3), int(point[1]*3)), radius = 1, color = (255, 255, 255), thickness = -1)

        return colormap
    

    def add_markers(self, contact_points, idx, color):
        '''
        Visualize the contact points. The radio of each marker is 0.0005
        Input:
            contact_points: list(num_cps, 3) -> all contact points 
            idx: the index of current env
        '''
        sphere_rot = gymapi.Quat.from_euler_zyx(0.5 * math.pi, 0, 0)
        sphere_pose = gymapi.Transform(r=sphere_rot)
        sphere_geom = gymutil.WireframeSphereGeometry(0.001, 12, 12, sphere_pose, color=color)
        for point in contact_points:
            cp_pose = gymapi.Transform(p=gymapi.Vec3(point[0], point[1], point[2]))
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[idx], cp_pose)

    def remove_markers(self):
        self.gym.clear_lines(self.viewer)

    def draw_mesh(self, vertices, faces, idx, color):
        '''
        get lines to draw according to the mesh data
        vertices: list (num_vertices, 3)
        faces: list (num_faces, 3)
        return:
        np.array(num_lines, 6), each item in the array is [a.x, a.y, a.z, b.x, b.y, b.z] for line(a, b)
        '''
        lines = []
        for face in faces:
            #trimesh
            lines.append(vertices[face[0]]+vertices[face[1]])
            lines.append(vertices[face[0]]+vertices[face[2]])
            lines.append(vertices[face[1]]+vertices[face[2]])
        #lines = np.array(lines)
        for line in lines:
            self.gym.add_lines(self.viewer, self.envs[idx], 1, line, color)

    def get_centers(self):
        '''
        +++++ add 4 fsr
        '''
        self.fsrs = []
        self.centers = []
        self.center_dict = {}
        mark = 0
        for link in self.fts: # if-thumb
            lower = self.ind2link[link][0]
            #temp_ind = (self.hand_model.taxel_ind[link][0]).cpu().numpy().tolist()
            temp_ind = [j for j in range(lower+self.hand_model.taxel_ind[link][0], lower+self.hand_model.taxel_ind[link][1])]
            self.centers += temp_ind
            self.center_dict[link] = [mark, mark + len(temp_ind)]
            mark += len(temp_ind)

        for link in self.fsrlinkind.keys():
            if link == 'palm_lower':
                temp_fsrs = self.fsrlinkind[link]
                for temp_fsr in temp_fsrs:
                    temp_fsr = (temp_fsr).cpu().detach().numpy().tolist()
                    self.fsrs += temp_fsr
                pass
            else:
                temp_fsr = (self.fsrlinkind[link][0]).cpu().detach().numpy().tolist()
                self.fsrs += temp_fsr
                pass
        '''
        +++++ add 4 fsr end
        '''

        '''temp_dict1 = {}
        temp_dict1['centers'] = self.centers'''
        '''with open('./centers-2000-2000.txt', 'w') as f:
            f.write(json.dumps(temp_dict1))
        with open('./center-2000-2000-map.txt', 'w') as f:
            f.write(json.dumps(self.center_dict))'''

    '''
    TODO: use modified hand model and object model in DexGraspNet to get the contact info
    Get the position, rotation and dof states of hand, to build up a 'vitual' model (i.e., hand_model)

    we use the hm to execute the rl?

    we have to modify the object model, for simple objects, we can see the object as one rigid body
    '''
    def setup_model(self):
        '''
        use the state of hands to setup a 'vitual' hand model
        get pos, rot and dof states of the hand, to set the paras of the hand model

        use hand and object model to calculate the contact info
        '''

        joints = [1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11, 12, 13, 14, 15]
        except_link=['robot0:ffknuckle_child',
                    'robot0:mfknuckle_child',
                    'robot0:rfknuckle_child',
                    'robot0:lfknuckle_child',
                    'robot0:thhub_child',
                    'robot0:thbase_child']
        
        '''
        all u need is to replace the hand state and object state by ur collected data
        '''
        # translation of the hand
        hand_trans=self.rigid_body_states[:, self.root_handle][:, :, 0:3].squeeze()
        # rotation of the hand 
        hand_rots=self.rigid_body_states[:, self.root_handle][:, :, 3:7].squeeze()
        # translation & rotation
        obj_trans=self.object_pos
        obj_rots=self.object_rot


        # ignore, apply scale to the object
        ## multi object
        if self.iniflag==False:
            self.original_hand_trans = hand_trans
            self.obj_l = 0.08
            try:
                index = self.objects.index('block')
                temp_obj = self.object_model_list[index]
                temp_obj.object_mesh_list[0].apply_scale(self.obj_l/(temp_obj.object_mesh_list[0].volume ** (1/3)))
            except ValueError:
                pass
        ### multi object

        # u may ignore this, ind2link indicates the indices of points belong to a certain link
        # dict    key-link_name, value-[lower, upper] -> index range of points belong to link_name
        ind2link = self.ind2link
        #CHANGE FSR, [B, num_fsr], one-hot contact tensor
        linkdict = torch.zeros(self.num_envs, self.num_fsrs)
        # num_fsrs: 12

        # IGNORE
        ft_dist=[]  #the shortest distance between fingertip and contact points (if contact)
        rt_dist = []  #the shortest distance between root and contact points
        # number of contact points, indicates contact area, this is 4 RL training
        cps=[]  #num of cps
        joint_indexes = []
        for joint in joints:
            joint_idx=self.gym.find_actor_dof_index(self.envs[0], self.shadow_hands[0]
                                                    , str(joint), gymapi.DOMAIN_ACTOR)
            joint_indexes.append(joint_idx)
        mid_dof_states = self.shadow_hand_dof_pos[:, joint_indexes].clone().cpu().numpy().tolist()
        '''
        apply forward kinematics to the sensing nodes on the hand surface, u do not need to modify this
        '''
        # modify axis 4 rotation
        index=[3,0,1,2]
        mid_rotat = hand_rots[:, index].clone().cpu().numpy().tolist()

        object_translation = obj_trans
        object_rotation = obj_rots[:, index].clone().cpu().numpy().tolist()
        for ind in range(len(mid_rotat)):
            rot=np.array(transforms3d.euler.quat2mat(mid_rotat[ind]))
            rot= rot[:, :2].T.ravel().tolist()
            mid_rotat[ind] = rot
            object_rotation[ind] = (np.array(transforms3d.euler.quat2mat(object_rotation[ind]))).tolist()
        global_translation=hand_trans.cpu().numpy().tolist()
        temp = np.concatenate((global_translation, mid_rotat, mid_dof_states), axis=1)
        
        hand_pose=torch.tensor(temp, dtype=torch.float, 
                                device = self.device)
        hand_state = hand_pose.to(self.device).requires_grad_()
        self.hand_model.set_parameters(hand_state) # 3-trasnlation, 9-flatten rotation matrix, 16-dof

        '''
        apply forward kinematics to the object mesh, u do not need to modify this
        '''
        ## multi objects
        object_rotation = torch.Tensor(object_rotation)
        dist = torch.zeros((self.num_envs, self.num_surface_points)).to(self.device)
        clst_points = torch.zeros((self.num_envs, self.num_surface_points, 3)).to(self.device)
        surface_points = torch.zeros_like(clst_points)
        norm = torch.zeros_like(clst_points)
        for i, key in enumerate(self.objects):
            temp_object_model = self.object_model_list[i]
            indices = self.indices[key]
            temp_object_model.kinematics(object_translation[indices].cpu(), object_rotation[indices].cpu())

            if self.iniflag == False:
                self.iniflag = True
                '''
                self.cord: index of the nodes on the palm side
                '''
                _dist, _clst_points, _surface_points, _norm, self.cord, self.cord_dict = temp_object_model.distances(self.hand_model, indices, init=True) # self.cord is the contact cordinates
                self.origin_points = _surface_points[0].unsqueeze(0).expand(self.num_envs, -1, -1)

                dist[indices] = _dist
                clst_points[indices] = _clst_points
                surface_points[indices] = _surface_points
                norm[indices] = _norm

                if self.num_force_features != self.num_surface_points:
                    self.get_centers()
                else:
                    mark = 0
                    self.center_dict = {}
                    for link in self.ind2link.keys():
                        if link in except_link:
                            continue
                        lower, upper = self.ind2link[link]
                        self.center_dict[link] = [mark, mark+upper-lower]
                        mark += upper - lower

                self.cord_ind = torch.zeros_like(dist[0, :])
                self.cord_ind[self.cord] = 1.0
            else:
                _dist, _clst_points, _surface_points, _norm = temp_object_model.distances(self.hand_model, indices)
                dist[indices] = _dist
                clst_points[indices] = _clst_points
                surface_points[indices] = _surface_points
                norm[indices] = _norm

        '''
        ***** change this threshold to modify the sensing range
        '''
        # thresholds, if the distance between a node and the object mesh is below the threshold, a contact is detected
        thre = 0.002  
        thre1 = 0.002
        
        mask = (dist < thre) & (dist >= 0)  # positive distance means a direct penetration
        # indicate which nodes are in contact
        mask_ = mask | ((-dist < thre1) & (dist < 0))  # [B, num_points]

        # contact points on the palm side
        mask2 = mask_ & (self.cord_ind.bool())

        '''test_idx = 30
        contact_points = surface_points[test_idx, mask_[test_idx]]
        #print(contact_points)
        faces = torch.tensor(self.object_model.object_mesh_list[0].faces).clone().cpu().numpy().tolist()
        self.remove_markers()
        points = contact_points.detach().clone().cpu().numpy().tolist()
        #self.add_markers(points, test_idx, (1,0,0))
        #sp_ = surface_points[test_idx, :].clone()
        
        sp_ = surface_points[test_idx, self.fsrs].clone()
        sps = sp_.detach().cpu().numpy().tolist()
        self.add_markers(sps,test_idx, (1,1,0))
        self.add_markers(points, test_idx, (1,0,0))
        mesh_points = torch.Tensor(self.object_model.object_mesh_list[0].vertices)#.clone().cpu().numpy().tolist()
        faces = torch.tensor(self.object_model.object_mesh_list[0].faces)
        for i in range(1, len(self.object_model.object_mesh_list)):
            faces = torch.cat((faces, self.object_model.object_mesh_list[i].faces), dim=-1)
            mesh_points = torch.cat((mesh_points, self.object_model.object_mesh_list[i].vertices), dim=-1)
            pass
        faces = faces.clone().cpu().numpy().tolist()
        mesh_points = mesh_points.cpu() @ object_rotation[test_idx].T.cpu() + object_translation[test_idx].unsqueeze(0).cpu()
        mesh_points = mesh_points.clone().detach().cpu().numpy().tolist()
        self.draw_mesh(mesh_points, faces, test_idx, [255, 255, 255])'''
    
        # penetration depths
        depths = dist.clone() + thre # dist -> [-0.002, 0.002], depths -> [0, 0.004]
        # avoid divide zero
        depths = torch.where(mask_.int()==1, torch.where(depths==0, torch.zeros_like(depths)+1e-4, torch.abs(depths)), torch.zeros_like(depths))


        forces = torch.zeros(self.num_envs, surface_points.shape[1]).to(self.device) # [B, num_points] magnitudes
        forces_ = torch.zeros(self.num_envs, surface_points.shape[1], 3).to(self.device) #[B, num_points, 3], forces in 3-axis

        # cps: number of contact points, indicating the contact area
        cps = torch.sum(mask_.int(), dim = -1)
        front_cps = torch.sum(mask2.int(), dim = -1) # contact points on the palm side
        mask1 = cps==0 # no contact

        # get the velocities of each surface node w.r.t. its cloest point on obj mesh
        obj_vel = self.cal_vel(obj_trans, clst_points, self.object_linvel, self.object_angvel)

        '''
        calculate the estimated distances between hand/fingertips and the object, 4 RL training, U CAN IGNORE IT
        '''
        fingertip_pos = self.fingertip_pos.clone().to(self.device)
        temp_rt_dist = torch.zeros(self.num_envs, 1).to(self.device)
        temp_ft_dist = torch.zeros(self.num_envs, 1).to(self.device)
        with torch.no_grad():
            for idx in range(self.num_envs):
                if not mask_[idx].any():
                    continue
                contact_points = surface_points[idx, mask_[idx]]
                ftd = torch.zeros_like(temp_ft_dist[idx])
                for ft in range(self.num_fingertips):
                    ftd += torch.norm(fingertip_pos[idx, ft].unsqueeze(0) - contact_points, p = 2, dim=-1).topk(1, largest = False).values
                temp_ft_dist[idx] = ftd
                temp = torch.norm(hand_trans[idx].unsqueeze(0) - contact_points, p = 2, dim = -1).topk(1, largest = False)
                temp_rt_dist[idx] = temp.values.squeeze()
        temp_ft_dist[mask1] = -1 # no contact points, distance is -1, since the distance is non negative
        temp_rt_dist[mask1] = -1
        ft_dist = temp_ft_dist
        rt_dist = temp_rt_dist
        cps = cps.unsqueeze(1)

        
        '''
        Calculate forces for contact points, according to the relative velocitys & penetration depths
        '''
        pts_ind = []
        for i, link in enumerate(ind2link.keys()):
            if self.ft_contact:
                if link not in self.fts:
                    continue
            lower = ind2link[link][0]
            upper = ind2link[link][1]

            if len(pts_ind) == 0:
                if link not in except_link:
                    pts_ind += [k for k in range(lower, upper)]
            
            link_trans=self.rigid_body_states[:, self.link_handles[i], 0:3]
            linvel=self.rigid_body_states[:, self.link_handles[i], 7:10]
            angvel=self.rigid_body_states[:, self.link_handles[i], 10:13]
            
            with torch.no_grad():
                # calculate the exact velocity of each node
                vel = self.cal_vel(link_trans, surface_points[:, lower: upper], linvel, angvel)
                # relative velocity between each node and the object mesh
                delta_vel = obj_vel[:, lower: upper] - vel 
                # forces [B, num_points], magnitude of the force
                # force_ [B, num_points, 3]
                force, force_ = self.cal_force(depths[:, lower: upper], norm[:, lower: upper], delta_vel)
                forces[:, lower: upper] = force
                forces_[:, lower: upper] = force_

        '''
        set the value of the fsr
        '''
        for i, mas in enumerate(mask_):  # iteration for num_envs times
            if cps[i]==0:
                continue
            j = 0
            #change: fsr
            for link in self.fsrlinks:  # if->thumb, palm is the last
                # fsrlinkind: key-link_name, value-indices of points belong to fsr range
                lower = self.ind2link[link][0]
                if link == 'palm_lower': #palm with 4 fsrs
                    fsr_inds = self.fsrlinkind[link]
                    for fsr_ind in fsr_inds:
                        con1 = mas[(fsr_ind)]  # there is contact in the fsr range
                        if (con1).any():
                            linkdict[i, j]=1 # in the i-th environment, the j-th link contacts with the obj
                        j += 1
                else:
                    fsr_ind = self.fsrlinkind[link][0]
                    con1 = mas[(fsr_ind)] # there is contact in the fsr range
                    # if there is a contact point in the area of the fsr, the fsr is activated
                    if (con1).any():
                        linkdict[i, j]=1 # in the i-th environment, the j-th link contacts with the obj
                    j += 1
        
        # ignore this
        if self.num_surface_points == self.num_force_features:
            key_points = self.origin_points
        else:
            key_points = self.origin_points.clone()[:, self.centers]   

        '''
        calculation of propagation, U CAN IGNORE THIS
        '''
        if self.sensor_type == 'strain':
            with torch.no_grad():
                # forces_fea = self.rbf.forward_strain1(key_points, self.origin_points, forces_)
                # added: only aggrerate the force on certain link
                forces_fea = torch.zeros(self.num_envs, self.num_force_features, 3).to(self.device) # to be check
                forces_fea1 = torch.zeros_like(forces_)
                for link in self.center_dict.keys(): # five fingers to the palm
                    if link in except_link:
                        continue
                    lower = self.ind2link[link][0]
                    upper = self.ind2link[link][1]
                    #lower = self.cord_dict[link][0]
                    #upper = self.cord_dict[link][1]
                    klower = self.center_dict[link][0]
                    kupper = self.center_dict[link][1]
                    if self.num_force_features == self.num_surface_points:
                        forces_fea[:, klower: kupper] = self.rbf.forward_strain2(key_points[:, lower: upper], self.origin_points[:, lower: upper], forces_[:, lower: upper])
                    else:
                        forces_fea[:, klower: kupper] = self.rbf.forward_strain2(key_points[:, klower: kupper], self.origin_points[:, lower: upper], forces_[:, lower: upper])      
        else: # we use this
            '''
            U just need check this
            '''
            with torch.no_grad():
                # added: only aggrerate the force on certain link
                forces_fea = torch.zeros(self.num_envs, self.num_force_features).to(self.device)
                for link in self.center_dict.keys():
                    lower = self.ind2link[link][0]
                    upper = self.ind2link[link][1]
                    klower = self.center_dict[link][0]
                    kupper = self.center_dict[link][1]
                    forces_fea[:, klower: kupper] = self.rbf.forward1(key_points[:, klower: kupper], self.origin_points[:, lower: upper], forces[:, lower: upper])

        # this type in ur situation
        if self.sensor_type == 'binary':
            '''
            ***** change this threshold 4 calibration, it determines the activate tolerance of the taxels
            '''
            thres = [5e-4, 1e-3]
            gap = (torch.rand(1)) * (thres[1] - thres[0])
            thre = (thres[0] + gap).to(self.device)
            #thre = 1e-3
            forces_fea = torch.where(forces_fea>thre, torch.ones_like(forces_fea), torch.zeros_like(forces_fea))
            pass

        ft_dist = ft_dist.to(self.device)
        cps = cps.to(self.device)
        self.reach_flag = torch.where(cps.squeeze()>0, torch.ones_like(self.reach_flag), self.reach_flag)
        front_cps = front_cps.to(self.device)
        linkdict = linkdict.to(self.device)
        rt_dist = rt_dist.to(self.device)
        forces_fea = forces_fea.to(self.device)

        return ft_dist, cps, front_cps, linkdict, rt_dist, forces_fea#temp_rt_point, force_fea

#####################################################################
###=========================jit functions=========================###
#####################################################################

'''
couputer_hand_reward:

reset_buf: whether reset env
reset _

'''

@torch.jit.script
def compute_grasp_reward(hand_pos, hand_rot, object_pos, object_rot, num_surface_points, num_contacts, num_front_contacts, contact_links, fingertip_pos, ft_dist, rt_dist,
                         reset_buf, reset_goal_buf, progress_buf, grasp_buf, successes, current_successes, consecutive_successes, last_goal_dist, last_hand_dist, 
                         max_episode_length: float, target_pos, target_rot, dist_reward_scale: float, 
                         actions, action_penalty_scale: float, con_rew_scale: float, 
                         success_tolerance: float, reach_goal_bonus: float, out_dist: float,
                         fall_penalty: float, max_consecutive_successes: int, av_factor: float, goal_cond: bool
    ):
    #num_front_coontacts: number of contact points that belongs to the palm side
    #SEE UniDexGrasp
    # PART 1, number of contact points: Just a positive weight? Purely encourage more cps?
    # Intuitively, more contact points during grasp is more robust
    con_rew = 5 * num_contacts.squeeze(1)/num_surface_points


    # PART 2, distance between hand and object, our goal is to minimize this distance
    # hand_dist is estimated by the distance between the hand root and its closest
    # contact point
    hand_dist = torch.norm(hand_pos - object_pos, p=2, dim=-1)
    

    # PART 3, encourage more links of the hand to contact with the obj
    # similar to the contact graph of HOI
    num_links = torch.sum(contact_links, dim = -1).to(hand_dist.device)
    link_rew = 0.5 * num_links/contact_links.shape[1]

    # PART 4, lifting reward --IMPORTANT ONE!
    # encourages the robot hand to lift the object when the hand root and the fingers are 
    # close enough to the object.

    ft_dist = torch.zeros_like(hand_dist)
    for i in range(4):
        ft_dist += torch.norm(fingertip_pos[:, i] - object_pos, p=2, dim=-1)


    # ft_dist = ft_dist.squeeze(1)
    # ft_dist = torch.where(ft_dist>=0, ft_dist, torch.ones_like(ft_dist))
    #temp_flag = (num_contacts.squeeze(1)>0) & (hand_pos[:, 2]>=0.2)
    #lift_flag = (hand_dist <= 0.10).int() + (ft_dist <= 0.25).int() + (num_links/contact_links.shape[1] >= 0.25).int() + temp_flag.int()
    #lift_flag = (hand_dist <= 0.05).int() + (ft_dist <= 0.12).int() + (num_contacts.squeeze(1)!=0).int()
    lift_flag = (hand_dist <= 0.15).int() + (ft_dist <= 0.40).int() + (num_contacts.squeeze(1)!=0).int()

    lift_rew = torch.zeros_like(hand_dist)

    '''mask = lift_flag == 3
    print(hand_dist)
    print(ft_dist)
    print('===============')'''

    init_hei = 0.25
    # hei_delta = hand_pos[:, 2] - init_hei
    # hei_delta = torch.where(hei_delta<0, torch.zeros_like(hei_delta), hei_delta)  
    goal_dist = target_pos[:, 2] - object_pos[:, 2] #- init_hei

    object_hei = object_pos[:, 2]
    last_obj_hei = last_goal_dist
    hei_delta = object_hei - last_obj_hei
    #hei_delta = last_goal_dist - goal_dist
    
    #hei_delta = torch.where(hei_delta<0, torch.zeros_like(hei_delta), hei_delta)
    hei_delta = torch.where(goal_dist < 0, goal_dist.clone(), hei_delta)
    #goal_dist = torch.where(goal_dist < 0, 0, goal_dist)
    

    # encourage to increase the force to let the hand go up when it is close enough to the obj, 
    # actions[:,2] is the upward force applied to the hand root
    #lift_rew = torch.where(lift_flag >= 3, 1 * actions[:,2], lift_rew)
    #lift_rew = torch.where(lift_flag >= 4, 1 * actions[:, 2], lift_rew)
    #lift_rew = torch.where(lift_flag>=3, -1*actions[:, 2], lift_rew)
    lift_rew = torch.where(lift_flag>=3, 40 * hei_delta, lift_rew)
    lift_rew = torch.where(((lift_flag>=3).int()+(hand_pos[:, 2]>=0.4).int())>=2, 2.0, lift_rew)

    '''
    vital update:
        activate the contact & fsr rewards only if the lift flag is satisfied
    '''
    discount = 0.3
    #discount = 0
    con_rew = torch.where(lift_flag>=3, con_rew, discount * con_rew)
    link_rew = torch.where(lift_flag>=3, link_rew, discount * link_rew)




    goal_hand_dist = torch.abs(target_pos[:, 2] - object_pos[:, 2])
    hand_hei = hand_pos[:, 2]
    last_hand_hei = last_hand_dist
    hand_delta = hand_hei - last_hand_hei
    #hand_delta = last_hand_dist - goal_hand_dist
    #hand_delta = torch.where(hand_delta<0, torch.zeros_like(hand_delta), hand_delta)
    # print(goal_dist)
    #goal_dist = torch.where(goal_dist < 0, 0, goal_dist)
    

    

    goal_hand_rew = torch.zeros_like(ft_dist)
    #goal_hand_rew = torch.where(lift_flag >= 3, 0.5 * (1 - 3.5 * goal_hand_dist), goal_hand_rew)
    goal_hand_rew = torch.where(lift_flag >= 3, 1 * hand_delta, torch.zeros_like(goal_hand_rew))
    # goal_hei: 0.40 -> 0.25
    #table height 0.06
    #goal_hand_rew = torch.where(lift_flag >= 3, 0.5 * (1 - 10 * goal_dist), goal_hand_rew)

    # add end
    goal_hand_rew = torch.where(goal_hand_rew<0, torch.zeros_like(goal_hand_rew), goal_hand_rew)

    #reach the success con., bonus
    bonus = torch.zeros_like(goal_hand_dist)
    bonus = torch.where(lift_flag >= 3, torch.where(goal_dist <= 0.03, 0.5, bonus), torch.zeros_like(bonus))
    #bonus = torch.where(lift_flag >= 3, torch.where(goal_dist < 0, torch.zeros_like(bonus), bonus), torch.zeros_like(bonus))
    #bonus = torch.where(lift_flag >= 3, torch.where(goal_dist <= 0.05, 1.0, bonus), bonus)

    nc_flag = (num_contacts.squeeze(1)==0).int()

    # penalty for no contact
    #penalty = -2.0
    penalty = -2.0
    #nc_pen = -0.5
    nc_pen = -0.5

    # when the object is far from the hand, fail and reset
    true_hand_dist = torch.norm(hand_pos - object_pos, dim=-1)
    #fail_flag = (hand_pos[:, 2] >= out_dist).int() + nc_flag
    fail_flag = (true_hand_dist >= out_dist).int()

    # action penalty
    action_penelty_arm = 1e-4
    action_penalty_hand = 1e-5

    action_penalty = action_penelty_arm * torch.sum(actions[:, :6] ** 2, dim=-1) + action_penalty_hand * torch.sum(actions[:, 6:] ** 2, dim=-1)

    # action_penalty = torch.sum(actions ** 2, dim=-1)

    #reward = -1.0 * ft_dist - 0.8 * hand_dist + lift_rew + 0.3 * con_rew + 0.3 * link_rew + bonus + 10 * goal_hand_rew #+ action_penalty

    #reward = -1.0 * ft_dist - 0.8 * hand_dist + lift_rew + con_rew + link_rew + bonus + 10 * goal_hand_rew + action_penalty  #0907

    reward = -0.8 * ft_dist - 1.0 * hand_dist + lift_rew + con_rew + link_rew + bonus + action_penalty + 40 * goal_hand_rew

        
    '''print(target_pos[30, 2])
    print(object_pos[30, 2])
    print(goal_dist[30])
    print(goal_hand_rew[30] * 20)
    print('=================================================')'''

    #reward = -1.0 * ft_dist - 1.0 * hand_dist + 1.5 * lift_rew + 4 * con_rew + 4 * link_rew + bonus + 8 * goal_hand_rew#+ step_pen
    
    reward = torch.where(fail_flag == 1, reward + penalty, reward)
    #may change back
    #reward = torch.where(nc_flag == 1, reward + nc_pen, reward)
    # when not contact, penalize the upward movement of the hand

    # add for log
    rewards = {
            "ft_dist": ft_dist.reshape(-1),
            "hand_dist": hand_dist.reshape(-1),
            "goal_hand_rew": goal_hand_rew.reshape(-1),
            "lift_rew": lift_rew.reshape(-1),
            "con_rew": con_rew.reshape(-1),
            "link_rew": link_rew.reshape(-1)
        }
    # add end

    resets = reset_buf
    # Find out which envs hit the goal and update successes count
    resets = torch.where(progress_buf >= max_episode_length, torch.ones_like(resets), resets)
    
    #resets = torch.where(hand_dist >= out_dist, torch.ones_like(resets), resets)
    resets = torch.where(fail_flag == 1, torch.ones_like(resets), resets)

    goal_resets = resets

    success_flag = (goal_dist <= 0.03).int() + (num_contacts.squeeze(1) != 0).int() # hand_dist>=0 means the hand is still contact with the object
    #success_flag = (num_contacts.squeeze(1) != 0).int()
    
    grasp_buf = torch.where(success_flag == 2, grasp_buf + 1, grasp_buf)

    # long time without success
    # avoid repeated penalties
    early_reset_flag = (progress_buf >= 0.5 * max_episode_length).int() + (success_flag < 2).int() + (resets == 0).int()
    resets = torch.where(early_reset_flag==3, torch.ones_like(resets), resets)
    reward = torch.where(early_reset_flag==3, reward + 6*penalty, reward)

    successes = torch.where(success_flag == 2, torch.ones_like(successes), successes)
    
    #successes = torch.where(goal_dist <= 0.05, torch.ones_like(successes), successes)
    num_resets = torch.sum(resets)
    finished_cons_successes = torch.sum(successes * resets.float())
    

    current_successes = torch.where(resets == 1, successes, current_successes)
    cons_successes = torch.where(num_resets > 0, av_factor * finished_cons_successes / num_resets + (
                1.0 - av_factor) * consecutive_successes, consecutive_successes)

    return rewards, reward, resets, goal_resets, progress_buf, successes, current_successes, cons_successes, grasp_buf, object_hei, hand_hei


@torch.jit.script
def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
    return quat_mul(quat_from_angle_axis(rand0 * np.pi, x_unit_tensor),
                    quat_from_angle_axis(rand1 * np.pi, y_unit_tensor))


@torch.jit.script
def randomize_rotation_pen(rand0, rand1, max_angle, x_unit_tensor, y_unit_tensor, z_unit_tensor):
    rot = quat_mul(quat_from_angle_axis(0.5 * np.pi + rand0 * max_angle, x_unit_tensor),
                   quat_from_angle_axis(rand0 * np.pi, z_unit_tensor))
    return rot
