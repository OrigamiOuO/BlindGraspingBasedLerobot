from fulltac_sys.tactile_sim.hand_model_lite_leap_fsr import HandModelMJCFLite
from fulltac_sys.tactile_sim.object_model_new import ObjectModel
import json
import torch
import transforms3d
import numpy as np
# from fulltac_sys.tactile_sim.rbf import RBF
from fulltac_sys.tactile_sim.rbf import RBF

'''
    what do u need: hand urdf file path, hand mesh path, object mesh path, 
    the path of the .txt file which saves the cordinates of tactile points, the file saves fsr/taxel indices

    to get tactile info u need: hand state, object state, states of each link of the hand

    sequence: init -> setup_models(once) -> cal_tactile_info

    in instance:

    initialize:
    self.model = models(hand_file_path, hand_mesh_path, object_mash_path, device, num_points, batch_size)
    self.model.setup_models('pts/leappts-4000.txt', 'pts/leapfsr-4000.txt', 'pts/leaptaxel-4000.txt')
    self.model.set_object(mesh_file_path)

    get tactile info(durint simulation):
    fsr_vec, taxel_vec = model.cal_tactile_info(hand_state, object_state, all_link_states)
    '''


class models:
    def __init__(self, hand_file_path, hand_mesh_path, object_root_path, device, num_points=4000 ,batch_size=1):
        self.hand_model = HandModelMJCFLite(
            mjcf_path=hand_file_path,
            mesh_path=hand_mesh_path,
            n_surface_points=num_points,
            device=device
        )
        self.hand_model.add_sensor_pts()

        self.object_model = ObjectModel(
            data_root_path=object_root_path,
            batch_size_each=batch_size,
            device=device
        )

        self.device = device

        self.fsrlinks = ["dip", "pip", "dip_2", "pip_2", "dip_3", "pip_3", "thumb_fingertip", "thumb_dip", "palm_lower"]
        self.fsrlinkind = {}  # key-link name, values-indices of points in fsr range
        self.num_fsrs = 12
        self.num_force_features = 32 # 32 taxels on the four ft

        self.fingertips = ["fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"]
        self.root = ["palm_lower"]
        self.fts = self.fingertips

        self.k_n = 150
        self.k_d = 37
        self.k_t = 1.1
        self.mu = 1.3

        self.rbf = RBF(320)
        self.thre = 0.004 # contact threshold
        self.force_thre = 5e-4 # force threshold
        self.fsr_force_thre = 1e-4
        self.fsr_force_mode = "sum"

        # Mapper checkpoints are intentionally disabled. Taxel raw values now
        # use the RBF-aggregated force directly, which keeps all fingers on the
        # same physical scale and avoids per-checkpoint sign/scale artifacts.
        self.use_mappers = False

        self.init = False
        
    def reset_parameters(self, alpha, contact_thre, force_thre, fsr_force_thre=None, fsr_force_mode=None):
        self.rbf.alpha.data = torch.tensor(alpha, dtype=torch.float32, device=self.device)
        self.thre = contact_thre
        self.force_thre = force_thre
        if fsr_force_thre is not None:
            self.fsr_force_thre = fsr_force_thre
        if fsr_force_mode is not None:
            if fsr_force_mode not in ("sum", "max"):
                raise ValueError(f"Unsupported fsr_force_mode: {fsr_force_mode}")
            self.fsr_force_mode = fsr_force_mode

    def set_pts_file(self, hand_pt_path, taxel_path, fsr_path):
        '''
        hand_pt_path: file of tactile pts on the hand surface
        taxel_path: taxel indices on the fingertips
        fsr_path: pts in the fsr ranges, all txt files
        '''
        with open(hand_pt_path, 'r') as f:
            data = json.loads(f.read())
            for link in data.keys():
                self.hand_model.mesh[link]['surface_points'] = torch.tensor(data[link]).to(self.device)
        with open(fsr_path, 'r') as f:
            data = json.loads(f.read())
            for link in data.keys():
                for i in range(len(data[link])):
                    self.hand_model.fsr_ind[link][i] = torch.tensor(data[link][i]).to(self.device)
                #self.hand_model.mesh[link]['surface_points'] = torch.tensor(data[link]).to(self.device)
        with open(taxel_path, 'r') as f:
            data = json.loads(f.read())
            for link in data.keys():
                self.hand_model.taxel_ind[link] = [int(data[link][0]), int(data[link][1])]

    def __set_dicts(self):
        '''
        '''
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

    def set_dicts(self):
        SPECIAL_CONFIG = {
            # --- MCP 修改: X轴, 保留 > -0.02 的点 ---
            "mcp": (0, -0.001, '>'),

            "dip": (0, 0.00, '<'),

            "pip": (2, -0.015, '<'),
            
            # 指尖: Y轴, 保留 < -0.005 (只留指腹深处)
            "fingertip": (0, -0.001, '<'),
            
            # 拇指 DIP: Y轴, 保留 < 0.015
            "thumb_dip": (0, 0.0, '>'),

            "thumb_pip": (1, 0.03, '<'),
            "thumb_temp_base": (0, 0.0, '<'),
        }

        # 默认设置 (如果没有匹配到上面的任何规则)
        DEFAULT_FINGER_AXIS = 1     # Y轴
        DEFAULT_FINGER_THRESH = 0.002
        DEFAULT_FINGER_OP = '<'
        
        PALM_AXIS = 2               # Z轴
        PALM_THRESH = -0.02
        PALM_OP = '<'

        total_removed = 0
        total_original = 0

        # === 关键修改：按关键词长度降序排序 ===
        # 这样 "thumb_dip" (9字符) 会排在 "dip" (3字符) 前面
        # 确保 thumb_dip 先被匹配到
        sorted_config_keys = sorted(SPECIAL_CONFIG.keys(), key=len, reverse=True)

        for link in self.hand_model.mesh:
            old_pts = self.hand_model.mesh[link]['surface_points']
            if len(old_pts) == 0: continue
            
            num_old = old_pts.shape[0]
            total_original += num_old

            # --- 2. 确定该 Link 的配置 ---
            
            # A. 预设默认值
            if "palm" in link:
                filter_axis = PALM_AXIS
                current_thresh = PALM_THRESH
                current_op = PALM_OP
            else:
                filter_axis = DEFAULT_FINGER_AXIS
                current_thresh = DEFAULT_FINGER_THRESH
                current_op = DEFAULT_FINGER_OP

            # B. 匹配特殊配置 (使用排序后的 Key)
            matched_key = None
            for key in sorted_config_keys:
                if key in link:
                    # 找到匹配！提取配置
                    filter_axis, current_thresh, current_op = SPECIAL_CONFIG[key]
                    matched_key = key
                    break # 找到最长匹配后立即停止，防止被短名字覆盖
            
            # --- 3. 执行过滤 ---
            axis_name = ["X", "Y", "Z"][filter_axis]
            pts_min = old_pts[:, filter_axis].min().item()
            pts_max = old_pts[:, filter_axis].max().item()
            
            if current_op == '<':
                mask = old_pts[:, filter_axis] < current_thresh
            else:
                mask = old_pts[:, filter_axis] > current_thresh
            
            num_kept = mask.sum().item()
            num_removed = num_old - num_kept
            total_removed += num_removed
            
            # 打印包含匹配到的关键词，方便调试
            # match_info = f"[{matched_key}]" if matched_key else "[Default]"
            # print(f"Link: {link:<18} | {match_info:<11} | Axis:{axis_name} | Keep {current_op} {current_thresh:<6} | Rmv: {num_removed}/{num_old}")

            if num_removed == 0:
                continue

            # --- 4. 更新数据 & 映射索引 ---
            mapping = torch.full((num_old,), -1, dtype=torch.long, device=self.device)
            kept_indices = torch.nonzero(mask, as_tuple=True)[0]
            mapping[kept_indices] = torch.arange(len(kept_indices), device=self.device)
            
            self.hand_model.mesh[link]['surface_points'] = old_pts[mask]
            
            # 更新 FSR
            if hasattr(self.hand_model, 'fsr_ind') and link in self.hand_model.fsr_ind:
                old_fsr_dict = self.hand_model.fsr_ind[link]
                new_fsr_dict = {}
                is_dict = isinstance(old_fsr_dict, dict)
                iterable = old_fsr_dict.items() if is_dict else enumerate(old_fsr_dict)
                for k, v in iterable:
                    old_indices = v.to(dtype=torch.long, device=self.device)
                    new_indices_raw = mapping[old_indices]
                    valid_new_indices = new_indices_raw[new_indices_raw != -1]
                    if len(valid_new_indices) > 0:
                        new_fsr_dict[k] = valid_new_indices
                self.hand_model.fsr_ind[link] = new_fsr_dict

            # 更新 Taxel
            if hasattr(self.hand_model, 'taxel_ind') and link in self.hand_model.taxel_ind:
                t_start, t_end = self.hand_model.taxel_ind[link]
                region_map = mapping[t_start:t_end]
                valid_new_indices = region_map[region_map != -1]
                if len(valid_new_indices) > 0:
                    self.hand_model.taxel_ind[link] = [
                        valid_new_indices.min().item(), 
                        valid_new_indices.max().item() + 1
                    ]

        # print(f"{'='*20}")
        # print(f"过滤汇总: 总点数 {total_original} -> 剩余 {total_original - total_removed} (共删除了 {total_removed} 个点)")
        # print(f"{'='*20}\n")

        # ==========================================================
        # Part 2: 计算全局 Offset (原逻辑)
        # ==========================================================
        self.ind2link = {}
        self.num_links = 0
        mark = 0
        
        for link in self.hand_model.mesh:
            pts_count = self.hand_model.mesh[link]['surface_points'].shape[0]
            self.ind2link[link] = [mark, mark + pts_count]
            mark += pts_count
            self.num_links += 1 
            
            if link in self.fsrlinks:
                self.fsrlinkind[link] = []
                lower = self.ind2link[link][0]
                
                # 获取该 link 的 FSR 数据容器
                container = self.hand_model.fsr_ind[link]
                
                if link == 'palm_lower':
                    # Palm 通常有多个传感器 (0, 1, 2, 3...)
                    # 如果是字典，遍历 keys
                    if isinstance(container, dict):
                        keys = container.keys()
                        for j in keys:
                            global_idx = container[j] + lower
                            self.fsrlinkind[link].append(global_idx)
                    # 如果是列表，遍历索引
                    elif isinstance(container, list):
                        for j, val in enumerate(container):
                            # 列表里可能有空值或None，需检查
                            if val is not None:
                                global_idx = val + lower
                                self.fsrlinkind[link].append(global_idx)

                else:
                    # 手指通常只有一个传感器 (索引 0)
                    target_tensor = None
                    
                    # 1. 如果是字典: 检查 key 0 是否存在
                    if isinstance(container, dict):
                        if 0 in container:
                            target_tensor = container[0]
                            
                    # 2. 如果是列表: 检查长度 > 0 (修复报错的关键！)
                    elif isinstance(container, list):
                        # 不要用 "if 0 in container"，会报错！
                        if len(container) > 0 and container[0] is not None:
                            target_tensor = container[0]
                    
                    # 3. 添加到全局索引
                    if target_tensor is not None:
                        # target_tensor 是一组点，加上 offset (lower)
                        global_idx = target_tensor + lower
                        self.fsrlinkind[link].append(global_idx)
                        
    def set_object(self, object_mesh_path):
        self.object_model.initialize('object', object_mesh_path)
        pass


    def set_hand_model_pos(self, hand_pos, hand_dofs):
        '''
        hand_pos: tensor[B, 7], HAND root trans+rotations 
        hand_dof: HAND dofs [B, 15]
        '''
        hand_trans = hand_pos[:, :3]
        hand_rots = hand_pos[:, 3:7]

        mid_dof_states = hand_dofs.clone().cpu().numpy().tolist()
        # index=[3,0,1,2]
        # mid_rotat = hand_rots[:, index].clone().cpu().numpy().tolist() # For GYM
        mid_rotat = hand_rots.clone().cpu().numpy().tolist()

        for ind in range(len(mid_rotat)):
            rot=np.array(transforms3d.euler.quat2mat(mid_rotat[ind]))
            rot= rot[:, :2].T.ravel().tolist()
            mid_rotat[ind] = rot

        global_translation=hand_trans.cpu().numpy().tolist()
        temp = np.concatenate((global_translation, mid_rotat, mid_dof_states), axis=1)

        hand_pose=torch.tensor(temp, dtype=torch.float, 
                                device = self.device)
        hand_state = hand_pose.to(self.device).requires_grad_()
        self.hand_model.set_parameters(hand_state) # 3-trasnlation, 6-flatten rotation matrix, 16-dof
    
    def set_object_model_pos(self, object_pos):
        '''
        object_pos: tensor[B, 7], object trans+rotations
        '''
        obj_trans = object_pos[:, :3]
        obj_rots = object_pos[:, 3:7]

        object_translation = obj_trans
        index=[3,0,1,2]
        object_rotation = obj_rots[:, index].clone().cpu().numpy().tolist()

        for ind in range(len(object_rotation)):
            object_rotation[ind] = (np.array(transforms3d.euler.quat2mat(object_rotation[ind]))).tolist()

        object_rotation = torch.Tensor(object_rotation)
        self.object_model.kinematics(object_translation.cpu(), object_rotation.cpu())

    def cal_force(self, depths, normal_direction, vel_delta):
        '''
        depth->[B, num_points]: the penetration depth of each point, the point that does not contact with the obj, its depth is 0
        normal_direction->[B, num_points, 3]: the direction vector of the normals
        vel_delta->[B, num_points, 3]: the relative vel of each point (w.r.t. the clst points of each of them)

        return:
            the value of force -> [B, num_points]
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
        
        # f_t = -v_t/(v_t_.unsqueeze(-1)) * torch.min(temp_vt, temp_fn).unsqueeze(-1) # (B, num_points, 3)
        v_t_safe = torch.clamp(v_t_, min=1e-8)
        f_t_dir = -v_t / v_t_safe.unsqueeze(-1)
        f_t_dir = torch.where(v_t_.unsqueeze(-1) > 1e-8, f_t_dir, torch.zeros_like(f_t_dir))
        f_t = f_t_dir * torch.min(temp_vt, temp_fn).unsqueeze(-1)

        force_  = f_n + f_t

        # we just need to get the value of the force?
        #sign = torch.sign(torch.sum(normal_direction * force_, dim = -1)) # (B, num_points)
        sign = torch.sign(torch.sum(normal_direction * f_n, dim = -1)) # (B, num_points)
        force = torch.norm(force_, p = 2, dim = -1) * (-sign)

        # use absolute value or not?
        return torch.abs(force), force_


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

    def setup_models(self, hand_pt_path=None, taxel_path=None, fsr_path=None):
        if hand_pt_path is not None:
            pass
            # self.set_pts_file(hand_pt_path, taxel_path, fsr_path)
        self.set_dicts()


    def cal_tactile_info(self, hand_state, object_state, dof_pos, all_link_states):
        '''
        hand_state: [B, 13], pos + rot + vel + angvel
        object_state: [B, 13], same
        dof_pos: [B, 16], positions of all dofs
        
        all_link_states: [B, num_links, 13] states of all hand links

        return:
        linkdict: tensor[B, 12], one-hot dict of fsrs
        forces_fea: tensor[B, 32], tactile readings of 32 taxels(0/1 contact signals here)
        '''
        B, _ = hand_state.shape

        hand_pos = hand_state[:, :7]
        hand_trans = hand_pos[:, :3]
        # hand_vel = hand_state[:, 7:10]
        # hand_angvel = hand_state[:, 10:13]

        object_pos = object_state[:, :7]
        object_trans = object_pos[:, :3]
        object_vel = object_state[:, 7:10]
        object_angvel = object_state[:, 10:13]

        all_link_trans = all_link_states[:, :, :3]
        all_link_vels = all_link_states[:, :, 7:]

        self.set_hand_model_pos(hand_pos, dof_pos)
        self.set_object_model_pos(object_pos)

        dist = None  # [B, num_points], signed distances between each node and the object mesh
        clst_points = None # closest points on the object mesh w.r.t each node
        surface_points = None # nodes after fk
        norm = None # contact normals

        if self.init == False:
            self.init = True
            
            '''
            self.cord: index of the nodes on the palm side
            calculate sdf HERE
            '''
            dist, clst_points, surface_points, norm, self.cord, self.cord_dict = self.object_model.distances(self.hand_model, init=True)
            

            self.origin_points = surface_points
            self.get_centers()
            self.cord_ind = torch.zeros_like(dist[0, :])
            self.cord_ind[self.cord] = 1.0

        else:
            '''
            calculate sdf HERE
            '''
            dist, clst_points, surface_points, norm = self.object_model.distances(self.hand_model)


        thre = self.thre
        # thre1 = 0.004

        # mask = (dist < thre) & (dist >= 0)  # positive distance means a direct penetration
        mask = (dist >=0)
        # indicate which nodes are in contact
        mask_ = mask | ((-dist < thre) & (dist < 0))  # [B, num_points]

        # penetration depths
        depths = dist.clone() + thre # dist -> [-0.002, 0.002], depths -> [0, 0.004]
        # avoid divide zero
        depths = torch.where(mask_.int()==1, torch.where(depths==0, torch.zeros_like(depths)+1e-4, torch.abs(depths)), torch.zeros_like(depths))
        forces = torch.zeros(B, surface_points.shape[1]).to(self.device) # [B, num_points] magnitudes
        forces_ = torch.zeros(B, surface_points.shape[1], 3).to(self.device) #[B, num_points, 3], forces in 3-axis

        # cps: number of contact points, indicating the contact area
        cps = torch.sum(mask_.int(), dim = -1)
        mask1 = cps==0 # no contact

        # get the velocities of each surface node w.r.t. its cloest point on obj mesh
        obj_vel = self.cal_vel(object_trans, clst_points, object_vel, object_angvel)
        
        '''
        Calculate forces for contact points, according to the relative velocitys & penetration depths
        '''
        for i, link in enumerate(self.ind2link.keys()):
            lower = self.ind2link[link][0]
            upper = self.ind2link[link][1]

            
            # link_trans = all_link_trans[:, i].squeeze()
            # linvel = all_link_vels[:, i, :3].squeeze()
            # angvel = all_link_vels[:, i, 3:7].squeeze()

            link_trans = all_link_trans[:, i]
            linvel = all_link_vels[:, i, :3]
            angvel = all_link_vels[:, i, 3:6]
            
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
        #CHANGE FSR, [B, num_fsr], one-hot contact tensor
        linkdict = torch.zeros(B, self.num_fsrs, device=self.device)
        fsr_force_raw = torch.zeros(B, self.num_fsrs, device=self.device)
        # num_fsrs: 12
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
                        patch_forces = forces[i, fsr_ind][con1]
                        if patch_forces.numel() > 0:
                            if self.fsr_force_mode == "max":
                                fsr_force = patch_forces.max()
                            else:
                                fsr_force = patch_forces.sum()
                            fsr_force_raw[i, j] = fsr_force
                        if (con1).any() and fsr_force_raw[i, j] > self.fsr_force_thre:
                            linkdict[i, j]=1 # in the i-th environment, the j-th link contacts with the obj
                        j += 1
                else:
                    fsr_ind = self.fsrlinkind[link][0]
                    con1 = mas[(fsr_ind)] # there is contact in the fsr range
                    patch_forces = forces[i, fsr_ind][con1]
                    if patch_forces.numel() > 0:
                        if self.fsr_force_mode == "max":
                            fsr_force = patch_forces.max()
                        else:
                            fsr_force = patch_forces.sum()
                        fsr_force_raw[i, j] = fsr_force
                    # if there is a contact point in the area of the fsr, the fsr is activated
                    if (con1).any() and fsr_force_raw[i, j] > self.fsr_force_thre:
                        linkdict[i, j]=1 # in the i-th environment, the j-th link contacts with the obj
                    j += 1

        # incorprate forces to key pts
        key_points = self.origin_points.clone()[:, self.centers]

        with torch.no_grad():
                # added: only aggrerate the force on certain link
                forces_fea = torch.zeros(B, self.num_force_features).to(self.device)
                for link in self.center_dict.keys():
                    lower = self.ind2link[link][0]
                    upper = self.ind2link[link][1]
                    klower = self.center_dict[link][0]
                    kupper = self.center_dict[link][1]
                    mid_force = self.rbf.forward1(key_points[:, klower: kupper], self.origin_points[:, lower: upper], forces[:, lower: upper])
                    forces_fea[:, klower: kupper] = torch.clamp(mid_force, min=0.0)

        forces_fea_raw = forces_fea.clone()
        forces_fea = torch.where(forces_fea>=self.force_thre, torch.ones_like(forces_fea), torch.zeros_like(forces_fea))

        forces_fea = forces_fea.to(self.device)

        self.current_surface_points = surface_points  # [B, N, 3]
        self.current_forces = torch.cat([forces_, forces.unsqueeze(-1)], dim=-1)  # [B, N, 3 + 1] 力的方向+ magnitude
        self.current_distances = dist  # [B, N], positive means inside object mesh
        self.current_closest_points = clst_points  # [B, N, 3], closest points on object mesh
        self.current_contact_mask = mask_  # [B, N], points within the +/- contact threshold band
        self.current_taxel_raw = forces_fea_raw  # [B, 32], before binary thresholding
        self.current_fsr_raw = fsr_force_raw  # [B, 12], aggregated patch force before thresholding

        return linkdict, forces_fea
