import torch
import random
import numpy as np
import torch.backends.cudnn as cudnn
import os
import math

ALL_INTENT = {
    "use": "0001",
    "hold": "0002",
    "liftup": "0003",
    "handover": "0004",
}

ALL_INTENT_INVERSE = {
    "1": "use",
    "2": "hold",
    "3": "liftup",
    "4": "handover",
}


def visualize_contact(point_cloud, contact_map, viz=True, offset=0.0, rotate_z=0.0):
    import matplotlib.pyplot as plt
    import open3d as o3d

    if torch.is_tensor(contact_map):
        contact_map = contact_map.detach().cpu().numpy()
    if torch.is_tensor(point_cloud):
        point_cloud = point_cloud.detach().cpu().numpy()
    contact_map = contact_map.squeeze()
    point_cloud -= point_cloud.mean(axis=0)

    contact_map_rgb = plt.cm.coolwarm(contact_map)[:, :3]
    pcd = o3d.geometry.PointCloud()
    point_cloud += [0, offset, 0]
    # rotate the point cloud
    if rotate_z != 0.0:
        R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, math.radians(rotate_z)))
        point_cloud = point_cloud @ R
        R = o3d.geometry.get_rotation_matrix_from_xyz((math.radians(60.0), 0, 0))
        point_cloud = point_cloud @ R
    pcd.points = o3d.utility.Vector3dVector(point_cloud)
    pcd.colors = o3d.utility.Vector3dVector(contact_map_rgb)

    if viz:
        o3d.visualization.draw_geometries([pcd])
        return
    return pcd

def visualize_cmp_contact(pcd_lst, contact_lst, offset=0.13):
    import open3d as o3d
    color_pcd_lst = []
    for i in range(len(pcd_lst)):
        color_pcd_lst.append(visualize_contact(pcd_lst[i], contact_lst[i], viz=False, offset=i*offset, rotate_z=90.0))
    # o3d.visualization.draw_geometries(color_pcd_lst)

    return color_pcd_lst

def split_data(data):

    template_condition = data['raw_obj_contact'].cuda()
    obj_pcd = data['obj_contact'][:, :, :3].cuda()
    X = data['obj_contact'][:, :, -1].unsqueeze(-1).cuda()
    intent = data['intent'].cuda()
    caption = data['caption_features'].cuda()
    label = intent
    
    # FIXME: use vertex normal in the network
    x_vn = data['obj_vn'].cuda()
    condition_vn = data['raw_obj_vn'].cuda()

    #cate_id = data['cate_id'].cuda() # FIXME-think: whether we should use this as label?
    # language condition shape is (b, k, 768), randomly select 1 from k to make it as b, 768
    if not caption is None:
        B = caption.shape[0]
        K = caption.shape[1]
        idx = torch.randint(0, K, (B, 1)).cuda()
        caption = caption[torch.arange(B), idx.squeeze(1), :]

    return X, template_condition, obj_pcd, label, caption

def set_seed(seed=None):
    if seed is None:
        seed = get_random_seed()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)

def calc_diffusion_hyperparams(T, beta_0, beta_T, device="cuda"):
    """
    Compute diffusion process hyperparameters

    Parameters:
    T (int):                    number of diffusion steps
    beta_0 and beta_T (float):  beta schedule start/end value,
                                where any beta_t in the middle is linearly interpolated

    Returns:
    a dictionary of diffusion hyperparameters including:
        T (int), Beta/Alpha/Alpha_bar/Sigma (torch.tensor on cpu, shape=(T, ))
        These cpu tensors are changed to cuda tensors on each individual gpu
    """

    Beta = torch.linspace(beta_0, beta_T, T)
    Alpha = 1 - Beta
    Alpha_bar = Alpha + 0
    Beta_tilde = Beta + 0
    for t in range(1, T):
        Alpha_bar[t] *= Alpha_bar[t - 1]
        Beta_tilde[t] *= (1 - Alpha_bar[t - 1]) / (
                    1 - Alpha_bar[t])
    Sigma = torch.sqrt(Beta_tilde)

    _dh = {}
    _dh["T"], _dh["Beta"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"] = T, Beta, Alpha, Alpha_bar, Sigma
    # move to device
    for key in _dh:
        if isinstance(_dh[key], torch.Tensor):
            _dh[key] = _dh[key].to(device)
    diffusion_hyperparams = _dh
    return diffusion_hyperparams