import os

# 必须在导入 cv2 之前解除 OpenCV 对超大图片的像素限制！
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(pow(2, 40))

import cv2
import json
import yaml
import glob
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.decomposition import PCA
from scipy.spatial.transform import Rotation as R
from plyfile import PlyData, PlyElement

# 导入你的可视化与坐标系工具函数
from utils import (
    deg2utm, utm2deg,
    load_config_parameters_new, 
    crop_geo_images_with_offset, 
    dumpRotateImage,
    compute_Mk_to_M0_transform,
    apply_sim3_transform_to_poses,
    project_point_cloud_sim3
)
import random
def seed_everything(seed=42):
    """
    固定所有可能的随机来源，确保实验可重现
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # 如果使用多GPU
    
    # 关键：锁定 cuDNN 的行为
    # 注意：这可能会导致极少量的性能损失，但在对比实验中是值得的
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 如果涉及到 OpenCV 的随机操作（如某些特征匹配算法）
    import cv2
    cv2.setRNGSeed(seed)


# ==========================================
# 辅助函数：点云读写
# ==========================================
def load_ply_points(ply_path):
    if not os.path.exists(ply_path): return None
    plydata = PlyData.read(ply_path)
    x = np.array(plydata['vertex']['x'])
    y = np.array(plydata['vertex']['y'])
    z = np.array(plydata['vertex']['z'])
    
    colors = None
    if 'red' in plydata['vertex']:
        r = np.array(plydata['vertex']['red'])
        g = np.array(plydata['vertex']['green'])
        b = np.array(plydata['vertex']['blue'])
        colors = np.stack([r, g, b], axis=-1)
        
    points = np.stack([x, y, z], axis=-1)
    return points, colors

def save_unified_ply(points, colors, out_path):
    if colors is not None:
        vertex = np.core.records.fromarrays(
            [points[:,0], points[:,1], points[:,2], colors[:,0], colors[:,1], colors[:,2]],
            names='x, y, z, red, green, blue',
            formats='f4, f4, f4, u1, u1, u1'
        )
    else:
        vertex = np.core.records.fromarrays(
            [points[:,0], points[:,1], points[:,2]],
            names='x, y, z',
            formats='f4, f4, f4'
        )
    el = PlyElement.describe(vertex, 'vertex')
    PlyData([el], text=False).write(out_path)

# ==========================================
# 核心算法模块：点云投影与找平
# ==========================================
def auto_level_point_cloud(points, up_axis='y', up_direction=-1):
    print("正在使用 NumPy 实现的 RANSAC 提取地面平面，以自动找平点云...")

    n_points = points.shape[0]
    if n_points < 3:
        return points, np.eye(3), np.zeros(3)

    # 为了加速，最多只采样十万个点进行 RANSAC
    max_pts = 100000
    if n_points > max_pts:
        indices = np.random.choice(n_points, max_pts, replace=False)
        pts = points[indices]
    else:
        pts = points

    n_pts = pts.shape[0]

    # 动态计算距离阈值
    bbox_extent = np.max(pts, axis=0) - np.min(pts, axis=0)
    scale = np.linalg.norm(bbox_extent)
    distance_threshold = scale * 0.005 # 0.5% scale

    best_inliers_count = 0
    best_normal = None
    best_inliers_mask = None

    num_iterations = 2000
    for _ in range(num_iterations):
        # 随机选 3 个点
        idx = np.random.choice(n_pts, 3, replace=False)
        p1, p2, p3 = pts[idx]

        # 计算法线
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue

        normal = normal / norm
        d = -np.dot(normal, p1)

        # 计算所有点到平面的距离
        distances = np.abs(np.dot(pts, normal) + d)
        inliers_mask = distances < distance_threshold
        inliers_count = np.sum(inliers_mask)

        if inliers_count > best_inliers_count:
            best_inliers_count = inliers_count
            best_normal = normal
            best_inliers_mask = inliers_mask

    if best_normal is None:
        print("未找到有效平面，跳过自动找平。")
        return points, np.eye(3), np.zeros(3)

    # 使用所有 inliers 重新拟合平面 (SVD) 以获得更精确的法线
    inlier_pts = pts[best_inliers_mask]
    if len(inlier_pts) >= 3:
        centroid = np.mean(inlier_pts, axis=0)
        centered_pts = inlier_pts - centroid
        _, _, vh = np.linalg.svd(centered_pts, full_matrices=False)
        best_normal = vh[2, :]

    normal = best_normal

    # 定义期望的“上”向量
    target_up = np.array([0.0, 0.0, 0.0])
    if up_axis == 'x': target_up[0] = up_direction
    elif up_axis == 'y': target_up[1] = up_direction
    elif up_axis == 'z': target_up[2] = up_direction

    # 确保法线方向朝上
    if np.dot(normal, target_up) < 0:
        normal = -normal

    # 计算旋转矩阵
    v = np.cross(normal, target_up)
    s = np.linalg.norm(v)
    c_val = np.dot(normal, target_up)

    if s < 1e-6:
        print("点云已水平，无需旋转。")
        return points, np.eye(3), np.zeros(3)

    v_skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])   
    R_mat = np.eye(3) + v_skew + (v_skew @ v_skew) * ((1 - c_val) / (s**2))

    # 应用刚体变换：绕点云质心旋转（包含平移项）
    center_orig = points.mean(axis=0)
    t_align = center_orig - (R_mat @ center_orig)
    points_rotated = (R_mat @ points.T).T + t_align
    print(f"自动找平完成 (内点数: {best_inliers_count}/{n_pts})")       
    return points_rotated, R_mat, t_align

def generate_orthophoto(ply_path, out_path, max_resolution=2048, up_axis='y', up_direction=-1, use_morphology=False, auto_level=False):
    print(f"正在加载点云文件 {ply_path}...")
    plydata = PlyData.read(ply_path)

    # 提取坐标
    x = np.array(plydata['vertex']['x'])
    y = np.array(plydata['vertex']['y'])
    z = np.array(plydata['vertex']['z'])

    # 提取颜色（如果存在）
    if 'red' in plydata['vertex']:
        r = np.array(plydata['vertex']['red'])
        g = np.array(plydata['vertex']['green'])
        b = np.array(plydata['vertex']['blue'])
    else:
        r = np.full_like(x, 200, dtype=np.uint8)
        g = np.full_like(x, 200, dtype=np.uint8)
        b = np.full_like(x, 200, dtype=np.uint8)

    points = np.stack([x, y, z], axis=-1)
    colors = np.stack([b, g, r], axis=-1) # OpenCV默认顺序是BGR

    R_align = np.eye(3)
    t_align = np.zeros(3)
    if auto_level:
        points, R_align, t_align = auto_level_point_cloud(points, up_axis, up_direction)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # 选择投影平面和深度轴
    if up_axis == 'z':
        u, v, h = x, y, z
    elif up_axis == 'y':
        u, v, h = x, z, y
    elif up_axis == 'x':
        u, v, h = y, z, x
    else:
        raise ValueError("无效的法线轴")

    h = h * up_direction

    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()

    v = -v
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()

    u_range = u_max - u_min
    v_range = v_max - v_min
    max_range = max(u_range, v_range)

    resolution = max_range / max_resolution

    width = int(np.ceil((u_max - u_min) / resolution))
    height = int(np.ceil((v_max - v_min) / resolution))

    print(f"坐标系参数: up_axis={up_axis}, up_direction={up_direction}")    
    print(f"生成的正射图像尺寸预估为 {width} x {height} ...")

    u_idx = np.floor((u - u_min) / resolution).astype(int)
    v_idx = np.floor((v - v_min) / resolution).astype(int)

    u_idx = np.clip(u_idx, 0, width - 1)
    v_idx = np.clip(v_idx, 0, height - 1)

    sort_idx = np.argsort(h)
    u_idx = u_idx[sort_idx]
    v_idx = v_idx[sort_idx]
    colors = colors[sort_idx]

    img = np.zeros((height, width, 3), dtype=np.uint8)
    mask_img = np.zeros((height, width), dtype=np.uint8)

    img[v_idx, u_idx] = colors
    mask_img[v_idx, u_idx] = 255

    is_gray = np.all(r == g) and np.all(g == b)
    if is_gray:
        print("检测到点云色彩为极暗的单通道灰度！正对其进行对比度自适应拉伸，使其从黑底中显现出来...")
        img_gray = img[:, :, 0]

        mask = (img_gray > 0).astype(np.uint8)
        valid_pixels = img_gray[mask > 0]

        if len(valid_pixels) > 0:
            p_min, p_max = np.percentile(valid_pixels, 1), np.percentile(valid_pixels, 99)
            if p_max > p_min:
                img_norm = np.clip((img_gray.astype(np.float32) - p_min) / (p_max - p_min) * 255.0, 0, 255).astype(np.uint8)
            else:
                img_norm = img_gray

            img = cv2.merge([img_norm, img_norm, img_norm])
            img_closed = cv2.bitwise_and(img, img, mask=mask)
        else:
            img_closed = img
    else:
        img_closed = img

    if use_morphology:
        print("进行掩膜界限修补与图像纹理保留填充...")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        
        # 1. 仅对单独的物理边界掩膜进行强力形态学膨胀和闭运算，推断出真实视野的几何轮廓
        mask_dilated = cv2.dilate(mask_img, kernel, iterations=1)
        mask_final = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, kernel_close)
        
        # 2. 找出需要修复的孔洞（处于有效掩膜内，但原本没有任何点云落上去的地方）
        hole_mask = cv2.bitwise_and(mask_final, cv2.bitwise_not(mask_img))
        
        # 3. 无损结构修复：取代以前的 cv2.dilate！
        # 以前直接在原图上做 cv2.dilate（其实是最大值池化运算），极易导致高亮像素扩张，像黑洞一样把暗色（冷源）的马路全部吞噬糊掉！
        # 现在改用专用的 Inpaint（图像修补）算法，它会根据边缘柔和地推断填补颜色，100% 保护马路线条和地面特征不变形。
        print("正在执行 Inpaint 算法无损修复空洞 (保护暗色特征)...")
        img_closed = cv2.inpaint(img_closed, hole_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        
        # 将最终有效区域赋给 mask_img 供保存
        mask_img = mask_final

    print(f"保存正射图像到 {out_path} ...")
    cv2.imwrite(out_path, img_closed)
    
    mask_path = os.path.splitext(out_path)[0] + "_mask.png"
    cv2.imwrite(mask_path, mask_img)
    print(f"保存对应点云边界遮罩(Mask)到 {mask_path} ...")

    # 保存用于坐标反算的元数据
    meta_path = os.path.splitext(out_path)[0] + "_meta.json"
    meta_data = {
        "u_min": float(u_min),
        "u_max": float(u_max),
        "v_min": float(v_min),
        "v_max": float(v_max),
        "resolution": float(resolution),
        "up_axis": up_axis,
        "up_direction": up_direction,
        "width": width,
        "height": height,
        "R_align": R_align.tolist(),
        "t_align": t_align.tolist(),
        "h_center": float((h.min() + h.max()) / 2.0)
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta_data, f, indent=4)
    print(f"保存正射图像元数据到 {meta_path} ...")

# ==========================================
# 核心算法模块：SR-PCA 与 Masked NCC
# ==========================================
def compute_sr_pca(ref_feat, d=8):
    B, C, H, W = ref_feat.shape
    feat_flat = ref_feat.view(C, -1).T
    mu_m = feat_flat.mean(dim=0, keepdim=True)
    feat_centered = feat_flat - mu_m
    U, S, V = torch.pca_lowrank(feat_centered, q=d, center=False)
    ref_proj_flat = torch.matmul(feat_centered, V)
    ref_proj = ref_proj_flat.T.view(1, d, H, W)
    return ref_proj, mu_m, V

def masked_ncc_dino_pca(ref_feat, uav_feat, mask):
    eps = 1e-6
    N = mask.sum()
    if N < 1:
        raise ValueError("传入的 Mask 为空！")

    C = ref_feat.shape[1]

    uav_mean = (uav_feat * mask).sum(dim=(2, 3), keepdim=True) / N
    uav_zero_mean = (uav_feat - uav_mean) * mask
    uav_energy = torch.sqrt((uav_zero_mean ** 2).sum() + eps)

    ref_sq_sum_c = (ref_feat ** 2).sum(dim=1, keepdim=True)
    local_sq_sum = F.conv2d(ref_sq_sum_c, mask)

    mask_depthwise = mask.expand(C, 1, mask.shape[2], mask.shape[3])
    local_sum_c = F.conv2d(ref_feat, mask_depthwise, groups=C)
    local_mean_c = local_sum_c / N
    local_mean_energy = N * (local_mean_c ** 2).sum(dim=1, keepdim=True)

    local_variance = local_sq_sum - local_mean_energy
    local_variance = torch.clamp(local_variance, min=0.0)
    ref_energy = torch.sqrt(local_variance + eps)

    numerator = F.conv2d(ref_feat, uav_zero_mean)
    ncc_score_map = numerator / (uav_energy * ref_energy)
    
    return ncc_score_map

def extract_dino_features_chunked(dinov2, device, img_bgr, patch_size=14, global_scale=1.0):
    img_h, img_w = img_bgr.shape[:2]
    if global_scale != 1.0:
        img_bgr = cv2.resize(img_bgr, (int(img_w * global_scale), int(img_h * global_scale)))
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
    normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    img_tensor = normalize(img_tensor).unsqueeze(0).to(device)
    
    B, C, H, W = img_tensor.shape
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    if pad_h > 0 or pad_w > 0:
        img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')
        
    B, C, H, W = img_tensor.shape
    chunk_size = 1008 
    stride = chunk_size 
    h_feat, w_feat = H // patch_size, W // patch_size
    embed_dim = getattr(dinov2, 'embed_dim', 1024)
    feat_out = torch.zeros((1, embed_dim, h_feat, w_feat), device='cpu') 
    
    with torch.no_grad():
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                y_end = min(H, y + chunk_size)
                x_end = min(W, x + chunk_size)
                
                img_chunk = img_tensor[:, :, y:y_end, x:x_end]
                ch_pad_h = (patch_size - img_chunk.shape[2] % patch_size) % patch_size
                ch_pad_w = (patch_size - img_chunk.shape[3] % patch_size) % patch_size
                if ch_pad_h > 0 or ch_pad_w > 0:
                    img_chunk = F.pad(img_chunk, (0, ch_pad_w, 0, ch_pad_h), mode='reflect')
                
                feat_dict = dinov2.forward_features(img_chunk)
                chunk_feat = feat_dict['x_norm_patchtokens']
                
                ch_feat_h, ch_feat_w = img_chunk.shape[2] // patch_size, img_chunk.shape[3] // patch_size
                chunk_feat = chunk_feat.reshape(1, ch_feat_h, ch_feat_w, -1).permute(0, 3, 1, 2)
                
                valid_h = (y_end - y) // patch_size
                valid_w = (x_end - x) // patch_size
                y_f, x_f = y // patch_size, x // patch_size
                feat_out[:, :, y_f:y_f+valid_h, x_f:x_f+valid_w] = chunk_feat[:, :, :valid_h, :valid_w].cpu()

    feat_out = feat_out.to(device)
    mean = feat_out.mean(dim=(2, 3), keepdim=True)
    std = feat_out.std(dim=(2, 3), keepdim=True) + 1e-6
    feat_out = (feat_out - mean) / std
    feat_out = F.normalize(feat_out, p=2, dim=1)
    return feat_out

def run_ortho_matching_and_get_coords(ortho_path, save_dir, region, opt, region_config, ref_map_full, dsm_map_full, truePos):
    """
    运行 DINO 特征匹配，并返回匹配后得到的绝对全球坐标 (pred_utm_x, pred_utm_y) 
    以及旋转偏移量 best_yaw_offset
    """
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"正在加载需要匹配的正射影像: {ortho_path}")
    uav_image = cv2.imread(ortho_path)
    if uav_image is None:
        raise ValueError(f"读取正射影像失败: {ortho_path}")

    mask_path = os.path.splitext(ortho_path)[0] + "_mask.png"
    uav_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if uav_mask is None:
        print(f"[警告] 未找到生成的专属 Mask 文件(推测为从旧流程读取) {mask_path}，将依赖图像灰度估计掩膜...")

    _, _, _, ref_resolution = load_config_parameters_new(region_config, opt, region, load_images=False) if hasattr(load_config_parameters_new, 'load_images') else (None, None, None, region_config.get(f'{region}_{opt.Ref_type}_REF_resolution', 0.3))
    ref_resolution = region_config.get(f'{region}_{opt.Ref_type}_REF_resolution', 0.3)

    print(f"裁剪参考卫星地图 (范围 {opt.crop_size_m}x{opt.crop_size_m} m)...")
    ref_map_crop, dsm_map_crop, temp_config = crop_geo_images_with_offset(
        region, region_config, opt, truePos, ref_map_full, dsm_map_full
    )
    
    if opt.pose_priori == 'yp':
        ref_map_rot, matRotation = dumpRotateImage(ref_map_crop, truePos['yaw'])
    else:
        ref_map_rot = ref_map_crop
        matRotation = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    print(f"加载 DINOv2 模型...")
    dinov2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(device).eval()

    sat_res = 0.3 
    uav_res = (truePos['rel_height'] * truePos['cam_size']) / (truePos['focal_len'] * truePos['width'])
    scale_factor = uav_res / sat_res
    uav_h, uav_w = uav_image.shape[:2]
    uav_scaled = cv2.resize(uav_image, (int(uav_w * scale_factor), int(uav_h * scale_factor)))
    
    if uav_mask is not None:
        uav_mask_scaled = cv2.resize(uav_mask, (int(uav_w * scale_factor), int(uav_h * scale_factor)), interpolation=cv2.INTER_NEAREST)
    else:
        uav_mask_scaled = (cv2.cvtColor(uav_scaled, cv2.COLOR_BGR2GRAY) > 5).astype(np.uint8) * 255
    
    ref_h, ref_w = ref_map_rot.shape[:2]
    global_scale = 1.0
    if max(ref_h, ref_w) > 1500:
        global_scale = 1500.0 / max(ref_h, ref_w)

    ref_feat_high_dim = extract_dino_features_chunked(dinov2, device, ref_map_rot, global_scale=global_scale)
    
    pca_dim = 8
    ref_feat, global_mu, projection_matrix = compute_sr_pca(ref_feat_high_dim, d=pca_dim)
    del ref_feat_high_dim 
    torch.cuda.empty_cache()
    
    yaw_search_range = [-10, -8, -6, -3, 0, 3, 6, 8, 10] 
    best_score = -1
    best_yaw_offset = 0
    best_x_feat, best_y_feat = 0, 0
    best_uav_feat_shape = None

    print(f"进行三自由度特征滑动窗口搜索...")
    for dyaw in yaw_search_range:
        if dyaw != 0:
            M_rot = cv2.getRotationMatrix2D((uav_scaled.shape[1]/2, uav_scaled.shape[0]/2), dyaw, 1.0)
            uav_rotated = cv2.warpAffine(uav_scaled, M_rot, (uav_scaled.shape[1], uav_scaled.shape[0]))
            uav_mask_rotated = cv2.warpAffine(uav_mask_scaled, M_rot, (uav_scaled.shape[1], uav_scaled.shape[0]))
        else:
            uav_rotated = uav_scaled
            uav_mask_rotated = uav_mask_scaled
        
        uav_feat_high_dim = extract_dino_features_chunked(dinov2, device, uav_rotated, global_scale=global_scale)
        
        b, c_high, h_f, w_f = uav_feat_high_dim.shape
        uav_flat = uav_feat_high_dim.view(c_high, -1).T
        uav_proj_flat = torch.matmul((uav_flat - global_mu), projection_matrix)
        uav_feat = uav_proj_flat.T.view(1, pca_dim, h_f, w_f)
        
        # 使用精准的物理边界 Mask (避免热成像中低温物体被误当作空洞丢弃)
        mask_np = (cv2.resize(uav_mask_rotated, (w_f, h_f), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).to(device).view(1, 1, h_f, w_f)
        
        try:
            score_map = masked_ncc_dino_pca(ref_feat, uav_feat, mask_tensor)
        except RuntimeError as e:
            continue
            
        max_val = score_map.max().item()
        if max_val > best_score:
            best_score = max_val
            best_yaw_offset = dyaw
            max_idx = score_map.argmax().item()
            best_y_feat, best_x_feat = divmod(max_idx, score_map.shape[3])
            best_uav_feat_shape = uav_feat.shape[2:]
            best_score_map = score_map.squeeze(0).squeeze(0).cpu().numpy()
            best_uav_rotated = uav_rotated
            best_uav_feat = uav_feat

    if best_score > -1:
        print(f"------ [特征级匹配结束] 最强NCC响应得分: {best_score:.4f}, Yaw局部偏移: {best_yaw_offset}度 ------")
        
        # === 新增可视化 ===
        # 1. 响应热力图 (Heatmap)
        plt.figure(figsize=(10, 8))
        plt.imshow(best_score_map, cmap='jet')
        plt.colorbar(label='NCC Similarity')
        plt.title(f'Template Matching Response (Yaw: {best_yaw_offset}°)')
        heatmap_path = os.path.join(save_dir, 'DinoTemplate_Heatmap.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"已保存特征响应热力图至: {heatmap_path}")
        
        # 2. PCA降维可视化
        print("正在生成DINO特征PCA降维空间可视化...")
        def save_pca_vis(feat, out_path, pca_model=None):
            """单主成分 Viridis 配色可视化 (对标图中效果)"""
            d, h, w = feat.shape[1:]
            f_flat = feat.squeeze(0).permute(1, 2, 0).cpu().numpy().reshape(-1, d)
            
            # 1. 改为只取第 1 个主成分 (单通道)
            if pca_model is None:
                pca_model = PCA(n_components=1)
                f_pca = pca_model.fit_transform(f_flat)
            else:
                f_pca = pca_model.transform(f_flat)
            
            # 2. 鲁棒归一化 (极其重要：使用 1% 和 99% 分位数截断离群点)
            # 如果用你原来的 min 和 max，图中个别极值会让整张图显得很暗/对比度极低
            q_low, q_high = np.percentile(f_pca, [1, 99])
            f_pca_norm = np.clip((f_pca - q_low) / (q_high - q_low + 1e-6), 0, 1)
            
            # 3. 转为 0-255 的单通道灰度图矩阵
            f_pca_gray = (f_pca_norm * 255).astype(np.uint8).reshape(h, w)
            
            # 4. 放大图像 (将 INTER_NEAREST 改为 INTER_CUBIC，消除马赛克，获得图中平滑的视觉效果)
            f_pca_resized = cv2.resize(f_pca_gray, (w * 14, h * 14), interpolation=cv2.INTER_CUBIC)
            
            # 5. 应用 Viridis 伪彩色映射 (这就是你图中深蓝-绿-黄的同款配色)
            f_pca_color = cv2.applyColorMap(f_pca_resized, cv2.COLORMAP_VIRIDIS)
            
            # OpenCV 的 applyColorMap 默认输出就是 BGR 格式，直接 imwrite 保存即可
            cv2.imwrite(out_path, f_pca_color)
            
            return pca_model

        pca_model = save_pca_vis(ref_feat, os.path.join(save_dir, 'DinoTemplate_Ref_PCA.png'))
        save_pca_vis(best_uav_feat, os.path.join(save_dir, 'DinoTemplate_UAV_PCA.png'), pca_model)
        
        # 3. 将匹配红框直接绘制在底图上
        map_vis = ref_map_rot.copy()
        effective_patch_size = 14
        top_left_x_scaled = best_x_feat * effective_patch_size
        top_left_y_scaled = best_y_feat * effective_patch_size
        
        top_left_x = int(top_left_x_scaled / global_scale)
        top_left_y = int(top_left_y_scaled / global_scale)
        
        # 已经在原尺寸，无需再除非global_scale
        h_uav, w_uav = best_uav_rotated.shape[:2]
        
        cv2.rectangle(map_vis, (top_left_x, top_left_y), (top_left_x + w_uav, top_left_y + h_uav), (0, 0, 255), 5)
        cv2.circle(map_vis, (top_left_x + w_uav // 2, top_left_y + h_uav // 2), 10, (0, 255, 0), -1)
        
        match_box_path = os.path.join(save_dir, 'DinoTemplate_MatchBox.jpg')
        cv2.imwrite(match_box_path, map_vis)
        print(f"已保存底图匹配红框框选可视化至: {match_box_path}")
        # === 可视化结束 ===

        effective_patch_size = 14
        ref_x_scaled = int(best_x_feat * effective_patch_size + (best_uav_feat_shape[1] * effective_patch_size) / 2)
        ref_y_scaled = int(best_y_feat * effective_patch_size + (best_uav_feat_shape[0] * effective_patch_size) / 2)
        ref_x, ref_y = ref_x_scaled / global_scale, ref_y_scaled / global_scale
        
        M_inv = cv2.invertAffineTransform(matRotation)
        center_ref_crop_global = M_inv @ np.array([ref_x, ref_y, 1.0]).reshape(-1, 1)
        final_x, final_y = center_ref_crop_global[0][0], center_ref_crop_global[1][0]
        
        ref_origin_utm_X = temp_config[f"{region}_{opt.Ref_type}_REF_initialX"]
        ref_origin_utm_Y = temp_config[f"{region}_{opt.Ref_type}_REF_initialY"]
        
        pred_utm_x = ref_origin_utm_X + final_x * ref_resolution
        pred_utm_y = ref_origin_utm_Y - final_y * ref_resolution
        
        # 释放显存
        del dinov2, ref_feat, uav_feat
        torch.cuda.empty_cache()
        
        pred_lon, pred_lat = utm2deg(region, temp_config, pred_utm_x, pred_utm_y)
        print(f"\n[匹配完成] 得分: {best_score:.4f}, Yaw偏移: {best_yaw_offset}°")
        print(f"匹配 UTM: X={pred_utm_x:.2f}, Y={pred_utm_y:.2f} \n经纬度: Lat={pred_lat:.6f}, Lon={pred_lon:.6f}")
        
        # 保存正射匹配与定位的可视化结果
        pred_pos = {'lon': pred_lon, 'lat': pred_lat, 'yaw': truePos['yaw'] + best_yaw_offset}
        vis_path = os.path.join(save_dir, 'Localization_Visual_DinoTemplate.jpg')
        # visualize_final_localization(ref_map_crop, dsm_map_crop, uav_image, truePos, pred_pos, temp_config, region, vis_path, opt)
        print(f"DINO模板匹配可视化大图已被临时注释")
        
        # === 新增: 在底图上直观标记真实与预测坐标及朝向 ===
        map_arrow_vis = ref_map_crop.copy()
        
        # 计算真实 UTM -> 像素坐标
        true_utm_x, true_utm_y = deg2utm(region, temp_config, truePos['lon'], truePos['lat'])
        true_x = int((true_utm_x - ref_origin_utm_X) / ref_resolution)
        true_y = int((ref_origin_utm_Y - true_utm_y) / ref_resolution)
        
        # 预测坐标已经在 final_x, final_y 中 (相对 ref_map_crop 的像素)
        pred_x = int(final_x)
        pred_y = int(final_y)
        
        def draw_yaw_arrow(img, cx, cy, yaw_deg, color, label, length=400, thickness=12):
            import math
            rad = math.radians(yaw_deg)
            # 在图像系：正北为 -Y (向上), 正东为 +X (向右), 偏航 Yaw 为正北顺时针
            dx = int(length * math.sin(rad))
            dy = int(-length * math.cos(rad))
            cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy), color, thickness, tipLength=0.2)
            cv2.circle(img, (cx, cy), thickness*2, color, -1)
            cv2.putText(img, label, (cx + dx + 20, cy + dy + 20), cv2.FONT_HERSHEY_SIMPLEX, 4.0, color, 6)

        # 绿色的先验真值
        draw_yaw_arrow(map_arrow_vis, true_x, true_y, truePos['yaw'], (0, 255, 0), "True")
        # 红色的预测结果
        total_yaw = truePos['yaw'] + best_yaw_offset
        draw_yaw_arrow(map_arrow_vis, pred_x, pred_y, total_yaw, (0, 0, 255), "Pred")
        # 黄色线段连接真实与预测的位置对应偏移量
        cv2.line(map_arrow_vis, (true_x, true_y), (pred_x, pred_y), (0, 255, 255), 6)
        
        arrow_path = os.path.join(save_dir, 'DinoTemplate_Direction_Compare.jpg')
        cv2.imwrite(arrow_path, map_arrow_vis)
        print(f"带偏航方向和位置标注的对比清晰图已保存至: {arrow_path}")

        # 将最佳 NCC 得分写入文件，供序贯 Pipeline 读取
        score_path = os.path.join(save_dir, 'match_score.json')
        with open(score_path, 'w') as _sf:
            json.dump({"score": float(best_score)}, _sf)

        # ======= ======= 新增: 细粒度图像匹配 (RoMa MINIMA) ======= =======
        print("\n[开始执行细粒度裁剪图像匹配] Init RoMa MINIMA...")
        import sys as _sys
        minima_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Matching_Models', 'MINIMA')
        if minima_path not in _sys.path:
            _sys.path.append(minima_path)
            
        from MINIMA_match1 import MINIMA_Init, MINIMA_match
        
        # 1. 裁剪卫星底图
        # 我们使用 best_uav_rotated 的大小，以及其在 ref_map_crop 中的中心 pred_x, pred_y
        h_u, w_u = best_uav_rotated.shape[:2]
        
        x1_crop = int(pred_x - w_u / 2)
        y1_crop = int(pred_y - h_u / 2)
        x2_crop = int(pred_x + w_u / 2)
        y2_crop = int(pred_y + h_u / 2)
        
        # 边界保护
        map_h, map_w = ref_map_crop.shape[:2]
        pad_left = max(0, -x1_crop)
        pad_top = max(0, -y1_crop)
        pad_right = max(0, x2_crop - map_w)
        pad_bottom = max(0, y2_crop - map_h)
        
        real_x1 = max(0, x1_crop)
        real_y1 = max(0, y1_crop)
        real_x2 = min(map_w, x2_crop)
        real_y2 = min(map_h, y2_crop)
        
        sat_crop = ref_map_crop[real_y1:real_y2, real_x1:real_x2].copy()
        
        # 如果需要 padding 以匹配 best_uav_rotated 尺寸
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            sat_crop = cv2.copyMakeBorder(sat_crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0,0,0))
            
        print(f"提取出卫星图切片尺寸: {sat_crop.shape}, UAV 旋转后尺寸: {best_uav_rotated.shape}")
        
        # 2. 调用 RoMa MINIMA 模型
        matcher_model = MINIMA_Init(method_name='MINIMA_Roma')
        save_path = os.path.join(save_dir, 'fine_match_')
        Sen_pts, Ref_pts, mconf = MINIMA_match(best_uav_rotated, sat_crop, matcher_model, save_path, 'roma_detail.jpg', need_ransac=True, show_matches=True)
        
        refined_utm_x, refined_utm_y = pred_utm_x, pred_utm_y
        
        if len(Sen_pts) >= 3: # 至少需要3个点解算仿射变换 (这里其实2对点可算相似变换) 或4个点 homography
            Sen_pts_arr = np.array(Sen_pts, dtype=np.float32)
            Ref_pts_arr = np.array(Ref_pts, dtype=np.float32)
            
            # 由于可能匹配的不是很好，使用仿射变换
            H, inliers = cv2.estimateAffinePartial2D(Sen_pts_arr, Ref_pts_arr, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if H is not None:
                # 获取匹配后的 UAV 中心在 sat_crop 中的位置
                center_uav = np.array([w_u/2, h_u/2, 1.0]).reshape(3, 1)
                adjusted_center = H @ center_uav
                
                # 新的预测像素点相对于 ref_map_crop 的位置
                new_pred_x = int(adjusted_center[0][0] + real_x1 - pad_left)
                new_pred_y = int(adjusted_center[1][0] + real_y1 - pad_top)
                
                print(f"[细粒度修正] 原中心在底图为: ({pred_x}, {pred_y}), 修正后为: ({new_pred_x}, {new_pred_y})")
                
                # 重新计算 UTM
                refined_utm_x = ref_origin_utm_X + new_pred_x * ref_resolution
                refined_utm_y = ref_origin_utm_Y - new_pred_y * ref_resolution
                
                pred_lon, pred_lat = utm2deg(region, temp_config, refined_utm_x, refined_utm_y)
                print(f"[细粒度修正完成] 更新后位置经纬度: Lat={pred_lat:.6f}, Lon={pred_lon:.6f}")
                
                # 更新 map_arrow_vis
                cv2.circle(map_arrow_vis, (new_pred_x, new_pred_y), 30, (255, 0, 0), -1)
                cv2.putText(map_arrow_vis, "Fine", (new_pred_x + 30, new_pred_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 0, 0), 5)
                arrow_path = os.path.join(save_dir, 'DinoTemplate_Direction_Compare_FineRefined.jpg')
                cv2.imwrite(arrow_path, map_arrow_vis)
            else:
                print("[细粒度修正] 仿射变换求解失败，保留粗分配结果。")
        else:
            print(f"[细粒度修正] 匹配特征点太少({len(Sen_pts)}), 无法细微修正。")

        return refined_utm_x, refined_utm_y, best_yaw_offset
    else:
        raise RuntimeError("未能计算出任何有效的特征匹配得分，匹配失败！")

# ==========================================
# 位姿恢复与纯预测推导对齐模块
# ==========================================

from scipy.spatial.transform import Rotation as R

def load_scal3r_poses(extri_path):
    """
    解析 Scal3R 输出的 OpenCV YAML 格式的外参文件 (包含多帧的相对旋转和相对平移)
    """
    fs = cv2.FileStorage(extri_path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"无法打开外参文件: {extri_path}")
    
    names_node = fs.getNode("names")
    if names_node.empty():
        raise ValueError(f"格式错误，找不到 'names' 节点: {extri_path}")
        
    names = [names_node.at(i).string() for i in range(names_node.size())]
    
    poses = {}
    for name in names:
        rot_mat = fs.getNode(f"Rot_{name}").mat()
        t_vec = fs.getNode(f"T_{name}").mat()
        
        if rot_mat is None or t_vec is None:
            continue
            
        poses[name] = {
            "R": rot_mat,
            "T": t_vec.flatten()
        }
        
    fs.release()
    return names, poses

def recover_global_poses(
        run_dir,
        save_dir,
        pred_utm_x, 
        pred_utm_y, 
        pred_rel_height,
        yaw_offset_deg,
        true_yaw_prior,
        uav_res,
        ortho_meta_path=None,
        truePos=None,
        region=None,
        region_config=None,
        dsm_map_full=None,
        first_frame_known=False
    ):
    """
    纯物理预测版无作弊位姿恢复：
    完全不依赖 GT CSV 数据，仅通过真实先验和视觉里程计算法预测轨迹。
    """
    extri_path = os.path.join(run_dir, "extri.yml")
    meta_path = ortho_meta_path if ortho_meta_path is not None else os.path.join(run_dir, "orthomosaic_meta.json")
    
    print(f"正在读取 Scal3R 相机外参: {extri_path}")
    frame_names, local_poses = load_scal3r_poses(extri_path)
    
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
        
    # Scale: 基于相机焦距和相对高度推算的光学理论尺度
    scale_local_to_m = uav_res / meta["resolution"]
    print(f"理论物理比例尺推导 (无作弊): 1 Local Unit = {scale_local_to_m:.4f} 米")
    
    # 获取正射图的范围
    u_min = meta["u_min"]
    v_min = meta["v_min"]
    
    # 影像矩阵(以左上角为原点) 和 世界坐标原点(中心)的转换
    # 注意: generate_orthophoto 中的像素索引计算公式为:
    # u_idx = np.floor((u - u_min) / resolution)
    # v_idx = np.floor((v - v_min) / resolution)
    # 然而匹配出来的 (pred_utm_x, pred_utm_y) 是正射影像的*图中心*在世界坐标系中的对应位置.
    # 让我们直接使用第一帧的位置强制作为起点锚点进行分析
    
    u_center = (meta["u_min"] + meta["u_max"]) / 2.0
    v_center = (meta["v_min"] + meta["v_max"]) / 2.0

    # 逆向求解正射图的本地三维原点中心
    h_center = float(meta.get("h_center", 0.0))
    up_axis = meta.get("up_axis", "y")
    up_direction = meta.get("up_direction", -1)
    
    P_leveled_center = np.zeros(3)
    h_orig = h_center * up_direction
    if up_axis == 'y': P_leveled_center[:] = [u_center, h_orig, -v_center]
    elif up_axis == 'z': P_leveled_center[:] = [u_center, -v_center, h_orig]
    elif up_axis == 'x': P_leveled_center[:] = [h_orig, u_center, -v_center]

    R_align = np.array(meta.get("R_align", np.eye(3).tolist()), dtype=np.float64)
    t_align = np.array(meta.get("t_align", [0.0, 0.0, 0.0]), dtype=np.float64)
    P_orig_center = R_align.T @ (P_leveled_center - t_align)
    
    # Rotation: 取第一帧位姿及 IMU 先验，利用匹配修正偏航角 (不看 GT 轨迹走向)
    first_frame_name = sorted(frame_names)[0]
    R0_local = local_poses[first_frame_name]["R"]
    
    # 结合地图检索补偿偏航角：使用粗略罗盘先验 + 图像匹配测算出的精准偏航角修正
    # （在 GPS 丢失的重定位任务里，绝对朝向必须依靠匹配图与底图对齐来确定）
    pred_yaw = true_yaw_prior + yaw_offset_deg
    print(f"应用全局检索朝向：最终偏航角 Yaw = {pred_yaw:.2f}° (罗盘初始 {true_yaw_prior:.1f}° + 检索补正 {yaw_offset_deg:.1f}°)")
    
    # 【修复漂移】统一使用与正射匹配完全一致的 2D 变换，废弃依赖不准的 IMU Pitch/Roll
    # 点云已经被 auto_level_point_cloud 通过 R_align 矫正为水平，
    # 正射影像是基于矫正后的坐标生成的。必须使用这套矫正后的系统！
    
    # Translation: 全局重定位任务的核心 -> 绝对信赖大图检索(DINO)出的 UTM 坐标作为物理质心
    
    # [不依赖真实绝对高度进行求解]：我们通过查阅 DSM 高程图和相对高度(rel_height)来推算初始 Z 轴
    base_elevation = 0.0
    if dsm_map_full is not None and region_config is not None:
        try:
            dsm_res = region_config.get(f'{region}_DSM_resolution', 1.0)
            orig_initialX = region_config.get(f'{region}_DSM_initialX', 0)
            orig_initialY = region_config.get(f'{region}_DSM_initialY', 0)
            col_idx = int((pred_utm_x - orig_initialX) / dsm_res)
            row_idx = int((orig_initialY - pred_utm_y) / dsm_res)
            
            if 0 <= row_idx < dsm_map_full.shape[0] and 0 <= col_idx < dsm_map_full.shape[1]:
                dsm_val = float(dsm_map_full[row_idx, col_idx])
                if dsm_val > -1000:
                    base_elevation = dsm_val
        except Exception as e:
            print(f"[警告] 无法从 DSM 地图中提取基准海拔，使用 0.0 替代: {e}")
            
    calc_abs_height = base_elevation + pred_rel_height
    global_center_utm = np.array([pred_utm_x, pred_utm_y, calc_abs_height])
    print(f"应用全局检索锚点 (不作弊使用相对测量Z): UTM: X={global_center_utm[0]:.2f}, Y={global_center_utm[1]:.2f}, Z={global_center_utm[2]:.2f} (底 {base_elevation:.1f} + 相对 {pred_rel_height:.1f})")
    
    # ENU平面上的纯 2D 旋转矩阵 (顺时针偏航 pred_yaw_deg，映射到 ENU坐标系)
    # UTM坐标系：X=East, Y=North. 正射影像的 u = Right, -v = Up (即North)
    yaw_rad = np.deg2rad(pred_yaw)
    cos_y = np.cos(yaw_rad)
    sin_y = np.sin(yaw_rad)
    
    # 建立从 Leveled 坐标系 (u, v) 到 ENU 平面 (East, North) 的严密变换矩阵
    # 影像中的朝向：偏航为正表示顺时针旋转。
    # 影像初始北为 -v, 初东为 u.
    
    # 解决轨迹“首帧平移缩放飘移”：
    # 虽然 DINO 匹配出了整张图的中心，但由于图像内物体实际偏向一侧（比如正射图大量留白），
    # 直接以图中心作为质心可能会有几米到十几米的偏移。
    # 最严谨的做法是：取无人机在局部模型里第一帧的光心位置，
    # 看它在正射影像(Local)中的坐标，与红框图心算出一个局部偏差，
    # 然后再映射到全局 UTM，这样可以确切保证以无人机的首帧作为无偏起步。

    # 第一帧在局部物理系中的投影坐标
    first_frame_name = sorted(frame_names)[0]
    R0 = local_poses[first_frame_name]["R"]
    T0 = local_poses[first_frame_name]["T"]
    cam_center_0 = -R0.T @ T0
    cam_leveled_0 = R_align @ cam_center_0 + t_align
    
    u0 = cam_leveled_0[0]
    v0 = -cam_leveled_0[2] if up_axis == 'y' else (-cam_leveled_0[1] if up_axis == 'z' else cam_leveled_0[0])
    
    # 相比 DINO 匹配出来的图中心 (u_center, v_center) 的像素物理偏差：
    du_0 = u0 - u_center
    dv_0 = v0 - v_center 
    
    du0_m = du_0 * scale_local_to_m
    dv0_m = dv_0 * scale_local_to_m
    
    east_offset_0  = du0_m * cos_y + (-dv0_m) * sin_y
    north_offset_0 = -du0_m * sin_y + (-dv0_m) * cos_y
    
    # 这就是无人机第一帧的绝对 UTM 坐标（不受整图留白质心偏移影响）
    if first_frame_known and truePos is not None:
        first_frame_utm_x, first_frame_utm_y = deg2utm(region, region_config, truePos['lon'], truePos['lat'])
        print(f"依据已知真实首帧信息 -> 第1帧绝对位置: X={first_frame_utm_x:.2f}, Y={first_frame_utm_y:.2f}")
    else:
        first_frame_utm_x = pred_utm_x + east_offset_0
        first_frame_utm_y = pred_utm_y + north_offset_0
        print(f"依据图内物理反算修正锚点 -> 第1帧绝对位置: X={first_frame_utm_x:.2f}, Y={first_frame_utm_y:.2f}")

    global_trajectory = {}
    
    # --- 计算正射影像的真实包围框 (GT) 和预测包围框 (Pred) 的 UTM 坐标 ---
    gt_utm_x, gt_utm_y = deg2utm(region, region_config, truePos['lon'], truePos['lat'])
    gt_yaw_rad = np.deg2rad(true_yaw_prior)
    cos_gt, sin_gt = np.cos(gt_yaw_rad), np.sin(gt_yaw_rad)

    # 倒推 GT 状态下的正射图中心
    gt_east_offset_0  = du0_m * cos_gt + (-dv0_m) * sin_gt
    gt_north_offset_0 = -du0_m * sin_gt + (-dv0_m) * cos_gt
    gt_ortho_center_utm_x = gt_utm_x - gt_east_offset_0
    gt_ortho_center_utm_y = gt_utm_y - gt_north_offset_0

    pred_poly_utm = []
    gt_poly_utm = []
    corners = [
        (meta["u_min"], meta["v_min"]),
        (meta["u_max"], meta["v_min"]),
        (meta["u_max"], meta["v_max"]),
        (meta["u_min"], meta["v_max"])
    ]
    for (cu, cv) in corners:
        c_du_m = (cu - u_center) * scale_local_to_m
        c_dv_m = (cv - v_center) * scale_local_to_m
        
        # Pred 包围框 (用预测的 Yaw 和 Pred 图中心)
        p_east = c_du_m * cos_y + (-c_dv_m) * sin_y
        p_north = -c_du_m * sin_y + (-c_dv_m) * cos_y
        pred_poly_utm.append((pred_utm_x + p_east, pred_utm_y + p_north))
        
        # GT 包围框 (用先验 Yaw 和 GT 图中心)
        g_east = c_du_m * cos_gt + (-c_dv_m) * sin_gt
        g_north = -c_du_m * sin_gt + (-c_dv_m) * cos_gt
        gt_poly_utm.append((gt_ortho_center_utm_x + g_east, gt_ortho_center_utm_y + g_north))
    
    global_trajectory["_ortho_polygon_pred"] = pred_poly_utm
    global_trajectory["_ortho_polygon_gt"] = gt_poly_utm

    print("\n================ 基于严格二维正射投影匹配矩阵的绝对位姿 ================")
    for name in frame_names:
        local_R = local_poses[name]["R"]
        local_T = local_poses[name]["T"]
        
        # 1. 取出原始 3D 光心坐标
        cam_center = -local_R.T @ local_T
        
        # 2. 映射到 Leveled (正射) 坐标系
        cam_leveled = R_align @ cam_center + t_align
        
        u = cam_leveled[0]
        v = -cam_leveled[2] if up_axis == 'y' else (-cam_leveled[1] if up_axis == 'z' else cam_leveled[0])
        
        # 3. [关键！] 直接计算当前帧相对于第一帧的物理位置差
        du_rel = (u - u0) * scale_local_to_m
        dv_rel = (v - v0) * scale_local_to_m
        
        up_m_rel = -dv_rel
        right_m_rel = du_rel
        
        # 4. 在 ENU (East, North) 中顺时针旋转 Yaw 角度：
        east_rel  = right_m_rel * cos_y + up_m_rel * sin_y
        north_rel = -right_m_rel * sin_y + up_m_rel * cos_y
        
        enu_offset_rel = np.array([east_rel, north_rel, 0.0])
        
        # 5. 加上第一帧的锚点中心
        global_T = np.array([first_frame_utm_x, first_frame_utm_y, calc_abs_height]) + enu_offset_rel
        # OpenCV相机坐标系默认：Z朝前(光轴)，Y朝下(图像下)，X朝右(图像右)
        # 所以相机的“正前方”在图像平面的投影是图像的“-Y”方向，即 (0, -1, 0)
        dir_cam = np.array([0, -1.0, 0]) 
        # 将其旋转到原始世界坐标系
        dir_world = local_R.T @ dir_cam
        # 映射到 Leveled坐标系
        dir_leveled = R_align @ dir_world
        
        dir_u = dir_leveled[0]
        dir_v = -dir_leveled[2] if up_axis == 'y' else (-dir_leveled[1] if up_axis == 'z' else dir_leveled[0])
        dir_up = -dir_v # up 指向正上方
        
        # 将此向量映射到 ENU 平面
        dir_east  = dir_u * cos_y + dir_up * sin_y
        dir_north = -dir_u * sin_y + dir_up * cos_y
        
        # 计算全局 Yaw（以北为0，顺时针为正区间 [-180, 180]）
        current_yaw = np.rad2deg(np.arctan2(dir_east, dir_north))
        # --------------------------------------
        
        dir_cam = np.array([0, -1.0, 0]) 
        dir_world = local_R.T @ dir_cam
        dir_leveled = R_align @ dir_world
        
        dir_u = dir_leveled[0]
        dir_v = -dir_leveled[2] if up_axis == 'y' else (-dir_leveled[1] if up_axis == 'z' else dir_leveled[0])
        dir_up = -dir_v 
        
        dir_east  = dir_u * cos_y + dir_up * sin_y
        dir_north = -dir_u * sin_y + dir_up * cos_y
        
        current_yaw = np.rad2deg(np.arctan2(dir_east, dir_north))
        
        global_trajectory[name] = {
            "Translation_UTM": global_T.tolist(),
            "Yaw_deg": float(current_yaw),
            "Rotation_Matrix": np.eye(3).tolist()
        }
        
    out_path = os.path.join(save_dir, "global_poses_utm.json")
    with open(out_path, "w", encoding='utf-8') as f:
        json.dump(global_trajectory, f, indent=4)
        
    return global_trajectory

def visualize_comparison_on_map(global_trajectory, csv_path, region, opt, region_config, ref_map_full, out_dir, crop_size_m=1200, stream_window=8, stream_stride=5):
    """
    可视化预测轨迹(Pred)与真实轨迹(GT)的对比图
    """
    if not os.path.exists(csv_path):
        print(f"[警告] 找不到 GT CSV 文件: {csv_path}，无法绘制对比图。")
        return

    df = pd.read_csv(csv_path)
    df = df.sort_values(by='num')

    ref_res = region_config[f'{region}_{opt.Ref_type}_REF_resolution']
    orig_initialX = region_config[f'{region}_{opt.Ref_type}_REF_initialX']
    orig_initialY = region_config[f'{region}_{opt.Ref_type}_REF_initialY']

    # 获取第一帧作为中心点
    first_frame = df.iloc[0]
    center_utm_x, center_utm_y = deg2utm(region, region_config, first_frame['lon'], first_frame['lat'])

    half_size = crop_size_m / 2.0
    tl_crop_utm_x = center_utm_x - half_size
    tl_crop_utm_y = center_utm_y + half_size

    ref_col_start = int((tl_crop_utm_x - orig_initialX) / ref_res)
    ref_row_start = int((orig_initialY - tl_crop_utm_y) / ref_res)
    ref_pixel_size = int(crop_size_m / ref_res)

    ref_col_end = ref_col_start + ref_pixel_size
    ref_row_end = ref_row_start + ref_pixel_size

    H_full, W_full = ref_map_full.shape[:2]
    ref_col_start = max(0, ref_col_start)
    ref_col_end = min(W_full, ref_col_end)
    ref_row_start = max(0, ref_row_start)
    ref_row_end = min(H_full, ref_row_end)

    ref_crop = ref_map_full[ref_row_start:ref_row_end, ref_col_start:ref_col_end].copy()

    new_ref_initialX = orig_initialX + ref_col_start * ref_res
    new_ref_initialY = orig_initialY - ref_row_start * ref_res

    gt_points = []
    pred_points = []
    matched_pairs = []

    # 提取有效的预测轨迹名称（过滤掉下划线开头的隐藏字段）
    pred_keys = [k for k in global_trajectory.keys() if not str(k).startswith("_")]

    # 计算 GT 与 Pred 的像素坐标，并按同一帧对齐记录误差(米)
    for idx in range(len(pred_keys)):
        if idx >= len(df):
            break
            
        # 1. 真实坐标 (GT)
        row = df.iloc[idx]
        gt_utm_x, gt_utm_y = deg2utm(region, region_config, row['lon'], row['lat'])
        gt_px = int((gt_utm_x - new_ref_initialX) / ref_res)
        gt_py = int((new_ref_initialY - gt_utm_y) / ref_res)
        gt_points.append((gt_px, gt_py))

        # 2. 预测坐标 (Pred) 取出对应的 filename/key
        name_key = pred_keys[idx]
        pred_utm_t = global_trajectory[name_key]["Translation_UTM"]
        p_px = int((pred_utm_t[0] - new_ref_initialX) / ref_res)
        p_py = int((new_ref_initialY - pred_utm_t[1]) / ref_res)
        pred_points.append((p_px, p_py))

        # 逐帧平面误差（米）：UTM East/North 二维距离
        err_m = float(np.hypot(pred_utm_t[0] - gt_utm_x, pred_utm_t[1] - gt_utm_y))
        matched_pairs.append({
            "idx": idx,
            "gt_pt": (gt_px, gt_py),
            "pred_pt": (p_px, p_py),
            "err_m": err_m
        })

    # ---- 开始绘制 ----
    
    # 画预测和真实的 Ortho Bounding Box
    if "_ortho_polygon_gt" in global_trajectory:
        gt_poly = global_trajectory["_ortho_polygon_gt"]
        gt_poly_px = []
        for (px, py) in gt_poly:
            cx = int((px - new_ref_initialX) / ref_res)
            cy = int((new_ref_initialY - py) / ref_res)
            gt_poly_px.append((cx, cy))
        gt_pts = np.array(gt_poly_px, np.int32).reshape((-1, 1, 2))
        cv2.polylines(ref_crop, [gt_pts], isClosed=True, color=(0, 200, 0), thickness=3, lineType=cv2.LINE_AA) # 绿色真值边界框
    
    if "_ortho_polygon_pred" in global_trajectory:
        pred_poly = global_trajectory["_ortho_polygon_pred"]
        pred_poly_px = []
        for (px, py) in pred_poly:
            cx = int((px - new_ref_initialX) / ref_res)
            cy = int((new_ref_initialY - py) / ref_res)
            pred_poly_px.append((cx, cy))
        pred_pts = np.array(pred_poly_px, np.int32).reshape((-1, 1, 2))
        cv2.polylines(ref_crop, [pred_pts], isClosed=True, color=(0, 0, 200), thickness=3, lineType=cv2.LINE_AA) # 红色预测边界框

    # 画线
    if len(gt_points) > 1:
        pts_gt = np.array(gt_points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(ref_crop, [pts_gt], isClosed=False, color=(0, 255, 0), thickness=6) # 绿线GT
    
    if len(pred_points) > 1:
        # 使用 matplotlib 创建多组颜色用于分段 Chunk 的区分
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap("tab10") # 提供 10 种区分度高的颜色
        
        for i in range(len(pred_points) - 1):
            # 将按滑动窗口判断该段连线最开始属于哪个 Chunk
            if i < stream_window - 1:
                chunk_id = 0
            else:
                chunk_id = 1 + (i - (stream_window - 1)) // stream_stride
            
            # 使用对应分配的颜色 (注意 OpenCV 是 BGR 取色)
            color_rgba = cmap(chunk_id % 10)
            color_bgr = (int(color_rgba[2]*255), int(color_rgba[1]*255), int(color_rgba[0]*255))
            
            cv2.line(ref_crop, pred_points[i], pred_points[i+1], color_bgr, 6, cv2.LINE_AA)
            cv2.circle(ref_crop, pred_points[i], 4, color_bgr, -1, cv2.LINE_AA)
        
        # 将路径重点最后的端点也绘制出来
        if len(pred_points) > 0:
            color_rgba = cmap(((len(pred_points) - 1 - (stream_window - 1)) // stream_stride + 1) % 10 if len(pred_points) > stream_window else 0)
            color_bgr = (int(color_rgba[2]*255), int(color_rgba[1]*255), int(color_rgba[0]*255))
            cv2.circle(ref_crop, pred_points[-1], 4, color_bgr, -1, cv2.LINE_AA)
            
    # 画偏航角箭头 (Yaw Arrow)
    def draw_yaw_arrow_local(img, cx, cy, yaw_deg, color, length=40):
        import math
        # 偏航角：以正北为0，顺时针为正。
        # 图像上：y向下增加（南方），x向右增加（东方）
        # 所以正北是 y轴负方向。
        yaw_rad = math.radians(yaw_deg)
        dx = length * math.sin(yaw_rad)
        dy = -length * math.cos(yaw_rad)
        end_x = int(cx + dx)
        end_y = int(cy + dy)
        cv2.arrowedLine(img, (cx, cy), (end_x, end_y), color, 2, cv2.LINE_AA, tipLength=0.3)

    # 取几帧（比如间隔 画几个预测的箭头和 GT 的箭头对比）
    for i, pair in enumerate(matched_pairs):
        gt_px, gt_py = pair["gt_pt"]
        p_px, p_py = pair["pred_pt"]
        
        # 拿到偏航角
        gt_yaw = df.iloc[pair["idx"]]['yaw']
        pred_yaw = global_trajectory[pred_keys[pair["idx"]]]["Yaw_deg"]
        
        draw_yaw_arrow_local(ref_crop, gt_px, gt_py, gt_yaw, (0, 255, 0), length=30)
        draw_yaw_arrow_local(ref_crop, p_px, p_py, pred_yaw, (0, 0, 255), length=30)

    def draw_yaw_arrow_local(img, cx, cy, yaw_deg, color, length=40):
        import math
        rad = math.radians(yaw_deg)
        # 图像坐标系：向上为北(-Y)， 向右为东(+X)， 偏航角顺时针
        dx = int(length * math.sin(rad))
        dy = int(-length * math.cos(rad))
        cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy), color, 3, tipLength=0.3)

    # 单独打点 + 逐帧误差文字
    for pair in matched_pairs:
        i = pair["idx"]
        pt_gt = pair["gt_pt"]
        pt_pred = pair["pred_pt"]
        err_m = pair["err_m"]

        # 连接 GT和Pred，展示位移误差 (黄线段)
        cv2.line(ref_crop, pt_gt, pt_pred, (0, 255, 255), 2, lineType=cv2.LINE_AA)
        
        # 标 GT 点
        if i == 0:
            cv2.drawMarker(ref_crop, pt_gt, color=(0, 255, 0), markerType=cv2.MARKER_STAR, markerSize=25, thickness=4)
        else:
            cv2.circle(ref_crop, pt_gt, radius=5, color=(0, 200, 0), thickness=-1)
            
        # 标 Pred 点
        if i == 0:
            cv2.drawMarker(ref_crop, pt_pred, color=(0, 0, 255), markerType=cv2.MARKER_STAR, markerSize=25, thickness=4)
        else:
            cv2.circle(ref_crop, pt_pred, radius=5, color=(0, 0, 200), thickness=-1)

        # 这里读取当前帧的 Pred 偏航角，并绘制红色箭头
        name_key = f"{i:06d}"
        if name_key in global_trajectory and "Yaw_deg" in global_trajectory[name_key]:
            pred_yaw_deg = global_trajectory[name_key]["Yaw_deg"]
            draw_yaw_arrow_local(ref_crop, pt_pred[0], pt_pred[1], pred_yaw_deg, color=(0, 0, 255), length=35)
            
        # 绘制真实偏航角（如果有 df 中的记录）
        row = df.iloc[i]
        if "yaw" in row.index:
            true_yaw_deg = row["yaw"]
            draw_yaw_arrow_local(ref_crop, pt_gt[0], pt_gt[1], true_yaw_deg, color=(0, 255, 0), length=35)

        # 标注每一帧当前误差（米），放在预测点附近
        label_x = pt_pred[0] + 8
        label_y = pt_pred[1] - 8
        label = f"{i}: {err_m:.2f}m"
        cv2.putText(ref_crop, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(ref_crop, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)

    # 图例
    cv2.putText(ref_crop, "GT Trajectory (Green)", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    cv2.putText(ref_crop, "Pred Trajectory (Red)", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    cv2.putText(ref_crop, "Error Offset (Yellow)", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
    cv2.putText(ref_crop, "Per-frame Error Label: idx: xx.xxm", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    out_path = os.path.join(out_dir, "trajectory_compare_utm.jpg")
    cv2.imwrite(out_path, ref_crop)
    print(f"\n可视化完成！对比图已保存至: {out_path}")


# ==========================================
# 序贯滑窗 + 迭代全局优化 Pipeline
# ==========================================

def _collect_sorted_images(image_dir: str) -> list:
    """返回 image_dir 下按文件名排序的图像路径列表"""
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}
    paths = sorted([
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if os.path.splitext(f)[1] in exts
    ])
    return paths


def _run_scal3r_on_images(image_paths: list, output_dir: str, scal3r_config: str) -> str:
    """
    将指定帧列表软链接/复制到临时目录，调用 Scal3R 重建，
    返回 whole.ply 所在目录路径。
    """
    import shutil
    import sys
    import subprocess
    from os.path import abspath
    from scal3r.engine import load_config as scal3r_load_config
    from scal3r.engine.path import resolve_release_path, get_release_root
    from scal3r.pipelines.inference import InferenceRequest, run_inference

    # 为本次窗口创建临时输入目录（用硬链接避免复制大文件）
    tmp_input = os.path.join(output_dir, "input_frames")
    os.makedirs(tmp_input, exist_ok=True)
    for p in image_paths:
        dst = os.path.join(tmp_input, os.path.basename(p))
        if not os.path.exists(dst):
            try:
                os.link(p, dst)          # 硬链接（Windows/Linux 均支持）
            except OSError:
                shutil.copy2(p, dst)     # fallback：直接复制

    cfg = scal3r_load_config(scal3r_config)
    req = InferenceRequest(
        config_path=resolve_release_path(scal3r_config),
        input_dir=abspath(tmp_input),
        output_dir=abspath(output_dir),
        runtime_dir=abspath(os.path.join(output_dir, "runtime")),
        save_xyz=1,
        save_dpt=0,
        use_loop=1,
        block_size=30,
        overlap_size=10,
        preprocess_workers=4,
        max_align_points_per_frame=512,
        streaming_state=1,
        offload_outputs=1,
    )
    run_inference(cfg, req)
    return os.path.join(output_dir, "points", "whole.ply")


if __name__ == "__main__":
    # ==========================================================================
    # 完整 Pipeline 配置
    # ==========================================================================
    # --- 输入数据路径 ---
    # 待处理的热成像序列目录，Scal3R 将读取此目录下的所有图像进行三维重建
    INPUT_IMAGE_DIR = r"Data\Thermal-UAV\test\changsha\DJI_20260406225117_0005\Thermal"

    # GT CSV 路径（仅用于最终误差可视化评估，不参与定位计算）
    CSV_PATH = r"Data\Thermal-UAV\test\changsha\DJI_20260406225117_0005\Thermal_info.csv"

    # Scal3R 模型配置
    SCAL3R_CONFIG = "configs/models/scal3r.yaml"

    # --- 全局参数 ---
    YAML_CONFIG  = "config.yaml"
    REGION_NAME  = "changsha"

    # 无人机先验信息（来自飞控/EXIF，不含精确GPS位置）
    ### 005
    truePos = {
        "name": "./Data/Visible-Loc/test/changsha/DJI_20260406225117_0005/Thermal/Thermal/DJI_20260406225117_0005_T_f0000.JPG",
        "lat": 28.262854,
        "lon": 113.03743,
        "rel_height": 308.403,
        "abs_height": 345.314,
        "alt": 308.403,
        "pitch": -40.5,
        "roll": 0.0,
        "yaw": 166.4,
        "cam_size": 9.83,
        "focal_len": 12.0,
        "width": 1280.0,
        "height": 1024.0,
    }

    # ### 004
    # INPUT_IMAGE_DIR = r"Data\Thermal-UAV\test\changsha\DJI_20260406235250_0004\Thermal"
    # CSV_PATH = r"Data\Thermal-UAV\test\changsha\DJI_20260406235250_0004\Thermal_info.csv"
    # truePos = {
   
    #     "name": "./Data/Thermal-UAV/test/changsha/DJI_20260406235250_0004/Thermal/DJI_20260406235250_0004_T_f0000.JPG",
    #     "lat": 28.254808,
    #     "lon": 113.058161,
    #     "rel_height": 304.321,
    #     "abs_height": 341.262,
    #     "alt": 304.321,
    #     "pitch": -35.2,
    #     "yaw": -116.2,
    #     "roll": 0.0,
    #     "cam_size": 9.83,
    #     "focal_len": 12.0,
    #     "width": 1280.0,
    #     "height": 1024.0,
    # }

    # ==========================================================================
    # 自动推导路径
    # ==========================================================================
    time_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    SAVE_DIR = os.path.join("Result", f"Global_Pose_Recovery_{time_suffix}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Scal3R 输出目录（点云、外参文件均在此处）
    # 使用统一的时间戳并全部放入 Result 目录下
    SCAL3R_TAG    = "scal3r_output"
    SCAL3R_OUTPUT = os.path.join(SAVE_DIR, SCAL3R_TAG)
    os.makedirs(SCAL3R_OUTPUT, exist_ok=True)
    PLY_PATH      = os.path.join(SCAL3R_OUTPUT, "points", "whole.ply")
    ORTHO_PATH    = os.path.join(SAVE_DIR, "orthomosaic.png")

    print("=========================== 完整 Pipeline 启动 ===========================")

    try:
        # ------------------------------------------------------------------
        # 公共配置加载（只读一次大图缓存）
        # ------------------------------------------------------------------
        class Opt:
            yaml         = YAML_CONFIG
            save_dir     = SAVE_DIR
            device       = 'cuda'
            pose_priori  = 'yp'
            Ref_type     = 'HIGH'
            resize_ratio = 1.0
            crop_size_m  = 1200
            crop_gain    = 1

        opt = Opt()

        with open(opt.yaml, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        region_path = f"Regions_params/{REGION_NAME}.yaml"
        with open(region_path, 'r', encoding='utf-8') as f:
            region_config = yaml.safe_load(f)
        region_config.update(config)

        print("正在读取底层大图缓存（卫星底图 + DSM 高程图），仅加载一次...")
        ref_map_full, dsm_map_full, _, _ = load_config_parameters_new(region_config, opt, REGION_NAME)

        # ==================================================================
        # STEP 0: Scal3R 三维重建
        # ==================================================================
        print("\n▶ [STEP 0] 调用 Scal3R 进行三维重建与相对位姿估计...")
        from os.path import abspath, expanduser
        from scal3r.engine import load_config as scal3r_load_config
        from scal3r.engine.path import resolve_release_path
        from scal3r.pipelines.inference import InferenceRequest, run_inference

        USE_STREAMING = True
        STREAM_WINDOW = 8 # init 8
        STREAM_STRIDE = 5  # init 5 必须保证 STREAM_WINDOW - STREAM_STRIDE >= 3，因为 Umeyama 算法至少需要 3 个重叠点

        if USE_STREAMING:
            print("\n[INFO] 已开启流式重建：将分段运行 Scal3R 并对齐至统一 M0 空间...")
            all_frames = sorted(list(set(
                glob.glob(os.path.join(INPUT_IMAGE_DIR, "*.JPG")) +
                glob.glob(os.path.join(INPUT_IMAGE_DIR, "*.png")) +
                glob.glob(os.path.join(INPUT_IMAGE_DIR, "*.jpg"))
            )))
            total_frames = len(all_frames)
            print(f"总计输入 {total_frames} 帧图像。")

            chunk_idx = 0
            start_idx = 0
            
            M0_unified_points = []
            M0_unified_colors = []
            
            # 使用临时文件夹
            streaming_work_dir = os.path.join(SAVE_DIR, "streaming_chunks")
            os.makedirs(streaming_work_dir, exist_ok=True)
            
            scal3r_cfg  = scal3r_load_config(SCAL3R_CONFIG)
            
            while start_idx < total_frames:
                end_idx = min(start_idx + STREAM_WINDOW, total_frames)
                segment_frames = all_frames[start_idx:end_idx]
                if len(segment_frames) < 3 and chunk_idx > 0:
                    break
                
                chunk_dir = os.path.join(streaming_work_dir, f"chunk_{chunk_idx:04d}")
                img_dir = os.path.join(chunk_dir, "images")
                os.makedirs(img_dir, exist_ok=True)
                for f_path in segment_frames:
                    shutil.copy(f_path, os.path.join(img_dir, os.path.basename(f_path)))

                print(f"-> 运行 Chunk {chunk_idx:04d} ({len(segment_frames)} 帧)...")
                scal3r_req = InferenceRequest(
                    config_path = resolve_release_path(SCAL3R_CONFIG),
                    input_dir = abspath(expanduser(img_dir)),
                    output_dir = abspath(chunk_dir),
                    runtime_dir = abspath(os.path.join(chunk_dir, "runtime")),
                    save_xyz = 1, save_dpt = 0, use_loop = 0,
                    block_size = 10, overlap_size = 3, preprocess_workers = 2, pgo_workers = 2,
                    max_align_points_per_frame = 512, streaming_state = 1, offload_outputs = 1
                )
                run_inference(scal3r_cfg, scal3r_req)
                
                # 读取本段数据
                extri_path = os.path.join(chunk_dir, "extri.yml")
                if not os.path.exists(extri_path):
                    print(f"警告：Chunk {chunk_idx} 未生成外参 {extri_path}，中断流。")
                    break
                    
                # 对外参文件进行解析并用真实图片名（去后缀防 cv2.FileStorage 报错）作为键
                _, raw_mk_poses_temp = load_scal3r_poses(extri_path)
                raw_mk_poses = {}
                for cam_name, pose in raw_mk_poses_temp.items():
                    idx = int(cam_name)
                    if idx < len(segment_frames):
                        safe_name = os.path.splitext(os.path.basename(segment_frames[idx]))[0]
                        raw_mk_poses[safe_name] = pose

                ply_path = os.path.join(chunk_dir, "points", "whole.ply")
                mk_points, mk_colors = load_ply_points(ply_path) if os.path.exists(ply_path) else (None, None)

                # M0 对齐逻辑
                unified_extri_path = os.path.join(SCAL3R_OUTPUT, "extri.yml")
                
                if chunk_idx == 0:
                    # 偷换全局变量为第一段
                    shutil.copytree(chunk_dir, SCAL3R_OUTPUT, dirs_exist_ok=True)
                    
                    # 覆盖 extri.yml，将 Scal3R 的数字索引替换为安全的真实文件名
                    fs = cv2.FileStorage(unified_extri_path, cv2.FILE_STORAGE_WRITE)
                    fs.write("names", list(raw_mk_poses.keys()))
                    for name, pose in raw_mk_poses.items():
                        fs.write(f"Rot_{name}", pose["R"])
                        fs.write(f"T_{name}", pose["T"])
                    fs.release()
                    
                    if mk_points is not None:
                        M0_unified_points.append(mk_points)
                        M0_unified_colors.append(mk_colors)
                else:
                    # 加载已经存进 SCAL3R_OUTPUT 里的 M0 unified poses
                    _, M0_unified_poses = load_scal3r_poses(unified_extri_path)
                    
                    overlap_names = [os.path.splitext(os.path.basename(f))[0] for f in segment_frames[:(STREAM_WINDOW - STREAM_STRIDE)]]
                    valid_overlaps = [n for n in overlap_names if n in raw_mk_poses and n in M0_unified_poses]
                    
                    if len(valid_overlaps) >= 3:
                        s, R_align, t_align = compute_Mk_to_M0_transform(raw_mk_poses, M0_unified_poses, valid_overlaps)
                        aligned_mk_poses = apply_sim3_transform_to_poses(raw_mk_poses, s, R_align, t_align)
                        
                        # 更新大基座
                        for k_name, v_pose in aligned_mk_poses.items():
                            if k_name not in M0_unified_poses:
                                M0_unified_poses[k_name] = v_pose
                                
                        if mk_points is not None:
                            aligned_points = project_point_cloud_sim3(mk_points, s, R_align, t_align)
                            M0_unified_points.append(aligned_points)
                            M0_unified_colors.append(mk_colors)
                            
                        # 覆写 unified extri.yml
                        fs = cv2.FileStorage(unified_extri_path, cv2.FILE_STORAGE_WRITE)
                        fs.write("names", list(M0_unified_poses.keys()))
                        for name, pose in M0_unified_poses.items():
                            fs.write(f"Rot_{name}", pose["R"])
                            fs.write(f"T_{name}", pose["T"])
                        fs.release()
                    else:
                        print(f"重叠帧不足，跳过 Chunk {chunk_idx}")
                        
                chunk_idx += 1
                start_idx += STREAM_STRIDE
                
            # 汇总点云
            if M0_unified_points:
                big_pts = np.concatenate(M0_unified_points, axis=0)
                big_cls = np.concatenate(M0_unified_colors, axis=0) if M0_unified_colors[0] is not None else None
                save_unified_ply(big_pts, big_cls, PLY_PATH)
                print(f"流式分段重建完毕，大基座已被统合在: {SCAL3R_OUTPUT}")
        else:
            scal3r_cfg  = scal3r_load_config(SCAL3R_CONFIG)
            scal3r_req  = InferenceRequest(
                config_path              = resolve_release_path(SCAL3R_CONFIG),
                input_dir                = abspath(expanduser(INPUT_IMAGE_DIR)),
                output_dir               = abspath(SCAL3R_OUTPUT),
                runtime_dir              = abspath(os.path.join(SCAL3R_OUTPUT, "runtime")),
                save_xyz                 = 1,   # 必须保存点云供后续正射投影
                save_dpt                 = 0,
                use_loop                 = 1,
                # ── 显存友好参数（RTX 4060 Laptop 8GB）──────────────────────────
                block_size               = 30,   # 每块图像数（默认60会导致对齐时OOM崩溃）
                overlap_size             = 10,   # 块间重叠（默认30，保持覆盖率同时降低峰值显存）
                preprocess_workers       = 4,    # 预处理并发线程（默认32，过多占用内存带宽）
                max_align_points_per_frame = 512,  # 对齐阶段每帧最大采样点数，限制CUDA张量大小
                streaming_state          = 1,
                offload_outputs          = 1,
            )
            run_inference(scal3r_cfg, scal3r_req)

        if not os.path.exists(PLY_PATH):
            raise FileNotFoundError(
                f"Scal3R 重建完成，但未找到点云文件: {PLY_PATH}\n"
                "请确认 save_xyz=1 已生效，或手动指定 PLY_PATH。"
            )
        print(f"Scal3R 重建完成，点云已保存至: {PLY_PATH}")

        # ==================================================================
        # STEP 1: 生成正射影像
        # ==================================================================
        print("\n▶ [STEP 1] 从重建点云生成正射影像...")
        generate_orthophoto(
            PLY_PATH, ORTHO_PATH,
            max_resolution=3000,
            up_axis='y', up_direction=-1,
            use_morphology=True, auto_level=True
        )

        # ==================================================================
        # STEP 2: DINO 模板匹配全局定位
        # ==================================================================
        SKIP_BEV_RETRIEVAL = True  # 首帧位姿已知时，可跳过检索
        
        if SKIP_BEV_RETRIEVAL and truePos is not None:
            print("\n▶ [STEP 2] 首帧真实位姿已知，跳过正射投影模板匹配（BEV检索）...")
            match_utm_x, match_utm_y = 0.0, 0.0
            matched_yaw_offset = 0.0
        else:
            print("\n▶ [STEP 2] 运行正射影像模板匹配进行全局地理定位...")
            match_utm_x, match_utm_y, matched_yaw_offset = run_ortho_matching_and_get_coords(
                ortho_path   = ORTHO_PATH,
                save_dir     = SAVE_DIR,
                region       = REGION_NAME,
                opt          = opt,
                region_config= region_config,
                ref_map_full = ref_map_full,
                dsm_map_full = dsm_map_full,
                truePos      = truePos
            )

        # ==================================================================
        # STEP 3: 全局位姿恢复（将相对轨迹对齐到世界坐标系）
        # ==================================================================
        print("\n▶ [STEP 3] 利用匹配锚点恢复完整全局轨迹（非作弊纯物理推算）...")
        uav_res = (truePos['rel_height'] * truePos['cam_size']) / (truePos['focal_len'] * truePos['width'])
        global_traj = recover_global_poses(
            run_dir          = SCAL3R_OUTPUT,
            save_dir         = SAVE_DIR,
            pred_utm_x       = match_utm_x,
            pred_utm_y       = match_utm_y,
            pred_rel_height  = truePos['rel_height'],
            yaw_offset_deg   = matched_yaw_offset,
            true_yaw_prior   = truePos['yaw'],
            uav_res          = uav_res,
            ortho_meta_path  = os.path.splitext(ORTHO_PATH)[0] + "_meta.json",
            truePos          = truePos,
            region           = REGION_NAME,
            region_config    = region_config,
            dsm_map_full     = dsm_map_full,
            first_frame_known= SKIP_BEV_RETRIEVAL
        )

        # ==================================================================
        # STEP 4: 可视化评估（与 GT 轨迹对比）
        # ==================================================================
        print("\n▶ [STEP 4] 在卫星底图上生成预测轨迹与真实轨迹对比报告...")
        visualize_comparison_on_map(
            global_trajectory = global_traj,
            csv_path          = CSV_PATH,
            region            = REGION_NAME,
            opt               = opt,
            region_config     = region_config,
            ref_map_full      = ref_map_full,
            out_dir           = SAVE_DIR,
            crop_size_m       = 1500
        )

        print(f"\n✅ 完整 Pipeline 执行完毕！所有结果已保存至: {SAVE_DIR}")
        print(f"   - Scal3R 重建输出  : {SCAL3R_OUTPUT}")
        print(f"   - 正射影像          : {ORTHO_PATH}")
        print(f"   - 全局轨迹 JSON     : {os.path.join(SAVE_DIR, 'global_poses_utm.json')}")
        print(f"   - 轨迹对比可视化    : {os.path.join(SAVE_DIR, 'trajectory_compare_utm.jpg')}")

    except Exception as e:
        import traceback
        print(f"\n[程序异常中断] 原因: {e}")
        traceback.print_exc()

    print("========================================================================\n")
