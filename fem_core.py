"""
有限元核心模块
提供8节点六面体单元的形函数、高斯积分、雅可比变换、
单元矩阵组装和SUPG稳定化
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def shape_funcs_3d(r, s, t):
    """
    8节点六面体单元形函数及其导数 (自然坐标 r,s,t ∈ [-1,1])

    节点编号顺序:
      0: (-1,-1,-1)  1: (+1,-1,-1)  2: (+1,+1,-1)  3: (-1,+1,-1)
      4: (-1,-1,+1)  5: (+1,-1,+1)  6: (+1,+1,+1)  7: (-1,+1,+1)

    Returns:
        N: (8,) 形函数值
        dN_dr, dN_ds, dN_dt: (8,) 形函数对自然坐标的导数
    """
    N = np.array([
        (1 - r) * (1 - s) * (1 - t) / 8,
        (1 + r) * (1 - s) * (1 - t) / 8,
        (1 + r) * (1 + s) * (1 - t) / 8,
        (1 - r) * (1 + s) * (1 - t) / 8,
        (1 - r) * (1 - s) * (1 + t) / 8,
        (1 + r) * (1 - s) * (1 + t) / 8,
        (1 + r) * (1 + s) * (1 + t) / 8,
        (1 - r) * (1 + s) * (1 + t) / 8,
    ])

    dN_dr = np.array([
        -(1 - s) * (1 - t) / 8,  (1 - s) * (1 - t) / 8,
         (1 + s) * (1 - t) / 8, -(1 + s) * (1 - t) / 8,
        -(1 - s) * (1 + t) / 8,  (1 - s) * (1 + t) / 8,
         (1 + s) * (1 + t) / 8, -(1 + s) * (1 + t) / 8,
    ])

    dN_ds = np.array([
        -(1 - r) * (1 - t) / 8, -(1 + r) * (1 - t) / 8,
         (1 + r) * (1 - t) / 8,  (1 - r) * (1 - t) / 8,
        -(1 - r) * (1 + t) / 8, -(1 + r) * (1 + t) / 8,
         (1 + r) * (1 + t) / 8,  (1 - r) * (1 + t) / 8,
    ])

    dN_dt = np.array([
        -(1 - r) * (1 - s) / 8, -(1 + r) * (1 - s) / 8,
        -(1 + r) * (1 + s) / 8, -(1 - r) * (1 + s) / 8,
         (1 - r) * (1 - s) / 8,  (1 + r) * (1 - s) / 8,
         (1 + r) * (1 + s) / 8,  (1 - r) * (1 + s) / 8,
    ])

    return N, dN_dr, dN_ds, dN_dt


def jacobian_3d(coord, dN_dr, dN_ds, dN_dt):
    """
    计算雅可比矩阵及其行列式、逆矩阵

    Args:
        coord: (8, 3) 节点物理坐标
        dN_dr, dN_ds, dN_dt: (8,) 形函数导数

    Returns:
        J: (3, 3) 雅可比矩阵
        detJ: float 雅可比行列式
        invJ: (3, 3) 雅可比逆矩阵
    """
    J = np.zeros((3, 3))
    for a in range(8):
        J[0, 0] += dN_dr[a] * coord[a, 0]
        J[0, 1] += dN_dr[a] * coord[a, 1]
        J[0, 2] += dN_dr[a] * coord[a, 2]
        J[1, 0] += dN_ds[a] * coord[a, 0]
        J[1, 1] += dN_ds[a] * coord[a, 1]
        J[1, 2] += dN_ds[a] * coord[a, 2]
        J[2, 0] += dN_dt[a] * coord[a, 0]
        J[2, 1] += dN_dt[a] * coord[a, 1]
        J[2, 2] += dN_dt[a] * coord[a, 2]

    detJ = np.linalg.det(J)
    invJ = np.linalg.inv(J)
    return J, detJ, invJ


def compute_element_diffusion(coord, kappa, gp_pts, gp_w):
    """
    计算单元扩散矩阵 (8x8)

    K_e_ab = ∫ κ ∇N_a · ∇N_b dΩ

    Args:
        coord: (8, 3) 节点坐标
        kappa: 扩散系数 (标量或各向同性)
        gp_pts: 高斯积分点列表 [(r,s,t), ...]
        gp_w: 高斯权重列表 [(w1,w2,w3), ...]

    Returns:
        K_e: (8, 8) 单元扩散矩阵
    """
    K_e = np.zeros((8, 8))

    for (r, s, t), (wr, ws, wt) in zip(gp_pts, gp_w):
        N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
        J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

        dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
        dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
        dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

        w = wr * ws * wt * detJ
        for a in range(8):
            for b in range(8):
                K_e[a, b] += kappa * (
                    dN_dx[a] * dN_dx[b] +
                    dN_dy[a] * dN_dy[b] +
                    dN_dz[a] * dN_dz[b]
                ) * w

    return K_e


def compute_element_convection(coord, rho, cp, vel, gp_pts, gp_w, use_supg=False, kappa_eff=0.0):
    """
    计算单元对流矩阵 (8x8)
    可选SUPG稳定化

    标准 Galerkin: C_e_ab = ∫ ρ c_p N_a (v·∇N_b) dΩ
    SUPG修正:   C_e_ab += ∫ τ_SUPG (v·∇N_a) (v·∇N_b) dΩ

    Args:
        coord: (8, 3) 节点坐标
        rho: 密度 [kg/m³]
        cp: 比热 [J/(kg·K)]
        vel: (3,) 速度向量 [m/s]
        gp_pts: 高斯积分点列表
        gp_w: 高斯权重列表
        use_supg: 是否启用SUPG稳定化
        kappa_eff: 有效导热系数, 用于计算Peclet数和tau

    Returns:
        C_e: (8, 8) 单元对流矩阵
    """
    C_e = np.zeros((8, 8))

    for (r, s, t), (wr, ws, wt) in zip(gp_pts, gp_w):
        N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
        J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

        dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
        dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
        dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

        w = wr * ws * wt * detJ

        v_grad_N = vel[0] * dN_dx + vel[1] * dN_dy + vel[2] * dN_dz

        for a in range(8):
            for b in range(8):
                C_e[a, b] += rho * cp * N[a] * v_grad_N[b] * w

        if use_supg and kappa_eff > 0:
            v_mag = np.linalg.norm(vel)
            if v_mag > 1e-12:
                h_e = detJ ** (1.0 / 3.0) * 2.0
                Pe = v_mag * h_e * rho * cp / (2.0 * kappa_eff)
                tau = h_e / (2.0 * v_mag) * max(0.0, 1.0 - 1.0 / Pe) if Pe > 1e-12 else 0.0
                if Pe > 1.0:
                    for a in range(8):
                        for b in range(8):
                            C_e[a, b] += tau * rho * cp * v_grad_N[a] * v_grad_N[b] * w

    return C_e


def compute_element_mass(coord, rho, gp_pts, gp_w):
    """
    计算单元质量矩阵 (8x8)
    M_e_ab = ∫ ρ N_a N_b dΩ

    Args:
        coord: (8, 3) 节点坐标
        rho: 密度或系数
        gp_pts: 高斯积分点列表
        gp_w: 高斯权重列表

    Returns:
        M_e: (8, 8) 单元质量矩阵
    """
    M_e = np.zeros((8, 8))

    for (r, s, t), (wr, ws, wt) in zip(gp_pts, gp_w):
        N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
        J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)
        w = wr * ws * wt * detJ

        for a in range(8):
            for b in range(8):
                M_e[a, b] += rho * N[a] * N[b] * w

    return M_e


def compute_element_source(coord, f_func, gp_pts, gp_w):
    """
    计算单元源项向量 (8,)
    f_e_a = ∫ f(x) N_a dΩ

    Args:
        coord: (8, 3) 节点坐标
        f_func: 源项函数 f(x,y,z) -> float
        gp_pts: 高斯积分点列表
        gp_w: 高斯权重列表

    Returns:
        f_e: (8,) 单元源项向量
    """
    f_e = np.zeros(8)

    for (r, s, t), (wr, ws, wt) in zip(gp_pts, gp_w):
        N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
        J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

        phys_x = np.dot(N, coord[:, 0])
        phys_y = np.dot(N, coord[:, 1])
        phys_z = np.dot(N, coord[:, 2])

        f_val = f_func(phys_x, phys_y, phys_z)
        w = wr * ws * wt * detJ

        for a in range(8):
            f_e[a] += f_val * N[a] * w

    return f_e


def get_gauss_points_3d(order=2):
    """
    获取3D高斯积分点和权重

    Args:
        order: 积分阶数 (1=1点, 2=8点, 3=27点)

    Returns:
        gp_pts: [(r,s,t), ...] 积分点列表
        gp_w: [(wr,ws,wt), ...] 对应权重列表
    """
    if order == 1:
        pts = [0.0]
        w = [2.0]
    elif order == 2:
        inv_sqrt3 = 1.0 / np.sqrt(3.0)
        pts = [-inv_sqrt3, inv_sqrt3]
        w = [1.0, 1.0]
    elif order == 3:
        sqrt_6_5 = np.sqrt(0.6)
        pts = [-sqrt_6_5, 0.0, sqrt_6_5]
        w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    else:
        inv_sqrt3 = 1.0 / np.sqrt(3.0)
        pts = [-inv_sqrt3, inv_sqrt3]
        w = [1.0, 1.0]

    gp_pts = []
    gp_w = []
    for ri in pts:
        for sj in pts:
            for tk in pts:
                gp_pts.append((ri, sj, tk))
    for wr_i in w:
        for ws_j in w:
            for wt_k in w:
                gp_w.append((wr_i, ws_j, wt_k))

    return gp_pts, gp_w


def assemble_sparse_matrix(elements, elem_matrices, N_nodes):
    """
    组装全局稀疏矩阵

    Args:
        elements: (N_elem, 8) 单元连接关系
        elem_matrices: list of (8,8) 单元矩阵
        N_nodes: 总节点数

    Returns:
        A: csr_matrix 全局矩阵
    """
    rows, cols, vals = [], [], []

    for elem, Ke in zip(elements, elem_matrices):
        for a, nai in enumerate(elem):
            for b, nbi in enumerate(elem):
                rows.append(nai)
                cols.append(nbi)
                vals.append(Ke[a, b])

    A = coo_matrix((vals, (rows, cols)), shape=(N_nodes, N_nodes)).tocsr()
    return A


def assemble_sparse_vector(elements, elem_vectors, N_nodes):
    """
    组装全局右端项向量

    Args:
        elements: (N_elem, 8) 单元连接关系
        elem_vectors: list of (8,) 单元向量
        N_nodes: 总节点数

    Returns:
        b: ndarray (N_nodes,) 全局向量
    """
    b = np.zeros(N_nodes)

    for elem, fe in zip(elements, elem_vectors):
        for a, nai in enumerate(elem):
            b[nai] += fe[a]

    return b


def apply_neumann_boundary(elements, nodes, b, elem_surface_fluxes, surface_elements):
    """
    施加诺伊曼边界条件 (热流边界)

    Args:
        b: 全局右端项
        elem_surface_fluxes: list of surface element flux matrices
        surface_elements: list of (face_nodes, element_id)
    """
    for (face_nodes, eid), q_face in zip(surface_elements, elem_surface_fluxes):
        for a, nid in enumerate(face_nodes):
            b[nid] += q_face[a]
    return b


def get_face_nodes(elem_nodes, face_id):
    """
    获取六面体单元的面节点 (用于边界积分)

    face_id: 0=z-面, 1=z+面, 2=y-面, 3=y+面, 4=x-面, 5=x+面
    """
    faces = {
        0: [elem_nodes[0], elem_nodes[1], elem_nodes[2], elem_nodes[3]],
        1: [elem_nodes[4], elem_nodes[5], elem_nodes[6], elem_nodes[7]],
        2: [elem_nodes[0], elem_nodes[1], elem_nodes[5], elem_nodes[4]],
        3: [elem_nodes[3], elem_nodes[2], elem_nodes[6], elem_nodes[7]],
        4: [elem_nodes[0], elem_nodes[3], elem_nodes[7], elem_nodes[4]],
        5: [elem_nodes[1], elem_nodes[2], elem_nodes[6], elem_nodes[5]],
    }
    return faces.get(face_id, elem_nodes[:4])
