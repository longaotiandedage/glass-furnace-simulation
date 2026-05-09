"""
辐射传热模型模块
包含 Rosseland 和 P1 近似两种辐射模型

Rosseland模型 (光学厚介质):
    k_rad = 16σn²T³ / (3κ_R)
    适用于炉膛内部远离壁面的区域

P1模型:
    -∇·(Γ ∇G) + κ_a G = 4κ_a σT⁴
    其中 Γ = 1/(3(κ_a + σ_s))
    辐射热通量: q_rad = -Γ ∇G
    能量方程源项: Q_rad = κ_a(G - 4σT⁴)
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from params import *
from fem_core import (
    shape_funcs_3d, jacobian_3d, get_gauss_points_3d,
    assemble_sparse_matrix, assemble_sparse_vector
)


def rosseland_conductivity(T):
    """
    Rosseland等效辐射导热系数
    k_rad = 16σn²T³/(3κ_R)

    Args:
        T: 温度 [K] (标量或ndarray)

    Returns:
        k_rad: 辐射导热系数 [W/(m·K)]
    """
    return 16.0 * sigma_sb * n_refr**2 * T**3 / (3.0 * kappa_R)


def compute_rosseland_krad_field(T_nodes):
    """
    计算全场节点的Rosseland辐射导热系数

    Args:
        T_nodes: (N,) 节点温度数组

    Returns:
        k_rad_nodes: (N,) 节点辐射导热系数
    """
    T_safe = np.maximum(T_nodes, 300.0)
    return rosseland_conductivity(T_safe)


class P1RadiationSolver:
    """
    P1辐射模型求解器

    求解方程: -∇·(Γ ∇G) + κ_a G = 4κ_a σT⁴
    其中 G 为入射辐射 [W/m²]

    壁面边界条件: q_rad,w = ε_w(G - 4σT_w⁴) / (2(2-ε_w))
    或 Marshak边界条件
    """

    def __init__(self, nodes, elements, kappa_a=None, kappa_s=None):
        self.nodes = nodes
        self.elements = elements
        self.N_nodes = nodes.shape[0]
        self.kappa_a = kappa_a if kappa_a is not None else kappa_abs
        self.kappa_s = kappa_s if kappa_s is not None else kappa_sca
        self.Gamma = 1.0 / (3.0 * (self.kappa_a + self.kappa_s))
        self.gp_pts, self.gp_w = get_gauss_points_3d(2)

    def assemble_p1_system(self, T_nodes, epsilon_w=0.8):
        """
        组装P1模型的线性系统

        Args:
            T_nodes: (N,) 节点温度
            epsilon_w: 壁面发射率

        Returns:
            A_G: csr_matrix 系统矩阵
            b_G: ndarray 右端项
        """
        A_elems = []
        b_vec_elems = []
        T4_nodes = T_nodes ** 4

        for elem in self.elements:
            coord = self.nodes[elem]
            Ke = np.zeros((8, 8))
            fe = np.zeros(8)

            for (r, s, t), (wr, ws, wt) in zip(self.gp_pts, self.gp_w):
                N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
                J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

                dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
                dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
                dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

                w = wr * ws * wt * detJ

                T4_local = np.dot(N, T4_nodes[elem])

                for a in range(8):
                    for b in range(8):
                        Ke[a, b] += (
                            self.Gamma * (
                                dN_dx[a] * dN_dx[b] +
                                dN_dy[a] * dN_dy[b] +
                                dN_dz[a] * dN_dz[b]
                            ) + self.kappa_a * N[a] * N[b]
                        ) * w
                    fe[a] += 4.0 * self.kappa_a * sigma_sb * T4_local * N[a] * w

            A_elems.append(Ke)
            b_vec_elems.append(fe)

        A_G = assemble_sparse_matrix(self.elements, A_elems, self.N_nodes)
        b_G = assemble_sparse_vector(self.elements, b_vec_elems, self.N_nodes)

        return A_G, b_G

    def solve(self, T_nodes, epsilon_w=0.8):
        """
        求解P1辐射传输方程

        Returns:
            G: (N,) 入射辐射 [W/m²]
            q_rad: (N, 3) 辐射热通量向量 [W/m²]
            Q_rad: (N,) 辐射源项 [W/m³]
        """
        A, b = self.assemble_p1_system(T_nodes, epsilon_w)

        A = A.tocsr()
        G = spsolve(A, b)
        G = np.maximum(G, 0.0)

        q_rad = np.zeros((self.N_nodes, 3))
        Q_rad_nodes = self.kappa_a * (G - 4.0 * sigma_sb * T_nodes ** 4)

        return G, q_rad, Q_rad_nodes

    def compute_eddington_factor(self, G, T):
        """
        计算Eddington因子 (用于各向异性修正)
        """
        return 1.0 / 3.0


def compute_radiative_source(T_nodes, model='rosseland', p1_solver=None):
    """
    计算辐射源项 (高层接口)

    Args:
        T_nodes: (N,) 节点温度
        model: 'rosseland' 或 'p1'
        p1_solver: P1求解器实例 (P1模式时需要)

    Returns:
        k_rad_nodes: (N,) 辐射当量导热系数
        Q_rad_nodes: (N,) 辐射源项 (对Rosseland为0)
        extra: dict 额外输出
    """
    extra = {}

    if model == 'rosseland':
        k_rad = compute_rosseland_krad_field(T_nodes)
        Q_rad = np.zeros_like(T_nodes)
        extra['k_rad'] = k_rad

    elif model == 'p1':
        if p1_solver is None:
            raise ValueError("P1模式需要提供P1RadiationSolver实例")
        G, q_rad, Q_rad = p1_solver.solve(T_nodes)
        k_rad = np.zeros_like(T_nodes)
        extra['G'] = G
        extra['q_rad'] = q_rad
        extra['k_rad'] = k_rad

    else:
        raise ValueError(f"未知辐射模型: {model}")

    return k_rad, Q_rad, extra
