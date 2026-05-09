"""
k-ε 湍流模型模块
实现标准k-ε模型的FEM求解

输运方程:
  k方程:  ∇·(ρuk) - ∇·((μ + μ_t/σ_k)∇k) = P_k - ρε
  ε方程:  ∇·(ρuε) - ∇·((μ + μ_t/σ_ε)∇ε) = C₁ε P_k ε/k - C₂ε ρ ε²/k

  其中: μ_t = ρC_μ k²/ε
        P_k = μ_t [2(∂u/∂x)² + 2(∂v/∂y)² + 2(∂w/∂z)² 
               + (∂u/∂y+∂v/∂x)² + (∂u/∂z+∂w/∂x)² + (∂v/∂z+∂w/∂y)²]
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from params import *
from fem_core import (
    shape_funcs_3d, jacobian_3d, get_gauss_points_3d,
    compute_element_diffusion, compute_element_convection,
    compute_element_mass, compute_element_source,
    assemble_sparse_matrix, assemble_sparse_vector
)


def compute_strain_rate_magnitude(elements, nodes, vel):
    """
    计算应变率张量的模 |S| = sqrt(2S_ij S_ij)

    使用恢复法 (recovery method) 从节点速度计算单元中心应变率

    Args:
        elements: (N_elem, 8) 单元连接
        nodes: (N_nodes, 3) 节点坐标
        vel: (N_nodes, 3) 节点速度场

    Returns:
        S_mag_cell: (N_elem,) 单元中心应变率模量
    """
    gp_pts, gp_w = get_gauss_points_3d(2)
    N_elem = len(elements)
    S_mag_cell = np.zeros(N_elem)

    for eid, elem in enumerate(elements):
        coord = nodes[elem]
        vel_e = vel[elem]

        S_quad = 0.0
        n_quad = 0

        for (r, s, t), (wr, ws, wt) in zip(gp_pts, gp_w):
            N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
            J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

            dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
            dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
            dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

            dudx = np.dot(dN_dx, vel_e[:, 0])
            dudy = np.dot(dN_dy, vel_e[:, 0])
            dudz = np.dot(dN_dz, vel_e[:, 0])
            dvdx = np.dot(dN_dx, vel_e[:, 1])
            dvdy = np.dot(dN_dy, vel_e[:, 1])
            dvdz = np.dot(dN_dz, vel_e[:, 1])
            dwdx = np.dot(dN_dx, vel_e[:, 2])
            dwdy = np.dot(dN_dy, vel_e[:, 2])
            dwdz = np.dot(dN_dz, vel_e[:, 2])

            S2 = (2.0 * dudx ** 2 + 2.0 * dvdy ** 2 + 2.0 * dwdz ** 2
                  + (dudy + dvdx) ** 2
                  + (dudz + dwdx) ** 2
                  + (dvdz + dwdy) ** 2)

            S_quad += S2 * detJ
            n_quad += 1

        S_mag_cell[eid] = np.sqrt(max(S_quad / max(n_quad, 1), 1e-12))

    return S_mag_cell


def compute_mu_t_from_ke(k_nodes, eps_nodes, rho_field=None):
    """
    从k和ε计算湍流粘度

    μ_t = ρC_μ k²/ε

    Args:
        k_nodes: (N,) 湍动能 [m²/s²]
        eps_nodes: (N,) 耗散率 [m²/s³]
        rho_field: (N,) 密度场或标量

    Returns:
        mu_t_nodes: (N,) 湍流粘度 [Pa·s]
    """
    if rho_field is None:
        rho_field = rho_gas

    k_safe = np.maximum(k_nodes, 1e-10)
    eps_safe = np.maximum(eps_nodes, 1e-10)

    if np.isscalar(rho_field):
        mu_t = rho_field * C_mu * k_safe ** 2 / eps_safe
    else:
        mu_t = rho_field * C_mu * k_safe ** 2 / eps_safe

    return np.clip(mu_t, 0.0, 1e3)


def compute_turbulent_conductivity(mu_t_nodes, Pr_t_local=None):
    """
    计算湍流导热系数

    k_t = c_p μ_t / Pr_t

    Args:
        mu_t_nodes: (N,) 湍流粘度
        Pr_t_local: 湍流普朗特数

    Returns:
        k_t_nodes: (N,) 湍流导热系数 [W/(m·K)]
    """
    if Pr_t_local is None:
        Pr_t_local = Pr_t
    return cp_gas * mu_t_nodes / Pr_t_local


def compute_production_rate(elements, nodes, vel, mu_t_cell):
    """
    计算湍流产生项 P_k

    P_k = μ_t S², 其中 S = sqrt(2S_ij S_ij)

    Args:
        elements: (N_elem, 8)
        nodes: (N_nodes, 3)
        vel: (N_nodes, 3)
        mu_t_cell: (N_elem,) 单元中心湍流粘度

    Returns:
        P_k_cell: (N_elem,) 单元中心产生项
    """
    S_mag = compute_strain_rate_magnitude(elements, nodes, vel)
    return mu_t_cell * S_mag ** 2


def cell_to_node(values_cell, elements, N_nodes):
    """
    将单元中心值插值到节点 (简单平均)
    """
    values_node = np.zeros(N_nodes)
    counts = np.zeros(N_nodes, dtype=np.int32)

    for eid, elem in enumerate(elements):
        for nid in elem:
            values_node[nid] += values_cell[eid]
            counts[nid] += 1

    counts = np.maximum(counts, 1)
    return values_node / counts


class KESolver:
    """
    k-ε 方程求解器
    使用有限元法离散，固定点迭代求解
    """

    def __init__(self, nodes, elements, vel_func=None):
        self.nodes = nodes
        self.elements = elements
        self.N_nodes = nodes.shape[0]
        self.gp_pts, self.gp_w = get_gauss_points_3d(2)
        self.vel_func = vel_func

    def assemble_k_system(self, k_prev, eps_prev, vel, mu_t_nodes, P_k_cell):
        """
        组装k输运方程的线性系统

        ∇·(ρuk) - ∇·(Γ_k ∇k) = P_k - ρε
        Γ_k = μ + μ_t/σ_k

        Returns:
            A_k, b_k
        """
        A_elems = []
        b_elems = []
        Gamma_k_nodes = mu_gas + mu_t_nodes / sigma_k
        P_k_nodes = cell_to_node(P_k_cell, self.elements, self.N_nodes)

        for elem in self.elements:
            coord = self.nodes[elem]
            vel_e = vel[elem]
            Gamma_e = Gamma_k_nodes[elem]
            k_prev_e = k_prev[elem]
            eps_prev_e = eps_prev[elem]
            P_k_e = P_k_nodes[elem]
            mu_t_e = mu_t_nodes[elem]

            Ke = np.zeros((8, 8))
            Ce = np.zeros((8, 8))
            Me = np.zeros((8, 8))
            fe = np.zeros(8)
            rho_e = rho_gas

            for (r, s, t), (wr, ws, wt) in zip(self.gp_pts, self.gp_w):
                N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
                J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

                dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
                dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
                dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

                w = abs(wr * ws * wt * detJ)

                Gamma_local = max(np.dot(N, Gamma_e), 1e-10)
                P_k_local = max(np.dot(N, P_k_e), 0.0)
                eps_local = max(np.dot(N, eps_prev_e), 1e-10)
                vel_local = np.array([
                    np.dot(N, vel_e[:, 0]),
                    np.dot(N, vel_e[:, 1]),
                    np.dot(N, vel_e[:, 2])
                ])

                v_grad_N = vel_local[0] * dN_dx + vel_local[1] * dN_dy + vel_local[2] * dN_dz

                for a in range(8):
                    for b in range(8):
                        Ke[a, b] += Gamma_local * (
                            dN_dx[a] * dN_dx[b] +
                            dN_dy[a] * dN_dy[b] +
                            dN_dz[a] * dN_dz[b]
                        ) * w
                        Ce[a, b] += rho_e * N[a] * v_grad_N[b] * w
                    fe[a] += (P_k_local - rho_e * eps_local) * N[a] * w

            A_elems.append(Ke + Ce)
            b_elems.append(fe)

        A_k = assemble_sparse_matrix(self.elements, A_elems, self.N_nodes)
        b_k = assemble_sparse_vector(self.elements, b_elems, self.N_nodes)

        return A_k, b_k

    def assemble_eps_system(self, k_prev, eps_prev, vel, mu_t_nodes, P_k_cell):
        """
        组装ε输运方程的线性系统

        ∇·(ρuε) - ∇·(Γ_ε ∇ε) = C₁ε P_k ε/k - C₂ε ρ ε²/k
        Γ_ε = μ + μ_t/σ_ε

        线性化: 将-C₂ε ρ ε²/k 隐式处理为 -C₂ε ρ ε₀/k₀ · ε
        RHS: C₁ε P_k₀ ε₀/k₀
        LHS 附加对角: C₂ε ρ ε₀/k₀

        Returns:
            A_eps, b_eps
        """
        A_elems = []
        b_elems = []
        Gamma_e_nodes = mu_gas + mu_t_nodes / sigma_e
        P_k_nodes = cell_to_node(P_k_cell, self.elements, self.N_nodes)

        for elem in self.elements:
            coord = self.nodes[elem]
            vel_e = vel[elem]
            Gamma_e = Gamma_e_nodes[elem]
            k_prev_e = k_prev[elem]
            eps_prev_e = eps_prev[elem]
            P_k_e = P_k_nodes[elem]

            Ke = np.zeros((8, 8))
            Ce = np.zeros((8, 8))
            De = np.zeros((8, 8))
            fe = np.zeros(8)
            rho_e = rho_gas

            for (r, s, t), (wr, ws, wt) in zip(self.gp_pts, self.gp_w):
                N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
                J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

                dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
                dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
                dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

                w = abs(wr * ws * wt * detJ)

                Gamma_local = max(np.dot(N, Gamma_e), 1e-10)
                k_local = max(np.dot(N, k_prev_e), 1e-10)
                eps_local = max(np.dot(N, eps_prev_e), 1e-10)
                P_k_local = max(np.dot(N, P_k_e), 0.0)
                vel_local = np.array([
                    np.dot(N, vel_e[:, 0]),
                    np.dot(N, vel_e[:, 1]),
                    np.dot(N, vel_e[:, 2])
                ])
                v_grad_N = vel_local[0] * dN_dx + vel_local[1] * dN_dy + vel_local[2] * dN_dz

                C1_term = C_1e * P_k_local / k_local
                C2_term = C_2e * rho_e * eps_local / k_local

                for a in range(8):
                    for b in range(8):
                        Ke[a, b] += Gamma_local * (
                            dN_dx[a] * dN_dx[b] +
                            dN_dy[a] * dN_dy[b] +
                            dN_dz[a] * dN_dz[b]
                        ) * w
                        Ce[a, b] += rho_e * N[a] * v_grad_N[b] * w
                        De[a, b] += C2_term * N[a] * N[b] * w
                    fe[a] += C1_term * eps_local * N[a] * w

            A_elems.append(Ke + Ce + De)
            b_elems.append(fe)

        A_eps = assemble_sparse_matrix(self.elements, A_elems, self.N_nodes)
        b_eps = assemble_sparse_vector(self.elements, b_elems, self.N_nodes)

        return A_eps, b_eps

    def _setup_default_bcs(self, boundary_nodes):
        """
        设置默认的k-ε边界条件

        壁面: k=0.01, eps=0.01 (数值上不为零以避免奇异)
        入口: k = 1.5*(0.05*u_inlet)^2, eps = C_mu^0.75 * k^1.5 / (0.07*D_hyd)
        """
        N = self.N_nodes
        bc_k_nodes = set()
        bc_k_vals = {}
        bc_e_nodes = set()
        bc_e_vals = {}

        if boundary_nodes is not None:
            wall_types = ['wall_x0', 'wall_xL', 'wall_y0', 'wall_yL', 'crown', 'glass_surface']
            for wt in wall_types:
                for nid in boundary_nodes.get(wt, []):
                    bc_k_nodes.add(nid)
                    bc_k_vals[nid] = 0.01
                    bc_e_nodes.add(nid)
                    bc_e_vals[nid] = 0.01

            inlet_k = 1.5 * (0.05 * u_inlet) ** 2
            D_hyd = 2 * Ly * Lz / (Ly + Lz)
            inlet_e = C_mu ** 0.75 * inlet_k ** 1.5 / (0.07 * D_hyd)
            for nid in boundary_nodes.get('inlet_hot', []):
                bc_k_nodes.add(nid)
                bc_k_vals[nid] = inlet_k
                bc_e_nodes.add(nid)
                bc_e_vals[nid] = inlet_e

        bc_k_list = list(bc_k_nodes)
        bc_e_list = list(bc_e_nodes)
        bc_k_val_list = [bc_k_vals[n] for n in bc_k_list]
        bc_e_val_list = [bc_e_vals[n] for n in bc_e_list]

        return bc_k_list, bc_k_val_list, bc_e_list, bc_e_val_list

    def solve_ke(self, k_init, eps_init, vel, mu_t_prev, P_k_cell,
                 bc_nodes_k=None, bc_vals_k=None,
                 bc_nodes_eps=None, bc_vals_eps=None,
                 boundary_nodes=None):
        """
        耦合求解k和ε

        Args:
            k_init: (N,) 初始k场
            eps_init: (N,) 初始ε场
            vel: (N_nodes, 3) 速度场
            mu_t_prev: (N,) 前次迭代的湍流粘度
            P_k_cell: (N_elem,) 产生项

        Returns:
            k_new, eps_new, mu_t_new
        """
        k_prev = k_init.copy()
        eps_prev = eps_init.copy()

        if boundary_nodes is not None and bc_nodes_k is None:
            bc_nodes_k, bc_vals_k, bc_nodes_eps, bc_vals_eps = self._setup_default_bcs(boundary_nodes)

        A_k, b_k = self.assemble_k_system(k_prev, eps_prev, vel, mu_t_prev, P_k_cell)
        A_eps, b_eps = self.assemble_eps_system(k_prev, eps_prev, vel, mu_t_prev, P_k_cell)

        k_new = self._solve_with_bc(A_k, b_k, k_init,
                                     bc_nodes_k, bc_vals_k)
        eps_new = self._solve_with_bc(A_eps, b_eps, eps_init,
                                       bc_nodes_eps, bc_vals_eps)

        k_new = np.maximum(k_new, 1e-12)
        eps_new = np.maximum(eps_new, 1e-12)

        mu_t_new = compute_mu_t_from_ke(k_new, eps_new)

        return k_new, eps_new, mu_t_new

    def _solve_with_bc(self, A, b, init_val, bc_nodes=None, bc_vals=None):
        """施加边界条件并求解"""
        N = self.N_nodes

        if bc_nodes is not None and len(bc_nodes) > 0:
            free_nodes = np.setdiff1d(np.arange(N), bc_nodes)
            A_free = A[free_nodes][:, free_nodes].tocsr()
            b_free = b[free_nodes] - A[free_nodes][:, bc_nodes].tocsr() @ np.array(bc_vals)
            A_free = A_free + csr_matrix((1e-6 * np.ones(len(free_nodes)),
                                          (np.arange(len(free_nodes)), np.arange(len(free_nodes)))),
                                         shape=(len(free_nodes), len(free_nodes)))
            x_free = spsolve(A_free, b_free)
            x = np.zeros(N)
            x[free_nodes] = x_free
            x[bc_nodes] = bc_vals
        else:
            A_reg = A + csr_matrix((1e-6 * np.ones(N),
                                    (np.arange(N), np.arange(N))),
                                   shape=(N, N))
            x = spsolve(A_reg, b)

        return x

    def modify_velocity_profile(self, vel, mu_t_nodes, strength=0.3):
        """
        根据湍流粘度调整速度分布 (湍流展平效应)

        在湍流区域, 速度分布更平坦 (plug flow-like)
        u_mod = u * (1 + strength * log(1 + μ_t/μ))^(-1)

        Args:
            vel: (N_nodes, 3) 原始速度场
            mu_t_nodes: (N,) 湍流粘度
            strength: 修正强度

        Returns:
            vel_mod: (N_nodes, 3) 修正速度场
        """
        ratio = mu_t_nodes / max(mu_gas, 1e-10)
        factor = 1.0 / (1.0 + strength * np.log1p(ratio))
        factor = np.clip(factor, 0.3, 1.0)

        vel_mod = vel * factor[:, np.newaxis]
        return vel_mod
