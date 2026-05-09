"""
耦合求解器模块
实现温度场-辐射-湍流-燃烧的全耦合迭代求解

求解策略:
  1. 初始化温度场和湍流场
  2. 迭代至收敛:
     a. 计算辐射导热系数 k_rad(T)
     b. 计算湍流产生项 P_k
     c. 求解k-ε方程, 更新 μ_t
     d. 计算湍流导热系数 k_t
     e. 更新有效物性: k_eff = k + k_t + k_rad
     f. 根据 μ_t/μ 修正速度剖面
     g. 组装并求解能量方程
     h. 检查收敛性
  3. 输出最终结果
"""

import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from params import *
from fem_core import (
    get_gauss_points_3d, shape_funcs_3d, jacobian_3d,
    compute_element_diffusion, compute_element_convection,
    compute_element_source, assemble_sparse_matrix, assemble_sparse_vector
)
from radiation import compute_radiative_source, P1RadiationSolver, compute_rosseland_krad_field
from turbulence import KESolver, compute_mu_t_from_ke, compute_turbulent_conductivity, compute_production_rate, cell_to_node
from combustion import CombustionModel


class CoupledSolver:
    """
    全耦合求解器
    """

    def __init__(self, nodes, elements, boundary_nodes, region_info):
        self.nodes = nodes
        self.elements = elements
        self.boundary_nodes = boundary_nodes
        self.region_info = region_info
        self.N_nodes = nodes.shape[0]
        self.N_elem = len(elements)
        self.gp_pts, self.gp_w = get_gauss_points_3d(2)

        self.combustion = CombustionModel()
        self.ke_solver = KESolver(nodes, elements)
        self.p1_solver = P1RadiationSolver(nodes, elements) if radiation_model == 'p1' else None

        self.T = None
        self.k_field = None
        self.eps_field = None
        self.mu_t = None
        self.k_rad = None
        self.k_t = None
        self.vel = None
        self.Q_comb_nodes = None

        self.convergence_history = {
            'T_max_diff': [],
            'k_max_diff': [],
            'eps_max_diff': [],
            'mu_t_max': [],
        }

    def initialize_fields(self):
        """
        初始化所有场变量
        """
        self.T = np.ones(self.N_nodes) * T_wall

        for nid in self.boundary_nodes['glass_surface']:
            x_pos = self.nodes[nid, 0]
            if x_pos < 5:
                self.T[nid] = T_glass_surf[0]
            elif x_pos < 10:
                self.T[nid] = T_glass_surf[1]
            elif x_pos < 15:
                self.T[nid] = T_glass_surf[2]
            elif x_pos < 20:
                self.T[nid] = T_glass_surf[3]
            else:
                self.T[nid] = T_glass_surf[4]

        for nid in self.boundary_nodes['inlet_hot']:
            self.T[nid] = T_inlet_given

        T_init = T_inlet_given * 0.7 + T_wall * 0.3
        self.T[:] = T_init

        self.k_field = np.ones(self.N_nodes) * 0.5
        self.eps_field = np.ones(self.N_nodes) * 0.5

        for nid in self.boundary_nodes.get('inlet_hot', []):
            inlet_k = 1.5 * (0.05 * u_inlet) ** 2
            D_hyd = 2 * Ly * Lz / (Ly + Lz)
            inlet_e = C_mu ** 0.75 * inlet_k ** 1.5 / (0.07 * D_hyd)
            self.k_field[nid] = inlet_k
            self.eps_field[nid] = inlet_e

        mu_t_init = compute_mu_t_from_ke(self.k_field, self.eps_field)
        self.mu_t = np.clip(mu_t_init, 0.0, 1e3)

        self.k_rad = compute_rosseland_krad_field(self.T)
        self.k_t = compute_turbulent_conductivity(self.mu_t)

        self._init_velocity()
        self._init_combustion_source()

        print(f"场变量初始化完成")
        print(f"  温度范围: {self.T.min():.0f} - {self.T.max():.0f} K")
        print(f"  速度范围: |u|={np.linalg.norm(self.vel, axis=1).max():.1f} m/s")
        print(f"  燃烧热源峰值: {self.Q_comb_nodes.max()/1e6:.2f} MW/m³")

    def _init_velocity(self):
        """
        初始化速度场
        基于炉膛流动特征: 入口射流 + 回流区
        """
        self.vel = np.zeros((self.N_nodes, 3))

        for nid in range(self.N_nodes):
            px, py, pz = self.nodes[nid]

            vx = 5.0
            vy = 0.0
            vz = 1.0 * (1.0 - pz / Lz)

            for (bx, by, bz) in burner_positions:
                dx = px - bx
                dy = py - by
                dz = pz - bz
                d = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
                if d < 0.8:
                    strength = np.exp(-d ** 2 / (2 * 0.25 ** 2))
                    vx += 10.0 * strength
                    vz += 5.0 * strength

            self.vel[nid] = [vx, vy, vz]

    def _init_combustion_source(self):
        """
        初始化燃烧热源
        """
        self.Q_comb_nodes = np.zeros(self.N_nodes)
        for nid in range(self.N_nodes):
            px, py, pz = self.nodes[nid]
            self.Q_comb_nodes[nid] = self.combustion.heat_source(px, py, pz)

    def _setup_temperature_bc(self):
        """
        设置温度边界条件

        Returns:
            bc_nodes: list of constrained node indices
            bc_values: list of corresponding temperature values
        """
        bc_set = {}
        tol = 1e-6

        for nid in self.boundary_nodes['glass_surface']:
            x_pos = self.nodes[nid, 0]
            if x_pos < 5:
                T_val = T_glass_surf[0]
            elif x_pos < 10:
                T_val = T_glass_surf[1]
            elif x_pos < 15:
                T_val = T_glass_surf[2]
            elif x_pos < 20:
                T_val = T_glass_surf[3]
            else:
                T_val = T_glass_surf[4]
            bc_set[nid] = T_val

        for nid in self.boundary_nodes['inlet_hot']:
            bc_set[nid] = T_inlet_given

        for nid in self.boundary_nodes['wall_x0']:
            if nid not in bc_set:
                bc_set[nid] = T_wall
        for nid in self.boundary_nodes['wall_xL']:
            if nid not in bc_set:
                bc_set[nid] = T_wall
        for nid in self.boundary_nodes['wall_y0']:
            if nid not in bc_set:
                bc_set[nid] = T_wall
        for nid in self.boundary_nodes['wall_yL']:
            if nid not in bc_set:
                bc_set[nid] = T_wall
        for nid in self.boundary_nodes['crown']:
            if nid not in bc_set:
                bc_set[nid] = T_crown

        bc_nodes = list(bc_set.keys())
        bc_values = [bc_set[nid] for nid in bc_nodes]

        return bc_nodes, bc_values

    def _assemble_energy_system(self, k_eff, vel, Q_source):
        """
        组装能量方程系统

        ∇·(k_eff ∇T) - ρc_p u·∇T + Q = 0

        Returns:
            A: csr_matrix 系统矩阵
            b: ndarray 右端项
        """
        A_elems = []
        b_elems = []

        for eid, elem in enumerate(self.elements):
            coord = self.nodes[elem]
            vel_e = vel[elem]
            k_eff_e = k_eff[elem]
            Q_e = Q_source[elem]

            Ke = np.zeros((8, 8))
            Ce = np.zeros((8, 8))
            fe = np.zeros(8)

            for (r, s, t), (wr, ws, wt) in zip(self.gp_pts, self.gp_w):
                N, dN_dr, dN_ds, dN_dt = shape_funcs_3d(r, s, t)
                J, detJ, invJ = jacobian_3d(coord, dN_dr, dN_ds, dN_dt)

                dN_dx = invJ[0, 0] * dN_dr + invJ[0, 1] * dN_ds + invJ[0, 2] * dN_dt
                dN_dy = invJ[1, 0] * dN_dr + invJ[1, 1] * dN_ds + invJ[1, 2] * dN_dt
                dN_dz = invJ[2, 0] * dN_dr + invJ[2, 1] * dN_ds + invJ[2, 2] * dN_dt

                w = abs(wr * ws * wt * detJ)

                k_local = max(np.dot(N, k_eff_e), 1e-10)
                vel_local = np.array([
                    np.dot(N, vel_e[:, 0]),
                    np.dot(N, vel_e[:, 1]),
                    np.dot(N, vel_e[:, 2])
                ])
                Q_local = np.dot(N, Q_e)

                v_grad_N = vel_local[0] * dN_dx + vel_local[1] * dN_dy + vel_local[2] * dN_dz

                for a in range(8):
                    for b in range(8):
                        Ke[a, b] += k_local * (
                            dN_dx[a] * dN_dx[b] +
                            dN_dy[a] * dN_dy[b] +
                            dN_dz[a] * dN_dz[b]
                        ) * w
                        Ce[a, b] += rho_gas * cp_gas * N[a] * v_grad_N[b] * w
                    fe[a] += Q_local * N[a] * w

                if use_supg:
                    v_mag = np.linalg.norm(vel_local)
                    if v_mag > 1e-12:
                        h_e = abs(detJ) ** (1.0 / 3.0) * 2.0
                        k_safe = max(k_local, 1e-6)
                        Pe = v_mag * h_e * rho_gas * cp_gas / (2.0 * k_safe)
                        if Pe > 1.0:
                            tau = h_e / (2.0 * v_mag) * (1.0 - 1.0 / Pe)
                            for a in range(8):
                                for b in range(8):
                                    Ce[a, b] += tau * rho_gas * cp_gas * v_grad_N[a] * v_grad_N[b] * w

            A_elems.append(Ke + Ce)
            b_elems.append(fe)

        A = assemble_sparse_matrix(self.elements, A_elems, self.N_nodes)
        b = assemble_sparse_vector(self.elements, b_elems, self.N_nodes)

        return A, b

    def solve_energy(self, k_eff, vel, Q_source, bc_nodes, bc_vals):
        """
        求解能量方程
        """
        A, b = self._assemble_energy_system(k_eff, vel, Q_source)

        free_nodes = np.setdiff1d(np.arange(self.N_nodes), bc_nodes)
        A_free = A[free_nodes][:, free_nodes]
        b_free = b[free_nodes] - A[free_nodes][:, bc_nodes] @ np.array(bc_vals)

        T_free = spsolve(A_free, b_free)
        T_new = np.zeros(self.N_nodes)
        T_new[free_nodes] = T_free
        T_new[bc_nodes] = bc_vals

        return T_new

    def solve(self):
        """
        执行全耦合迭代求解

        Returns:
            results: dict 包含所有求解结果
        """
        self.initialize_fields()

        T_old = self.T.copy()
        k_old = self.k_field.copy()
        eps_old = self.eps_field.copy()

        bc_nodes_T, bc_vals_T = self._setup_temperature_bc()

        print("\n开始耦合迭代求解...")
        print(f"{'迭代':>4s} | {'ΔT_max':>10s} | {'Δk_max':>10s} | {'Δε_max':>10s} | {'μ_t_max':>10s} | {'T_avg':>8s}")
        print("-" * 70)

        converged = False
        for iteration in range(1, n_iter_max + 1):
            iter_start = time.time()

            if use_radiation:
                self.k_rad = compute_rosseland_krad_field(T_old)
            else:
                self.k_rad = np.zeros(self.N_nodes)

            if use_turbulence:
                mu_t_cell = self.mu_t[self.elements].mean(axis=1)
                P_k_cell = compute_production_rate(
                    self.elements, self.nodes, self.vel, mu_t_cell
                )
                bc_k, bc_kv, bc_e, bc_ev = self.ke_solver._setup_default_bcs(self.boundary_nodes)
                A_k, b_k = self.ke_solver.assemble_k_system(k_old, eps_old, self.vel, self.mu_t, P_k_cell)
                A_eps, b_eps = self.ke_solver.assemble_eps_system(k_old, eps_old, self.vel, self.mu_t, P_k_cell)
                k_prev = k_old.copy()
                eps_prev = eps_old.copy()
                k_new = self.ke_solver._solve_with_bc(A_k, b_k, k_old, bc_k, bc_kv)
                eps_new = self.ke_solver._solve_with_bc(A_eps, b_eps, eps_old, bc_e, bc_ev)
                k_new = np.maximum(k_new, 1e-12)
                eps_new = np.maximum(eps_new, 1e-12)
                mu_t_new = compute_mu_t_from_ke(k_new, eps_new)
                self.mu_t = relax_k * mu_t_new + (1.0 - relax_k) * self.mu_t
                self.mu_t = np.clip(self.mu_t, 0.0, 1e3)
                self.k_field = relax_k * k_new + (1.0 - relax_k) * k_old
                self.eps_field = relax_eps * eps_new + (1.0 - relax_eps) * eps_old
                self.k_t = compute_turbulent_conductivity(self.mu_t)
                self.vel = self.ke_solver.modify_velocity_profile(self.vel, self.mu_t)
            else:
                self.k_t = np.zeros(self.N_nodes)

            k_eff_total = k_gas + self.k_t + self.k_rad

            Q_source = np.zeros(self.N_nodes)
            if use_combustion:
                Q_source += self.Q_comb_nodes

            T_new = self.solve_energy(k_eff_total, self.vel, Q_source, bc_nodes_T, bc_vals_T)
            self.T = relax_T * T_new + (1.0 - relax_T) * T_old

            dT_max = np.max(np.abs(self.T - T_old))
            dk_max = np.max(np.abs(self.k_field - k_old))
            deps_max = np.max(np.abs(self.eps_field - eps_old))
            mu_t_max_val = np.max(self.mu_t)
            T_avg_val = np.mean(self.T)

            self.convergence_history['T_max_diff'].append(dT_max)
            self.convergence_history['k_max_diff'].append(dk_max)
            self.convergence_history['eps_max_diff'].append(deps_max)
            self.convergence_history['mu_t_max'].append(mu_t_max_val)

            elapsed = time.time() - iter_start
            print(f"{iteration:4d} | {dT_max:10.4f} | {dk_max:10.6f} | {deps_max:10.6f} | {mu_t_max_val:10.4f} | {T_avg_val:8.1f}  [{elapsed:.1f}s]")

            if dT_max < tol_temp and dk_max < tol_k and deps_max < tol_eps and iteration > 3:
                converged = True
                print(f"\n✓ 迭代收敛于第 {iteration} 步")
                break

            T_old = self.T.copy()
            k_old = self.k_field.copy()
            eps_old = self.eps_field.copy()

        if not converged:
            print(f"\n! 达到最大迭代次数 {n_iter_max}")

        results = self._collect_results()
        return results

    def _collect_results(self):
        """
        收集所有结果
        """
        results = {
            'T': self.T.copy(),
            'k': self.k_field.copy(),
            'eps': self.eps_field.copy(),
            'mu_t': self.mu_t.copy(),
            'k_rad': self.k_rad.copy(),
            'k_turb': self.k_t.copy(),
            'k_eff': k_gas + self.k_t + self.k_rad,
            'vel': self.vel.copy(),
            'Q_comb': self.Q_comb_nodes.copy(),
            'convergence': self.convergence_history.copy(),
            'nodes': self.nodes,
            'elements': self.elements,
            'boundary_nodes': self.boundary_nodes,
        }

        print(f"\n最终结果统计:")
        print(f"  温度范围: {self.T.min():.1f} - {self.T.max():.1f} K")
        print(f"  温度平均: {self.T.mean():.1f} K")
        print(f"  μ_t范围: {self.mu_t.min():.6f} - {self.mu_t.max():.4f} Pa·s")
        print(f"  k_rad范围: {self.k_rad.min():.4f} - {self.k_rad.max():.4f} W/(m·K)")
        print(f"  k_eff范围: {results['k_eff'].min():.4f} - {results['k_eff'].max():.4f} W/(m·K)")

        return results
