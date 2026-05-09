"""
可视化模块
生成温度场、湍流场、辐射特性的各类图表
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D

from params import Lx, Ly, Lz, dy, dz


plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.dpi': 120,
})


def plot_overview(results, save_path='furnace_overview.png'):
    """
    综合结果总览图
    """
    nodes = results['nodes']
    T = results['T']
    mu_t = results['mu_t']
    k_eff = results['k_eff']
    Q_comb = results['Q_comb']
    k_field = results['k']
    eps_field = results['eps']

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0], projection='3d')
    sc = ax1.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                     c=T, cmap='hot', s=3, alpha=0.7)
    ax1.set_xlabel('x (m)'); ax1.set_ylabel('y (m)'); ax1.set_zlabel('z (m)')
    ax1.set_title('Temperature Distribution')
    plt.colorbar(sc, ax=ax1, shrink=0.5, label='T (K)')

    ax2 = fig.add_subplot(gs[0, 1], projection='3d')
    sc2 = ax2.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                      c=mu_t, cmap='viridis', s=3, alpha=0.7)
    ax2.set_xlabel('x (m)'); ax2.set_ylabel('y (m)'); ax2.set_zlabel('z (m)')
    ax2.set_title('Turbulent Viscosity μ_t')
    plt.colorbar(sc2, ax=ax2, shrink=0.5, label='μ_t (Pa·s)')

    ax3 = fig.add_subplot(gs[0, 2], projection='3d')
    sc3 = ax3.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                      c=k_eff, cmap='plasma', s=3, alpha=0.7)
    ax3.set_xlabel('x (m)'); ax3.set_ylabel('y (m)'); ax3.set_zlabel('z (m)')
    ax3.set_title('Effective Conductivity k_eff')
    plt.colorbar(sc3, ax=ax3, shrink=0.5, label='k_eff (W/(m·K))')

    ax4 = fig.add_subplot(gs[1, 0], projection='3d')
    sc4 = ax4.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                      c=np.log10(np.maximum(k_field, 1e-10)), cmap='magma', s=3, alpha=0.7)
    ax4.set_xlabel('x (m)'); ax4.set_ylabel('y (m)'); ax4.set_zlabel('z (m)')
    ax4.set_title('log₁₀(Turb. Kinetic Energy k)')
    plt.colorbar(sc4, ax=ax4, shrink=0.5, label='log₁₀(k) [m²/s²]')

    ax5 = fig.add_subplot(gs[1, 1], projection='3d')
    sc5 = ax5.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                      c=np.log10(np.maximum(eps_field, 1e-10)), cmap='inferno', s=3, alpha=0.7)
    ax5.set_xlabel('x (m)'); ax5.set_ylabel('y (m)'); ax5.set_zlabel('z (m)')
    ax5.set_title('log₁₀(Dissipation Rate ε)')
    plt.colorbar(sc5, ax=ax5, shrink=0.5, label='log₁₀(ε) [m²/s³]')

    ax6 = fig.add_subplot(gs[1, 2], projection='3d')
    sc6 = ax6.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                      c=Q_comb / 1e6, cmap='Reds', s=3, alpha=0.7)
    ax6.set_xlabel('x (m)'); ax6.set_ylabel('y (m)'); ax6.set_zlabel('z (m)')
    ax6.set_title('Combustion Heat Source Q_comb')
    plt.colorbar(sc6, ax=ax6, shrink=0.5, label='Q_comb (MW/m³)')

    conv = results['convergence']
    ax7 = fig.add_subplot(gs[2, :])
    iters = np.arange(1, len(conv['T_max_diff']) + 1)
    ax7.semilogy(iters, conv['T_max_diff'], 'b-o', lw=1.5, ms=3, label='ΔT_max')
    if len(conv['k_max_diff']) > 0:
        ax7.semilogy(iters, conv['k_max_diff'], 'r-s', lw=1.5, ms=3, label='Δk_max')
    if len(conv['eps_max_diff']) > 0:
        ax7.semilogy(iters, conv['eps_max_diff'], 'g-^', lw=1.5, ms=3, label='Δε_max')
    ax7.set_xlabel('Iteration'); ax7.set_ylabel('Max Difference')
    ax7.set_title('Convergence History')
    ax7.legend(); ax7.grid(alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"总览图已保存: {save_path}")


def plot_slice_temperature(results, y_pos=None, save_path='furnace_slice_T.png'):
    """
    温度切片图
    """
    nodes = results['nodes']
    T = results['T']

    if y_pos is None:
        y_pos = Ly / 2

    y_mask = np.abs(nodes[:, 1] - y_pos) < dy / 2
    idx = np.where(y_mask)[0]

    if len(idx) == 0:
        print("切片位置无节点")
        return

    nnx_actual = len(np.unique(nodes[idx, 0]))
    nnz_actual = len(np.unique(nodes[idx, 2]))

    X_slice = nodes[idx, 0].reshape((nnx_actual, nnz_actual))
    Z_slice = nodes[idx, 2].reshape((nnx_actual, nnz_actual))
    T_slice = T[idx].reshape((nnx_actual, nnz_actual))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    levels = np.linspace(T_slice.min(), T_slice.max(), 50)
    cf1 = ax1.contourf(X_slice, Z_slice, T_slice, levels=levels, cmap='hot', extend='both')
    ax1.set_xlabel('x (m)'); ax1.set_ylabel('z (m)')
    ax1.set_title(f'Temperature Slice at y={y_pos:.1f}m')
    fig.colorbar(cf1, ax=ax1, label='T (K)')

    cf2 = ax2.contourf(X_slice, Z_slice, T_slice, levels=levels, cmap='hot', extend='both')
    cset = ax2.contour(X_slice, Z_slice, T_slice, levels=10, colors='k', linewidths=0.5)
    ax2.clabel(cset, inline=True, fontsize=8, fmt='%.0f')
    ax2.set_xlabel('x (m)'); ax2.set_ylabel('z (m)')
    ax2.set_title('Temperature with Isotherms')
    fig.colorbar(cf2, ax=ax2, label='T (K)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"切片图已保存: {save_path}")


def plot_centerline_profiles(results, save_path='furnace_profiles.png'):
    """
    中心线剖面图
    """
    nodes = results['nodes']
    T = results['T']
    mu_t = results['mu_t']
    k_eff = results['k_eff']

    y_mid = Ly / 2
    z_prof = Lz / 3
    y_mask = np.abs(nodes[:, 1] - y_mid) < dy / 2
    z_mask = np.abs(nodes[:, 2] - z_prof) < dz / 2
    idx = np.where(y_mask & z_mask)[0]

    if len(idx) == 0:
        print("中心线无节点")
        return

    sort_idx = np.argsort(nodes[idx, 0])
    x_line = nodes[idx[sort_idx], 0]
    T_line = T[idx[sort_idx]]
    mu_t_line = mu_t[idx[sort_idx]]
    k_eff_line = k_eff[idx[sort_idx]]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(x_line, T_line, 'r-', lw=2)
    axes[0, 0].set_xlabel('x (m)'); axes[0, 0].set_ylabel('Temperature (K)')
    axes[0, 0].set_title(f'Centerline T (y={y_mid:.1f}m, z={z_prof:.1f}m)')
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(x_line, mu_t_line, 'b-', lw=2)
    axes[0, 1].set_xlabel('x (m)'); axes[0, 1].set_ylabel('μ_t (Pa·s)')
    axes[0, 1].set_title('Turbulent Viscosity along Centerline')
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(x_line, k_eff_line, 'g-', lw=2)
    axes[1, 0].set_xlabel('x (m)'); axes[1, 0].set_ylabel('k_eff (W/(m·K))')
    axes[1, 0].set_title('Effective Conductivity along Centerline')
    axes[1, 0].grid(alpha=0.3)

    if 'k' in results:
        k_line = results['k'][idx[sort_idx]]
        axes[1, 1].plot(x_line, k_line, 'm-', lw=2, label='k')
        axes[1, 1].set_xlabel('x (m)'); axes[1, 1].set_ylabel('k (m²/s²)')
        axes[1, 1].set_title('Turbulent Kinetic Energy')
        axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"剖面图已保存: {save_path}")


def plot_comparison_original(results, save_path='furnace_comparison.png'):
    """
    与原简单模型对比图
    """
    nodes = results['nodes']
    T = results['T']
    k_eff = results['k_eff']
    k_rad = results['k_rad']
    k_turb = results['k_turb']

    y_mid = Ly / 2
    z_prof = Lz / 3
    y_mask = np.abs(nodes[:, 1] - y_mid) < dy / 2
    z_mask = np.abs(nodes[:, 2] - z_prof) < dz / 2
    idx = np.where(y_mask & z_mask)[0]

    if len(idx) == 0:
        return

    sort_idx = np.argsort(nodes[idx, 0])
    x_line = nodes[idx[sort_idx], 0]
    T_line = T[idx[sort_idx]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(x_line, T_line, 'r-', lw=2.5, label='Enhanced (with rad + turb)')
    ax1.set_xlabel('x (m)'); ax1.set_ylabel('Temperature (K)')
    ax1.set_title('Enhanced Model Temperature Profile')
    ax1.grid(alpha=0.3); ax1.legend()

    k_rad_line = k_rad[idx[sort_idx]]
    k_turb_line = k_turb[idx[sort_idx]]
    k_total_line = k_eff[idx[sort_idx]]

    ax2.plot(x_line, k_rad_line, 'orange', lw=2, label='k_rad (Rosseland)')
    ax2.plot(x_line, k_turb_line, 'b', lw=2, label='k_t (turbulent)')
    ax2.plot(x_line, k_total_line, 'k--', lw=2, label='k_eff total')
    ax2.axhline(y=0.05, color='gray', ls=':', label='k_gas (original)')
    ax2.set_xlabel('x (m)'); ax2.set_ylabel('Conductivity (W/(m·K))')
    ax2.set_title('Conductivity Components Comparison')
    ax2.grid(alpha=0.3); ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"对比图已保存: {save_path}")


def plot_velocity_field(results, save_path='furnace_velocity.png'):
    """
    速度场可视化
    """
    nodes = results['nodes']
    vel = results['vel']

    y_mid = Ly / 2
    y_mask = np.abs(nodes[:, 1] - y_mid) < dy / 2
    idx = np.where(y_mask)[0]

    if len(idx) == 0:
        return

    nnx_actual = len(np.unique(nodes[idx, 0]))
    nnz_actual = len(np.unique(nodes[idx, 2]))

    X_s = nodes[idx, 0].reshape((nnx_actual, nnz_actual))
    Z_s = nodes[idx, 2].reshape((nnx_actual, nnz_actual))
    U_s = vel[idx, 0].reshape((nnx_actual, nnz_actual))
    W_s = vel[idx, 2].reshape((nnx_actual, nnz_actual))
    speed = np.sqrt(U_s ** 2 + W_s ** 2)

    fig, ax = plt.subplots(figsize=(10, 4))
    stride = max(1, nnx_actual // 15)
    cf = ax.contourf(X_s, Z_s, speed, levels=30, cmap='viridis')
    ax.streamplot(X_s, Z_s, U_s, W_s, color='white', linewidth=0.8,
                  density=1.0, arrowsize=0.8)
    ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
    ax.set_title(f'Velocity Field at y={y_mid:.1f}m (streamlines)')
    fig.colorbar(cf, ax=ax, label='Speed (m/s)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"速度场图已保存: {save_path}")


def plot_all(results, prefix='furnace'):
    """
    生成所有可视化图表
    """
    plot_overview(results, f'{prefix}_overview.png')
    plot_slice_temperature(results, y_pos=Ly/2, save_path=f'{prefix}_slice.png')
    plot_centerline_profiles(results, save_path=f'{prefix}_profiles.png')
    plot_comparison_original(results, save_path=f'{prefix}_comparison.png')
    plot_velocity_field(results, save_path=f'{prefix}_velocity.png')
    print("所有可视化图表生成完毕。")
