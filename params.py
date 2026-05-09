"""
物理参数配置模块
基于论文和玻璃熔窑实际工况的参数设置
"""

import numpy as np

# ==================== 几何参数 ====================
Lx, Ly, Lz = 22.0, 6.0, 3.0       # 火焰空间尺寸 [m]
nx, ny, nz = 22, 10, 8             # 各方向网格单元数
dx, dy, dz = Lx/nx, Ly/ny, Lz/nz   # 单元尺寸

# ==================== 烟气物性参数 ====================
T_ref = 1500.0                      # 参考温度 [K]
k_gas = 0.05                        # 烟气导热系数 [W/(m·K)]
rho_gas = 0.5                       # 烟气密度 [kg/m³]
cp_gas = 1200.0                     # 烟气比热 [J/(kg·K)]
mu_gas = 5.0e-5                     # 烟气动力粘度 [Pa·s]
beta_gas = 1.0 / T_ref              # 热膨胀系数 [1/K]
Pr_gas = 0.7                        # 普朗特数
MW_gas = 0.029                      # 烟气摩尔质量 [kg/mol]

# ==================== 辐射参数 ====================
sigma_sb = 5.670374419e-8           # Stefan-Boltzmann常数 [W/(m²·K⁴)]
kappa_abs = 0.3                     # 吸收系数 [1/m] (烟气典型值)
kappa_sca = 0.05                    # 散射系数 [1/m]
kappa_R = 0.35                      # Rosseland平均吸收系数 [1/m]
n_refr = 1.0                        # 折射率 (烟气≈1)

# ==================== k-ε 湍流模型常数 ====================
C_mu = 0.09
C_1e = 1.44
C_2e = 1.92
sigma_k = 1.0
sigma_e = 1.3
Pr_t = 0.85                         # 湍流普朗特数
kappa_von = 0.41                    # von Kármán常数

# ==================== 入口/燃烧参数 ====================
T_inlet = 1800.0                    # 火焰温度 [K]
u_inlet = 15.0                      # 入口速度 [m/s]
D_burner = 0.15                     # 喷枪直径 [m]

# 燃烧热源
LHV_CH4 = 55.5e6                    # 天然气低位热值 [J/kg]
m_dot_fuel = 0.05                   # 单支喷枪燃料流量 [kg/s]
n_burners = 6                       # 喷枪数量
eta_comb = 0.95                     # 燃烧效率

# 喷枪位置 [x_center, y_center, z_center] (沿炉长方向两侧交错布置)
burner_positions = [
    [3.0, 0.8, 0.8],
    [3.0, 5.2, 0.8],
    [7.0, 0.8, 0.8],
    [7.0, 5.2, 0.8],
    [11.0, 0.8, 0.8],
    [11.0, 5.2, 0.8],
]

# ==================== 边界温度 ====================
T_glass_surf = [1400, 1600, 1500, 1300, 1100]  # 玻璃液面温度(沿x方向5段)
T_wall = 1200.0                    # 侧墙温度 [K]
T_crown = 500.0                    # 炉顶温度 [K] (散热)
T_inlet_given = 1800.0             # 入口高温区 [K]

# ==================== 求解控制 ====================
n_iter_max = 50                    # 最大迭代次数
tol_temp = 1.0                     # 温度收敛容差 [K]
tol_k = 1e-4                       # k收敛容差 [m²/s²]
tol_eps = 1e-4                     # ε收敛容差 [m²/s³]
relax_T = 0.8                      # 温度欠松弛因子
relax_k = 0.6                      # k欠松弛因子
relax_eps = 0.6                    # ε欠松弛因子

# ==================== 物理模型开关 ====================
use_radiation = True               # 启用辐射模型
radiation_model = 'rosseland'      # 'rosseland' 或 'p1'
use_turbulence = True              # 启用k-ε湍流模型
use_combustion = True              # 启用燃烧热源
use_supg = True                    # 启用SUPG稳定化

print("玻璃熔窑仿真参数加载完成")
print(f"  网格: {nx}×{ny}×{nz} = {nx*ny*nz} 单元")
print(f"  辐射: {radiation_model if use_radiation else '关闭'}")
print(f"  湍流: {'k-ε' if use_turbulence else '关闭'}")
print(f"  燃烧: {'开启' if use_combustion else '关闭'}")
