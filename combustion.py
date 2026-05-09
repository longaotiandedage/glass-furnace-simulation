"""
燃烧模型模块
将燃烧简化为体积热源项

基于天然气燃烧的简化模型:
  CH₄ + 2O₂ → CO₂ + 2H₂O, ΔH = -55.5 MJ/kg

热源分布: 在喷枪附近区域用高斯函数描述
"""

import numpy as np
from params import *


class CombustionModel:
    """
    简化燃烧模型

    在每个喷枪位置附近添加体积热源:
    Q(x) = Σ_i Q_max_i * exp(-d_i²/(2σ²))

    其中 d_i 为距第i支喷枪的距离
    Q_max_i = η * m_dot_i * LHV / (ρ * V_eff)
    """

    def __init__(self, burner_positions_local=None):
        if burner_positions_local is not None:
            self.burner_positions = burner_positions_local
        else:
            self.burner_positions = burner_positions
        self.n_burners = len(self.burner_positions)
        self.sigma_burner = 0.35
        self.Q_total = 0.0
        self._compute_burner_power()

    def _compute_burner_power(self):
        """
        计算每支喷枪的热功率

        Q_burner = η * m_dot * LHV [W]
        """
        self.Q_burners = []
        for i in range(self.n_burners):
            Q_b = eta_comb * m_dot_fuel * LHV_CH4
            self.Q_burners.append(Q_b)
        self.Q_total = sum(self.Q_burners)
        print(f"燃烧模型: {self.n_burners} 支喷枪, 总热功率 {self.Q_total/1e6:.2f} MW")

    def heat_source(self, x, y, z):
        """
        计算位置 (x,y,z) 处的燃烧热源密度 [W/m³]

        Args:
            x, y, z: 空间坐标

        Returns:
            Q: 体积热源 [W/m³]
        """
        Q = 0.0
        for i, (bx, by, bz) in enumerate(self.burner_positions):
            dx_val = x - bx
            dy_val = y - by
            dz_val = z - bz
            d2 = dx_val ** 2 + dy_val ** 2 + dz_val ** 2
            Q += self.Q_burners[i] * np.exp(-d2 / (2.0 * self.sigma_burner ** 2))
        V_norm = (2 * np.pi * self.sigma_burner ** 2) ** 1.5
        Q /= V_norm
        return Q

    def get_heat_source_field(self, X, Y, Z):
        """
        计算网格点上的热源分布

        Args:
            X, Y, Z: 坐标网格

        Returns:
            Q: 热源密度数组
        """
        shape = X.shape
        Q = np.zeros_like(X, dtype=np.float64)
        flat = Q.ravel()
        Xf, Yf, Zf = X.ravel(), Y.ravel(), Z.ravel()

        for i in range(len(flat)):
            flat[i] = self.heat_source(Xf[i], Yf[i], Zf[i])

        return Q

    def get_burner_centerline_temperature(self, T_nodes, nodes):
        """
        获取喷枪中心线温度 (用于结果分析)
        """
        centerline_T = []
        for bx, by, bz in self.burner_positions:
            dists = np.sqrt((nodes[:, 0] - bx) ** 2 +
                            (nodes[:, 1] - by) ** 2 +
                            (nodes[:, 2] - bz) ** 2)
            idx = np.argmin(dists)
            centerline_T.append(T_nodes[idx])
        return np.array(centerline_T)


class PremixedFlamelet:
    """
    预混火焰面模型 (简化版)
    用于更精确的燃烧温度分布估算
    """

    def __init__(self):
        self.T_ad = 1950.0
        self.phi_stoich = 1.0

    def flame_temperature(self, phi):
        """
        基于当量比估算火焰温度
        """
        if phi <= 1.0:
            return self.T_ad * phi / self.phi_stoich
        else:
            return self.T_ad * (1.0 + phi) / (2.0 * self.phi_stoich)
