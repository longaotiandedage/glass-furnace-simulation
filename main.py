"""
玻璃熔窑全耦合仿真主程序
=======================================
物理模型:
  - 能量方程: 稳态导热-对流 (有限元法)
  - 辐射传热: Rosseland/P1 等效导热系数
  - 湍流模型: 标准 k-e 模型
  - 燃烧模型: 简化体积热源

求解器: 分离式迭代耦合求解
网格: 8节点六面体结构化网格
=======================================
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import matplotlib
matplotlib.use('Agg')

from params import *
from mesh_utils import create_mesh
from coupled_solver import CoupledSolver
from visualize import plot_all


def main():
    print("=" * 60)
    print("  Enhanced Glass Furnace Simulation")
    print("  * Rosseland/P1 Radiation Model")
    print("  * k-e Turbulence Model")
    print("  * Simplified Combustion Model")
    print("=" * 60)

    nodes, elements, boundary_nodes, region_info = create_mesh()

    solver = CoupledSolver(nodes, elements, boundary_nodes, region_info)

    results = solver.solve()

    print("\n" + "=" * 60)
    print("  Generating visualization...")
    print("=" * 60)

    try:
        plot_all(results, prefix='furnace_enhanced')
    except Exception as e:
        print(f"Visualization warning: {e}")

    print("\n" + "=" * 60)
    print("  Simulation complete!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - furnace_enhanced_overview.png    (overview)")
    print("  - furnace_enhanced_slice.png       (temperature slice)")
    print("  - furnace_enhanced_profiles.png    (centerline profiles)")
    print("  - furnace_enhanced_comparison.png  (property comparison)")
    print("  - furnace_enhanced_velocity.png    (velocity field)")

    return results


if __name__ == "__main__":
    results = main()
