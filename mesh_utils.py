"""
六面体结构化网格生成模块
生成炉膛火焰空间网格，标记边界区域和燃烧器区域
"""

import numpy as np
from params import *

def create_mesh():
    """
    生成结构化六面体网格

    Returns:
        nodes: ndarray (N_nodes, 3) 节点坐标
        elements: list of 8-node connectivity
        boundary_nodes: dict of boundary node groups
        region_info: dict of region information
    """
    nnx, nny, nnz = nx + 1, ny + 1, nz + 1
    N_nodes = nnx * nny * nnz

    x = np.linspace(0, Lx, nnx)
    y = np.linspace(0, Ly, nny)
    z = np.linspace(0, Lz, nnz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    nodes = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))

    elements = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = i + j * nnx + k * nnx * nny
                n1 = n0 + 1
                n2 = n0 + 1 + nnx
                n3 = n0 + nnx
                n4 = n0 + nnx * nny
                n5 = n4 + 1
                n6 = n4 + 1 + nnx
                n7 = n4 + nnx
                elements.append([n0, n1, n2, n3, n4, n5, n6, n7])

    elements = np.array(elements, dtype=np.int32)
    nn = np.array([nnx, nny, nnz])

    boundary_nodes, region_info = _mark_regions(nodes, nn)

    print(f"网格生成完毕: {N_nodes} 节点, {len(elements)} 单元")
    return nodes, elements, boundary_nodes, region_info


def _mark_regions(nodes, nn):
    """
    标记边界节点和功能区域
    """
    nnx, nny, nnz = nn
    N_nodes = nodes.shape[0]
    tol = 1e-6

    bnd = {
        'glass_surface': [],   # z=0
        'inlet_hot': [],       # 燃烧器高温区
        'wall_x0': [],         # x=0
        'wall_xL': [],         # x=Lx
        'wall_y0': [],         # y=0
        'wall_yL': [],         # y=Ly
        'crown': [],           # z=Lz
        'burner_zones': [],    # 燃烧器区域
    }

    for nid in range(N_nodes):
        px, py, pz = nodes[nid]

        if abs(pz) < tol:
            bnd['glass_surface'].append(nid)

        if abs(pz - Lz) < tol:
            bnd['crown'].append(nid)

        if abs(px) < tol:
            bnd['wall_x0'].append(nid)
        if abs(px - Lx) < tol:
            bnd['wall_xL'].append(nid)
        if abs(py) < tol:
            bnd['wall_y0'].append(nid)
        if abs(py - Ly) < tol:
            bnd['wall_yL'].append(nid)

        for bx, by, bz in burner_positions:
            r = 0.4
            if ((px - bx) ** 2 + (py - by) ** 2 + (pz - bz) ** 2) ** 0.5 <= r:
                bnd['burner_zones'].append(nid)
                if abs(pz - bz) < r * 0.5 and ((px - bx) ** 2 + (py - by) ** 2) ** 0.5 < r * 0.8:
                    bnd['inlet_hot'].append(nid)

    region_info = {
        'n_burners': len(burner_positions),
        'burner_positions': burner_positions,
        'dx': dx, 'dy': dy, 'dz': dz,
    }

    return bnd, region_info


def get_element_centers(nodes, elements):
    """
    计算单元中心坐标
    """
    centers = np.zeros((len(elements), 3))
    for eid, elem in enumerate(elements):
        centers[eid] = nodes[elem].mean(axis=0)
    return centers


def map_nodes_to_cells(nodes, elements, field_nodes):
    """
    将节点场映射到单元中心
    """
    field_cells = np.zeros(len(elements))
    for eid, elem in enumerate(elements):
        field_cells[eid] = field_nodes[elem].mean()
    return field_cells
