"""Complete undefined coarse-grid SW ghost interpolation, without changing LU.

Existing axial ghost choices are retained. Undefined ghosts use a diagonal
arm, or a two-cell arm at acute corners, to the physical Dirichlet boundary.
"""
import numpy as np
from scipy.sparse import coo_matrix
import shortley_weller_point as sw


def interpolation_plan(system, targets):
    targets=np.asarray(targets,dtype=np.float64)
    points=system["points"]
    if len(points)==len(targets) and np.array_equal(points,targets):
        return dict(identity=True)
    h,M,geometry=system["h"],system["M"],system["geometry"]
    fractional=(targets-geometry.bbox_min)/h-.5
    lower=np.floor(fractional).astype(int)
    theta=fractional-lower
    rows,cols,values=[],[],[]
    boundary_rows,boundary_points,boundary_values=[],[],[]
    diagonal_count,extended_count=0,0
    axial=((1,0),(-1,0),(0,1),(0,-1))
    diagonal=((1,1),(-1,1),(1,-1),(-1,-1))
    extended=tuple((dx,dy) for dy in range(-2,3) for dx in range(-2,3)
                   if max(abs(dx),abs(dy))==2)
    for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
        ij=lower+[dx,dy]
        weight=(theta[:,0] if dx else 1-theta[:,0])*(theta[:,1] if dy else 1-theta[:,1])
        nonzero=weight>1e-15
        in_grid=np.all((ij>=0)&(ij<M),axis=1)
        node=np.full(len(targets),-1,dtype=np.int64)
        node[in_grid]=system["lookup"][ij[in_grid,1]*M+ij[in_grid,0]]
        internal=(node>=0)&nonzero
        rows.extend(np.flatnonzero(internal)); cols.extend(node[internal]); values.extend(weight[internal])
        missing=np.flatnonzero((node<0)&nonzero)
        if not len(missing):
            continue
        best_t=np.full(len(missing),-np.inf)
        best_node=np.full(len(missing),-1,dtype=int)
        best_boundary=np.zeros((len(missing),2))
        for family in (axial,diagonal,extended):
            eligible=np.ones(len(missing),dtype=bool) if family is axial else best_node<0
            if family is diagonal:
                diagonal_count+=int(eligible.sum())
            elif family is extended:
                extended_count+=int(eligible.sum())
            for direction in family:
                direction=np.asarray(direction,dtype=np.int64)
                neighbour=ij[missing]+direction
                valid=np.all((neighbour>=0)&(neighbour<M),axis=1)
                near=np.full(len(missing),-1,dtype=int)
                near[valid]=system["lookup"][neighbour[valid,1]*M+neighbour[valid,0]]
                valid &= (near>=0)&eligible
                if not np.any(valid):
                    continue
                index=np.flatnonzero(valid)
                inside=points[near[index]]
                length=float(np.linalg.norm(direction))*h
                unit=direction/np.linalg.norm(direction)
                arm=sw.cut_distance(geometry,inside,-unit,length)
                fraction=arm/length
                improve=fraction>best_t[index]
                chosen=index[improve]
                best_t[chosen]=fraction[improve]
                best_node[chosen]=near[chosen]
                best_boundary[chosen]=inside[improve]-arm[improve,None]*unit
        if np.any(best_node<0):
            unresolved=missing[best_node<0]
            raise RuntimeError(
                f"SW ghost interpolation lacks a physical neighbour within two cells: "
                f"{geometry.name} M={M}, ghost={ij[unresolved[:4]].tolist()}, "
                f"targets={targets[unresolved[:4]].tolist()}"
            )
        stable=best_t>1e-8
        inverse=np.where(stable,1/np.maximum(best_t,1e-8),1)
        rows.extend(missing); cols.extend(best_node); values.extend(weight[missing]*(1-inverse))
        boundary_rows.extend(missing); boundary_points.extend(best_boundary); boundary_values.extend(weight[missing]*inverse)
    matrix=coo_matrix((values,(rows,cols)),shape=(len(targets),len(points))).tocsr()
    boundary_points=np.asarray(boundary_points,dtype=float).reshape(-1,2)
    boundary_map=coo_matrix((boundary_values,(boundary_rows,np.arange(len(boundary_rows)))),
                           shape=(len(targets),len(boundary_rows))).tocsr()
    return dict(identity=False,matrix=matrix,boundary_map=boundary_map,cut_points=boundary_points,
                ghost_terms=len(boundary_points),diagonal_ghost_terms=diagonal_count-extended_count,
                extended_ghost_terms=extended_count,
                note="bilinear; unchanged axial SW ghosts; diagonal/two-cell cut extension only where axial neighbour is absent")
