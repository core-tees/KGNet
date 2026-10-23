"""Analytic disk/theta rectangle references and the reflected triangle.

These implement the formulas described in the manuscript, independently of
the separately supplied reference file. The finite sinc expression removes
the corrector's removable diagonal singularity.
"""
import numpy as np


def phi(targets, sources):
    distance = np.linalg.norm(np.asarray(targets)[None] - np.asarray(sources)[:, None], axis=-1)
    with np.errstate(divide="ignore"):
        return -np.log(distance)/(2*np.pi)


def rectangle_corrector(target, source, L=500., terms=16):
    z = np.asarray(target)[:, 0] + 1j*np.asarray(target)[:, 1]
    w = complex(*source)
    scale = np.pi/(2*L)
    arguments = scale*np.stack([z-w, z+w, z-w.conjugate(), z+w.conjugate()])
    n = np.arange(terms, dtype=float)
    k = 2*n+1
    coefficients = 2*(-1.)**n*np.exp(-np.pi*(n+.5)**2)
    theta = np.sum(coefficients[:, None, None]*np.sin(k[:, None, None]*arguments[None]), axis=0)
    self_ratio = scale*np.sum((coefficients*k)[:, None]*np.sinc(k[:, None]*arguments[0][None]/np.pi), axis=0)
    with np.errstate(divide="ignore"):
        logs = np.log(np.abs(self_ratio))+np.log(np.abs(theta[1]))-np.log(np.abs(theta[2]))-np.log(np.abs(theta[3]))
    return -logs/(2*np.pi)


def corrector(name, target, sources):
    sources = np.asarray(sources, dtype=float).reshape(-1,2)
    target = np.asarray(target, dtype=float).reshape(-1,2)
    if name == "circle":
        x = (target[:,0]-250 + 1j*(target[:,1]-250))/250
        y = (sources[:,0]-250 + 1j*(sources[:,1]-250))/250
        return (np.log(250)+np.log(np.abs(1-x[None]*y[:,None].conj())))/(2*np.pi)
    if name not in ("square", "triangle"):
        raise ValueError("Analytic corrector is only available on disk/square/triangle")
    result = np.stack([rectangle_corrector(target, point) for point in sources])
    if name == "triangle":
        mirrors = 500-sources[:, ::-1]
        result -= np.stack([rectangle_corrector(target, point) for point in mirrors]) + phi(target, mirrors)
    return result

