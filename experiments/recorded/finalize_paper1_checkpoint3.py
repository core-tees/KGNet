"""English checkpoint-3 delivery and validation, with optional queued diagnosis."""
from pathlib import Path
import argparse
import ast
import base64
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
import paper1_checkpoint3 as cp3


def markdown_table(frame):
    values=[]
    for _,row in frame.iterrows():
        line=[]
        for val in row:
            if isinstance(val,(float,np.floating)):
                line.append("" if np.isnan(val) else f"{val:.6g}")
            else:
                line.append(str(val))
        values.append("| "+" | ".join(line)+" |")
    return "| "+" | ".join(frame.columns)+" |\n| "+" | ".join(["---"]*len(frame.columns))+" |\n"+"\n".join(values)


def validated_tables(root):
    table=pd.read_csv(root/'wp2c.csv')
    pairs=pd.read_csv(root/'wp2c_backend_pairs.csv')
    assert len(table)==28,("wp2c",len(table))
    assert len(pairs)==18,("pairs",len(pairs))
    assert table.backend.eq(cp3.MERGED).all()
    assert not table.duplicated(['domain','q','K','M']).any()
    assert not pairs.duplicated(['domain','q','K','M','backend']).any()
    assert pairs.groupby(['domain','q','K']).size().eq(2).all()
    assert pairs.groupby(['domain','q','K']).session_id.nunique().eq(1).all()
    assert pairs.groupby(['domain','q','K']).frozen_coefficients_sha256.nunique().eq(1).all()
    assert pairs.gpu_peak_allocated_MiB.max()<7*1024
    tests=[]
    for _,row in table[table.accepted_measurement.astype(str).str.lower().ne('true')].iterrows():
        path=root/'timings'/f'wp2c_{row.domain}_q{int(row.q)}_K{int(row.K)}_M{int(row.M)}_timings.npy'
        raw=np.load(path)
        assert raw.shape==(20,) and np.isfinite(raw).all() and (raw>0).all(),path
        np.testing.assert_allclose(np.median(raw),row.b_median_s,rtol=1e-12,atol=1e-15)
        tests.append(dict(check='20 synchronized host-to-host batch means',configuration=path.stem,status='pass'))
    for _, row in pairs.iterrows():
        backend = 'merged' if row.backend == cp3.MERGED else 'parity'
        tag = f'{row.domain}_q{int(row.q)}_K{int(row.K)}_M{int(row.M)}'
        cold = [cp3.read(root/'cold'/f'{tag}_{backend}_r{i}.json') for i in range(3)]
        assert len({item['pid'] for item in cold}) == 3, (tag, backend)
        assert all(item['fit_s'] > 0 and item['plan_s'] > 0 for item in cold)
        np.testing.assert_allclose(np.median([item['offline_s'] for item in cold]), row.A_s, rtol=1e-12)
        tests.append(dict(check='three independent cold-process measurements', configuration=f'{tag}_{backend}', status='pass'))
    for row in cp3.read(root/'model_provenance.json'):
        actual=cp3.cp.digest(root/row['file'])
        assert actual==row['sha256'],row['file']
        tests.append(dict(check='accepted coefficient bytes unchanged',configuration=row['file'],status='pass'))
    for _,row in pairs[pairs.backend.eq(cp3.MERGED)].iterrows():
        assert row.max_rel_l2_diff_merged_vs_parity<1e-7,row.to_dict()
        tests.append(dict(check='paired backend relative discrepancy below 1e-7',configuration=f'{row.domain}_q{int(row.q)}_K{int(row.K)}',status='pass'))
    accepted=cp3.read(root/'accepted_records.json')
    for previous in accepted:
        new=table[(table.domain==previous['domain'])&(table.q==previous['q'])&(table.K==previous['K'])&(table.M==previous['M'])].iloc[0]
        for col in ('A_s','b_median_s','E_mean','E_median','E_max','storage_MiB'):
            np.testing.assert_allclose(new[col],previous[col],rtol=1e-12,atol=1e-15)
        tests.append(dict(check='accepted measurement retained',configuration=f"{previous['domain']}_q{previous['q']}_K{previous['K']}_M{previous['M']}",status='pass'))
        prefix = f"methodLGNN_domain{previous['domain']}_q{int(previous['q'])}_K{int(previous['K'])}_M{int(previous['M'])}_v2_r"
        cold = [cp3.read(root/'inputs/accepted/cold'/f'{prefix}{i}.json') for i in range(3)]
        np.testing.assert_allclose(np.median([item['offline_s'] for item in cold]), previous['A_s'], rtol=1e-12)
        tests.append(dict(check='accepted offline median agrees with three original cold records',configuration=prefix,status='pass'))
    pd.DataFrame(tests).to_csv(root/'validation_checks.csv',index=False)
    joined=pairs[pairs.backend.eq(cp3.MERGED)].merge(pairs[pairs.backend.eq(cp3.PARITY)],on=['domain','q','K','M'],suffixes=('_merged','_parity'))
    summary=pd.DataFrame(dict(domain=joined.domain,q=joined.q.astype(int),K=joined.K.astype(int),
        E_mean=joined.E_mean_merged,merged_b_ms=joined.b_median_s_merged*1e3,parity_b_ms=joined.b_median_s_parity*1e3,
        parity_over_merged=joined.b_median_s_parity/joined.b_median_s_merged,
        merged_storage_MiB=joined.storage_MiB_merged,parity_storage_MiB=joined.storage_MiB_parity,
        max_relative_backend_gap=joined.max_rel_l2_diff_merged_vs_parity_merged))
    summary.to_csv(root/'backend_equivalence_summary.csv',index=False)
    return table,pairs,summary


def report(root,diagnosis=None):
    table,pairs,summary=validated_tables(root)
    columns=['domain','q','K','M','E_mean','E_max','A_s','fit_s','plan_s','b_median_s','storage_MiB']
    view=table[columns].copy()
    view['b_median_ms']=view.pop('b_median_s')*1e3
    text=f'''# Paper 1 Checkpoint 3: Results and Delivery

Prepared for Zexuan Xu and R. M. Younis. Protocol: `{cp3.PROTOCOL}`.

## Main result

All 17 requested E1 configurations have been measured with the merged-image FFT backend. Together with the 11 accepted measurements, `wp2c.csv` contains all 28 required LGNN rows. The nine E2 comparisons contain 18 backend rows. In every E2 comparison the saved coefficients, 50 physical loads and in-domain evaluation points are identical. The largest relative discrepancy across all backend pairs is {summary.max_relative_backend_gap.max():.3e}; the two implementations therefore preserve the computed field to substantially better accuracy than the reported model errors.

The merged evaluation combines the physical and image source strengths before a single convolution. This changes evaluation cost and storage without changing the fitted Green representation. The measured crossover is reported directly below; a value above one in the ratio column means that the merged backend is faster for that configuration. No claim of a universal speed advantage is inferred from these timings.

{markdown_table(summary)}

## Unified error and cost data

The table below reports the mean and worst relative field error across the same 50 archived distributed loads, complete offline cost A, its fit and plan phases, median online milliseconds per query, and persistent storage. Accepted measurements retain their original values. The median of the three complete offline measurements need not equal the sum of the separate phase medians.

{markdown_table(view)}

## Measurement protocol

The workstation is an NVIDIA GeForce RTX 3070 Laptop GPU (8 GiB), AMD Ryzen 7 5800H, using PyTorch 2.8.0+cu126 in float64/complex128 with eight CPU threads and TF32 disabled. Offline A is the median of three independent processes after imports and CUDA context creation; it includes source/boundary sampling, fitting, kernel preparation and first FFT use. Online b is the median of twenty completed 50-query batch times divided by 50, after three warmup batches. `torch.cuda.synchronize()` brackets each batch, and both host-to-device input and device-to-host output transfers are included. Quartiles and all twenty timing samples are deposited. Peak allocation is kept below 7 GiB by source sub-batching, and the actual batch size is recorded.

Existing coefficients are byte-for-byte unchanged. Circle (q=2,K=3), triangle (q=2,K=3) and triangle (q=16,K=3) lacked retained coefficient files and were reconstructed using the original seed, sampling and solver under the author's explicit authorization. Their origin and comparison with saved historical errors are recorded separately. Fresh fitting is repeated solely to measure offline cost; the frozen deployment coefficients are used for every error and online test.

## Figures and supporting files

F4 is supplied as a 1000-dpi PNG, vector PDF, standalone CSV-only script, plotting CSV and offline/storage companion table; panels (a) and (b) denote circle and triangle. Its B1 and B2 values are the archived checkpoint1 results, with B1 eta locked on the tuning loads for each source count. F1-F3 and P1 remain the previously accepted figures. F5's 100 refits are verified as q=1,K=2, with sample-level source/error agreement documented in the companion CSV.

`answers_cp2.md` gives the eight written answers and code evidence. The 3D top-flux surface rule is explicitly specified as a 50 x 50 midpoint rule with weight 0.04 per node; the representation uses G times the prescribed flux on the top face. Training configurations and the archived B1 ranks/condition numbers are supplied as separate CSVs.

## Scope of the reported evidence

These results establish the accuracy, storage and cost of the reusable image representation for the operators, load families and configurations tested. Backend equivalence concerns evaluation of the same fitted representation. For nonzero boundary data the paper reports the accepted lifting experiment with its volume and lifting errors separately; accurate differentiation of an approximate Green kernel is an additional implementation requirement for the direct surface-integral route. Close timing comparisons are described using their median and quartiles.

## Remaining delivery actions

The private repository URL, unpublished reserved Zenodo DOI and author ORCID require the author's account information. The legacy Origin projects have been mapped, but automation returned a server-start error, so axis-only re-exports and the last-digit legacy plateau checks are explicitly listed in the delivery status. The archived Figure16 field arrays were not found; its original image and plotting source are retained for a data-preserving re-export. These are distinguished from the completed numerical E1-E3 tasks.
'''
    if diagnosis is not None:
        dirichlet_components(root)
        historical=diagnosis[(diagnosis.route=='learned_G_finite_difference')&(diagnosis.q==4)&(diagnosis.boundary_points==128)&np.isclose(diagnosis.step,500/128/4)]
        chosen = ((diagnosis.route.eq('exact_Poisson_kernel') & diagnosis.boundary_points.isin((128,16384)))
                  | (diagnosis.route.eq('exact_G_same_finite_difference') & diagnosis.boundary_points.eq(128)
                     & np.isclose(diagnosis.step,500/128/4))
                  | (diagnosis.route.eq('learned_G_finite_difference') & diagnosis.q.eq(4)
                     & diagnosis.boundary_points.eq(128) & np.isclose(diagnosis.step,500/128/4))
                  | (diagnosis.route.eq('learned_G_analytic_source_derivative') & diagnosis.boundary_points.eq(512)))
        rows=diagnosis.loc[chosen, ['route','q','boundary_points','step','E_w','total_field_mean_rel_l2']]
        text+='\n## Nonzero Dirichlet diagnostic\n\nThe historical value 0.399009 is the mean global relative L2 error over 50 queries, not a boundary residual or a percentage of 0.39%. The test uses g(x,y)=x^2-y^2+0.3xy+5. Even the exact Green kernel passed through the original differentiation and surface rule has lifting error 0.384407, identifying a substantial surface-evaluation error independent of learning. Source-derivative consistency of the fitted kernel is assessed separately. Representative controls follow; all controls and the vector decomposition are deposited in DIRICHLET_DIAGNOSIS_EN.md and the diagnostic CSVs.\n\n'+markdown_table(rows)+'\n'
        if len(historical):
            gap=abs(float(historical.iloc[0].total_field_mean_rel_l2)-0.39900913054590426)
            text+=f'\nThe original finite-difference route was reproduced with an absolute error-statistic discrepancy of {gap:.3e}. The diagnostic files report E_v and E_w independently, so a small combined error cannot obscure an inaccurate component.\n'
        (root/'DIRICHLET_DIAGNOSIS_EN.md').write_text(dirichlet_report(diagnosis),encoding='utf-8')
    (root/'CHECKPOINT3_RESULTS_EN.md').write_text(text,encoding='utf-8')
    repair_file = root/'dirichlet_repair/boundary_repair_summary.csv'
    if repair_file.is_file():
        repaired = pd.read_csv(repair_file)
        main = repaired[repaired.route.eq('LGNN_volume_plus_boundary_only_Poisson_lift')]
        direct = repaired[repaired.route.eq('learned_G_analytic_derivative_free_product')]
        controls = repaired[repaired.route.eq('boundary_only_Poisson_product_integration')
                            & repaired.boundary_points.eq(128)]
        text += '''
## Nonzero Dirichlet evaluation repair

The old inward source-difference surface recipe is not uniformly valid near
the boundary: its displaced sources can pass the radial location of a receiver.
Its coarse periodic trapezoid also fails to preserve constant boundary data.
These failures are reproduced with the exact disk Green function and therefore
are numerical boundary-evaluation defects, not evidence against the validated
zero-Dirichlet volume convolution.

The circle supplement now uses analytic Poisson-kernel product integration of
a boundary trigonometric interpolant. Only boundary g samples enter this
numerical lifting; no interior w is supplied. The current polynomial and an
additional nonpolynomial boundary case are checked separately. The volume
solver uses the original frozen LGNN model and the merged FFT. The direct
learned-Green route is also repaired through analytic image differentiation
and free-space product integration, but is not relabeled as an exact boundary
solver. Component and full-field errors follow.

'''+markdown_table(main[['case','q','K','boundary_points','E_w','E_v_mean','E_mean','E_max']])
        text += '\n\nDirect learned-Green surface evaluation, with numerical differentiation removed:\n\n'
        text += markdown_table(direct[['q','K','boundary_points','E_w','E_mean']])
        text += '\n\nExact disk Poisson-kernel controls using 128 boundary samples only:\n\n'
        text += markdown_table(controls[['case','boundary_points','E_w']])
        text += '''

For the large-amplitude polynomial, total relative error is reduced by its
normalizing denominator; E_v is not replaced by the much smaller E_u.
DIRICHLET_CORRECTION_EN.md supplies the mathematical derivation, failure
controls and explicit scope. The historical 0.399009 measurement, accepted
MFS lifting experiment, E1/E2 timing records and Geo-FNO results are unchanged.
Lift wall times in the supplement are diagnostic single measurements, not new
offline/online benchmark costs.
'''
        (root/'CHECKPOINT3_RESULTS_EN.md').write_text(text,encoding='utf-8')
        (root/'DIRICHLET_CORRECTION_EN.md').write_text(boundary_repair_report(root),encoding='utf-8')
    note=f'''# Checkpoint 3 Delivery Note

The merged-backend supplement is complete: 17 new E1 rows, 11 accepted rows retained, and nine E2 backend pairs. The maximum paired relative field discrepancy is {summary.max_relative_backend_gap.max():.3e}. F4, its plotting data, the offline/storage table, raw timing arrays, written answers and hash manifest are included. Geo-FNO results are reused from the accepted archive.

The private repository/DOI/ORCID entries require author account information. Legacy axis relabeling and Figure16 re-export remain explicitly documented source/export tasks. Numerical results and their provenance are ready for review.
'''
    if repair_file.is_file():
        note += '''
The nonzero Dirichlet supplement has been corrected and verified separately.
DIRICHLET_CORRECTION_EN.md distinguishes known harmonic add-back, a numerical
boundary-only circle lifting, and direct evaluation of the learned Green source
derivative. The original failed measurement and accepted MFS lifting are
retained. No E1/E2 cost measurement or Geo-FNO result was replaced.
'''
    (root/'DELIVERY_NOTE_EN.md').write_text(note,encoding='utf-8')


def boundary_repair_report(root):
    frame = pd.read_csv(root/'dirichlet_repair/boundary_repair_summary.csv')
    protocol = cp3.read(root/'dirichlet_repair/exact_G_verification/protocol.json')
    main = frame[frame.route.eq('LGNN_volume_plus_boundary_only_Poisson_lift')]
    direct = frame[frame.route.eq('learned_G_analytic_derivative_free_product')]
    exact = frame[frame.route.eq('boundary_only_Poisson_product_integration')]
    text = r'''# Nonzero Dirichlet Boundary Evaluation: Verified Correction

## What is retained and what is changed

The historical mean full-field relative L2 error 0.3990091305 remains in the
original archive. Frozen LGNN coefficients, the 50 distributed loads, M=128
evaluation grid, zero-boundary convolution, accepted MFS harmonic lifting,
Geo-FNO results and all E1/E2 timings are unchanged. The correction is confined
to the surface-evaluation supplement. All 12,892 physical disk cell centres
are evaluated; no boundary collar or source mask is excluded.

Two boundary treatments are distinguished:

1. If an exact harmonic lifting w is provided, compute uhat=vhat+w.
2. If only g is provided, compute a lifting from boundary data. On the disk
   this supplement uses exact Poisson-kernel product integration of a boundary
   trigonometric interpolant. This computes w numerically without supplying
   its interior values. It is a separate circle boundary solver, not a claim
   about the source derivative of the learned Green approximation.

An additional diagnostic retains the old learned Green representation, but
replaces its inward differences with analytic image derivatives and its
free-space surface trapezoid with product integration. Its residual error is
reported rather than hidden.

## 1. PDE decomposition

For a well-posed Poisson Dirichlet problem,

\[
-\Delta u=f,\qquad u|_\Gamma=g,
\]

define the harmonic lifting by

\[
-\Delta w=0,\qquad w|_\Gamma=g.
\]

Then v=u-w satisfies -Delta v=f and v|Gamma=0. If w is unknown, it must be
computed, not assumed nonexistent. If an arbitrary nonharmonic extension is
used instead, the volume right-hand side is f+Delta w, or f-Lw for general L.

## 2. Exact Green representation and sign

Let G be the exact Dirichlet Green function for -Delta. In the source variable,
Green's second identity for harmonic w gives

\[
-w(x)=\int_\Omega(w\Delta_sG-G\Delta_sw)\,ds
      =\int_\Gamma(g\partial_{n_s}G-G\partial_{n_s}w)\,d\ell_s.
\]

Since G(x,s)=0 on Gamma,

\[
w(x)=-\int_\Gamma g(s)\partial_{n_s}G(x,s)\,d\ell_s.
\]

The minus sign and outward normal in the original implementation are correct.
The integral is a boundary line integral in 2D, not the volume convolution.

For a disk of centre c and radius R, put r=|x-c| and
s=c+R(cos theta,sin theta). Then

\[
-\partial_{n_s}G(x,s)=P(x,s)
 =\frac{R^2-r^2}{2\pi R|x-s|^2}.
\]

## 3. Why the original inward stencil is not valid for all receivers

Write F(t)=G(x,s-tn). The derivative at t=0 is -partial_n G. The formula

\[
\frac{5F(\epsilon)-8F(2\epsilon)+3F(3\epsilon)}{2\epsilon}
 =\partial_nG+O(\epsilon^2)
\]

requires smoothness of the source dependence on the whole sampled interval.
For near-boundary x, the displaced source may approach or pass x. There is no
uniform remainder estimate when 3 epsilon exceeds the distance to the source
singularity. Here epsilon=0.9765625, while the nearest receiver has boundary
distance 0.1068343506.

This is verified without any learned kernel, using constant g=1. If
rho=R-k epsilon is the radius of the displaced source circle, the angular
mean of the exact disk Green function is

\[
\frac{1}{2\pi}\int_0^{2\pi}G(x,c+\rho e^{i\theta})\,d\theta
 =-\frac{1}{2\pi}\log\frac{\max(r,\rho)}{R}.
\]

Consequently, even with exact continuous angular integration, the old
stencil returns the constant-boundary lifting

\[
w_\epsilon(r)=\frac{R}{2\epsilon}
 \left[5\log\frac{\max(r,R-\epsilon)}R
       -8\log\frac{\max(r,R-2\epsilon)}R
       +3\log\frac{\max(r,R-3\epsilon)}R\right].
\]

If r>R-epsilon, all three logarithms are equal. Their coefficients sum to
zero, so w_epsilon=0, although the exact solution is w=1. Increasing the
number of angular quadrature points cannot repair this fixed-step error.
The saved dense-angular check at boundary distance 0.1 returns approximately
7.24e-13 instead of one. This is a decisive implementation counterexample.

## 4. Why the coarse exact-kernel trapezoid also fails

Even if the derivative is analytic, a uniform N-node trapezoid applied
directly to the sharply peaked Poisson kernel need not preserve constants.
With z=((x_1-c_1)+i(x_2-c_2))/R, its mass is exactly

\[
\sum_{j=0}^{N-1}P(x,s_j)\frac{2\pi R}{N}
 =\frac{1-|z|^{2N}}{|1-z^N|^2},
\]

which is not generally one. At the original grid the constant-boundary
relative field error is 0.1423310 for N=128. For the polynomial g, the
analytic-kernel trapezoid error is 0.2023085; combining the original stencil
and trapezoid gives 0.3844068 even with exact G.

## 5. Corrected boundary-only product integration

Let c_n=N^{-1} sum_j g(theta_j) exp(-i n theta_j), the Fourier coefficients
of the boundary trigonometric interpolant. Analytic integration of the
Poisson kernel against each resolved mode gives

\[
w_N(x)=c_0+2\operatorname{Re}\sum_{n=1}^{N/2-1}c_n z^n
            +\operatorname{Re}(c_{N/2}z^{N/2})
\]

for even N. The Nyquist mode is counted once; for odd N every positive
mode is paired. This integrates the near-singular kernel analytically
against the boundary interpolant rather than sampling its spike. For a
continuous boundary g, the maximum principle gives

\[
\|w-w_N\|_{L^\infty(\Omega)}
 \leq\|g-I_Ng\|_{L^\infty(\Gamma)}.
\]

Thus the remaining error is boundary interpolation error, not the invalid
source difference. The current degree-two harmonic polynomial is exactly
resolved, up to roundoff, by 128 boundary samples. Only its boundary samples
are passed to the numerical solver; interior polynomial values are used
solely for validation.

The extra boundary input is

\[
g(\theta)=1+0.3e^{12(\cos(\theta-0.8)-1)}+0.2\sin(7\theta).
\]

No analytic interior w is supplied for this case. Its reference uses 4096
boundary samples, with an independent 8192-sample agreement check.

'''
    text += markdown_table(exact[['case','boundary_points','E_w']])
    text += r'''

## 6. What can be repaired without replacing the learned Green function

For Phi=-(2pi)^{-1} log|x-s| on the circle,

\[
-\partial_{n_s}\Phi(x-s)=\frac{1}{4\pi R}+\frac12P(x,s).
\]

For Ghat=Phi+Hhat, the repaired source-derivative route is therefore

\[
\widehat w_N(x)=\tfrac12\operatorname{mean}_N(g)
 +\tfrac12 w_N(x)
 -\sum_j g(s_j)\partial_{n_s}\widehat H(x,s_j)\Delta\ell.
\]

The moving-image normal derivative is evaluated analytically using the
reflection Jacobian. Cell coefficients are held fixed within each source
cell. The correction removes numerical differentiation and the free-space
near-singular trapezoid, but does not impose source-side Dirichlet traces,
reciprocity, or continuity of source-cell coefficients. Those conditions
are distinct from field-side boundary-value fitting. Therefore direct use
of -partial_n Ghat is not automatically certified by a Green-value error.

'''
    text += markdown_table(direct[['q','K','boundary_points','E_w','E_mean']])
    text += r'''

## 7. Complete field results and normalization

For each of the same fifty archived loads, report

\[
E_v=\frac{\|v-\widehat v\|_2}{\|v\|_2},\quad
E_w=\frac{\|w-\widehat w\|_2}{\|w\|_2},\quad
E_u=\frac{\|v+w-\widehat v-\widehat w\|_2}{\|v+w\|_2}.
\]

'''
    text += markdown_table(main[['case','q','K','boundary_points','E_w','E_v_mean','E_mean','E_max']])
    text += f'''

For the original polynomial, the mean ratio ||v||/||u|| is approximately
8.058e-6. The very small full-field relative errors therefore do not replace
the reported volume-component errors. The additional nonpolynomial case
has a ratio of approximately 0.4363 and avoids this large-amplitude masking.

## Validation and reporting scope

Nine CPU unit tests verify constant preservation, polynomial recovery,
resolved modes, the Nyquist convention, boundary refinement, the free-space
identity, the invalid difference collar, the coarse-rule failure and target
validation. Independent analytic-derivative checks agree with the earlier
controls to the deposited tolerance. All coefficient hashes and the original
failed diagnostic hash are unchanged. The original stencil has
{protocol['points_in_invalid_FD_collar']} receivers within 3 epsilon of the
boundary; {protocol['points_with_constant_FD_limit_zero']} of these satisfy
the constant-boundary zero-output condition.

The corrected circle lifting establishes that nonzero Dirichlet data need
not produce the historical 39.9% error. It is explicitly a boundary-only
circle solver paired with the unchanged LGNN volume solver. The repaired
learned-Green diagnostic is reported separately, not silently replaced by
the analytic kernel. Single lifting wall times are diagnostics, not repeat
benchmark A/b values. Existing accepted MFS-lifting results remain intact.
'''
    return text


def dirichlet_report(frame):
    exact=frame[frame.route.eq('exact_Poisson_kernel')].sort_values('boundary_points')
    learned=frame[frame.route.str.startswith('learned') & ~frame.route.eq('learned_G_full_boundary_identity')]
    best=float(learned.E_w.min())
    text=r'''# Nonzero Dirichlet Boundary Diagnostic

The archived value 0.3990091305 is the mean full-field relative L2 error over fifty smooth distributed-source queries on the circle at M=128, q=4, K=3. It is approximately 39.9% error. The reference is the zero-Dirichlet manufactured field plus the harmonic polynomial w=x^2-y^2+0.3xy+5. The nearly identical query errors reflect the common boundary lifting, which is much larger in amplitude than the query-dependent zero-boundary field.

For L=-Delta, the exact representation is

\[
u(x)=\int_\Omega G(x,\xi)f(\xi)\,d\xi
      -\int_{\partial\Omega}g(\xi)\,\partial_{n_\xi}G(x,\xi)\,ds_\xi.
\]

The old implementation estimates the outward source-normal derivative from three inward values with epsilon=h/4=0.9765625:

\[
D_\epsilon\widehat G=
\frac{5\widehat G(x,s-\epsilon n)-8\widehat G(x,s-2\epsilon n)+3\widehat G(x,s-3\epsilon n)}{2\epsilon}.
\]

This stencil has the correct outward sign. It can cross coefficient-sharing cells, and it differentiates a kernel whose training controlled boundary values rather than source-normal derivatives. A small Green-value error does not by itself guarantee a small derivative error. In particular, the stencil's error amplification can be bounded by 8*eta/epsilon when each of its three Green values has absolute error at most eta.

In the original q=4, 128-node calculation, zero derivative stencils cross a
source-sharing cell. Cell crossing is therefore not the explanation for that
specific historical value. At 512 nodes, eight stencils cross cells, and the
finite-difference implementation deteriorates rather than improves.

The control uses the exact disk Poisson kernel

\[
-\partial_{n_s}G(x,s)=\frac{R^2-|x-c|^2}{2\pi R|x-s|^2},\qquad s\in\partial\Omega.
\]

Both this exact kernel and the exact Green function with the original finite-difference stencil use the same receiver points and boundary values. Learned-kernel analytic derivatives retain the same coefficients and differentiate the reflection map inside the corresponding source cell. No model is refitted.

## Main Findings

1. The original LGNN boundary route is reproduced: total mean field error
   0.3990091305 and harmonic lifting error 0.3990096928.
2. **Even the exact Green function gives lifting error 0.3844067635 when passed
   through the same finite-difference and 128-node integration recipe.** A large
   error is thus possible without any Green-model approximation error.
3. Using the exact analytic Poisson kernel, the 128-node rule still gives
   lifting error 0.2023084955. The nearest evaluation point is only 0.10683435
   from the boundary; the boundary arc spacing is 12.2718463, while the derivative
   step is 0.9765625. These settings do not resolve the sharp near-boundary kernel.
   With 512 nodes, the exact-kernel error more than 2h from the boundary is
   1.31e-8; most of the remaining quadrature error lies in the boundary band.
4. The learned kernel also has a source-derivative consistency error: analytic
   differentiation at q=4 with 512 nodes still gives lifting error 0.13237249.
   Field-side value fitting does not by itself certify source-normal derivatives.

These facts identify a surface-evaluation problem distinct from the validated
zero-Dirichlet volume convolution. They do not attribute the entire 39.9% to one
component. `dirichlet_error_components.csv` gives a vector-level decomposition;
the component norms are not added or subtracted as scalar errors.

The accepted, separately computed MFS harmonic-lifting experiment has
E_w=3.8032672e-6. With the LGNN volume evaluation, its total field errors are
3.8043532e-6 (q=4) and 3.8032695e-6 (q=16). Their volume-component errors E_v
remain 1.0218745e-2 and 3.5738179e-4 and are reported separately. This lifting
route, not the coarse direct surface recipe, is the existing nonzero-boundary
result accepted for Paper1. Exact harmonic add-back below is only a diagnostic
control and is not reported as a numerical solver's achieved accuracy.

'''
    text+=markdown_table(frame[['route','q','boundary_points','step','E_w','total_field_mean_rel_l2','differentiation_stencils_crossing_source_cells']])+'\n'
    text+=f'\nWith the exact Poisson kernel, increasing boundary quadrature from 128 to {int(exact.iloc[-1].boundary_points)} points changes the harmonic-field error from {exact.iloc[0].E_w:.6e} to {exact.iloc[-1].E_w:.6e}. The smallest measured learned-kernel lifting error among the tested differentiation/quadrature configurations is {best:.6e}.\n'
    text+=r'''
The `learned_G_full_boundary_identity` control restores the additional surface
term that is zero for the exact Dirichlet Green function but need not be zero
for the fitted kernel:

\[
w_{\rm boundary}(x)=-\int_\Gamma g(s)\partial_{n_s}\widehat G(x,s)\,ds
                    +\int_\Gamma\widehat G(x,s)\partial_{n_s}w(s)\,ds.
\]

Fitting the field-side trace \(\widehat G(s,\xi)\) does not impose the same
condition on the source-side trace \(\widehat G(x,s)\) without reciprocity.
Moreover, cellwise source coefficients may leave source-interface jumps;
the full Green identity then has interface terms as well. This control is
therefore a diagnostic with known analytical \(w\), not a general-purpose
boundary solver or a new corrected accuracy claim.

'''
    text+='''
The diagnosis therefore assigns the observed error to the measured surface-evaluation components rather than interpreting 0.399 as the error of the zero-boundary distributed convolution. The deposited controls distinguish boundary quadrature from kernel derivative approximation. The accepted lifting route is reported with E_v and E_w separately; substituting it for the direct Green surface term is stated as a different boundary treatment, not as a silent correction of the historical measurement.
'''
    return text


def dirichlet_components(root):
    directory = root/'dirichlet_diagnosis'
    exact = np.load(directory/'exact_harmonic_lifting_control_q4_nb0_stepNone_harmonic.npy')
    poisson = np.load(directory/'exact_Poisson_kernel_qNone_nb128_stepNone_harmonic.npy')
    finite = np.load(directory/'exact_G_same_finite_difference_qNone_nb128_step0.9765625_harmonic.npy')
    learned = np.load(directory/'learned_G_finite_difference_q4_nb128_step0.9765625_harmonic.npy')
    components = {
        'surface_quadrature_with_exact_Poisson_kernel': poisson-exact,
        'finite_difference_deviation_from_analytic_kernel_on_same_nodes': finite-poisson,
        'learned_kernel_deviation_from_exact_G_under_same_recipe': learned-finite,
    }
    total = learned-exact
    np.testing.assert_allclose(sum(components.values()), total, rtol=1e-12, atol=1e-9)
    denominator = float(np.linalg.norm(exact))
    rows = [dict(component=name, relative_L2_norm=np.linalg.norm(value)/denominator,
                 normalization='norm of exact harmonic lifting on all 12892 disk receivers')
            for name, value in components.items()]
    rows.append(dict(component='total_harmonic_field_error', relative_L2_norm=np.linalg.norm(total)/denominator,
                     normalization='same; vector sum, not sum of component norms'))
    pd.DataFrame(rows).to_csv(root/'dirichlet_error_components.csv', index=False)


def update_status(root):
    frame=pd.read_csv(root/'delivery_status.csv')
    for item in ('E1','E2','E3/F4','answer_1','answer_5','answer_6','answer_8','F5'):
        frame.loc[frame.item.eq(item),'status']='delivered'
    for item,reason in (('answer_1','Top-face quadrature and boundary-kernel evaluation documented with numbered code evidence'),
                        ('answer_5','Training, validation, boundary, Arnoldi and SVD settings deposited for each model'),
                        ('answer_6','Archived source counts, locked eta, boundary counts, ranks and condition numbers deposited'),
                        ('answer_8','Both FFT implementations, sampling, padding, batching and storage rules documented')):
        frame.loc[frame.item.eq(item),'reason']=reason
    frame.loc[frame.item.eq('repository'), ['status','reason']]=[
        'partial','Local licensed code/data and per-figure/table scripts prepared; private GitHub URL requires author account']
    frame.loc[frame.item.eq('F5'),'reason']='q=1,K=2; same 100 archived refits, sample comparison and original figure citation verified'
    for item,reason in (("answer_2","Replacement full offline phases verified; original rounded 2.58 s scope not recoverable"),
                        ("answer_3","Illustrative q,K established; legacy plateau last digits await native worksheet export"),
                        ("answer_4","Local code/data prepared; repository URL and reserved DOI require author account"),
                        ("answer_7","Author ORCID/funding and role confirmation not supplied"),
                        ("F6","49 native projects found and 41 PNG mappings established; Origin COM export failed with 0x80080005"),
                        ("Figure16","Original PNG and plot source retained; saved field arrays not found for unchanged-data re-export")):
        frame.loc[frame.item.eq(item),['status','reason']]=['partial',reason]
    frame.to_csv(root/'delivery_status.csv',index=False)
    fail=pd.read_csv(root/'failures.csv')
    if len(fail):
        fail['resolved']=fail['case'].map(lambda name:(root/'chunks'/f'{name}_completed.json').is_file())
        fail['resolution']=np.where(fail.resolved,'Missing local dependency frozen into run; configuration completed successfully','See worker log')
        fail.to_csv(root/'failures.csv',index=False)
    recovered = []
    for logfile in (root/'cold').glob('*_batch*.log'):
        message = logfile.read_text(encoding='utf-8', errors='replace')
        if any(word in message.lower() for word in ('out of memory', 'exceeds 7 gib', 'memoryerror')):
            case = logfile.stem.split('_merged_')[0].split('_parity_')[0]
            recovered.append(dict(case=case, attempt=logfile.name, status='memory_retry',
                                  resolved=(root/'chunks'/f'{case}_completed.json').is_file(),
                                  message=message[-5000:]))
    pd.DataFrame(recovered, columns=['case','attempt','status','resolved','message']).to_csv(
        root/'memory_retry_attempts.csv', index=False)


def execute_notebook(root):
    path=cp3.ROOT/'Paper1_Checkpoint3_20261005.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    ns={'__name__':'checkpoint3_notebook','display':lambda value:print(value.to_string(index=False) if isinstance(value,pd.DataFrame) else str(value))}
    executed=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code':
            continue
        source=''.join(cell['source'])
        ast.parse(source)
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(source,'Paper1_Checkpoint3_20261005.ipynb','exec'),ns)
        executed+=1
        cell['execution_count']=executed
        cell['outputs']=[dict(output_type='stream',name='stdout',text=stream.getvalue().splitlines(keepends=True))]
        if 'from plot_paper1_checkpoint3 import plot' in source:
            png = (root/'figures/F4_merged_error_cost.png').read_bytes()
            cell['outputs'].append(dict(output_type='display_data', metadata={},
                                        data={'image/png': base64.b64encode(png).decode('ascii')}))
    notebook['metadata']['checkpoint3_run_directory']=str(root)
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False),encoding='utf-8')
    shutil.copy2(path,root/path.name)


def package(root):
    target=cp3.ROOT/'outputs'/'Paper1_Checkpoint3_Results_EN_20261005'
    target.mkdir(parents=True,exist_ok=True)
    for file in root.rglob('*'):
        if not file.is_file() or file.suffix=='.pt' and 'geofno' in file.name.lower():
            continue
        relative=file.relative_to(root)
        if relative.parts[0] in ('references','__pycache__') or file.suffix=='.log':
            continue
        destination=target/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(file,destination)
    (target/'README.md').write_text('''# Paper 1 Checkpoint 3

Start with CHECKPOINT3_RESULTS_EN.md and DELIVERY_NOTE_EN.md. Detailed written answers are in answers_cp2.md; delivery_status.csv distinguishes completed computations from account-dependent or native-figure export tasks.

DIRICHLET_CORRECTION_EN.md documents the repaired nonzero Dirichlet surface
evaluation, with boundary-only and learned-kernel results distinguished.
dirichlet_repair/boundary_repair_summary.csv and boundary_repair_per_query.csv
contain the new measurements; the old failed surface route is retained in
dirichlet_diagnosis and in historical_failed_surface_route.csv. The notebook's
last section can rerun this supplement independently, without refitting models.

wp2c.csv is the sole source of the 28 merged-backend LGNN rows. wp2c_backend_pairs.csv and backend_equivalence_summary.csv compare both evaluations of identical coefficients and loads. Raw timings, cold-process phase records, frozen runtimes, fitted LGNN coefficients, seeds and load definitions are deposited. Geo-FNO weights and regenerable full-grid analytic reference arrays are excluded. Reference arrays can be regenerated from the hashed load definitions and frozen runtime.

Run plot_paper1_checkpoint3.py against this folder to redraw F4 without fitting models. The notebook provides the full computation and resume entry points. Windows numerical runtime: D:/env/greens_funcution/Scripts/python.exe on the original workstation.

Existing checkpoint1/2 archives remain unchanged. Hashes for this delivery are in file_manifest.csv. The scientific interpretation is limited to the measured configurations; no universal solver ranking is asserted.
''',encoding='utf-8')
    cp3.manifest(target)
    archive=target.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in target.rglob('*'):
            if file.is_file():
                z.write(file,str(file.relative_to(target)))
    return archive


def finish(root,diagnose=False):
    root=Path(root)
    from prepare_paper1_cp3_repository import prepare
    prepare(root)
    validated_tables(root)
    diagnosis=None
    if diagnose:
        cp3.dump(root/'finalization_progress.json',dict(status='dirichlet_diagnosis_running',time=cp3.stamp()))
        log=root/'dirichlet_diagnosis.log'
        with log.open('w',encoding='utf-8') as stream:
            subprocess.run([sys.executable,str(cp3.ROOT/'paper1_cp3_dirichlet_diagnosis.py')],stdout=stream,stderr=subprocess.STDOUT,check=True)
        diagnosis=pd.read_csv(root/'dirichlet_diagnosis/dirichlet_decomposition.csv')
    elif (root/'dirichlet_diagnosis/dirichlet_decomposition.csv').is_file():
        diagnosis=pd.read_csv(root/'dirichlet_diagnosis/dirichlet_decomposition.csv')
    report(root,diagnosis)
    update_status(root)
    execute_notebook(root)
    for name in ('finalize_paper1_checkpoint3.py', 'paper1_cp3_written_answers.py',
                 'paper1_cp3_dirichlet_diagnosis.py', 'build_paper1_checkpoint3_notebook.py',
                 'paper1_cp3_figures_audit.py', 'plot_paper1_checkpoint3.py',
                 'prepare_paper1_cp3_repository.py', 'paper1_checkpoint3.py',
                 'paper1_cp3_boundary_fix.py', 'audit_dirichlet_exact_boundary.py',
                 'test_paper1_cp3_boundary_fix.py'):
        shutil.copy2(cp3.ROOT/name, root/name)
    archive = cp3.ROOT/'outputs/Paper1_Checkpoint3_Results_EN_20261005.zip'
    cp3.dump(root/'finalization.json',dict(status='local_numerical_delivery_complete',time=cp3.stamp(),archive=str(archive),diagnosis=diagnose,
                 outstanding_items='Account identifiers, native-figure re-export and legacy plateau last-digit verification are explicit in delivery_status.csv'))
    cp3.dump(root/'finalization_progress.json',dict(status='complete',time=cp3.stamp(),archive=str(archive)))
    cp3.manifest(root)
    archive=package(root)
    print(archive,flush=True)


def follow(root):
    root=Path(root)
    print('Waiting for checkpoint3 numerical completion:',root,flush=True)
    while True:
        progress=cp3.read(root/'progress.json')
        if progress['status']=='numerical_complete':
            break
        if progress['status']=='partial_with_failures':
            # A previous failed attempt may still be present while a resumed
            # coordinator starts. Confirm the coordinator is no longer alive.
            import psutil
            launch=cp3.read(root/'launcher.json')
            if not psutil.pid_exists(launch['pid']):
                raise RuntimeError('Numerical run finished with unresolved failures; do not issue a complete report')
        time.sleep(10)
    # Reload the finalization code after the potentially long numerical run.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--diagnose',
                    '--directory', str(root)], check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('--launch-follow',action='store_true')
    parser.add_argument('--directory',type=Path)
    args=parser.parse_args()
    root=args.directory or Path(cp3.read(cp3.LATEST)['directory'])
    if args.launch_follow:
        logfile=root/'finalization.log'
        with logfile.open('a',encoding='utf-8') as stream:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--follow'],stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        cp3.dump(root/'finalization_launcher.json',dict(pid=process.pid,time=cp3.stamp()))
        cp3.dump(root/'finalization_progress.json',dict(status='waiting_for_numerical_run',time=cp3.stamp()))
        print('Queued English report and Dirichlet diagnosis; PID',process.pid)
    else:
        try:
            (follow if args.follow else lambda p:finish(p,args.diagnose))(root)
        except Exception:
            cp3.dump(root/'finalization_progress.json', dict(status='failed', time=cp3.stamp(),
                                                            error=traceback.format_exc()))
            raise
