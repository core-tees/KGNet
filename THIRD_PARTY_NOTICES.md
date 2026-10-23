# Third-Party Code and Data

## KGNet

Original project code retains its existing MIT license. Zexuan Xu: ORCID 0009-0002-3592-6623. R. M. Younis is listed as coauthor. Manuscript PDFs are not redistributed. No unassigned DOI, journal acceptance, or GitHub URL is asserted.

## Geo-FNO

The official mathematical implementation is retained in `experiments/recorded/geofno_official.py` and the flower vendor directory, with original MIT license at `third_party/Geo-FNO/LICENSE`. Recorded upstream commit: `d499bde15104f4ac34db6eaf57d3528a101e4ef6`. Local wrappers supply the paper's geometry, data normalization, precision and timing protocol.

## Sun et al.

Upstream: https://github.com/q1sun/SgEncd_Green_Function . Recorded commit: `b867c0e3991ce448c8f9e9a8fc75df01f6181252`.

No redistribution license was found in the available upstream checkout. Therefore its source and pretrained author assets are **not vendored**. `scripts/fetch_upstream.py --sun` performs an explicit, user-requested checkout into ignored `external/`, verifies the pinned commit, and leaves upstream copyright intact. Our reproduction wrappers and accepted measurements are included. Do not upload the fetched source or its checkpoints under the KGNet MIT license without checking permission.

## Reference Functions

The original supplied theta reference files are not redistributed. `kgnet_paper/references.py` independently implements the mathematical formula and is checked against symmetry and boundary identities. The manuscript must still cite its mathematical reference sources; a software license does not replace scholarly citation.

Frozen KGNet models, test inputs and accepted measurements are the authors' scientific artifacts. Historical output metadata can mention the original workstation paths; supported execution paths are relative to this checkout. No credentials, private correspondence, review PDFs or training-resume dumps are intentionally included.
