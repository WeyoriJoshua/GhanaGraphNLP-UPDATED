# Research repository reorganization

Source commit: `d5cdd164e43f90e8c615128b4ae905e835445a39` (main).

This review branch rearranges existing tracked artifacts; no new research evidence, manuscript, author metadata, results, or datasets have been added. All original blobs and executable/file modes are intended to be retained, including duplicate copies, LFS pointers, and original control documents. Package subdirectories remain intact. `PATH_PREFIX_MAP.csv` is a deterministic migration map; entries not matching a prefix remain unchanged. The old `SOURCE_INDEX.csv` and historical manifests describe their original layout and are not updated integrity claims for the new paths. Refer to the source commit for exact historical paths.

## Operational cautions

- Git blob SHA compares tracked objects, not independently downloaded LFS payloads, dataset permissions, or experiment reproducibility.
- Scripts, notebooks, config files and manifests have not been rewritten. Review relative or absolute paths before running experiments. To reproduce the original layout, use the source commit or reverse the prefix map in a separate worktree.
- The branch does not certify that all locally held experiments are archived or that results are publication-ready. Later GhaFedTrust phases and unpublished manuscripts are not supplied by this reorganization.
- Unclassified documents are retained rather than guessed or deleted. The old review index has broader historical scope.
- The repository is currently public. This branch is a navigation change only and grants no additional licensing, redistribution, or publication permission. Do not add restricted data or unpublished artifacts without appropriate clearance.
