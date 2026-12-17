# Historical run tracking / Theo dõi thực nghiệm

This is an archive of operational provenance, not a current training queue. The dated progress snapshots and historical validation receipt remain versioned. Do not interpret historical scheduling plans as new experimental results.

- [4 December progress](20261204.json)
- [5 December progress](20261205.json)
- [6 December completion record](20261206.json)
- [Historical validation receipt](dual_account_validation_20261205.json): recorded 276 passed tests, 42 passed subtests, one expected warning. This is a historical report, not a test rerun during cleanup.

## Local-only artifacts

Raw orchestration plans, startup receipts and test logs are preserved at their original local paths and in a separately verified private backup. They are ignored by Git as of 17 Dec 2026. Anyone needing them for audit should request authorized local copies from the group, verify the hashes below and use the original experiment contract.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `dual_account_pytest_20261205.log` | 1175 | `9ed27761cf362a0cb3642b7196c8c53d289731389df41277f6a59da24434177e` |
| `dual_account_startup_20261205.json` | 1168 | `bd9e5a97b6a548636da00c118729aceb6fcc855984363441f71d14ad2127fcac` |
| `dual_account_plan_20261205.json` | 13733 | `aba620f6da8d22a1ca5dce6e187fefcf1e05911e0947d7377bf286cf4e578336` |
| `remaining_main_plan.json` | 9336 | `744c02818781e9e665e56220b53ccd20cf0612dd7dadb5407eba0821d46385d0` |

The historical validation receipt references the original local log path. Existing Git history was not rewritten.
