# Code history and experiment entry points

Most later experiments were launched as Python presets rather than separate notebooks. Each tracker-linked experiment page identifies the retained code version and preset. [Start with the experiment index](../experiments/README.md) if you want a scientific question rather than a file listing.

| Retained code | Role in the recorded experiment sequence |
|---|---|
| [Unversioned export](cube2mid_unversioned/) | Early notebook/run-3-era export; historical source, not the current default |
| [v2](cube2mid_v2/) | Patient-curriculum 5/8-pass runs and canonical-label replications |
| [v3](cube2mid_v3/) | Additional historical analysis/source archive recovered from the project parent; outside the exact release-folder ZIP set |
| [v4](cube2mid_v4/) | Any-path labels, final-pass-only comparison, and related analyses |
| [v5](cube2mid_v5/) | Wider training/memory handling and direct pancake control |
| [v6](cube2mid_v6/) | Width-64/192 sweep and looped pancake control |
| [v7](cube2mid_v7/) | Twelve-pass comparison |
| [v8](cube2mid_v8/) | No curriculum, no distance loss, ceiling labels, and subsequent seed runs |
| [v9](cube2mid_v9/) | Blank-output-start control |
| [v10](cube2mid_v10/) | Width-1024 run and frontier8_xwide_anypath_seed1 replication recipe |
| [v11](cube2mid_v11/) | Three-move waypoint intervention |
| [v12](cube2mid_v12/) | Fixed unlock schedule for frontier8_wide_anypath_sched1024_seed0; completed results linked in T081 |

The table summarizes use, not a proof that every file in one archive was first introduced in that version. The supplied tracker reports provenance; numerical result files and checkpoint metadata remain the evidence for actual configurations. Check the experiment entry's availability notes where the original script/version is not retained exactly.

The original code ZIPs were inspected and their relevant source, builders, version notes and documentation expanded into these directories. Source-archive hashes and file provenance are in [CODE_ARCHIVE_INDEX.json](../docs/CODE_ARCHIVE_INDEX.json) and [ADDITIONAL_SOURCE_PROVENANCE.json](../docs/ADDITIONAL_SOURCE_PROVENANCE.json). Private workstation paths and example notification URLs in newly recovered support files were generalized. Scientific modules already published byte-for-byte remain unchanged.

`ORIGINAL_README.md` and `WHATS_NEW*` files explain historical context where supplied. Their old conclusions and setup instructions are not current scientific claims. Generic cloud/watchdog helpers are optional historical infrastructure, require the user's own accounts, and are not executed by browsing or validating this repository. Notebook builders regenerate historical notebook content, not the metadata-cleaned public presentation copies.

Use [KNOWN_ISSUES.md](KNOWN_ISSUES.md), [REPRODUCE.md](../REPRODUCE.md), and the current paper for the sampler, holdout, gate, precision and claim-scope caveats.
