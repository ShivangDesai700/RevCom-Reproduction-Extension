# RevCom Dataset Audit

- Audit timestamp (UTC): 2026-10-31T19:23:50.153238+00:00
- Input file: `data\raw\dataset.csv`
- Original dataset modified: No

## Dataset overview
- Records: 56,068
- Unique IDs: 56,068
- Duplicate ID rows: 0
- Unique patches: 47,788

## Patch associations
- Repeated patches: 6,142
- Patches with multiple distinct comments: 6,127
- Patches across multiple projects: 0
- Patches across multiple file paths: 6

## Missing values
| Column | Missing | Empty/whitespace | Missing % |
|---|---:|---:|---:|
| msg | 0 | 0 | 0.0000% |
| patch | 0 | 0 | 0.0000% |
| oldf | 0 | 0 | 0.0000% |
| path | 0 | 0 | 0.0000% |
| import_tokens | 1,202 | 0 | 2.1438% |
| methods | 27,228 | 0 | 48.5625% |

## Project distribution
| Project | Records | Percentage |
|---|---:|---:|
| ansible | 16,608 | 29.6212% |
| django | 13,021 | 23.2236% |
| elasticsearch | 9,682 | 17.2683% |
| kafka | 9,437 | 16.8313% |
| youtube-dl | 4,182 | 7.4588% |
| keras | 1,729 | 3.0838% |
| spring-boot | 934 | 1.6658% |
| RxJava | 475 | 0.8472% |

## Comment length (characters)
```text
count    56068.000000
mean       153.301081
std        197.327095
min          6.000000
25%         55.000000
50%        101.000000
75%        183.000000
95%        436.000000
99%        889.000000
max       7282.000000
```

## Interpretation notes
- Repeated patches with multiple comments must be examined before defining retrieval targets.
- Missing values have been measured, not imputed.
- No rows were deduplicated and no train/test split was created.
- These results describe the supplied CSV; they do not by themselves establish the paper's split methodology.
