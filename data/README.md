# Data

Raw datasets are downloaded, not stored in this repository:

```bash
bash scripts/download_data.sh
```

The script clones each source repository into `data/raw/`, checks out the pinned commit and verifies every file it uses against `checksums.sha256`. It stops if any file differs.

| File | Content |
|---|---|
| `conflictqa_commit.txt` | pinned commit of github.com/OSU-NLP-Group/LLM-Knowledge-Conflict (conflictQA, Apache-2.0) |
| `conflicts_commit.txt` | pinned commit of github.com/google-research-datasets/rag_conflicts (CONFLICTS, Apache-2.0) |
| `rgb_commit.txt` | pinned commit of github.com/chen700564/RGB (RGB, CC BY-NC-SA 4.0) |
| `checksums.sha256` | SHA-256 of the 10 data files used |

The evaluation instances built from these sources are included in `../results/v4/gpu_export/`; they are exactly the instances on which all gates were compared. That folder contains:

- `instances.csv.gz`: one row per evidence set (split, seed, question, condition, label, generators);
- `pairs.jsonl.gz`: the passage pairs scored by the NLI model;
- `downstream.jsonl.gz`: the evidence sets used for gated generation.

These files contain passages from conflictQA and CONFLICTS (both Apache-2.0) and no RGB text. See `../DATA_CARD.md` for construction details, filtering counts and licences.
