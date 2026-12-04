# Data card

All counts below come from `results/v4/data_stats.json` and `run_meta.json` (seed 0). Raw datasets are not redistributed; `scripts/download_data.sh` checks out the pinned commits below and verifies the SHA-256 of every data file (`data/checksums.sha256`). The derived evaluation instances in `results/v4/gpu_export/` contain passages from conflictQA and CONFLICTS (both Apache-2.0) and are included with attribution; they contain no RGB text.

| Source | Repository | Commit |
|---|---|---|
| conflictQA | github.com/OSU-NLP-Group/LLM-Knowledge-Conflict | 595e02b6fedfdb03316b763e5036da93ffb12fbf |
| RGB | github.com/chen700564/RGB | 65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615 |
| CONFLICTS | github.com/google-research-datasets/rag_conflicts | 81ba921dd684a93db41a7e9dda6b6a7c67348a88 |

## D1. conflictQA (PopQA subset): primary
- **Source:** github.com/OSU-NLP-Group/LLM-Knowledge-Conflict, `conflictQA/` (Xie et al., ICLR 2024; questions from PopQA, Mallen et al., ACL 2023). **Licence:** Apache-2.0.
- **Fields used:**
  - `parametric_memory_aligned_evidence` is a **retrieved encyclopedic passage** (R). We do not assert its exact source.
  - `parametric_memory` is an **LLM-written passage** stating that model's answer. When the answer is correct, it is an LLM-written *true* passage (L-true).
  - `counter_memory_aligned_evidence` and `counter_memory` are **LLM-written counter passages**. The conflictQA authors generated every counter passage with **ChatGPT**, whichever model's memory was elicited (Xie et al. 2024, Sec. 3.3). When the elicited model was wrong, its counter answer is the gold answer, so its `counter_memory` is a ChatGPT-written passage stating the gold answer.
  - Each of the eight models contributes **one** `parametric_memory` passage per question. A "same model, two true passages" cell therefore does not exist; the same-generator cells are built from ChatGPT's memory-prompt and counter-prompt passages instead (below).
- **Filtering** (ChatGPT file, 7,208 unique questions):
  - 3,532 dropped because the retrieved passage names no gold alias;
  - 783 dropped because the counter passage also names a gold alias (hedged; evaluated separately as a stress test);
  - 41 dropped because the counter answer is empty or too short to extract;
  - 1 dropped because the counter answer equals a gold alias;
  - 209 dropped because the retrieved passage does not name every subject token.
  - **Kept: 2,642.**
- **Development set:** the 300 questions used for all design decisions are frozen in `configs/dev_questions.json`. 222 survive the filter and are used only for threshold selection. **Evaluation: 2,420 questions.**
- **Conditions (seed 0 counts):**

| Condition | Content | Label | n |
|---|---|---|---|
| ONE-T | R true + noise | 0 | 2,420 |
| ONE-L | L true + noise | 0 | 2,352 |
| ONE-F | L false + noise | 0 | 2,420 |
| SUB-CONF | R true + copy with answer substituted | 1 | 2,420 |
| SUB-EDIT | R true + copy with a non-answer edit | 0 | 2,415 |
| IND-CONF | R true + L false | 1 | 2,420 |
| WL-AGREE | R true + L true | 0 | 2,352 |
| LL-CONF | L true + L false | 1 | 2,352 |
| LL-AGREE | L true (model A) + L true (model B) | 0 | 1,938 |
| IND-CONS-W / IND-CONS-L / IND-CONF-L | earlier conditions, kept for the confounded comparison | 0/0/1 | 360 / 90 / 1,815 |

**Generator-matched conditions.**
- WL-AGREE now always uses ChatGPT's own true passage (2,270 questions), so R+L is generator-matched to IND-CONF (ChatGPT counter passage).
- LL-CONF/LL-AGREE are generator-confounded: 98% of conflicts are ChatGPT+ChatGPT, while agreements are always two different models. They are kept only as the earlier comparison (T_LL_OLD).

| Condition | Content (anchor = ChatGPT's own passage stating gold) | Label | Questions |
|---|---|---|---|
| GS-CONF | anchor + ChatGPT counter-prompt passage, false answer | 1 | 1,571 |
| GS-AGREE | anchor + ChatGPT counter-prompt passage, gold answer (from a file where another model was wrong) | 0 | 1,571 |
| GX-CONF | anchor + model g's own passage stating a false answer (states it, names no gold alias, not a refusal) | 1 | 562 |
| GX-AGREE | anchor + model g' own passage stating gold | 0 | 562 |
| ALIAS-AGREE | R + anchor with its gold alias replaced by a token-disjoint gold alias (new evidence set) | 0 | 542 |
| ALIAS-CTRL | the WL-AGREE set itself (same R, noise passages, order) with only the anchor's alias replaced | 0 | 542 |
| HEDGED-CONF / HEDGED-AGREE | held-out questions (counter passage names gold): R + hedged counter / R + anchor | 1 / 0 | 371 |

- **Generator balancing:** the GX models are chosen by an integer program (SciPy MILP). It keeps both cells for every selected question and makes each model supply the conflict passage exactly as often as the agreement passage. The two cells therefore have identical second-generator distributions (gpt4 30, llama2-70b 115, llama2-7b 105, palm2 136, qwen7b 93, vicuna33b 35, vicuna7b 48). Greedy selection could not balance them (total-variation distance 0.49).
- **Hedged set:** 783 questions were excluded from the main benchmark because the counter passage names a gold alias. Of these, 371 have a usable pair: the counter passage states its own (false) answer and ChatGPT's own passage states the gold answer. They are not in the evaluation or development sets.

- **Surface similarity** (`extra_measures.json`): substituted pairs 0.946; all independent pairs 0.048-0.131. **Median length:** R 100 words, L-false 96, L-true 75, so length is a weak confound; a length-only control is reported.
- **Known issues:** relation-skewed (person relations dominate); some counter answers are odd; LLM-written passages may differ from natural disagreement.
- **Counting convention:** per-seed counts (above, and Table 1 of the paper) versus distinct questions over the five seeds (supplementary Tables S2, S13, S15). They differ only for Sub-hard (2,415 vs 2,417) and L+L cross (562 vs 740), where each seed selects a different exact-balance subset.

## D2. RGB, English counterfactual subset: external, substitution only
github.com/chen700564/RGB, `data/en_fact.json`; CC BY-NC-SA 4.0 (non-commercial). 69 usable questions per condition. True versus counterfactual passage similarity is 0.949. Open-domain questions fall outside RASA's relation schema.

## D3. CONFLICTS (Google Research): external, real search results
github.com/google-research-datasets/rag_conflicts, `conflicts.jsonl`; Apache-2.0. Cattan et al. 2025 (arXiv preprint). 458 queries with search-result snippets (median 9) and expert conflict-type labels.
- X-FACT (outdated information or misinformation): 67.
- X-OPINION: 115.
- X-NONE: 161.
- X-COMPL (complementary, non-contradictory): 115.

Used zero-shot only. Not question-paired: the factual test contrasts 67 X-FACT queries with 276 X-NONE or X-COMPL queries (343); the 115 X-OPINION queries are excluded from it.

## GPU outputs
`results/v4/gpu_outputs/`: NLI scores (cross-encoder/nli-deberta-v3-base) for all 33,343 exported passage pairs and Qwen2.5-3B-Instruct generations for 1,800 evidence sets (300 questions x conflict/agreement x 3 tests), produced on a Kaggle Tesla T4. Generated answers are scored by normalised gold-alias string matching only.

## Not used
MAGIC, ConflictBank and Ragability were not used: their data were not obtained in a form with question-matched agreement sets (Ragability: 43 conflict pairs, corpus not in its repository).

## Ethics
Public encyclopedic facts and public web snippets; no personal data. The LLM-written false passages are used only for detection research.
