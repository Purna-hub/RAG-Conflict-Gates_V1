# Model card: RASA and baseline gates

- **Task:** flag knowledge conflicts in a retrieved evidence set before generation (score; higher = more likely conflict).
- **RASA:** training-free and **domain-dependent**: it maps the question to one of 15 PopQA relations with an answer type, cue words and typed name/place/role/genre patterns (supplementary Table S0, Algorithm S1). Unsupported relations fall back to weak generic patterns. It is an interpretable reference for this benchmark, not a general-purpose conflict detector.
- **CPU comparators:** near-duplicate, FailSafe-style coherence, mismatch (the heuristic part of EvidenceConflict, without NLI: an ablation, not a reproduction), length and style controls, logistic regression, GBM and SCAG+ on hand-crafted features.
- **GPU baselines:** cross-encoder/nli-deberta-v3-base (maximum contradiction probability over both directions of the focal pair; untuned) and an EvidenceConflict-style hybrid (logistic regression on logit NLI and mismatch, fitted on development questions).
- **Intended use:** research on the evaluation validity of conflict gates; a cheap pre-filter, not a fact checker.
- **Known failures:** RASA falls from 0.783 to 0.643 when only the agreeing passage's answer alias changes; it is at chance on RGB open questions and not reliably better than a length heuristic on CONFLICTS (0.601 [0.528, 0.672] vs 0.570); its score is nearly binary (maximum precision 0.768). English only.
- **Compute:** RASA 0.84 ms per evidence set on one 2.1 GHz Xeon core; NLI 46 ms per passage pair on a Tesla T4.
