"""~1-minute smoke test: one seed on 120 evaluation questions (transductive)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.experiment import run_seed, split_items  # noqa: E402
from ccgate.features import IDF  # noqa: E402

items, ev, dv, _ = split_items(Path("data/raw/LLM-Knowledge-Conflict/conflictQA"), Path("configs/dev_questions.json"))
idf = IDF([i.pm for i in items] + [i.cm for i in items])
r = run_seed(0, ev[:120], dv[:30], Path("data/raw/RGB/data/en_fact.json"),
             Path("data/raw/rag_conflicts/conflicts.jsonl"), idf)
assert r["scores"].RASA.notna().all()
print(f"smoke ok: {len(r['scores'])} evidence sets in {r['seconds']:.0f}s")
