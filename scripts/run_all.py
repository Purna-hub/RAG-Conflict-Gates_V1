"""Run the 5-seed experiment. Usage: python scripts/run_all.py results/v3 [transductive|inductive]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccgate.experiment import main  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/v3")
mode = sys.argv[2] if len(sys.argv) > 2 else "transductive"
main(out, Path("data/raw/LLM-Knowledge-Conflict/conflictQA"), Path("data/raw/RGB/data/en_fact.json"),
     Path("data/raw/rag_conflicts/conflicts.jsonl"), Path("configs/dev_questions.json"), mode=mode)
