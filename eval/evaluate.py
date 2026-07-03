"""RAGAS evaluation harness.

Usage:
    rag eval eval/dataset.example.jsonl

Dataset format (JSONL): {"question": "...", "ground_truth": "..."}
"""

import json
from pathlib import Path

FAITHFULNESS_THRESHOLD = 0.80  # CI fails below this


def run_evaluation(dataset_path: Path, output_dir: Path) -> dict:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    from rag_assistant.graph import ask
    from rag_assistant.retriever import retrieve

    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    records = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for row in rows:
        question = row["question"]
        result = ask(question)
        contexts = [d.page_content for d in retrieve(question)]
        records["question"].append(question)
        records["answer"].append(result["answer"])
        records["contexts"].append(contexts)
        records["ground_truth"].append(row["ground_truth"])

    scores = evaluate(
        Dataset.from_dict(records),
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    summary = {metric: float(value) for metric, value in scores.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if summary.get("faithfulness", 1.0) < FAITHFULNESS_THRESHOLD:
        raise SystemExit(
            f"Faithfulness {summary['faithfulness']:.2f} below threshold {FAITHFULNESS_THRESHOLD}"
        )
    return summary
