from __future__ import annotations

import json
import sys
from pathlib import Path

from app.config import get_settings
from app.agent.question_agent import QuestionClassifierAgent
from app.reader.question_loader import load_questions_from_txt


def main() -> int:
    settings = get_settings()
    if not settings.openai_api_key:
        print("Errore: manca OPENAI_API_KEY nelle variabili d'ambiente o nel .env", file=sys.stderr)
        return 1

    # Usa automaticamente app/data/questions.txt
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "data" / "questions.txt"

    if not input_path.exists():
        print(f"Errore: file non trovato: {input_path}", file=sys.stderr)
        return 1

    questions = load_questions_from_txt(str(input_path))
    if not questions:
        print("Nessuna domanda trovata nel file (righe vuote?)", file=sys.stderr)
        return 1

    agent = QuestionClassifierAgent()
    results = []

    for q in questions:
        res = agent.classify(q)
        results.append(
            {
                "id": q.id,
                "text": q.text,
                "predicted_subject": getattr(res.predicted_subject, "value", None) if res else None,
                "reasoning": getattr(res, "reasoning", None) if res else None,
            }
        )

    # Salva anche su file JSON in app/data/results.json
    output_path = base_dir / "data" / "results.json"
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Risultati salvati in: {output_path}")
    except Exception as e:
        print(f"Errore nel salvataggio del file JSON: {e}", file=sys.stderr)

    # Continua a stampare anche su stdout
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
