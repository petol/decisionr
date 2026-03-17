import json
import os
from datetime import datetime

from decisionr.state import GraphState


def write_output(state: GraphState, output_dir: str = "output") -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    yes_votes = [v for v in state["vote_outputs"] if v["vote"] == "yes"]
    no_votes = [v for v in state["vote_outputs"] if v["vote"] == "no"]

    report = {
        "question": state["question"],
        "final_decision": {
            "decision": state["synthesized_decision"],
            "rationale": state["synthesized_rationale"],
            "vote_tally": {
                "yes": len(yes_votes),
                "no": len(no_votes),
                "total": len(state["vote_outputs"]),
            },
        },
        "research_phase": state["research_outputs"],
        "vote_phase": state["vote_outputs"],
        "generated_at": timestamp,
    }

    json_path = os.path.join(output_dir, f"decision_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    txt_path = os.path.join(output_dir, f"decision_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        sep = "=" * 60
        f.write(f"QUESTION\n{sep}\n{state['question']}\n\n")
        f.write(f"FINAL DECISION\n{sep}\n{state['synthesized_decision']}\n\n")
        f.write(f"RATIONALE\n{sep}\n{state['synthesized_rationale']}\n\n")
        f.write(f"VOTE RESULT: {len(yes_votes)} yes / {len(no_votes)} no\n{sep}\n")
        for v in state["vote_outputs"]:
            f.write(f"[{v['vote'].upper()}] {v['agent_id']} ({v['model']}): {v['reason']}\n")
        f.write(f"\nRESEARCH SUMMARIES\n{sep}\n")
        for r in state["research_outputs"]:
            f.write(f"\n{r['agent_id']} ({r['model']})\n")
            f.write(f"Decision: {r['suggested_decision']}\n")
            f.write(f"Rationale: {r['rationale']}\n")

    return txt_path
