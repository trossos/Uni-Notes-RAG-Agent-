import argparse
import sys
import os
from rag.ingest import ingest
from rag.search import query as query_fn
from rag.agentic import run_agent as run_agentic
from rag.evaluation import run_eval


def main():
    parser = argparse.ArgumentParser(prog="notes-rag", description="CLI for indexing and querying your notes")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Scan NOTES_DIRS and (re)index new/changed files")
    p_ingest.add_argument("--rebuild", action="store_true", help="Clear index and rebuild from scratch")
    p_ingest.add_argument("--debug", action="store_true", help="Enable debug output")

    p_query = sub.add_parser("query", help="Ask a question against the index")
    p_query.add_argument("question", type=str, help="Your question")
    p_query.add_argument("--k", type=int, default=5, help="Top-k passages to retrieve")
    p_query.add_argument("--debug", action="store_true", help="Enable debug output")

    # Agentic reasoning command
    p_agent = sub.add_parser("agent", help="Agentic reasoning: multi-query retrieval + synthesis")
    p_agent.add_argument("task", type=str, help="Task to perform (e.g., 'Compare EKF and Unscented Kalman Filter')")
    p_agent.add_argument("--k", type=int, default=4, help="Top-k passages per subquery")
    p_agent.add_argument("--max-queries", type=int, default=5, help="Max subqueries to generate")
    p_agent.add_argument("--debug", action="store_true", help="Enable debug output")

    # Eval command
    p_eval = sub.add_parser("eval", help="Run evaluation over a JSONL dataset with heuristics and optional LLM judging")
    p_eval.add_argument("--data", required=True, help="Path to JSONL dataset with fields: id, question, optional gold_answer")
    p_eval.add_argument("--k", type=int, default=5, help="Top-k passages to retrieve")
    p_eval.add_argument("--mode", choices=["attributive", "extractive"], help="Override ANSWERING_MODE for eval run")
    p_eval.add_argument("--no-judge", action="store_true", help="Disable LLM judging (heuristics only)")
    p_eval.add_argument("--out", help="Write per-example results JSONL here and a .summary.json next to it")
    p_eval.add_argument("--debug", action="store_true", help="Enable debug output")

    args = parser.parse_args()

    if getattr(args, "debug", False):
        os.environ["NOTES_RAG_DEBUG"] = "1"
        print("[debug] Debug output enabled")

    if args.cmd == "ingest":
        ingest(rebuild=args.rebuild)
    elif args.cmd == "query":
        answer, used = query_fn(args.question, n_results=args.k)
        print(answer)
        if used:
            print("\nSources:")
            for m in used:
                print(f"- {m.get('source')} (p={m.get('page')}, chunk={m.get('chunk')})")
    elif args.cmd == "agent":
        try:
            answer, used, subs = run_agentic(args.task, k=args.k, max_queries=args.max_queries)
        except RuntimeError as e:
            print(str(e))
            sys.exit(1)
        print(answer)
        if subs:
            print("\nSubqueries:")
            for i, s in enumerate(subs, start=1):
                print(f"  Q{i}: {s}")
        if used:
            print("\nSources:")
            for m in used:
                print(f"- {m.get('source')} (p={m.get('page')}, chunk={m.get('chunk')})")
    elif args.cmd == "eval":
        rep = run_eval(dataset_path=args.data, out_path=args.out, n_results=args.k, mode=args.mode, do_judge=(not args.no_judge))
        print("Summary:")
        for k, v in rep["summary"].items():
            print(f"- {k}: {v}")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
