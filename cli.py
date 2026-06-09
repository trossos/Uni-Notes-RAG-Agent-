import argparse
import sys
from rag.ingest import ingest
from rag.search import query as query_fn
from rag.agentic import run_agent as run_agentic


def main():
    parser = argparse.ArgumentParser(prog="notes-rag", description="CLI for indexing and querying your notes")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Scan NOTES_DIRS and (re)index new/changed files")
    p_ingest.add_argument("--rebuild", action="store_true", help="Clear index and rebuild from scratch")

    p_query = sub.add_parser("query", help="Ask a question against the index")
    p_query.add_argument("question", type=str, help="Your question")
    p_query.add_argument("--k", type=int, default=5, help="Top-k passages to retrieve")

    # Agentic reasoning command
    p_agent = sub.add_parser("agent", help="Agentic reasoning: multi-query retrieval + synthesis")
    p_agent.add_argument("task", type=str, help="Task to perform (e.g., 'Compare EKF and Unscented Kalman Filter')")
    p_agent.add_argument("--k", type=int, default=4, help="Top-k passages per subquery")
    p_agent.add_argument("--max-queries", type=int, default=5, help="Max subqueries to generate")

    args = parser.parse_args()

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
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
