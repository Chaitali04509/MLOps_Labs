"""Run the course test bench (tests/test_methods.py) against the bot using the real OpenAI API.

Usage (from inside Lab4):
    python -m src.grade --min-score 90
"""
import argparse
import os
import sys

from dotenv import load_dotenv

from src.customer_service_bot import CustomerServiceBot
from tests.test_methods import TestAICustomerServiceBot, print_test_results


def write_summary(results: dict, min_score: float) -> None:
    """Add a results table to the GitHub Actions run page"""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    lines = ["| Component | Score | Feedback |", "|---|---|---|"]
    for component, result in results["component_scores"].items():
        lines.append(f"| {component} | {result['score']} | {'; '.join(result['feedback'])} |")
    lines += ["", f"**Overall score: {results['total_score']:.2f}%** (minimum {min_score:g}%)"]

    with open(summary_path, "a") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-score", type=float, default=90.0,
                        help="Quality gate: fail if the overall score is below this")
    args = parser.parse_args(argv)

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. Add it to Lab4/.env or export it first.")
        return 1

    bot = CustomerServiceBot()
    print(f"Grading with model {bot.model}")
    results = TestAICustomerServiceBot(bot).run_all_tests()
    print_test_results(results)
    write_summary(results, args.min_score)

    if results["total_score"] < args.min_score:
        print(f"\nQUALITY GATE FAILED: score {results['total_score']:.2f}% is below {args.min_score:g}%")
        return 1

    print(f"\nQuality gate passed: score {results['total_score']:.2f}% >= {args.min_score:g}%")
    return 0


if __name__ == "__main__":
    load_dotenv()
    sys.exit(main())
