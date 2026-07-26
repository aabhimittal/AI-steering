"""Reasoning Enhancement demo — CoT, Tree of Thoughts, and self-consistency."""

from ai_steering import chain_of_thought, get_client, self_consistency, tree_of_thoughts

QUESTION = "A farmer has 17 sheep. All but 9 die. How many sheep are left?"

if __name__ == "__main__":
    client = get_client()

    cot = chain_of_thought(client, QUESTION)
    print("=== Chain of Thought ===")
    print(cot.thinking)
    print(cot.answer)

    print("\n=== Tree of Thoughts ===")
    tot = tree_of_thoughts(client, QUESTION, num_branches=3)
    for branch in tot.branches:
        print(f"- [{branch.score:.2f}] {branch.approach}: {branch.answer}")
    print(f"\nBest answer ({tot.best.score:.2f}): {tot.best.answer}")

    print("\n=== Self-Consistency ===")
    sc = self_consistency(client, QUESTION, num_samples=5)
    print(f"votes: {sc.votes}")
    print(f"answer: {sc.answer} (agreement {sc.agreement:.0%})")
