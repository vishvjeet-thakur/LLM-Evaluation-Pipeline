"""
improve/optimize_prompt.py — Prompt engineering templates for ARC-Challenge.

Provides both baseline (0-shot) and optimized (3-shot CoT) prompt builders.
"""

import json


# ── Baseline: 0-shot, direct answer ─────────────────────────────────────────

def construct_baseline_prompt(question, choices):
    """
    0-shot baseline prompt. No examples, no chain-of-thought.
    Simply asks for the answer letter.
    """
    prompt = "Answer the following multiple-choice question. Reply with ONLY the letter of the correct answer.\n\n"
    prompt += f"Question: {question}\n"
    choices_text = [f"{lbl}. {txt}" for lbl, txt in zip(choices['label'], choices['text'])]
    prompt += f"Choices: {', '.join(choices_text)}\n"
    prompt += "Answer: "
    return prompt


# ── Optimized: 3-shot CoT ──────────────────────────────────────────────────

def construct_few_shot_prompt(question, choices, few_shot_pool):
    """
    Constructs an optimized prompt using Chain-of-Thought and 3-shot examples.
    """
    prompt = (
        "You are an expert AI taking a science test. For each question, "
        "provide a step-by-step reasoning (Chain of Thought), then select "
        "the correct answer.\n\n"
    )

    # Add few-shot examples
    for item in few_shot_pool[:3]:
        prompt += f"Question: {item['question']}\n"
        choices_text = [f"{lbl}. {txt}" for lbl, txt in zip(item['choices']['label'], item['choices']['text'])]
        prompt += f"Choices: {', '.join(choices_text)}\n"
        prompt += (
            f"Reasoning: Let's think step by step. The question asks for "
            f"the correct fact among the choices. The correct choice is "
            f"{item['answerKey']}.\n"
        )
        prompt += f"Answer: {item['answerKey']}\n\n"

    # Add actual question
    prompt += f"Question: {question}\n"
    choices_text = [f"{lbl}. {txt}" for lbl, txt in zip(choices['label'], choices['text'])]
    prompt += f"Choices: {', '.join(choices_text)}\n"
    prompt += "Reasoning: "

    return prompt


if __name__ == "__main__":
    print("Testing prompt generation...\n")
    question = "Which planet is closest to the sun?"
    choices = {"label": ["A", "B", "C", "D"], "text": ["Earth", "Mars", "Mercury", "Venus"]}

    print("=== BASELINE PROMPT ===")
    print(construct_baseline_prompt(question, choices))

    pool = [{"question": "What is water?", "choices": {"label": ["A"], "text": ["H2O"]}, "answerKey": "A"}]
    print("\n=== OPTIMIZED PROMPT ===")
    print(construct_few_shot_prompt(question, choices, pool))
