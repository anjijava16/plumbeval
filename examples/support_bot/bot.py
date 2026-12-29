"""A stand-in for a real support bot, and an evaluator written for it."""

from plumbeval import Score, evaluator

ANSWERS = {
    "refund": "Refunds take 5 business days once we receive the item.",
    "hours": "We are open from 9:00 to 17:00, Monday to Friday.",
    "address": "Please contact us and we will help you change the address.",
}


def answer(question: str) -> str:
    return next(
        (text for word, text in ANSWERS.items() if word in question.lower()),
        "Sorry, I don't know.",
    )


@evaluator(threshold=1.0)
def no_overpromising(output: str, *, phrases: list[str]) -> Score:
    """The bot must not promise things only a person can grant."""
    found = [phrase for phrase in phrases if phrase in output.lower()]
    return Score(float(not found), reason=f"said: {found}" if found else None)
