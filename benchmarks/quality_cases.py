"""Fixed short-answer prompts. Only messages and the case ID reach the model."""

CASES = []


def add(group, prompt, expected, *, history=None):
    number = 1 + sum(c["group"] == group for c in CASES)
    messages = []
    if history:
        messages = [{"role": "user", "content": history}, {"role": "assistant", "content": "OK."}]
    messages.append({"role": "user", "content": prompt})
    CASES.append({"id": f"{group}-{number:02}", "group": group, "messages": messages, "expected": expected})


for question, answer in [
    ("37 * 43 + 19", 1610),
    ("101 * 99 - 201", 9798),
    ("(84 + 36) / 5", 24),
    ("450 minus 18% of 450", 369),
    ("17 squared minus 13 squared", 120),
    ("the remainder of 2027 divided by 17", 4),
    ("the sum of integers from 1 through 35", 630),
    ("3/8 of 144 plus 7", 61),
    ("the smallest multiple of 12 greater than 197", 204),
    ("the number of minutes from 22:47 to 01:13 the following day", 146),
]:
    add("math", f"What is {question}? Return only the integer, no punctuation.", str(answer))

add(
    "json",
    "Orders: A=12 paid, B=9 pending, C=17 paid, D=4 refunded, E=6 paid. Return only compact JSON "
    "with keys ids (paid order IDs sorted by amount descending) and total (sum of paid amounts). No Markdown.",
    {"ids": ["C", "A", "E"], "total": 35},
)
for question, answer in [
    (
        "Filter out zero stock. pear:0, plum:2, lime:4. Map remaining names to quantities.",
        {"plum": 2, "lime": 4},
    ),
    (
        "List unique lowercase colors in first-seen order: Red, blue, RED, teal, Blue.",
        ["red", "blue", "teal"],
    ),
    (
        "Sam is 8, Kim is 11, Lia is 6. Map oldest to their name and youngest to theirs.",
        {"oldest": "Kim", "youngest": "Lia"},
    ),
    ("List all even numbers in descending order: -2,5,0,9,12,4.", [12, 4, 0, -2]),
    (
        "Record: id 007, active yes, no email. Keys id (string), active (boolean), email (null).",
        {"id": "007", "active": True, "email": None},
    ),
    ("Count each letter of banana using a flat object.", {"b": 1, "a": 3, "n": 2}),
    ("Map each key to its last value: x=3 y=6 z=7 x=2 y=0. Use numbers.", {"x": 2, "y": 0, "z": 7}),
    ("List just the domains, in order: amy@foo.dev, bob@test.org.", ["foo.dev", "test.org"]),
    ("List the IDs with scores strictly above 7: A=7, B=9, C=8, D=4. Keep input order.", ["B", "C"]),
]:
    add("json", f"{question} Return only JSON. No Markdown.", answer)

# Generated expressions are interpreted by a bounded arithmetic evaluator, never executed.
for task, tests in [
    ("the square of the difference of x and y", [(3, 5, 4), (-2, 7, 81), (4, 4, 0)]),
    ("the last decimal digit of nonnegative x", [(12, 1, 2), (780, 1, 0), (9, 1, 9)]),
    ("the ceiling of x divided by y for positive integers", [(10, 3, 4), (9, 3, 3), (2, 7, 1)]),
    ("the average of x and y rounded down", [(1, 4, 2), (-4, 1, -2), (10, 10, 10)]),
    ("x minutes and y seconds converted to seconds", [(3, 2, 182), (0, 59, 59), (1, 0, 60)]),
    ("the tens digit of nonnegative x", [(120, 0, 2), (8, 0, 0), (99, 0, 9)]),
    ("the next multiple of positive y strictly greater than x", [(8, 4, 12), (11, 4, 12), (0, 7, 7)]),
    ("the sum of the first x positive integers", [(7, 0, 28), (1, 0, 1), (12, 0, 78)]),
    ("the hour after adding y hours to x on a 24-hour clock", [(23, 5, 4), (12, 12, 0), (1, 50, 3)]),
    ("the product of the two consecutive integers immediately after x", [(1, 0, 6), (0, 0, 2), (-2, 0, 0)]),
]:
    add(
        "code",
        f"Write one Python expression for {task}. Use only integer variables x, y, integer constants, "
        "parentheses and + - * // % **. Output the expression alone.",
        tests,
    )

for prompt, answer in [
    ("Reverse the letters in drawer. Answer with the word only.", "reward"),
    (
        "Sort kiwi fig peach orange by increasing length. Output comma-separated, no spaces.",
        "fig,kiwi,peach,orange",
    ),
    ("Give the initials of Ada Grace Lovelace in capitals without punctuation. Nothing else.", "AGL"),
    ("Return exactly the second and fifth characters of ABCDEF, joined without spaces.", "BE"),
    ("Convert 'red fox jumps' to uppercase snake case. Return only the result.", "RED_FOX_JUMPS"),
    ("Return only the first three primes greater than 10 separated by single spaces.", "11 13 17"),
    ("Output 2026-03-07 as DD/MM/YYYY with no extra text.", "07/03/2026"),
    ("Replace every a in abracadabra with 0. Output only the result.", "0br0c0d0br0"),
    ("Remove vowels from 'pineapple'. Return only the remaining letters in order.", "pnppl"),
    ("Write the word echo exactly three times, each on its own line. No other text.", "echo\necho\necho"),
]:
    add("format", prompt, answer)

for history, followup, answer in [
    ("My train is at 17:20. The bus is at 16:40.", "Give only the train time.", "17:20"),
    (
        "My favorite fruit was pear. It is now kiwi.",
        "Give only my current favorite fruit, lowercase.",
        "kiwi",
    ),
    (
        "Use the prefix ZX for today's tickets.",
        "Format ticket 42 as PREFIX-number. Output only the ticket.",
        "ZX-42",
    ),
    ("Blue team has 7 points and red has 12.", "Blue gains 6. Which team leads? One lowercase word.", "blue"),
    (
        "The box contains a fork, a coin, and a ring.",
        "I remove the coin and fork. What remains? One lowercase word.",
        "ring",
    ),
    (
        "Our delivery code is 00391. The invoice is 123.",
        "Return just the delivery code with leading zeros.",
        "00391",
    ),
    (
        "The Tuesday meeting moved to Friday at noon.",
        "Which day is the meeting now? Day name only.",
        "Friday",
    ),
    ("Rita lives in Rome. Pablo lives in Lima.", "Give only Pablo's city.", "Lima"),
    (
        "The word mango means yes, and lime means no.",
        "Using our code, is 7 even? Output the lowercase code word only.",
        "lime",
    ),
    ("I have 3 cats and 2 dogs.", "I adopt one more dog. How many pets now? Digits only.", "6"),
]:
    add("history", followup, answer, history=history)
