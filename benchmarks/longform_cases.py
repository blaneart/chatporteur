"""Long-form prompts: multi-step math, functions with hidden tests and less common facts.

Reasoning stays on and replies may run for hundreds of tokens. Only the messages, token cap and effort reach the
model. Expected answers and tests stay in Python.
"""

CASES = []
MAX_TOKENS = 512


def add(group, prompt, expected):
    number = 1 + sum(c["group"] == group for c in CASES)
    CASES.append(
        {
            "id": f"{group}-{number:02}",
            "group": group,
            "messages": [{"role": "user", "content": prompt}],
            "expected": expected,
            "maxTokens": MAX_TOKENS,
            "effort": "low",
        }
    )


for question, answer in [
    (
        "A shop buys 48 notebooks at $1.25 each and 30 pens at $0.40 each. It sells two thirds of the notebooks at "
        "$2.10, the rest at $1.60, and all the pens at $0.75. What is the total profit in cents?",
        4330,
    ),
    (
        "A tank holds 900 litres. Pipe A fills 45 litres per minute, pipe B fills 30, and a drain removes 15. A and "
        "the drain run alone for 8 minutes from empty, then B joins. How many minutes in total until the tank is full?",
        19,
    ),
    (
        "A train leaves at 09:40 and travels 126 km at 84 km/h, waits 25 minutes, then travels 95 km at 76 km/h. "
        "How many minutes after midnight does it arrive?",
        770,
    ),
    ("How many integers from 1 to 500 are divisible by 6 or by 10 but not by 15?", 101),
    (
        "A loan of $2000 grows by 10% at the end of each year. Right after each increase, $500 is repaid. How many "
        "dollars are still owed after the third repayment?",
        1007,
    ),
]:
    add(
        "longmath",
        f"{question} Work step by step, then end with a line 'Answer: N' where N is an integer.",
        answer,
    )

for task, tests in [
    (
        "merge(intervals) that takes a list of [start, end] integer lists in any order and returns the merged list "
        "sorted by start. Intervals that touch at an endpoint are merged. The input must not be modified",
        [
            ("merge([])", []),
            ("merge([[5, 8], [1, 3], [3, 4]])", [[1, 4], [5, 8]]),
            ("merge([[1, 10], [2, 3], [11, 12]])", [[1, 10], [11, 12]]),
            ("(lambda a: (merge(a), a)[1])([[4, 6], [1, 5]])", [[4, 6], [1, 5]]),
        ],
    ),
    (
        "roman(n) that converts an integer from 1 to 3999 to a Roman numeral string",
        [("roman(4)", "IV"), ("roman(1994)", "MCMXCIV"), ("roman(3999)", "MMMCMXCIX"), ("roman(40)", "XL")],
    ),
    (
        "rle(s) that run-length encodes a string as a list of (character, count) tuples, keeping order",
        [
            ("rle('')", []),
            ("rle('aabccc')", [("a", 2), ("b", 1), ("c", 3)]),
            ("rle('aba')", [("a", 1), ("b", 1), ("a", 1)]),
        ],
    ),
    (
        "search(a, x) that returns the index of the first occurrence of x in the sorted list a using binary search, "
        "or -1 if x is absent",
        [
            ("search([], 3)", -1),
            ("search([1, 2, 2, 2, 5], 2)", 1),
            ("search([1, 3, 5], 4)", -1),
            ("search([7, 7, 7], 7)", 0),
            ("search([1, 2, 9], 9)", 2),
        ],
    ),
]:
    add(
        "longcode",
        f"Write a Python function {task}. Reply with one Python code block and no other text.",
        tests,
    )

for question, answer in [
    ("What is the atomic number of hafnium?", 72),
    ("Which HTTP status code means 'Misdirected Request'?", 421),
    ("In which year was the Treaty of Tordesillas signed?", 1494),
]:
    add(
        "longfact",
        f"{question} Explain briefly, then end with a line 'Answer: N' where N is an integer.",
        answer,
    )
