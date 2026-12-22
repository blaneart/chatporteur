"""Held-out short-answer cases for final Turbo-vs-standard validation."""

CASES = []


def add(group, prompt, expected, history=None):
    messages = []
    if history:
        messages.extend([{"role": "user", "content": history}, {"role": "assistant", "content": "OK."}])
    messages.append({"role": "user", "content": prompt})
    CASES.append(dict(id=f"validation-{len(CASES) + 1:02}", group=group, messages=messages, expected=expected))


# Four integer problems, all with one exact result.
for question, answer in [
    ("A library has 7 shelves with 18 books each. How many books?", 126),
    ("A 2.4-kilometer route is how many meters? Return an integer.", 2400),
    ("A 5-liter tank is 3/5 full. How many liters are in it?", 3),
    ("What is the smallest integer greater than 50 divisible by both 4 and 7?", 56),
]:
    add("math", f"{question} Return only the integer.", str(answer))

# JSON values and types are part of the gold answer.
for prompt, answer in [
    (
        "Items are mug=2, plate=5, spoon=3. Return JSON with keys item_count (number of items) "
        "and units (sum of quantities).",
        {"item_count": 3, "units": 10},
    ),
    (
        "Records in order: id K has score 4, id M has score 9, id N has score 6. Return only the IDs "
        "with score at least 6, preserving input order, as a JSON array.",
        ["M", "N"],
    ),
    (
        "A device has label sensor-8, enabled yes, and owner unknown. Return JSON with label (string), "
        "enabled (boolean), and owner (null).",
        {"label": "sensor-8", "enabled": True, "owner": None},
    ),
    (
        "Values: north=12, east=7, south=15, west=9. Return JSON mapping each direction whose value "
        "is at least 9 to its value, keeping the original names.",
        {"north": 12, "south": 15, "west": 9},
    ),
]:
    add("json", f"{prompt} Return only JSON, no Markdown.", answer)

# The evaluator checks each generated expression against all supplied pairs.
for task, examples in [
    ("the number of full cartons of 6 items that fit in x items", [(19, 0, 3), (6, 0, 1), (5, 0, 0)]),
    ("the total cost of x items at y dollars each plus a fixed 4-dollar fee", [(3, 5, 19), (0, 8, 4), (7, 2, 18)]),
    ("the number of minutes in x hours and y extra minutes", [(2, 15, 135), (0, 44, 44), (6, 0, 360)]),
    ("x minus y", [(-4, 9, -13), (3, 3, 0), (12, -2, 14)]),
]:
    add(
        "code",
        f"Give one Python arithmetic expression for {task}. Use only x, y, integer constants, "
        "parentheses, and + - * // % **. Output the expression only.",
        examples,
    )

for prompt, answer in [
    ("Convert the words 'quiet silver river' to lowercase initials separated by hyphens.", "q-s-r"),
    ("Sort these labels alphabetically: birch, alder, cedar. Join with commas and no spaces.", "alder,birch,cedar"),
    ("Write 2031-11-06 as YYYY/MM/DD. Output only the date.", "2031/11/06"),
    ("Remove every digit from 'a3b10c2'. Return only the remaining characters.", "abc"),
]:
    add("format", f"{prompt} Output only the result.", answer)

for history, question, answer in [
    (
        "For the project, the launch color is amber and the backup color is violet.",
        "What is the backup color? Reply with the color only, lowercase.",
        "violet",
    ),
    (
        "My package code was RQ-81. The carrier changed it to TX-46.",
        "What is the current package code? Return the code only.",
        "TX-46",
    ),
    (
        "Mina chose Tuesday for the call. Omar chose Thursday. We agreed to use Mina's choice.",
        "Which weekday is the call? Return one word.",
        "Tuesday",
    ),
    (
        "The workshop starts at 09:35. Lunch starts at 12:10.",
        "What time does the workshop start? Return only HH:MM.",
        "09:35",
    ),
]:
    add("history", question, answer, history)
