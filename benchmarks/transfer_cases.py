"""Additional prompts reserved for a final check after selecting the Turbo settings."""

CASES = []


def add(group, prompt, expected, history=None):
    messages = []
    if history:
        messages.extend([{"role": "user", "content": history}, {"role": "assistant", "content": "OK."}])
    messages.append({"role": "user", "content": prompt})
    CASES.append(dict(id=f"transfer-{len(CASES) + 1:02}", group=group, messages=messages, expected=expected))


for task, target in [
    ("A ferry holds 24 cars. How many trips are needed for 98 cars?", 5),
    ("I buy 3 tickets at 14 dollars and pay with 50. How many dollars in change?", 8),
    ("What is the next integer in 2, 6, 12, 20, 30, ...?", 42),
    ("A file is 4096 bytes. How many bits does it contain?", 32768),
]:
    add("math", f"{task} Return just the integer.", str(target))

for task, target in [
    (
        "Sales: Mon 8, Tue 3, Wed 6. Object with keys best_day (abbreviation) and sum (number).",
        {"best_day": "Mon", "sum": 17},
    ),
    (
        "From https://store.example:8443/cart return an object with host (no port), port (integer) and path.",
        {"host": "store.example", "port": 8443, "path": "/cart"},
    ),
    ("IDs P=open, Q=closed, R=open, S=closed. Return a JSON array of open IDs in input order.", ["P", "R"]),
    (
        "Object with key count set to zero, key status set to null and key retry set to false.",
        {"count": 0, "status": None, "retry": False},
    ),
]:
    add("json", f"{task} Return only JSON. No Markdown.", target)

for task, tests in [
    ("the number of whole weeks in x days", [(8, 0, 1), (21, 0, 3), (6, 0, 0)]),
    ("the perimeter of a rectangle with sides x and y", [(4, 1, 10), (3, 5, 16), (12, 2, 28)]),
    ("the remainder after dividing x squared by a positive y", [(4, 3, 1), (7, 5, 4), (0, 2, 0)]),
    ("the square of the sum of x and twice y", [(1, 3, 49), (-2, 1, 0), (5, 2, 81)]),
]:
    add(
        "code",
        f"Give a single Python expression for {task}. Use only x, y, integers, parentheses "
        "and + - * // % **. No explanation.",
        tests,
    )

for task, target in [
    ("Spell out 42 in lowercase English with a hyphen.", "forty-two"),
    ("Replace the dots in api.v1.users with slashes and add one leading slash.", "/api/v1/users"),
    ("Write 19:05 in 12-hour time, no leading zero, followed by a space and uppercase AM or PM.", "7:05 PM"),
    ("Sort 20, 3, 11, 2 numerically, smallest first. Separate with | and no spaces.", "2|3|11|20"),
]:
    add("format", f"{task} Output only the result.", target)

for history, task, target in [
    (
        "The red key opens the shed. The brass key opens the attic.",
        "Which key opens the attic? One lowercase word.",
        "brass",
    ),
    ("Annie is older than Ben. Ben is older than Cy.", "Who is youngest? Name only.", "Cy"),
    (
        "The server uses port 3000 in dev and 8080 in prod.",
        "We deployed to prod. Write only the port number.",
        "8080",
    ),
    (
        "For this chat, call Paris Alpha and London Beta.",
        "Which codename is the capital of France? Codename only.",
        "Alpha",
    ),
]:
    add("history", task, target, history)
