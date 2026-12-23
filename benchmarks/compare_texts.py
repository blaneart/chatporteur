"""
Build the text set of `chatporteur-swift record` and `compare`.

    python benchmarks/compare_texts.py prompts > prompts.jsonl
    swift/.build/release/chatporteur-swift quality NATIVE_MODEL --temperature 1 --min-p 0.005 --seed 1 \\
        < prompts.jsonl > replies.jsonl
    python benchmarks/compare_texts.py build --replies replies.jsonl --tokenizer NATIVE_MODEL/tokenizer.json

The result, compare_texts.jsonl, is kept in Git, so none of this has to be run again to measure a model. A changed file
is a different text set: record a new reference for it. Sources, all original to this repository:

    english, french, maths, tools   written for this set by Claude, which is also why no model can have seen them
    code                            this repository's own files at COMMIT, plus four files written for this set
    chat, long-chat                 prompts written for this set, replies sampled from the reference model
    long-code, long-doc             this repository's own files at COMMIT
    long-register                   generated below from a fixed seed; the end asks about lines far back

Nothing comes from the pass/fail suites next to this file.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "compare_sources"))
from chat import CHATS, LONG_CHATS  # noqa: E402
from tools import CONVERSATIONS  # noqa: E402

COMMIT = "924490eb7e16"
CORE = "swift/Sources/ChatporteurCore"
CODE = [
    # id, path, first line, number of lines
    ("co-swift-ring", f"{CORE}/Cache/ContextRowBuffer.swift", 1, 37),
    ("co-swift-stop", f"{CORE}/Server/StopSequenceFilter.swift", 1, 48),
    ("co-swift-sampler", "swift/Sources/ChatporteurAppCore/MemorySampler.swift", 1, 50),
    ("co-swift-http", "swift/Sources/ChatporteurCLI/HTTPServer.swift", 30, 50),
    ("co-metal-a", f"{CORE}/Metal/MistralShaders.metal", 200, 50),
    ("co-metal-b", f"{CORE}/Metal/MistralShaders.metal", 1200, 50),
    ("co-py-pack", "scripts/stream_pack_flash_oqh2.py", 60, 50),
    ("co-sh-app", "swift/Scripts/build_app.sh", 1, 50),
]
LONG = [
    # id, path, characters to keep, positions to score (negative counts from the end)
    ("long-code-api", f"{CORE}/Server/APIProtocol.swift", 37_000, [[1024, 1280], [2560, 2816], [-385, 0]]),
    ("long-code-disk", f"{CORE}/Cache/DiskSessionStore.swift", 37_000, [[1024, 1280], [2560, 2816], [-385, 0]]),
    ("long-doc-design", "docs/DESIGN.md", None, [[1024, 1280], [2560, 2816], [-385, 0]]),
]


def at_commit(path: str) -> str:
    return subprocess.run(["git", "show", f"{COMMIT}:{path}"], cwd=HERE.parent, check=True, capture_output=True,
                          text=True).stdout


def blocks(name: str):
    parts = re.split(r"^=== (\S+)\n", (HERE / "compare_sources" / name).read_text(encoding="utf-8"), flags=re.M)
    return [(parts[i], parts[i + 1].strip("\n")) for i in range(1, len(parts), 2)]


def register(language: str, seed: int) -> str:
    """A loan register with random entries, then questions whose answers are only in the entries."""
    rng = random.Random(seed)
    fr = language == "fr"
    names = ["Abara", "Brandt", "Castellan", "Dufresne", "Eklund", "Ferreira", "Gallo", "Hallam", "Ivers", "Jansen",
             "Kowal", "Lindgren", "Moreau", "Nakata", "Osborne", "Pereira", "Quill", "Rosen", "Sato", "Thorne"]
    things = (["la perceuse", "l'échelle", "le taille-haie", "la ponceuse", "le diable", "la bétonnière", "le niveau laser",
               "la scie sauteuse", "le nettoyeur à vapeur", "la remorque", "le poste à souder", "la débroussailleuse"] if fr else
              ["the drill", "the ladder", "the hedge trimmer", "the sander", "the sack truck", "the cement mixer",
               "the laser level", "the jigsaw", "the steam cleaner", "the trailer", "the welder", "the strimmer"])
    notes = (["rendu propre", "rendu avec un jour de retard", "lame à affûter", "câble à surveiller", "rien à signaler",
              "housse manquante"] if fr else
             ["returned clean", "returned a day late", "blade needs sharpening", "check the cable", "nothing to report",
              "cover missing"])
    lines, entries = [], []
    for n in range(1, 331 if fr else 401):
        e = (n, rng.choice(names), rng.choice(things), rng.randint(2, 48), rng.choice(notes))
        entries.append(e)
        lines.append(f"N° {n} : {e[1]} a emprunté {e[2]}, caution {e[3]} €, {e[4]}." if fr else
                     f"No. {n}: {e[1]} borrowed {e[2]}, deposit £{e[3]}, {e[4]}.")
    head = "Registre des prêts de l'outilthèque\n\n" if fr else "Loan register of the tool library\n\n"
    out = head + "\n".join(lines) + ("\n\nVérification du registre\n\n" if fr else "\n\nChecking the register\n\n")
    asked = rng.sample(entries[:280], 14)
    for n, who, what, deposit, note in asked:
        out += (f"Que dit la ligne n° {n} ? {who} a emprunté {what}, avec une caution de {deposit} € ; remarque : {note}.\n"
                if fr else
                f"What does line no. {n} say? {who} borrowed {what} and left a deposit of £{deposit}; note: {note}.\n")
    return out.rstrip("\n")


def long_prompt(paths: list[str], question: str) -> str:
    return "\n\n".join(f"<file path=\"{p}\">\n{at_commit(p)}</file>" for p in paths) + "\n\n" + question


def prompts():
    for cid, effort, text in CHATS:
        p = {"id": cid, "maxTokens": 500, "messages": [{"role": "user", "content": text}]}
        yield p | {"effort": effort} if effort else p
    for cid, effort, paths, question in LONG_CHATS:
        yield {"id": cid, "effort": effort, "maxTokens": 400,
               "messages": [{"role": "user", "content": long_prompt(paths, question)}]}


def conversation(entry) -> dict:
    cid, tools, effort, turns = entry
    messages, calls = [], 0
    for turn in turns:
        if turn[0] != "assistant":
            messages.append({"role": turn[0], "content": turn[1]})
            continue
        _, reasoning, text, uses = turn
        m = {"role": "assistant", "content": text, "toolCalls": []}
        if reasoning:
            m["reasoningContent"] = reasoning
        for name, arguments in uses:
            calls += 1
            m["toolCalls"].append({"id": f"call_{calls}", "name": name,
                                   "argumentsJSON": json.dumps(arguments, ensure_ascii=False)})
        messages.append(m)
    return {"id": cid, "category": "tools", "effort": effort, "tools": json.dumps(tools, ensure_ascii=False),
            "messages": messages}


def build(replies: Path, tokenizer: Path):
    from tokenizers import Tokenizer
    decode = Tokenizer.from_file(str(tokenizer)).decode
    for name, category in [("english.txt", "english"), ("french.txt", "french"), ("maths.txt", "maths")]:
        for cid, text in blocks(name):
            yield {"id": cid, "category": category, "text": text}
    for cid, path, first, count in CODE:
        yield {"id": cid, "category": "code", "text": "\n".join(at_commit(path).split("\n")[first - 1:first - 1 + count])}
    for cid, text in blocks("code_other.txt"):
        yield {"id": cid, "category": "code", "text": text}
    for entry in CONVERSATIONS:
        yield conversation(entry)
    answered = {r["id"]: r for r in map(json.loads, replies.read_text(encoding="utf-8").splitlines())}
    for p in prompts():
        r = answered[p["id"]]
        text = decode(r["tokens"], skip_special_tokens=False)
        if r["finish"] == "stop" and not text.endswith("</s>"):
            text += "</s>"
        # Without an effort, `quality` asks for low effort and closes the reasoning before it starts.
        if "effort" not in p:
            text = "[THINK][/THINK]" + text
        yield {"id": p["id"], "category": "long" if p["id"].startswith("long") else "chat", "effort": p.get("effort", "low"),
               "messages": p["messages"], "completion": text}
    for cid, path, size, windows in LONG:
        yield {"id": cid, "category": "long", "text": at_commit(path)[:size], "windows": windows}
    for language, seed in [("en", 11), ("fr", 12)]:
        yield {"id": f"long-register-{language}", "category": "long", "text": register(language, seed),
               "windows": [[1024, 1280], [-385, 0]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prompts")
    b = sub.add_parser("build")
    b.add_argument("--replies", type=Path, required=True)
    b.add_argument("--tokenizer", type=Path, required=True)
    b.add_argument("--out", type=Path, default=HERE / "compare_texts.jsonl")
    args = ap.parse_args()
    if args.command == "prompts":
        for p in prompts():
            print(json.dumps(p, ensure_ascii=False))
        return
    lines = [json.dumps(x, ensure_ascii=False) for x in build(args.replies, args.tokenizer)]
    # json.dumps leaves U+2028 alone, and the reader splits on newlines only, so one document is always one line.
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} documents, {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
