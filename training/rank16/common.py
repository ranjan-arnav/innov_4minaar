import hashlib
import json
from pathlib import Path


SYSTEM = (
    "Solve the reasoning puzzle. Work through the necessary deductions concisely. "
    "End with a separate line in the form ANSWER: <answer>. Put only the requested "
    "answer on that line and follow the format specified in the puzzle."
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def dump_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weight_hashes(directory):
    return {
        str(file.relative_to(directory).as_posix()): sha256(file)
        for file in sorted(Path(directory).rglob("*.safetensors"))
    }


def puzzle_text(row):
    for key in ("puzzle", "question", "input", "text", "problem", "prompt"):
        if isinstance(row.get(key), str):
            return row[key]
    raise ValueError("Expected a string puzzle field. Check the official starter schema.")


def answer_line(generation):
    _, marker, answer = generation.rpartition("ANSWER:")
    if not marker:
        return ""
    return answer.split("\n", 1)[0].strip()


def messages(puzzle, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": puzzle}]
