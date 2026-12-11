"""Refresh the generated blocks of results_round2.md: text between `<!-- include: PATH -->` and `<!-- /include -->`
is replaced by the content of PATH (relative to the repository), or by a "pending" line while PATH does not exist."""
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
PATTERN = re.compile(r"(<!-- include: (\S+) -->\n).*?(<!-- /include -->)", re.DOTALL)


def block(match: re.Match) -> str:
    path = EXP / match.group(2)
    body = path.read_text().strip() + "\n" if path.exists() else "_Pending._\n"
    return f"{match.group(1)}\n{body}\n{match.group(3)}"


target = EXP / "results_round2.md"
target.write_text(PATTERN.sub(block, target.read_text()))
