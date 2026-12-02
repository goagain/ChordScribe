"""Versioned prompt files (ADR-035).

A prompt file is ``prompts/<id>.md``::

    ---
    id: review_chords
    version: 1
    description: ...
    ---
    <system>
    ...
    </system>
    <user>
    ... $variables ...
    </user>

``Prompt.ref`` = ``id@version#hash`` goes into every call record and stage cache key.
``prompts.lock.json`` pins (version, hash) per id; a test fails if content changes
without a version bump.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).parent / "prompts"
LOCK_FILE = PROMPT_DIR / "prompts.lock.json"
_SECTION = re.compile(r"<(system|user)>\n(.*?)\n</\1>", re.DOTALL)


@dataclass(frozen=True)
class Prompt:
    id: str
    version: int
    description: str
    system: str
    user: str
    sha: str

    @property
    def ref(self) -> str:
        return f"{self.id}@v{self.version}#{self.sha[:10]}"

    def render_user(self, **variables: str) -> str:
        return Template(self.user).substitute(**variables)    # missing variable -> KeyError

    def render_system(self, **variables: str) -> str:
        return Template(self.system).substitute(**variables)


def parse_prompt(text: str) -> Prompt:
    if not text.startswith("---\n"):
        raise ValueError("prompt file must start with front matter")
    _, front, body = text.split("---\n", 2)
    meta: dict[str, str] = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    sections = dict(_SECTION.findall(body))
    if "system" not in sections or "user" not in sections:
        raise ValueError(f"prompt {meta.get('id')!r} needs <system> and <user> sections")
    return Prompt(id=meta["id"], version=int(meta["version"]),
                  description=meta.get("description", ""), system=sections["system"],
                  user=sections["user"],
                  sha=hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest())


def load_prompt(prompt_id: str, directory: Path = PROMPT_DIR) -> Prompt:
    prompt = parse_prompt((directory / f"{prompt_id}.md").read_text(encoding="utf-8"))
    if prompt.id != prompt_id:
        raise ValueError(f"{prompt_id}.md declares id {prompt.id!r}")
    return prompt


def all_prompts(directory: Path = PROMPT_DIR) -> dict[str, Prompt]:
    return {p.stem: load_prompt(p.stem, directory) for p in sorted(directory.glob("*.md"))}


def lock_problems(directory: Path = PROMPT_DIR, lock_file: Path = LOCK_FILE) -> list[str]:
    """Differences between prompt files and the lock: content changed without a version bump,
    or the lock not updated after a bump."""
    lock = json.loads(lock_file.read_text(encoding="utf-8")) if lock_file.exists() else {}
    problems = []
    for pid, p in all_prompts(directory).items():
        entry = lock.get(pid)
        if entry is None:
            problems.append(f"{pid}: not in {lock_file.name} (run `chordscribe prompts --lock`)")
        elif entry["version"] == p.version and entry["sha256"] != p.sha:
            problems.append(f"{pid}: content changed but version is still v{p.version} — "
                            "bump the version")
        elif entry["version"] != p.version:
            problems.append(f"{pid}: v{p.version} not locked (lock has v{entry['version']})")
    return problems


def write_lock(directory: Path = PROMPT_DIR, lock_file: Path = LOCK_FILE) -> None:
    data = {pid: {"version": p.version, "sha256": p.sha}
            for pid, p in all_prompts(directory).items()}
    lock_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
