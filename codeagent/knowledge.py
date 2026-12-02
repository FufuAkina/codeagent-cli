from pathlib import Path

from .store import valid_id
from .tools import Workspace


class Skills:
    def __init__(self, workspace: Workspace):
        self.workspace = workspace

    def catalog(self) -> list[str]:
        skills_root = self.workspace.path('skills')
        if not skills_root.is_dir():
            return []
        return [
            entry.name
            for entry in sorted(skills_root.iterdir())
            if valid_id(entry.name) and self._skill_file(entry.name).is_file()
        ][:50]

    def _skill_file(self, name: str) -> Path:
        return self.workspace.path(f'skills/{name}/SKILL.md')

    def load(self, name: str) -> dict[str, str | int | None]:
        if not valid_id(name):
            raise ValueError('invalid skill name')
        skill_file = self._skill_file(name)
        relative_path = skill_file.relative_to(self.workspace.root).as_posix()
        return self.workspace.read_file(relative_path, lines=160)
