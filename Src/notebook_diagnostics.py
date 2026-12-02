"""Keep Python warning locations readable in shared notebook and CLI output."""
from pathlib import Path
import warnings


def use_portable_warnings():
    project = Path(__file__).resolve().parent.parent

    def format_warning(message, category, filename, lineno, line=None):
        description = str(message)
        for folder, label in ((project, "."), (Path.home(), "~")):
            for prefix in (str(folder), folder.as_posix()):
                description = description.replace(prefix, label)
        return f"{category.__name__} ({Path(filename).name}, line {lineno}): {description}\n"

    warnings.formatwarning = format_warning
