"""Copy existing ADAN8888 report artifacts into the standard weekly layout."""
from pathlib import Path
from filecmp import cmp
from shutil import copyfileobj
import argparse
import hashlib
import re


# Published reference exports; the final-run images use the same filenames.
REFERENCE_HASHES = {
    "week9_figure_nine_model_bias_variance_diagnostic.png": "9a372a1ea99c3c71abf29ce000ccd9ee31d2cbd1036fe06f94ef9dcf695b16ed",
    "week9_figure_nine_model_validation_mae.png": "55187ced6baa9641908512bb1691d4f0755518bbdc95ea3ea63902fc69ff993a",
}


def destination(relative):
    """Map an existing report file to its canonical path below Reports."""
    first, *parts = relative.parts
    match = re.fullmatch(r"week(0?[1-9]|1[01])", first, re.I)
    if match and parts:
        week = int(match[1])
    elif first.lower() in {"figures_week2", "tables_week2"}:
        week = 2
        parts.insert(0, first)
    elif first.lower() == "week1_report_figures":
        week = 1
        parts.insert(0, first)
    elif re.match(r"week0?[1-9]_report_", first, re.I) and not parts:
        week = int(re.match(r"week(\d+)", first, re.I)[1])
        parts = [first]
    else:
        return relative

    if len(parts) > 1:
        folder = parts[0].lower()
        for category in ("tables", "figures"):
            if folder in {f"week{week}_{category}", f"week{week:02d}_{category}",
                          f"{category}_week{week}", f"week{week}_report_{category}"}:
                parts[0] = category
        if folder == "week9_reference_metrics":
            if Path(parts[-1]).suffix.lower() == ".png":
                parts[:1] = ["figures", "reference"]
            else:
                parts[0] = "tables"
        elif week == 9 and folder == "tables" and len(parts) == 2 and parts[1] in REFERENCE_HASHES:
            parts[:1] = ["figures", "reference"]
    else:
        suffix = Path(parts[0]).suffix.lower()
        if suffix in {".csv", ".tsv", ".xlsx", ".json", ".marker"}:
            parts.insert(0, "tables")
        elif suffix in {".png", ".jpg", ".jpeg", ".svg", ".webp"}:
            parts.insert(0, "figures")
    return Path(f"week{week:02d}", *parts)


def migrate(reports, week9_only=False):
    misplaced = []
    planned = {}
    conflicts = []
    for source in sorted(reports.rglob("*")):
        if not source.is_file():
            continue
        target = reports / destination(source.relative_to(reports))
        if week9_only and target.relative_to(reports).parts[0] != "week09":
            continue
        if (source.parent == reports / "week09" / "tables"
                and source.name in REFERENCE_HASHES):
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != REFERENCE_HASHES[source.name]:
                conflicts.append(f"Unrecognized image in tables: {source.name}. Inspect manually.")
                continue
            misplaced.append((source, target))
        if target == source:
            continue
        existing = target if target.exists() else planned.get(target)
        if existing is None:
            planned[target] = source
        elif not existing.is_file() or not cmp(source, existing, shallow=False):
            conflicts.append(f"{source.relative_to(reports)} -> {target.relative_to(reports)}")
    if conflicts:
        raise SystemExit("Different files map to the same destination. Review before rerunning:\n"
                         + "\n".join(conflicts))

    for week in ((9,) if week9_only else range(1, 12)):
        for category in ("tables", "figures"):
            (reports / f"week{week:02d}" / category).mkdir(parents=True, exist_ok=True)
    for target, source in planned.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            try:
                copyfileobj(incoming, outgoing)
            except BaseException:
                outgoing.close()
                target.unlink()
                raise
    for source, target in misplaced:
        if cmp(source, target, shallow=False) and hashlib.sha256(source.read_bytes()).hexdigest() == REFERENCE_HASHES[source.name]:
            source.unlink()
        else:
            raise SystemExit(f"Could not verify relocated image: {source.name}")
    print(f"Report migration complete. Copied {len(planned)} files; relocated {len(misplaced)} verified table-folder images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--week9-only", action="store_true", help="Process Week 9 report files only")
    args = parser.parse_args()
    migrate(Path(__file__).resolve().parents[1] / "Reports", args.week9_only)
