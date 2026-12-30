"""Execute the notebook, retain its outputs and refresh the README results."""
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def format_results(report):
    """Render only scores measured by the notebook."""
    lines = [
        "| Dataset | Model | Reviews | Accuracy | F1 (positive class) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["sentiment"]:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['n_reviews']} | "
            f"{row['accuracy']:.4f} | {row['f1']:.4f} |"
        )
    translation = report["translation"]
    lines += [
        "",
        f"Bundled translation: BLEU {translation['bleu']:.4f}; "
        f"chrF {translation['chrf']:.2f} (0–100).",
        "See the executed notebook and results.json for individual predictions.",
    ]
    return "\n".join(lines)


def main():
    notebook_path = ROOT / "analysis.ipynb"
    report_path = ROOT / "results.json"
    readme_path = ROOT / "README.md"
    start, end = "<!-- bundled-results:start -->", "<!-- bundled-results:end -->"
    readme = readme_path.read_text(encoding="utf-8")
    if readme.count(start) != 1 or readme.count(end) != 1:
        raise ValueError("README results markers are missing or duplicated.")

    # Only update the saved notebook and README once the entire run succeeds.
    notebook = nbformat.read(notebook_path, as_version=4)
    NotebookClient(
        notebook, timeout=3600, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}}
    ).execute()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    before, remainder = readme.split(start, 1)
    _, after = remainder.split(end, 1)
    table = format_results(report)

    nbformat.write(notebook, notebook_path)
    readme_path.write_text(
        before + start + "\n" + table + "\n" + end + after,
        encoding="utf-8"
    )
    print("Saved executed notebook and updated README with measured results.")


if __name__ == "__main__":
    main()
