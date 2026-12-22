"""Command-line access to Metron domain modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .base import DomainError
from .registry import analyze_domain, describe_domains


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a scientific CSV/series with a Metron domain module"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="list registered domains and operations")
    analyze_parser = subparsers.add_parser("analyze", help="run a domain operation on a CSV file")
    analyze_parser.add_argument("domain")
    analyze_parser.add_argument("operation")
    analyze_parser.add_argument("--csv", required=True, help="path to numeric CSV with a header")
    analyze_parser.add_argument("--analysis-id", default="domain-cli")
    analyze_parser.add_argument("--x-column", help="x column name or zero-based index")
    analyze_parser.add_argument("--y-column", help="y column name or zero-based index")
    analyze_parser.add_argument("--x-label")
    analyze_parser.add_argument("--y-label")
    analyze_parser.add_argument("--confidence-level", type=float)
    analyze_parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    analyze_parser.add_argument("--output", help="write JSON result to this path")
    arguments = parser.parse_args()
    if arguments.command == "list":
        print(json.dumps({"schema_version": 1, "domains": describe_domains()}, indent=2))
        return
    parameters: dict[str, object] = {}
    if arguments.x_column is not None:
        parameters["x_column"] = int(arguments.x_column) if arguments.x_column.isdigit() else arguments.x_column
    if arguments.y_column is not None:
        parameters["y_column"] = int(arguments.y_column) if arguments.y_column.isdigit() else arguments.y_column
    if arguments.x_label:
        parameters["x_label"] = arguments.x_label
    if arguments.y_label:
        parameters["y_label"] = arguments.y_label
    if arguments.confidence_level is not None:
        parameters["confidence_level"] = arguments.confidence_level
    for item in arguments.param:
        if "=" not in item:
            parser.error("--param must be KEY=VALUE")
        key, raw_value = item.split("=", 1)
        try:
            value: object = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        parameters[key.strip()] = value
    csv_path = Path(arguments.csv)
    if not csv_path.is_file():
        parser.error(f"CSV file not found: {csv_path}")
    try:
        result = analyze_domain(
            arguments.domain,
            arguments.operation,
            input_spec={"type": "csv", "csv_text": csv_path.read_text()},
            parameters=parameters,
            analysis_id=arguments.analysis_id,
        )
    except DomainError as error:
        parser.error(str(error))
    text = json.dumps(result, indent=2) + "\n"
    if arguments.output:
        Path(arguments.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
