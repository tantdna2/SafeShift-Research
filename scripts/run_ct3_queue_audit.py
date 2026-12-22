"""Verify and render local CT3-M1 reports and append synthetic decisions."""

import argparse
from html import escape
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from safeshift.evaluation import ct3_audit as audit


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def _markdown(report):
    # The fence always exceeds the longest backtick run in the content.
    body = _json(report)
    fence = chr(96) * max(3, 1 + max(map(len, re.findall(r"\x60+", body)), default=0))
    return f"# SafeShift CT3-M1\n\n{fence}json\n{body}\n{fence}\n"


def render_html(report):
    """Static HTML. Every dynamic value enters an escaped text node."""
    def block(value):
        return "<pre>" + escape(str(_json(value)), quote=True) + "</pre>\n"

    summary = {key: value for key, value in report.items() if key != "cases"}
    sections = [block(summary)]
    for case in report.get("cases", ()):
        heading = escape(str(case["rank"]), quote=True)
        sections.append(f"<section><h2>Ca {heading}</h2>{block(case)}</section>\n")
    return (
        '<!doctype html>\n<html lang="vi"><head><meta charset="utf-8">\n'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\';">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<title>SafeShift CT3-M1</title><style>body{margin:2rem auto;padding:0 1rem;'
        'max-width:72rem;font:1rem system-ui;background:#f5f7fa;color:#15243a}'
        'pre{background:white;border:1px solid #cad4df;padding:1rem;overflow:auto}'
        'section{margin-top:2rem}</style></head><body><main><h1>SafeShift CT3-M1</h1>\n'
        + "".join(sections) + "</main></body></html>\n"
    )


def _formats(value):
    parts = value.split(",")
    if len(set(parts)) != len(parts) or any(part not in {"json", "md", "html"} for part in parts):
        raise argparse.ArgumentTypeError("expected a comma-separated subset of json,md,html")
    return parts


def _parser():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=f"Access control scope {audit.ACCESS_CONTROL_SCOPE}")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "inspect", "append-decision", "render-report"):
        args = sub.add_parser(command)
        args.add_argument("--queue", type=Path, required=True)
        args.add_argument("--review-log", type=Path, required=command == "append-decision")
        args.add_argument("--trusted-head-receipt", type=Path)
        if command in ("inspect", "render-report"):
            args.add_argument("--role", choices=audit.VALID_ROLES, default="blind_reviewer")
            args.add_argument("--grant-file", type=Path)
        if command in ("inspect", "verify"):
            args.add_argument("--output", type=Path)
        if command == "verify":
            args.add_argument("--seal-registry", type=Path)
        elif command == "inspect":
            args.add_argument("--case-id")
            args.add_argument("--filter", choices=("reason", "conflict", "overload", *audit.REASONS))
            args.add_argument("--format", choices=("json", "md"), default="json")
        elif command == "append-decision":
            for name in ("audit-case-id", "reviewer-code", "policy-version", "decision",
                         "reason-code", "timestamp-utc"):
                args.add_argument("--" + name, required=True)
            args.add_argument("--head-receipt-out", type=Path)
        else:
            args.add_argument("--output-dir", type=Path, required=True)
            args.add_argument("--format", type=_formats, default="json,md,html")
    return parser


def _emit(content, output=None):
    if output is None:
        sys.stdout.buffer.write(content.encode("utf-8"))
    else:
        audit.write_fresh(output, content.encode("utf-8"))


def _run(args):
    registry = None
    if getattr(args, "seal_registry", None) is not None:
        registry = audit.read_json(args.seal_registry, "UNTRUSTED_OR_UNPINNED_SEAL")
        if not isinstance(registry, dict):
            raise audit.AuditError("UNTRUSTED_OR_UNPINNED_SEAL")
    export = audit.EvidenceIntegrityGate(registry).load(args.queue)
    if args.trusted_head_receipt is not None and args.review_log is None:
        raise audit.AuditError("TRUSTED_HEAD_REQUIRES_REVIEW_LOG")
    head = None
    if args.trusted_head_receipt is not None:
        head = audit.read_json(args.trusted_head_receipt, "LOG_TAIL_DELETED_OR_HEAD_MISMATCH")
        if not isinstance(head, dict):
            raise audit.AuditError("LOG_TAIL_DELETED_OR_HEAD_MISMATCH")
    if args.command == "append-decision":
        log = audit.AppendOnlyReviewLog(args.review_log, export)
        event = log.append(
            {"audit_case_id": args.audit_case_id, "reviewer_code": args.reviewer_code,
             "policy_or_rubric_version": args.policy_version, "reviewer_decision": args.decision,
             "reason_code": args.reason_code, "timestamp_utc": args.timestamp_utc},
            trusted_head=head, head_receipt_out=args.head_receipt_out,
        )
        _emit(_json({
            "event": event, "access_control_scope": audit.ACCESS_CONTROL_SCOPE,
            "chain_head_anchoring": audit.UNANCHORED, "warnings": [audit.TAIL_WARNING],
        }) + "\n")
        return
    events = audit.read_review_log(args.review_log) if args.review_log is not None else None
    grant = None
    if getattr(args, "grant_file", None) is not None:
        grant = audit.read_json(args.grant_file, "UNTRUSTED_OR_UNPINNED_SEAL")
        if not isinstance(grant, dict):
            raise audit.AuditError("UNTRUSTED_OR_UNPINNED_SEAL", status="ACCESS_DENIED")
    report = audit.audit_report(
        export, events=events, trusted_head=head, role=getattr(args, "role", "blind_reviewer"),
        grant=grant, case_id=getattr(args, "case_id", None), filter_by=getattr(args, "filter", None),
        include_cases=args.command != "verify",
    )
    formats = {"json": lambda value: _json(value) + "\n", "md": _markdown, "html": render_html}
    if args.command == "render-report":
        target = audit.output_path(args.output_dir)
        try:
            target.mkdir()
        except FileExistsError:
            raise audit.AuditError("OUTPUT_ALREADY_EXISTS") from None
        for extension in args.format:
            _emit(formats[extension](report), target / f"report.{extension}")
    else:
        _emit(formats[getattr(args, "format", "json")](report), args.output)


def main(argv=None):
    try:
        _run(_parser().parse_args(argv))
    except (audit.AuditError, OSError, RuntimeError) as err:
        status, code = (err.status, err.code) if isinstance(err, audit.AuditError) else (
            "INTEGRITY_HALT", "LOCAL_IO_ERROR")
        failure = {"status": status, "code": code, "access_control_scope": audit.ACCESS_CONTROL_SCOPE}
        if status == "INTEGRITY_HALT":
            failure["evidence_state"] = "conflict"
        sys.stderr.write(_json(failure) + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
