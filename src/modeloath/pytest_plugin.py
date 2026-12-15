"""pytest plugin: never run tests on AI artifacts that fail verification.

    pytest --modeloath-verify release/ --modeloath-pubkey keys/approver.pub \
           --modeloath-ledger evidence/runs.jsonl --modeloath-run-key keys/runner.key

1. Before any test is collected, every --modeloath-verify directory is checked
   against its signed manifest. If one fails, pytest stops and no test runs.
2. After the run, the directories are verified again. If a file changed
   while the tests were running, the session fails.
3. With --modeloath-ledger, a signed run report (artifacts, outcome, machine,
   time) is appended to a hash-chained ledger, including for refused runs.

The plugin does nothing unless --modeloath-verify (or the modeloath_verify ini
option) is given.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from .attest import append_to_ledger, artifact_record, build_run_report, utc_now
from .cli import EXIT_AUTHENTICITY, EXIT_INTEGRITY, EXIT_USAGE, describe_report
from .errors import ModelOathError
from .freshness import Freshness, parse_age
from .hashing import load_hmac_key
from .hybrid import load_trust
from .keyless import SigstoreTrust
from .manifest import default_manifest_path, read_envelope
from .signing import load_private_key, passphrase_from_env
from .verify import VerifyReport, verify_directory

PLUGIN_NAME = "modeloath-session"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("modeloath", "AI artifact integrity (modeloath)")
    group.addoption(
        "--modeloath-verify",
        action="append",
        default=[],
        metavar="DIR",
        help="verify DIR against its signed manifest before running tests (repeatable)",
    )
    group.addoption("--modeloath-pubkey", metavar="PATH", help="trusted public key of the approver")
    group.addoption(
        "--modeloath-cert-identity", metavar="ID", help="Sigstore keyless: identity that must have signed the manifests"
    )
    group.addoption("--modeloath-cert-oidc-issuer", metavar="URL", help="Sigstore keyless: OIDC issuer of that identity")
    group.addoption("--modeloath-ledger", metavar="PATH", help="append a signed run report to this ledger")
    group.addoption("--modeloath-run-key", metavar="PATH", help="private key that signs run reports")
    group.addoption("--modeloath-hmac-key", metavar="PATH", help="secret HMAC key, if the seal has sensitive files")
    group.addoption("--modeloath-max-age", metavar="AGE", help="refuse manifests signed longer ago than AGE (e.g. 30d)")
    group.addoption(
        "--modeloath-no-rollback",
        action="store_true",
        default=False,
        help="refuse a manifest older than the newest one accepted on this machine before",
    )
    parser.addini("modeloath_verify", "directories to verify before running tests", type="linelist", default=[])
    parser.addini("modeloath_pubkey", "trusted public key of the approver", default="")
    parser.addini("modeloath_cert_identity", "Sigstore identity that must have signed", default="")
    parser.addini("modeloath_cert_oidc_issuer", "OIDC issuer of the Sigstore identity", default="")
    parser.addini("modeloath_ledger", "ledger that receives signed run reports", default="")
    parser.addini("modeloath_run_key", "private key that signs run reports", default="")
    parser.addini("modeloath_hmac_key", "secret HMAC key for sensitive files", default="")
    parser.addini("modeloath_max_age", "refuse manifests signed longer ago than this (e.g. 30d)", default="")
    parser.addini("modeloath_no_rollback", "refuse manifests older than one accepted before", type="bool", default=False)


def _setting(config: pytest.Config, name: str, is_path: bool = True) -> Any:
    """Command-line option first, then ini value (paths resolved against the ini file)."""
    value = config.getoption(name)
    if value:
        return value
    value = config.getini(name)
    if not value or not is_path:
        return value
    base = config.inipath.parent if config.inipath else config.rootpath
    if isinstance(value, list):
        return [str(base / v) for v in value]
    return str(base / value)


def pytest_configure(config: pytest.Config) -> None:
    directories = _setting(config, "modeloath_verify")
    if not directories:
        return
    pubkey = _setting(config, "modeloath_pubkey")
    ledger = _setting(config, "modeloath_ledger")
    run_key = _setting(config, "modeloath_run_key")
    hmac_path = _setting(config, "modeloath_hmac_key")
    max_age = _setting(config, "modeloath_max_age", is_path=False)
    no_rollback = bool(_setting(config, "modeloath_no_rollback", is_path=False))
    identity = _setting(config, "modeloath_cert_identity", is_path=False)
    issuer = _setting(config, "modeloath_cert_oidc_issuer", is_path=False)
    if pubkey and (identity or issuer):
        raise pytest.UsageError(
            "modeloath: use either --modeloath-pubkey or --modeloath-cert-identity/--modeloath-cert-oidc-issuer"
        )
    if not pubkey and not (identity and issuer):
        raise pytest.UsageError(
            "--modeloath-verify needs --modeloath-pubkey (the approver's public key), or "
            "--modeloath-cert-identity and --modeloath-cert-oidc-issuer (Sigstore keyless)"
        )
    if bool(ledger) != bool(run_key):
        raise pytest.UsageError("--modeloath-ledger and --modeloath-run-key must be used together")
    try:
        public_key = load_trust(pubkey) if pubkey else SigstoreTrust(identity, issuer)
        private_key = load_private_key(run_key, passphrase_from_env()) if run_key else None
        hmac_key = load_hmac_key(hmac_path) if hmac_path else None
        freshness = Freshness(parse_age(max_age) if max_age else None, no_rollback)
    except ModelOathError as exc:
        raise pytest.UsageError(f"modeloath: {exc}") from exc
    config.pluginmanager.register(
        ModelOathSession([Path(d) for d in directories], public_key, ledger, private_key, hmac_key, freshness), PLUGIN_NAME
    )


def _describe_failure(directory: Path, report: VerifyReport) -> str:
    return "\n".join([f"  {directory}:"] + [f"    {line}" for line in describe_report(report)])


class ModelOathSession:
    def __init__(self, directories, public_key, ledger, run_key, hmac_key=None, freshness=None):
        self.directories: list[Path] = directories
        self.public_key = public_key
        self.ledger = ledger
        self.run_key = run_key
        self.hmac_key = hmac_key
        self.freshness = freshness
        self.envelopes: dict[Path, dict[str, Any]] = {}
        self.before: dict[Path, VerifyReport] = {}
        self.after: dict[Path, VerifyReport] = {}
        self.counts: Counter[str] = Counter()
        self.refused = False
        self.started_at = utc_now()
        self.ledger_entry: dict[str, Any] | None = None

    # -- before the run --------------------------------------------------

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(self, session: pytest.Session) -> None:
        self.started_at = utc_now()
        failures, exit_code = [], 0
        for directory in self.directories:
            try:
                envelope = read_envelope(default_manifest_path(directory))
            except ModelOathError as exc:
                self._refuse(session, f"modeloath: {exc}", EXIT_USAGE)
            report = verify_directory(directory, envelope, self.public_key, self.hmac_key, freshness=self.freshness)
            self.envelopes[directory], self.before[directory] = envelope, report
            if not report.ok:
                failures.append(_describe_failure(directory, report))
                exit_code = max(
                    exit_code, EXIT_AUTHENTICITY if not (report.signature_valid and report.fresh_ok) else EXIT_INTEGRITY
                )
        if failures:
            self._refuse(session, "modeloath: refusing to run tests on unverified artifacts\n" + "\n".join(failures), exit_code)

    def _refuse(self, session: pytest.Session, message: str, code: int) -> None:
        # pytest skips sessionfinish when sessionstart aborts, so the evidence
        # of a refused run is written here, before exiting.
        self.refused = True
        self._append_run_report(session)
        pytest.exit(message, returncode=code)

    def pytest_report_header(self, config: pytest.Config) -> list[str]:
        lines = []
        for directory, envelope in self.envelopes.items():
            m = envelope["manifest"]
            lines.append(
                f"modeloath: {directory} verified ({m['file_count']} files, merkle "
                f"{m['merkle_root'][:16]}..., signed by {self.before[directory].signer_key_id})"
            )
        return lines

    # -- during the run --------------------------------------------------

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            self.counts[report.outcome] += 1
        elif report.failed:
            self.counts["errors"] += 1
        elif report.skipped and report.when == "setup":
            self.counts["skipped"] += 1

    # -- after the run ---------------------------------------------------

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if not self.refused:
            for directory, envelope in self.envelopes.items():
                self.after[directory] = verify_directory(directory, envelope, self.public_key, self.hmac_key)
            if any(not r.ok for r in self.after.values()):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED

        self._append_run_report(session)

    def _append_run_report(self, session: pytest.Session) -> None:
        if not self.ledger:
            return
        artifacts = [artifact_record(d, self.envelopes[d], self.before[d], self.after.get(d)) for d in self.envelopes]
        tests = (
            None
            if self.refused
            else {
                "passed": self.counts["passed"],
                "failed": self.counts["failed"],
                "skipped": self.counts["skipped"],
                "errors": self.counts["errors"],
                "exit_status": int(session.exitstatus),
            }
        )
        report = build_run_report(artifacts, tests, self.started_at, utc_now(), "refused" if self.refused else "completed")
        self.ledger_entry = append_to_ledger(self.ledger, report, self.run_key)

    def pytest_terminal_summary(self, terminalreporter) -> None:
        if not (self.after or self.ledger_entry):
            return
        terminalreporter.section("modeloath")
        for directory, report in self.after.items():
            if report.ok:
                terminalreporter.write_line(f"{directory}: unchanged during the run")
            else:
                terminalreporter.write_line(f"{directory}: CHANGED DURING THE RUN, session marked as failed", red=True)
                terminalreporter.write_line(_describe_failure(directory, report))
        if self.ledger_entry:
            r = self.ledger_entry["report"]
            terminalreporter.write_line(f"run report #{r['sequence']} ({r['status']}) appended to {self.ledger}")


@pytest.fixture
def modeloath_manifests(request: pytest.FixtureRequest) -> dict[str, dict[str, Any]]:
    """Signed manifests of the verified directories, keyed by directory.

    Lets a test record or assert exactly which artifacts it ran against.
    """
    session = request.config.pluginmanager.get_plugin(PLUGIN_NAME)
    if session is None:
        pytest.skip("modeloath verification is not enabled (--modeloath-verify)")
    return {str(d): env["manifest"] for d, env in session.envelopes.items()}
