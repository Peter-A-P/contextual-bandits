"""The fairshare command line: data, the seal, OPE, and the report."""

from __future__ import annotations

import typer

from fairshare.data import obd
from fairshare.data.fetch import fetch, record_digest
from fairshare.data.registry import SOURCES

app = typer.Typer(no_args_is_help=True, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Fetch, verify and convert the datasets.")
ope_app = typer.Typer(no_args_is_help=True, help="Off-policy evaluation against the truth.")
app.add_typer(data_app, name="data")
app.add_typer(ope_app, name="ope")
simulate_app = typer.Typer(no_args_is_help=True, help="The semi-synthetic Hillstrom simulator.")
app.add_typer(simulate_app, name="simulate")


@data_app.command("fetch")
def data_fetch(
    keys: list[str] = typer.Argument(None, help="Sources to fetch; all when omitted."),  # noqa: B008
    record: bool = typer.Option(False, help="Record a digest for a source that has none."),
) -> None:
    """Download and verify raw files into the cache (never the working tree)."""
    for key in keys or list(SOURCES):
        fetch(key, record=record)
        if record and SOURCES[key].expected_sha256 is None:
            typer.echo(f"{key}: recorded {record_digest(key)}")


@data_app.command("convert")
def data_convert() -> None:
    """Convert the Open Bandit Dataset to Parquet and check its counts."""
    for key, counts in obd.convert_all().items():
        typer.echo(f"{key}: {counts['rows']:,} rows")


@ope_app.command("run")
def ope_run(
    campaigns: list[str] = typer.Argument(None, help="all, men, women; all three if omitted."),  # noqa: B008
) -> None:
    """Run the sealed protocol and write results/ope-<campaign>.json."""
    from fairshare.ope.obd_run import run_campaign, write_result

    for campaign in campaigns or ["all", "men", "women"]:
        path = write_result(run_campaign(campaign))  # type: ignore[arg-type]
        typer.echo(f"{campaign}: {path}")


@ope_app.command("verify-seal")
def ope_verify_seal() -> None:
    """Check that the OPE seal exists, matches its hash and is committed."""
    from fairshare.ope import seal

    settings = seal.verify()
    typer.echo(f"seal ok: {seal.digest(settings)}")


@simulate_app.command("calibrate")
def simulate_calibrate() -> None:
    """Fit both outcome-model families and write results/simulator-calibration.json."""
    import json

    from fairshare.data.registry import repo_root
    from fairshare.env.simulator import calibration_report

    path = repo_root() / "results" / "simulator-calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(calibration_report(), indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    typer.echo(f"wrote {path}")


@app.command("watchdog")
def watchdog(
    idle_minutes: float = 30.0,
    max_hours: float = 12.0,
    busy_pct: float | None = typer.Option(
        None, help="Idle at or under this whole-machine CPU percentage; default half a core."
    ),
) -> None:
    """Power this machine off when idle or past its lifetime. Runs on the rented machine."""
    from fairshare.sweep.watchdog import WatchdogPolicy, half_a_core_pct, watch

    threshold = busy_pct if busy_pct is not None else half_a_core_pct()
    typer.echo(f"watchdog: {idle_minutes} min under {threshold:.2f}% CPU, {max_hours} h cap")
    watch(WatchdogPolicy(idle_minutes, threshold, max_hours))


@app.command("report")
def report() -> None:
    """Fill the README's tables from results/."""
    from fairshare.report.tables import write_readme

    for name in write_readme():
        typer.echo(f"wrote {name}")
