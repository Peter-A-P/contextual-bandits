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


@app.command("report")
def report() -> None:
    """Fill the README's tables from results/."""
    from fairshare.report.tables import write_readme

    for name in write_readme():
        typer.echo(f"wrote {name}")
