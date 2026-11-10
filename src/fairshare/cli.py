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
sweep_app = typer.Typer(
    no_args_is_help=True, help="Sweeps on tuning seeds; runs on reporting ones."
)
app.add_typer(sweep_app, name="sweep")
shifts_app = typer.Typer(
    no_args_is_help=True, help="The sealed regime shifts: tuning, then the reporting runs."
)
app.add_typer(shifts_app, name="shifts")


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


@sweep_app.command("tune")
def sweep_tune(
    policies: list[str] = typer.Argument(None, help="Policies to sweep; all swept if omitted."),  # noqa: B008
    smoke: bool = typer.Option(False, help="Two short trials per policy; writes nothing."),
) -> None:
    """Ray Tune with Optuna on the tuning seeds; write configs/policies.yaml and results/."""
    import datetime as dt
    import json
    import tempfile
    from pathlib import Path

    from fairshare.sweep.tune import SPACES, run_sweep, write_sweep

    chosen = policies or list(SPACES)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    if smoke:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_sweep(
                chosen,
                Path(tmp),
                f"smoke-{stamp}",
                trials=dict.fromkeys(chosen, 2),
                horizon=500,
                n_seeds=1,
            )
        best = {p: r["params"] for p, r in result["policies"].items()}
        typer.echo(json.dumps(best, indent=2))
        return
    result = run_sweep(chosen, Path.home() / "ray_results", f"sweep-{stamp}")
    write_sweep(result)
    typer.echo(f"wrote configs/policies.yaml and results/sweep.json ({result['name']})")


@sweep_app.command("run")
def sweep_run(
    policies: list[str] = typer.Argument(None, help="Policies; every policy if omitted."),  # noqa: B008
    smoke: bool = typer.Option(False, help="Two tuning seeds at short horizons; staged only."),
    staging: str = typer.Option("~/fairshare-data/runs", help="Where finished jobs are kept."),
    obd_seeds: int = typer.Option(20, help="Seeds for replay on OBD's All uniform log."),
    capped: str = typer.Option("", help="Comma-separated policies to run under each cap."),
    remedies: str = typer.Option("", help="Comma-separated policies to run in each remedy."),
) -> None:
    """Every policy on the simulator (both models) and in Hillstrom replay, as Ray tasks."""
    from pathlib import Path

    from fairshare.data.registry import repo_root
    from fairshare.env.simulator import FAMILIES
    from fairshare.eval.regret import HORIZONS, RANKING_HORIZON
    from fairshare.eval.seeds import REPORTING_SEEDS, TUNING_SEEDS
    from fairshare.policies.registry import BUILDERS
    from fairshare.sweep.runner import check_seeds, collect, jobs_for, run_ray

    chosen = policies or list(BUILDERS)
    seeds = TUNING_SEEDS[:2] if smoke else REPORTING_SEEDS
    check_seeds(seeds, smoke=smoke)
    horizons = (500, 2_000) if smoke else tuple(sorted({*HORIZONS, RANKING_HORIZON}))
    where = Path(staging).expanduser() / ("smoke" if smoke else "reporting")
    n_obd = 0 if smoke else obd_seeds
    capped_policies = [p for p in capped.split(",") if p]
    remedy_policies = [p for p in remedies.split(",") if p]
    jobs = jobs_for(
        chosen,
        FAMILIES,
        seeds,
        obd_seeds=n_obd,
        capped_policies=capped_policies,
        remedy_policies=remedy_policies,
    )
    ran = run_ray(jobs, where, horizons=horizons)
    typer.echo(f"{ran} jobs run; staged in {where}")
    if not smoke:
        for path in collect(where, repo_root() / "results" / "runs"):
            typer.echo(f"wrote {path}")


@shifts_app.command("tune")
def shifts_tune(
    staging: str = typer.Option("~/fairshare-data/runs", help="Where finished jobs are kept."),
) -> None:
    """The forgetting parameters' grid on the tuning seeds, under the tuning schedule."""
    import json
    from pathlib import Path

    from fairshare.sweep.runner import run_ray
    from fairshare.sweep.shifts import choose, run_shift_job, tuning_jobs, write_choice

    where = Path(staging).expanduser() / "shift-tune"
    jobs = tuning_jobs()
    ran = run_ray(jobs, where, horizons=(), job=run_shift_job)
    typer.echo(f"{ran} jobs run; staged in {where}")
    results = [json.loads(p.read_text(encoding="utf-8")) for p in where.rglob("*.json")]
    choice = choose(results)
    write_choice(choice)
    typer.echo(json.dumps(choice["best"], indent=2))


@shifts_app.command("run")
def shifts_run(
    staging: str = typer.Option("~/fairshare-data/runs", help="Where finished jobs are kept."),
) -> None:
    """Every shift policy on the reporting seeds under the sealed schedule."""
    from pathlib import Path

    from fairshare.data.registry import repo_root
    from fairshare.env.schedule import load
    from fairshare.eval.seeds import REPORTING_SEEDS
    from fairshare.sweep.runner import collect, run_ray
    from fairshare.sweep.shifts import reporting_jobs, run_shift_job, tuned_params

    load()  # refuses a schedule that does not match its sealed hash
    tuned_params()  # refuses to run before the tuning has
    where = Path(staging).expanduser() / "shifts"
    ran = run_ray(reporting_jobs(REPORTING_SEEDS), where, horizons=(), job=run_shift_job)
    typer.echo(f"{ran} jobs run; staged in {where}")
    for path in collect(where, repo_root() / "results" / "runs"):
        typer.echo(f"wrote {path}")


@app.command("serve")
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    """The decision service over Redis (REDIS_URL); run in Docker for the measurement."""
    import uvicorn

    uvicorn.run("fairshare.online.service:app_from_env", factory=True, host=host, port=port)


@app.command("bench")
def bench_cmd(
    machine: str = typer.Option(..., help="The rented machine, named: type and region."),
    price: float = typer.Option(..., help="Its price in US$ an hour."),
    price_date: str = typer.Option(..., help="The date of that price, YYYY-MM-DD."),
    url: str = "http://localhost:8000",
    redis_url: str = "redis://localhost:6379/0",
    n: int = 20_000,
    concurrency: int = 16,
) -> None:
    """The loop's latency under a closed-loop load, and an audit of the log it wrote."""
    import json
    from typing import cast

    import redis

    from fairshare.data.registry import repo_root
    from fairshare.online.bench import bench, write
    from fairshare.online.join import audit
    from fairshare.online.store import RedisLike, RedisStore

    summary = bench(
        url,
        n=n,
        concurrency=concurrency,
        machine=machine,
        price_usd_hour=price,
        price_date=price_date,
    )
    store = RedisStore(cast("RedisLike", redis.Redis.from_url(redis_url)), 3, 12)
    checked = audit(store.records(), rewards_sent=summary["warmup"] + n)
    typer.echo(json.dumps(summary | {"audit": checked}, indent=2))
    typer.echo(f"wrote {write(summary, checked, repo_root())}")


gate_app = typer.Typer(no_args_is_help=True, help="The 03 release gate's paired comparison.")
app.add_typer(gate_app, name="gate")


@gate_app.command("run")
def gate_run(
    staging: str = typer.Option("~/fairshare-data/runs", help="Where finished jobs are kept."),
) -> None:
    """Visits at the gate's rounds for the fixed test and each candidate, reporting seeds."""
    from pathlib import Path

    from fairshare.data.registry import repo_root
    from fairshare.gate import gate_job, jobs
    from fairshare.sweep.runner import collect, run_ray

    where = Path(staging).expanduser() / "gate"
    ran = run_ray(jobs(), where, horizons=(), job=gate_job)
    typer.echo(f"{ran} jobs run; staged in {where}")
    for path in collect(where, repo_root() / "results" / "runs"):
        typer.echo(f"wrote {path}")


@gate_app.command("export")
def gate_export(out: str = "gate-files") -> None:
    """The gate's spec per candidate and one side file per policy, for 03's gate compare."""
    from pathlib import Path

    from fairshare.data.registry import repo_root
    from fairshare.gate import export

    for path in export(repo_root() / "results" / "runs", Path(out)):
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
    """Fill the README's tables and write the site's numbers, from results/."""
    from fairshare.report.tables import write_readme

    for name in write_readme():
        typer.echo(f"wrote {name}")
    from fairshare.data.registry import repo_root
    from fairshare.report.site import write

    for path in write(repo_root()):
        typer.echo(f"wrote {path.relative_to(repo_root()).as_posix()}")
