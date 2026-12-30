# Working notes for Claude Code

This repository is Learn Which Message Works, While Sending It, package `fairshare`:
contextual bandits for choosing which message to send each person, measured on the Open
Bandit Dataset and on the Hillstrom email experiment; regret and the crossover with a fixed
A/B test, off-policy estimator error against on-policy truth, the burden of exploration by
customer segment with a capped policy and its cost, and detection lag after sealed regime
shifts. The plan is in [PLAN.md](PLAN.md); the diagrams in
[docs/architecture.md](docs/architecture.md). Status: every measurement done
and the results site built (2026-11-09), the title settled and the repository public
(2026-12-25), the site live at bandits.peterparker.ca and `v0.1.0` released
and logged as shipped on peterparker.ca (2026-12-29). Nothing in the plan is left to do.

## Read first

- [README.md](README.md): what this is and, once there are any, the result tables.
- [PLAN.md](PLAN.md): the design. Do not deviate from it silently; if something in it turns
  out wrong, change the plan in the same commit as the code and say why in the commit
  message.
- `docs/data.md`, `docs/policies.md`, `docs/ope.md` and `docs/simulator.md` once they exist:
  the licences as quoted, what each policy is, each estimator's assumptions, and both outcome
  models with their calibration.

## Engineering standard

- Python 3.13, as the rest of the portfolio. `itx` v0.1.0 requires it, and Vowpal Wabbit
  9.11.7 onward ships 3.13 wheels (checked on PyPI 2026-11-07, PLAN.md section 3.1).
  Typed throughout; `mypy --strict` and `ruff` clean in CI.
- Tests that fail meaningfully: the closed-form estimator test, the seal, the replay on a toy
  log, propensities on every decision, the shift schedule's hash, the capped wrapper, and
  determinism by seed.
- `pyproject.toml` with pinned major versions and a comment saying why for each pin.
- Docs ship in the same commit as the change.
- Never commit credentials, cloud keys, or anything from `.env`.

## Rules specific to this repository

- **Every decision carries its propensity.** A policy that cannot state the probability of its
  choice does not implement the interface.
- **The OPE seal comes before the truth.** The loader refuses the on-policy click column until
  `manifests/ope-seal.json` exists and matches its committed hash. Never change an estimator
  setting after the seal without a new seal and a note in the README.
- **The shift schedule is sealed before any policy runs**, and checked against its hash.
- **Tuning seeds and reporting seeds never overlap.** Sweeps use the tuning seeds only.
- **Every simulator number is reported under both outcome models**, and the policy ranking is
  checked against the replay on real responses.
- **Segments are customer segments**, not protected classes; never write a claim about
  discrimination.
- **Nothing raw is committed.** Loaders fetch and verify checksums; licences are quoted in
  `docs/data.md` before the first fetch. The Open Bandit Dataset is never redistributed.
- **Nothing timed is reported from the laptop.** Sweeps and latency come from the rented
  machine, named, with the watchdog running.
- **Every reported number carries a confidence interval**, and every price carries its date.
- **No model vendor is called.** If a model-written message is ever added, it goes through the
  portfolio gateway.
- **Plain punctuation** in everything written here: no em-dashes or other typographic dashes,
  straight quotes only.

## What goes in the README

The README opens with the one-liner, the results tables and the honest limitation, before any
installation instructions. The report command fills the tables; do not hand-edit them. Record
one approach that was tried and rejected, with the evidence, once the work has produced it.
