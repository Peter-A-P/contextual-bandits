# The rented machine

Nothing timed is reported from the laptop, and Ray's Windows support is beta and
single-node, so the sweeps and the reporting runs go to one rented Linux machine
(PLAN.md section 2.7). It is stopped by something on the machine itself, not by a laptop
that might lose its connection: 16 lost about US$15 to machines left running. The setup is
project 19's, with this project's names.

## The machine (`deploy/aws/`)

One spot instance named `fairshare-cpu` in ca-central-1, 32 vCPU (c6a.8xlarge, c6i.8xlarge
or c7i-flex.8xlarge, whichever is cheapest under the price cap when it launches), Ubuntu
24.04, a 64 GB gp3 disk. Spot prices read 2026-11-07: US$0.45 to 0.56 an hour.

The account's spot quota in ca-central-1 is 32 vCPUs in all, shared with project 19's
machine. While that one runs (16 vCPUs), this one launches at 16 instead:
`TYPES="c6a.4xlarge c6i.4xlarge c7i-flex.4xlarge" MAX_PRICE_USD=0.32`, US$0.26 to 0.28 an
hour on 2026-11-07. The first machine, `i-0314fb6e05b0842e6`, was a c6a.4xlarge in
ca-central-1a at US$0.2589. Every timing names the type it ran on.

**Spend controls, in the order they bite.**

| Control | Where | What it does |
|---|---|---|
| Watchdog | `fairshare watchdog`, as `fairshare-watchdog.service` | Powers off after thirty minutes with the whole machine at or under half of one core (1.6% on 32 vCPUs) |
| Lifetime cap | `fairshare-lifetime.service`, written by cloud-init before any project code arrives | Powers off 12 hours after every boot, whatever is running |
| Price cap | `MAX_PRICE_USD`, default US$0.60 | Above it AWS interrupts the instance rather than charging more |
| Budget | AWS Budgets, `fairshare-cpu` | Emails at 50, 80 and 100 percent of US$30 a month (CA$40 at 1.35) on this machine's spot and disk usage; the cap set on 2026-11-07 |

Powering off stops the instance (shutdown behaviour "stop"); stopped, it bills only its
disk, about US$0.18 a day. A spot interruption also stops it.

**Access.** SSH with the key `~/.ssh/fairshare_cpu` from the desktop's current address only;
IMDSv2 only; no instance role, so the machine holds no AWS credentials. The launching profile
`fairshare` is an IAM user that can run instances in ca-central-1 and stop, start or
terminate only instances tagged `project=fairshare` (`deploy/aws/iam-policy.json`); the
account's own login is used once, to create it. The budget alerts' address is passed as
`EMAIL` when provisioning and is not written in the repository.

**Code and data.** The code goes as `git archive HEAD`, so nothing ignored (no `.env`, no
data, no private notes) reaches the machine. The machine fetches Hillstrom itself through the
checksummed loader; the Open Bandit Dataset is fetched there only if a run needs it.

**Steps.**

```bash
bash deploy/aws/iam-user.sh                          # once, with the account's own login
EMAIL=you@example.com bash deploy/aws/provision.sh   # launch, budget, setup, watchdog
bash deploy/aws/run.sh data fetch hillstrom
bash deploy/aws/pull.sh results/...                  # then commit it
bash deploy/aws/provision.sh start                   # after the watchdog has stopped it
bash deploy/aws/setup.sh                             # after a commit the machine needs
bash deploy/aws/teardown.sh                          # at the end; disk and all
```
