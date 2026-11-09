# The online decision loop

PLAN.md section 2.8. Its purpose is the shape, not the scale: what a production loop must log
for any later evaluation of it to be honest, and one latency number for that shape.

## The loop

- `POST /decide` with `{"context": [...]}` (the twelve features the simulator's policies see)
  reads linear Thompson sampling's statistics from Redis, draws its Monte Carlo distribution
  over 256 posterior draws, samples the email from it, writes the whole decision to the log
  and returns `decision_id`, `action`, `propensity`, `probabilities` and the statistics'
  `version`.
- `POST /reward` with `{"decision_id", "reward"}` joins the reward to its decision and updates
  the statistics in one optimistic Redis transaction (`WATCH`), retried if another reward
  raced it. An unknown id is a 404 and a second reward for one decision a 409.
- Each decision's random stream is seeded from the service seed and its id, so any decision
  can be recomputed from the log and the statistics version it names.

`fairshare.online.join.audit` is the check an evaluator runs before trusting a log: every
propensity is in (0, 1] and equals its distribution's probability of the action, every
distribution sums to one, and every reward sent was joined exactly once.

## The measurement

`deploy/aws/bench.sh` starts Redis and the service in Docker (`deploy/online/compose.yaml`)
on the rented machine and runs `fairshare bench` on the host against them: a closed loop of
16 clients, each sending a decision and then its reward, 1,000 warm-up decisions then 20,000
timed ones. Contexts are Hillstrom customers and each reward is a visit drawn from the
logistic outcome model's rate for that customer and email. Latency is measured at the client,
so it includes HTTP and the Redis round trips; p50 and p99 come with percentile bootstrap
intervals over requests. The client runs on the same machine as the service, which the
result says. The machine and its price, with the date of the price, are required arguments,
not inferred.
