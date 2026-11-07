# Data

Two public datasets. Neither is committed or redistributed: loaders fetch each file from its
publisher into a cache outside the working tree (`%LOCALAPPDATA%\fairshare` on Windows,
`~/.cache/fairshare` elsewhere, or `$FAIRSHARE_DATA`), which a synced folder never uploads;
check a committed SHA-256, check the row counts against the publisher's own
figures, and write a manifest to `manifests/`. This page quotes each licence as published,
and was written before the first fetch (PLAN.md section 3). Quotes were read on 2026-11-07.

## Open Bandit Dataset

| | |
|---|---|
| **Publisher** | ZOZO Research, <https://research.zozo.com/data.html> |
| **Paper** | Yuta Saito, Shunsuke Aihara, Megumi Matsutani and Yusuke Narita, "Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation", NeurIPS 2021 Datasets and Benchmarks Track, [arXiv:2008.07146](https://arxiv.org/abs/2008.07146) (v5, 26 Oct 2021) |
| **File** | <https://research.zozo.com/data_release/open_bandit_dataset.zip>, 412,931,917 bytes, `Last-Modified: Thu, 20 Aug 2020 07:57:35 GMT` (from a HEAD request on 2026-11-07, before any download) |
| **Licence** | CC BY 4.0, read with the authors' own gloss as research use only (below) |
| **Redistributed here** | No. Not the zip, not the CSVs, not a sample, not a derived row-level file |

### The licence, as published

The paper's main text, footnote 4:

> "The dataset is licensed under CC BY 4.0."

The paper's Appendix D, "Terms of use and License":

> "Open Bandit Dataset is published under CC BY 4.0. license, which means everyone can use
> this dataset for non-commercial research purposes."

The zip's own README (its VERSION file reads "08/18/2020 Open Bandit Dataset 1.0"):

> "This dataset is licensed under CC BY 4.0."

The dataset's web page states no licence. Its only sentence about use is in Japanese:

> 大学など公共の研究機関・研究者が研究目的で利用できるよう、ZOZOTOWN・WEARなどから取得されたデータを公開します

That is, roughly: the data, taken from ZOZOTOWN, WEAR and similar services, is published so
that public research bodies such as universities, and researchers, can use it for research.

CC BY 4.0 itself has no non-commercial clause; the authors' gloss adds one. This project
follows the stricter of the two readings: research use, the data never redistributed and no
derived dataset published, while the code and the aggregate results (estimates, intervals,
tables, figures) are published with attribution to the authors and the paper above.

The small example data in the Open Bandit Pipeline repository
(<https://github.com/st-tech/zr-obp/tree/master/obd>, 10,000 records per campaign and policy
by its README) sits in a repository licensed under Apache 2.0 ("Copyright 2020 Yuta Saito,
Yusuke Narita, and ZOZO Technologies, Inc."), but it is a sample of the same dataset, so it is
treated as the dataset is: fetched by a test, never committed.

### What it is

Seven days of fashion recommendations on ZOZOTOWN in late November 2019. Each campaign (All
items, Men's, Women's) was served by two behaviour policies on comparable traffic, uniform
random and Bernoulli Thompson sampling, with three recommendation slots per impression. The
paper's Table 1, as published:

| Campaign | Behaviour policy | Records | Items | Feature dimension | CTR (95% CI) | Relative CTR |
|---|---|---:|---:|---:|---|---:|
| All | Random | 1,374,327 | 80 | 84 | 0.35% ± 0.010 | 1.00 |
| All | Bernoulli TS | 12,168,084 | 80 | 84 | 0.50% ± 0.004 | 1.43 |
| Men's | Random | 452,949 | 34 | 38 | 0.51% ± 0.021 | 1.48 |
| Men's | Bernoulli TS | 4,077,727 | 34 | 38 | 0.67% ± 0.008 | 1.94 |
| Women's | Random | 864,585 | 46 | 50 | 0.48% ± 0.014 | 1.39 |
| Women's | Bernoulli TS | 7,765,497 | 46 | 50 | 0.64% ± 0.056 | 1.84 |

The six rows sum to 26,703,169 records. Every arXiv version, v1 to v5, prints the same
table. The table's notes: the interval is "calculated based
on the normal approximation of the Bernoulli sampling", and relative CTR is against the
Random policy on the All campaign. The loader asserts these record counts exactly, with one exception found on the first
conversion (2026-11-07):

| File | Table 1 | The published file | Difference |
|---|---:|---:|---:|
| `bts/all/all.csv` | 12,168,084 | 12,357,200 | +189,116 (1.55%) |

The other five files match Table 1 to the row. The extra rows are not an artefact of
parsing: the file's index runs 0 to 12,357,199 without a gap, the timestamps cover the seven
days 2019-11-24 to 2019-11-30, all 80 items appear and the three slots are balanced
(4,118,481, 4,119,618 and 4,119,101 rows). Nothing in the zip's README or the paper explains
the difference. It was found before the seal and without reading the click column. The loader
checks that file against its own count, which is committed in `manifests/obd.json` beside
Table 1's, so any change to the file still fails the check. The All campaign's Thompson log
carries only the on-policy truth, so the difference is stated beside that truth in the
results, together with the paper's own figure for its click rate (0.50%).

Columns of each `{policy}/{campaign}/{campaign}.csv` in the sample (an unnamed pandas index,
then): `timestamp`, `item_id`, `position`, `click`, `propensity_score`, `user_feature_0` to
`user_feature_3`, and `user-item_affinity_0` up to one less than the campaign's item count.
User and item features are hashed and carry no meaning, so there is no segment analysis on
this dataset (PLAN.md section 2.1). `item_context.csv` has a header: an unnamed index, `item_id`, `item_feature_0` (numeric) and
`item_feature_1` to `item_feature_3` (hashed categories). The zip unpacks to about 11.7 GB,
6.3 GB of it the All campaign's Thompson log.

### The propensities

Under the Random policy the propensity of every logged item is exact, by design. Under
Bernoulli Thompson sampling the published propensities are the authors' Monte Carlo
estimates "based on the policy parameters (e.g., parameters of the beta distribution used by
Bernoulli TS) used during the data collection process". That is why the uniform-random logs
carry every off-policy estimate here, and the Thompson logs carry only the on-policy truth
(the click rate the policy earned), which needs no propensity at all.

### The seal

The Thompson logs' `click` column is the truth the estimators are judged against. The loader
refuses to return it until `manifests/ope-seal.json` exists and its hash matches the one
committed in `manifests/ope-seal.sha256` (PLAN.md section 2.4).

### Citation

Saito, Y., Aihara, S., Matsutani, M., and Narita, Y. (2021). Open Bandit Dataset and Pipeline:
Towards Realistic and Reproducible Off-Policy Evaluation. NeurIPS Datasets and Benchmarks
Track. arXiv:2008.07146.

## Hillstrom MineThatData email challenge

| | |
|---|---|
| **Publisher** | Kevin Hillstrom, MineThatData, 2008 |
| **File** | <http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv>, 3,964,977 bytes |
| **SHA-256** | `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`, recorded by project 01 on 2026-09-10 |
| **Licence** | No formal licence stated; published openly for public use as a modelling challenge, with attribution to MineThatData |
| **Redistributed here** | No |

### Where the source of record lives

The URL, the digest, the column schema and the category encodings are imported from project
01's `itx` package at its `v0.1.0` tag (`itx.data.registry.source("hillstrom")` and
`itx.data.hillstrom`), not copied, so the two projects provably read the same file. 01's
card, [docs/data/hillstrom.md](https://github.com/Peter-A-P/intervention-targeting-engine/blob/v0.1.0/docs/data/hillstrom.md),
has the fields and outcome rates in full.

### What is different here

01 keeps two of the three arms, for a binary treatment. This project keeps all three as the
actions: Mens E-Mail, Womens E-Mail and No E-Mail, randomised in equal thirds, so the logging
propensity of every row is exactly one third. The reward is `visit`. The segments are the
customer segments the file records (`zip_code` as Rural, Suburban, Urban; `newbie`; and
`channel`), never protected attributes, which the file does not contain. The source spells
Suburban as `Surburban`; the loader keeps the source spelling, as 01 does.

## What is checked on every load

| Check | Open Bandit Dataset | Hillstrom |
|---|---|---|
| SHA-256 of the downloaded file against the committed digest | Yes | Yes, 01's digest |
| Row counts against the publisher's figures | Table 1, per campaign and policy; the All campaign's Thompson log against its own count, as above | 64,000 rows, and each arm within 1% of a third: measured 21,307 (Mens), 21,387 (Womens) and 21,306 (No E-Mail), visit rates 0.1828, 0.1514 and 0.1062, as 01's card records |
| Propensities | Present on every row, in (0, 1] | One third, by design |
| Manifest written to `manifests/` | Yes | Yes |
