# Rules for agents and people opening PRs here

This repository is public. It holds the harness, configurations and published results behind benchmarks.cekura.ai, one folder per benchmark (see the table in `README.md`).

## Versions

Every benchmark has a version, `vMAJOR.MINOR`, starting at v1.0.

- **Major (v1.0 to v2.0):** new data, or a change in what the benchmark measures. Scores from different major versions are not comparable.
- **Minor (v1.0 to v1.1):** any change that moves scores on the same data, whether a method change or a fix. Rescore every model.
- **No new version:** a new model, new provider code, a rerun, a documentation edit, or a fix that moves no score.

CK-Turn is run from two folders, `ck-turn/` (v1.0 and the model clients) and `ck-turn-v2/` (v2.0), and keeps one changelog, `ck-turn/CHANGELOG.md`. A new major version whose code differs a lot can get its own folder the same way.

The indexes (CK-STS-Index, CK-TTS-Index) and CK-TTS Arena are built on the website, so their versions are kept there only. An index gets a minor version when a change in one of its parts moves index scores.

## When a change needs a new version

1. Add an entry at the top of the benchmark folder's `CHANGELOG.md`: `## vX.Y · D Month YYYY`, then one short paragraph on what changed and how far scores moved, with numbers (for example "scores moved by -1.2 to +0.8 points; no rank changed").
2. Set `"version"` in every `results.json` scored under the new version, and in the heading of its results README.
3. Update the website with the same change: the version in `lib/bench-versions.ts` of cekura-benchmarks-website, and a changelog entry there that names the benchmark and the new version.
4. Update the version in the `README.md` table.

## When you add a model

No new version, and no `CHANGELOG.md` entry. Add its results under the current version, and add the website changelog entry (with its score) that the site already asks for.

## Writing here

- READMEs, configs and results describe each benchmark as it is now. Version history goes only in `CHANGELOG.md`.
- Run details stay in the private repository: reruns, retries, refills, dropped runs and how a number was gathered differently for one model.
- No API keys, private endpoints, customer names or call audio from the private splits.
- No em dashes, no filler words ("seamless", "robust", "leverage"), no "not X but Y" lines. Say the fact once.
