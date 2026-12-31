# Mullion contributions to BlackWine

Open BlackWine PRs against **`JoseHuertasDev/mullion:main`**.
Use `origin` for `JoseHuertasDev/mullion` and `upstream` for `dttdrv/mullion`.
Check the base repository in GitHub before submitting a PR.

## Everyday changes

1. Fetch `origin` and create a topic branch from `origin/main`.
2. Push only the topic branch to `origin`. Describe the change and test results in the PR.
3. Leave the merge to the maintainer. Send contributions to the original project separately.

The fork’s `main` includes BlackWine changes. The old `blackwine`, `merge/upstream-main` and `release/beta-10` branches are not the base for new work.

## Importing upstream changes

Start a fresh sync branch from `origin/main`. Fetch `upstream/main`
and merge the selected revision into the sync branch. Preserve BlackWine fixes.
Record the upstream SHA and build a BlackWine test app for game checks before merging.
Use the same PR base as above.

BlackWine builds use the `MULLION_TAG` entry in `JoseHuertasDev/blackwine`’s
`sources.lock`. After testing, publish a new annotated tag on the fork and
update the pin in a separate BlackWine PR. Never move a published tag.
