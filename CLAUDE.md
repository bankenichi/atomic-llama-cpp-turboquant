IMPORTANT: Ensure you’ve thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work.

Before and after any upstream merge, and whenever a change touches a file listed in `docs/development/fork-hooks.tsv`,
run `python scripts/check-fork-hooks.py`; a new hook inside an upstream-owned file gets a row in the same commit, and a
row is never deleted to make the check pass (section "Merging upstream: the fork hook table" in AGENTS.md).
