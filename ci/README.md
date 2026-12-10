# CI workflow (pending a one-time human move)

`ci/ci.yml` is the project's CI workflow, verified locally: it installs uv, pins Python
3.12, runs `uv sync --locked`, `uv run ruff check .`, `uv run pytest -q`, and smoke-tests
every `nl2vf --help` surface.

It is **not** at `.github/workflows/ci.yml` because the GitHub App that pushes these
branches does not hold the `workflows` permission, and GitHub rejects any push that
creates or updates a file under `.github/workflows/` without it:

```
! [remote rejected] refusing to allow a GitHub App to create or update workflow
  `.github/workflows/ci.yml` without `workflows` permission
```

A maintainer pushing with their own credentials should move it once:

```bash
mkdir -p .github/workflows
git mv ci/ci.yml .github/workflows/ci.yml
git rm ci/README.md
git commit -m "Enable CI workflow"
```

After that this directory can disappear; nothing in the package imports it.
