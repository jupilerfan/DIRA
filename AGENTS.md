# Instructions for coding agents

- Follow the project's existing patterns. Start with the root `README.md` for an overview and
  `CONTRIBUTING.md` for setup, the code map and pull request rules.
- Read data and external systems without changing them, unless the task explicitly allows
  changes.

## Verification

- Run checks for the changes you are making as you work. Run `make verify` before handing
  over the work.
- Do not make checks pass by weakening them, skipping them, replacing what they check with
  mocks, or adding special cases.
- Add repeatable tests for bug fixes and behavior that users or other code can observe.
- Report the commands you ran, any failures, work you skipped, and anything still uncertain.
- Never run a real coding CLI in tests. Use the fakes in `tests/fixtures/` instead.
