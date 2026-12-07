# Instructions for coding agents

- Follow the project's existing patterns. Start with the root `README.md` for an overview and
  `CONTRIBUTING.md` for setup, the code map and pull request rules.
- Read data and external systems without changing them, unless the task explicitly allows
  changes.

## Writing

- Write docs, help text, prompts and pull requests in plain, simple American English, in the
  active voice. No filler.

## Code

- Make the simplest change that works. Add complexity only when a case needs it.
- Handle the cases people run into. Do not add code that only guards against misuse.
- No comments and no docstrings. Two exceptions: the license header, and docstrings that DIRA
  shows to users or agents (MCP tools, the `dira://contracts` classes, labeler tools, CLI help).

## Tests

- Test end to end on small real inputs: through the MCP tools, the CLI, a run, the labeler
  tools, or a part's contract. Each test checks real usage. No unit tests and no trivial,
  redundant or mock-only tests; delete them when found.
- For a rewrite meant to keep behavior, add a differential test: old and new code on the same
  inputs.
- Add a Hypothesis property test where a clear invariant exists.
- Never fix a flaky test with sleeps, retries or skips. Find the cause, or delete the test.
- Keep the full test suite under 30 seconds.

## Verification

- Run checks for the changes you are making as you work. Run `make verify` before handing
  over the work, or `uv run python tools/checks.py verify` where make is missing.
- Do not make checks pass by weakening them, skipping them, replacing what they check with
  mocks, or adding special cases.
- Investigate every test failure, including timeouts.
- If a check still fails after three fix attempts, stop. Report what fails, what you tried and
  your best guess at the cause.
- Add repeatable tests for bug fixes and behavior that users or other code can observe.
- Report the commands you ran, any failures, work you skipped, and anything still uncertain.
- Never run a real coding CLI in tests. Use the fakes in `tests/fixtures/` instead.
