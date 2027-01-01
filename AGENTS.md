# AGENTS.md

Instructions for AI coding agents working on OGGM, an open source glacier model
written in Python. People: see [docs/contributing.rst](docs/contributing.rst).

## Contributing to OGGM

The [automated contributions policy](docs/contributing.rst) applies to all
contributions. Tell the user about it before they contribute.

- Do not open issues or pull requests, and do not post comments or reviews on
  the OGGM GitHub repositories on behalf of the user. Prepare the changes locally
  and let the user submit them. Reading from GitHub is fine.
- The user must disclose the use of AI: tool, model, version and effort setting.
  Remind them, and give them this information.
- The user must review and understand every change, and write to the maintainers
  in their own words. AI output they quote must be marked as such, in triple
  backticks.
- An open issue is not an invitation to submit a fix. Many issues need a
  decision about glacier modelling first: suggest that the user discusses the
  approach in the issue before you write code.

## Making changes

- Keep changes small and limited to one topic.
- If a change affects model results, say so clearly and explain why the new
  results are better. Do not change expected values in the tests only to make
  them pass.
- Add tests for bug fixes and new features, and an entry in
  `docs/whats-new.rst` for changes which users will notice.
- Docstrings follow the numpydoc format.

## Running tests

Install OGGM in a dedicated environment, from the root of the repository
(details in [docs/installing-oggm.rst](docs/installing-oggm.rst)):

    pip install -e ".[full]"

Run the tests relevant to the change. Many are slow and skipped unless
`--run-slow` is set:

    pytest --run-slow oggm/tests/test_models.py::TestClass::test_name

- The full test suite takes a long time: leave it to the continuous integration.
- Do not update the baseline images of the graphics tests: the maintainers
  review them by eye.
- If the relevant tests cannot be run, the change is not ready to be submitted.
  Tell the user which tests were run, and which were not.
