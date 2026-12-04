# Working on FunCAD-Harness

This public tree is exported from the development repository. Outside pull
requests are welcome. Maintainers port accepted changes there and re-export.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [.export.json](.export.json).

## Layout

Under `simulation_ready_cad_workflow/validation_pipeline/`, `slim_harness/`
owns setup, the CLI and the agent loop, `benchmark_sandbox/` implements the
Linux sandbox, `dashboard/` serves the GUI, and `tests/` holds the Python and
Node suites. `benchmark_templates/` provides the template API. Free-creation
examples are in `examples/tasks/`. Run data belongs in `.runtime_runs/`.

## Development

Run the affected tests from the checkout root with the CAD interpreter.
For example, on Linux or in WSL2:

```bash
~/.funcad/envs/cad/bin/python -X utf8 -m unittest simulation_ready_cad_workflow.validation_pipeline.tests.test_dashboard_i18n
~/.funcad/envs/cad/bin/python -X utf8 scripts/run_tests.py
node --test simulation_ready_cad_workflow/validation_pipeline/tests/test_dashboard_i18n.cjs
```

Keep changes focused. Write code, comments and docs in English. For dashboard
labels, preserve the Chinese source strings and add their English translations
to `dashboard/static/i18n/en.js`. Keep the two READMEs in sync.

Agents and generated programs run inside the installed sandbox on Linux and
WSL2. Native Windows supports unsandboxed free creation and the GUI only.
Read [CAD_TOOLCHAIN.md](CAD_TOOLCHAIN.md) before working on CAD. Preserve
revisions and evidence. The harness computes physical results and certificates.
