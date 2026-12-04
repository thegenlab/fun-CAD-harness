# Task templates

A task template states a functional test of a mechanism without naming a particular design: what is
operated, what is measured, and which expressions over the measured signals must hold. A *binding* then
connects one template to one delivered design: which part is the input, where the action is applied, which
signals are read, and the values of the template's open parameters. The evaluation simulates the delivered
geometry in PyChrono and decides every check from the measurements.

| Content | Location |
|---|---|
| The interface a template and a binding are written against | [AUTHORING_API.md](AUTHORING_API.md) |
| Shared task execution and judgement | `runtime.py` |
| Per-step actuation, native solve, observation and recording | `native.py` |
| Loading of the original CAD scene and internal forces | `cad_native.py`, `legacy_source_laws.py` |
| Loading a binding and the source it names | `source_loading.py` |

This library is part of the evaluation core. It holds no task.

In the FunCADBench repository the same directory also holds the task set, which `funcadbench` reads:

| Content | Location |
|---|---|
| The 46 tasks: number, family and name | `tasks.json` |
| The registered English request of each task | `prompts/` |
| The functional requirements of each task | `requirements/<ID>.json` |
| The test template of each task | `families/<ID>.py`, with its notes in `families/<ID>.meta.json` |

A task's text and its template are fixed. A submission delivers a design and a binding; it does not edit
either of them.
