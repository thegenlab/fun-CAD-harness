# Configuration

## Installation

On Linux and WSL2, `bench setup` writes everything under `~/.funcad` (or `$FUNCAD_HOME`, or
`--home DIR`): the CAD and PyChrono environments, the sandbox runtime, one
profile per agent CLI, and the commands in `bin/`.

| Command | What it runs |
|---|---|
| `funcad` | The harness command line: `create`, `resume`, `budget`, `bench …` |
| `funcad-dashboard` | The dashboard for runs under a directory |
| `funcadbench` | Present once a FunCADBench checkout was given with `--benchmark` |

The commands set the interpreters and the sandbox configuration themselves and
do not read your shell's `PYTHONPATH`.

| `bench setup` option | Meaning |
|---|---|
| `-a kimi\|codex\|claude-code` | Write the sandbox profile of this agent CLI; run once per agent |
| `--account PATH` | The agent's login, when it is not in its usual place |
| `--api-base URL --api-key-file FILE` | Your own model endpoint: `https://host` for Claude Code (Anthropic Messages), `https://host/v1` for Codex (OpenAI Responses) |
| `-a NAME --adapter package.module:Class` | An agent CLI of your own, through the adapter interface |
| `--benchmark DIR` | A FunCADBench checkout, for the `bench` commands |
| `--bwrap PATH` | A copy of bubblewrap an administrator approved for user namespaces |

On native Windows, setup installs the CAD and PyChrono environments and the
`funcad.cmd` and `funcad-dashboard.cmd` launchers. Free creation runs as your
user without a sandbox and FunCADBench is refused. See [Windows setup](windows.md).

## Modes

`create --mode free --task task.md` (or `--brief "text"`) starts a new
mechanism. The author agent writes the task template; the reviewer reviews it
and binds it to the design. `--construction` runs the project under the
supervisor, which keeps the loop going after agent mistakes.

Benchmark runs are started with `funcad bench run`, which needs a FunCADBench
checkout; see the README.

## Budgets

| Tier (`--tier`) | Total time | Per simulation | Tests per design | Parts |
|---|---|---|---|---|
| `light` | 1 h | 1 min | 2 | 10 |
| `medium` | 2 h | 3 min | 2 | 15 |
| `high` (default) | 3 h | 5 min | 5 | 20 |

The total time counts active work of agents, CAD, physics and audits, not
waiting for a provider. Choose your own limits with
`--budget-hours {1,2,3,5,8,12}` and `--simulation-timeout SECONDS`. A simulation
that runs longer than its limit is stopped and recorded as a timeout;
`--audit-timeout` limits the source-motion audit. When the total time is used up
the run finishes with the best evidence it has; `resume` continues a project
with its saved settings.

```bash
funcad budget status --project cam_toy
```

## Agents and models

| `--worker-provider` | Agent CLI | Default model |
|---|---|---|
| `codex` | Codex CLI | `gpt-6-astra` |
| `claude` | Claude Code | `claude-fable-5-1` |
| `kimi` | Kimi CLI | `kimi-code/k3` |

Use `--model` to pick another model of the same provider. Give the reasoning
effort with `--reasoning` (author) and `--reviewer-reasoning` (reviewer, an
option of `create`): Codex takes `low` to `xhigh`; Kimi K3 takes `low`, `high`
and `max`; with a Claude login the sandbox's network policy admits only
`claude-fable-5-1` at `high`. Left out, the effort is `high` for a Codex author
and `medium` otherwise, and `medium` for the reviewer of a `--construction`
run, which Kimi and a Claude login refuse. To run another model through Claude
Code, set it up with your own endpoint. The reviewer's agent and model are
chosen with `--reviewer-provider` and `--reviewer-model`. Login, quota and connection
failures are recorded as provider errors and are never returned to the author
as design defects.

## Dashboard

```bash
funcad-dashboard [--workspace-root DIR] [--host 127.0.0.1] [--port 8765] [--base-path /prefix]
```

By default the server opens a read-only viewer of `.runtime_runs/` under the workspace root (the current
directory by default). The Run monitor (`/runs`) lists every run with its phase,
budget use, latest agent activity and result. To create, queue, stop or resume tasks,
set `--workspace-root` to the checkout used for setup, keep the default
`.runtime_runs/` under it, and add `--enable-launch`. Open the printed **New task** link.

## Output layout

```
.runtime_runs/projects/<project>/
  task.md, workflow.json, mode.json       task and workflow state
  worker_turns/tNNN_<kind>/               prompts, events and responses of each agent turn
  runs/rNN/design/                        the revision's CAD source, STEP, scene.json, task_template.py
  runs/rNN/template_runs/aNNN/            prepared model, reviewer binding, trial results
  runs/rNN/result.json                    verdict and evidence of the revision
  completion_summary.md                   final summary
```
