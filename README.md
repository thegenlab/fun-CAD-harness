<p align="center"><img src="assets/readme/logo.svg" width="84" alt="FunCAD"></p>

<h1 align="center">FunCAD-Harness</h1>

<p align="center"><b>Coding agents design CAD mechanisms. A physics harness tells them whether the mechanisms actually work.</b></p>

<p align="center">
  <a href="https://thegenlab.ai/funcad/"><img src="assets/readme/project.svg" height="30" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2610.26861"><img src="assets/readme/paper.svg" height="30" alt="Paper"></a>
  <a href="https://thegenlab.ai/funcad/demo/"><img src="assets/readme/demo.svg" height="30" alt="Demo"></a>
  <a href="https://github.com/thegenlab/fun-CAD-bench"><img src="assets/readme/benchmark.svg" height="30" alt="FunCADBench"></a>
  <a href="https://github.com/thegenlab/fun-CAD-harness"><img src="assets/readme/harness.svg" height="30" alt="FunCAD-Harness"></a>
  <a href="https://github.com/thegenlab/fun-CAD-bench-leaderboard"><img src="assets/readme/leaderboard.svg" height="30" alt="Leaderboard"></a>
</p>

[Chinese edition](README.zh-CN.md)

## What this is

FunCAD-Harness lets a coding agent design a working mechanism. The agent (Codex CLI, Claude Code,
Kimi CLI, or your own) builds the mechanism as CAD source and STEP geometry from a written task. The
harness turns that geometry into a PyChrono simulation, a reviewer agent binds the task's functional
tests to this particular design, and the measured results go back to the agent for the next
revision, until the mechanism passes or the budget runs out. Whether it works is decided by the
program, from the simulation; no model judges.

```
task ─▶ author agent ─▶ CAD source + STEP ─▶ harness prepares geometry
              ▲                                        │
              │                                        ▼
   feedback & evidence ◀── PyChrono tests ◀── reviewer binds tests
```

Use it in two ways:

- **Build a mechanism of your own** from a description of what it must do.
- **Run a model through [FunCADBench](https://github.com/thegenlab/fun-CAD-bench)**, the benchmark of 46
  mechanism-design tasks, under the fixed conditions of its harness track.

On Linux and WSL2, everything an agent does runs in the sandbox that setup installs: it sees only the files of its own run and reaches no
network address except its model service.

## Quick start

Linux x86-64, about 12 GB of disk, and one agent CLI installed and logged in as you normally use it:
[Kimi CLI](https://www.kimi.com/code), [Codex CLI](https://github.com/openai/codex) or
[Claude Code](https://docs.anthropic.com/en/docs/claude-code).

```bash
git clone https://github.com/thegenlab/fun-CAD-harness.git
cd funcad-harness

# environments, the sandbox, and the profile of your agent CLI; any Python 3.10 or newer
python3 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup setup -a codex
export PATH="$HOME/.funcad/bin:$PATH"

funcad bench doctor            # checks the installation; calls no model
```

Setup installs everything under `~/.funcad` and changes no system file. `-a` is `kimi`, `codex` or
`claude-code`; run it once per agent you want to use.

### Build a mechanism of your own

Write what the mechanism must do, with measurable functional requirements, in a text file (four
examples are in [`examples/tasks/`](examples/tasks)), and start a run:

```bash
funcad --worker-provider codex --reasoning high --tier light \
    create --mode free --construction --reviewer-reasoning high \
    --project cam_toy --task examples/tasks/cam_follower_toy.md

funcad resume cam_toy          # continues a stopped run with its remaining budget
```

The command runs until the run ends: when the mechanism passes, when the budget is used up, or when
the agent's login or quota needs you. The project is written to `.runtime_runs/projects/cam_toy/`
under the directory you start it in, or under `--workspace DIR` (an option of `funcad`, before
`create`).

## GUI

From the root of the FunCAD-Harness checkout you used for setup, start the dashboard:

```bash
funcad-dashboard --workspace-root . --enable-launch
```

Open the full **New task** link printed in the terminal, including its
`#human=…` fragment. Describe a task or load an example, choose an agent and a
budget, then select **Start now** or **Add to queue**. Queued tasks start in
order when the active dashboard runs finish. Keep the server running. The
**Run monitor** lets you stop or resume a run and open its CAD revisions,
trajectory, simulation results and motion replays. Omit `--enable-launch` for
a read-only dashboard, which can view other workspaces with `--workspace-root DIR`. The default port is 8765.

![The New task page: mode, task description, agent, model, budget and time limits](docs/images/new-task.png)

## Windows

Use **WSL2** for the full Linux sandbox, including FunCADBench.
Follow the [Windows setup guide](docs/windows.md) for installation, agent login
and PowerShell launchers.

**Native Windows runs without a sandbox.** The agent and every program it writes
run as your Windows user and can access your files and network. Use a trusted
machine and agent. Free creation and the GUI are available, and every such run
is marked unsandboxed. All FunCADBench commands, including local evaluation,
are refused.

## Run FunCADBench

On Linux or WSL2, the harness track of FunCADBench compares models: every model runs in this harness with three hours
of active time and one attempt per task, and the tests are bound by the same model in a new session.
The tasks are in the [FunCADBench repository](https://github.com/thegenlab/fun-CAD-bench). After the quick start
above, which installed the `funcad` command, give the installation a checkout of the benchmark once:

```bash
git clone https://github.com/thegenlab/fun-CAD-bench.git ../funcadbench
funcad bench setup -a codex --benchmark ../funcadbench

funcad bench doctor                                   # now also evaluates a known design and runs a model-free agent through a task
funcad bench run -a codex -m <model> -j 8 -o runs/my-model
funcad bench status runs/my-model
```

`-a` is the agent you set up: `kimi`, `codex`, `claude-code`, or your own.

Running the same `bench run` command again continues an interrupted run: ended tasks are skipped and
interrupted ones resume.

### Internal mixed-review experiment

Add `--internal-mixed` to `funcad bench run -a codex -m gpt-6.3-astra --reasoning high -o runs/mixed`
to use a fresh GPT-6 Astra medium reviewer for each binding. Repeat the flag
when resuming. This preset retains the binding deadline and records
`track: internal` and `protocol: internal-v2-mixed`. Do not submit this
report as protocol v1. Resume, reporting and export check each saved workflow
against the batch protocol and reject conflicts. Without the flag the reviewer
still matches the author.

Independently of this preset, a template may declare `STRUCTURE_MOTION`
by trial and role. A binding then maps roles to distinct prepared bodies in
`STRUCTURE_BODIES`. The recorded motion must satisfy the declared movement
in addition to existing checks. The solver records maximum excursions from
the initial pose at each accepted step for the declared bodies. A turn requires
more than 0.01 rad. A move requires a turn or more than 0.00001 m of translation.
The rise and drop rules require both a turn and a vertical excursion over
0.00001 m in the specified direction during the trial, possibly at different
steps. Templates without declarations keep the original reviewer prompt.

### Submit to the leaderboard

```bash
funcad bench report runs/my-model --organization "My Lab"   # results.json and metadata.yaml
funcad bench submit runs/my-model -o submission       # each task's design, binding, trajectories and time ledger
```

1. Publish the `submission` directory in a public data repository of your own (a Hugging Face dataset,
   a GitHub repository or release, Zenodo), downloadable without logging in, and write its address into
   `artifacts` of `metadata.yaml`. The leaderboard keeps no copy; the entry links to your repository.
2. Open a pull request to the [leaderboard repository](https://github.com/thegenlab/fun-CAD-bench-leaderboard) that
   adds `submissions/<yyyymm>_<model>_<agent>/` with `metadata.yaml` and `results.json`.

`--organization` is who submits the entry, shown on the leaderboard. `results.json` carries each task's
token usage as the agents reported it (input, cached input, cache writes, output), the constructor's and
the reviewer's apart; the leaderboard prices the constructor's at the model's public API rates, as the
paper does, so you do not enter a cost.

Publish the `submission` directory, not the run directory: under `.benchmark-sandbox/` the run
directory keeps each agent's private session files.

`bench submit` redacts the recorded turns, results and time ledgers: the directories of the run, the
Harness, the installation and home directories become `<RUN>`, `<HARNESS>`, `<FUNCAD_HOME>`, `~` or
`/home/<USER>`, a host name like `ip-10-0-0-5` becomes `<HOST>`, and text shaped like an API key, token,
private key or e-mail address becomes `<REDACTED:kind>`. Prompts, the agents' thoughts and outputs, token
usage and session ids stay as recorded, and designs and bindings are not touched. `redaction.json` in the
submission counts what was replaced. Read through the submission before publishing it all the same: a
name or secret of another shape is not recognised. `--no-redact` keeps everything as recorded.

---

## Details

### Platforms

| Platform | Support |
|---|---|
| Linux x86-64 | Full sandbox, free creation, GUI and FunCADBench |
| WSL2 (x86-64 Linux) | Full Linux sandbox, free creation, GUI and FunCADBench |
| Native Windows | Free creation and GUI only. No sandbox or FunCADBench |
| macOS | Unsupported |
| Docker | Unsupported. The earlier image is gone. Run on a Linux host or WSL2 |

### Requirements

Linux x86-64 with `/usr/bin/python3` and CA certificates. Budget 2 CPU cores and 8 GiB of memory for
each task that runs at the same time. The sandbox is built on unprivileged user namespaces; setup
checks them and, where the system refuses them (Ubuntu 24.04 with AppArmor does), prints the one rule
an administrator has to add. An interrupted setup continues when you run it again.

### Agents and reasoning effort

| Agent | `bench setup -a` and `bench run -a` | `--worker-provider` | Reasoning effort |
|---|---|---|---|
| Codex CLI (releases 0.155.1 to 0.172.0) | `codex` | `codex` | `low` to `xhigh` |
| Claude Code | `claude-code` | `claude` | with a Claude login, `high` only |
| Kimi CLI | `kimi` | `kimi` | K3 has `low`, `high` and `max` |
| Cursor CLI | `cursor` | `cursor` | part of the model name (`-m`); `--reasoning` does not change it |

- `bench run` uses `high` unless you name another with `--reasoning`; one run has one effort.
- For a run of your own (`create`), give `--reasoning` and `--reviewer-reasoning` as in the quick
  start: left out, they are `medium` for Claude Code and Kimi, which neither takes, and the turn is
  refused.
- Setup makes a private copy of the CLI's program and points the sandbox at your login. It supports
  the official standalone installers; an npm installation, whose command is a launcher script, is
  refused with a message.
- For Cursor, setup also records the model list of your Cursor CLI (`cursor-agent models`); each turn's
  model is checked against it. Run `bench setup -a cursor` again after updating the CLI.
- With a Claude login, the sandbox's network policy admits only `claude-fable-5-1` at `high`. To run
  another model through Claude Code, use your own endpoint.

### Your own model endpoint

```bash
funcad bench setup -a codex --api-base https://host/v1 --api-key-file key.txt
```

With `--api-base` and `--api-key-file`, Codex talks to an OpenAI Responses endpoint
(`https://host/v1`) and Claude Code to an Anthropic Messages endpoint (`https://host`). The Kimi CLI
takes its endpoint and key from its own `config.toml`. The sandbox inspects the requests to your
endpoint as it does for the built-in services: only inference in that interface passes, with no
other path of the host, no tool the provider would run (web search, code execution) and no remote
file or image.

### Your own agent CLI

An agent CLI the harness does not know is connected with an *agent adapter*: one Python class that
says how the CLI runs a turn inside the sandbox.

```bash
funcad bench setup -a my-agent --adapter my_package.my_adapter:MyAdapter \
    --adapter-path /path/to/the/directory/holding/my_package --account ~/.my-agent
funcad bench run -a my-agent -m my-model -t 3 -o runs/try
```

The class subclasses `CliAdapter`
([`benchmark_sandbox/agent_adapter.py`](simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/agent_adapter.py),
whose docstring is the reference) and provides:

| Method | What it says |
|---|---|
| `setup(options)` | The settings of a new profile: where the CLI and its login are |
| `command(turn)` | The argv and environment that start one turn |
| `events(line, turn)` | The CLI's output, line by line, as turn events |
| `prepare_home(turn)` | The login and configuration in the turn's fresh private home |
| `capture_session`, `restore_session` | The files that let a later turn continue a session |
| `model_api(settings)` | The model endpoint and the interface it speaks: `{"kind": ..., "base_url": "https://host/path"}`, kind `anthropic_messages`, `openai_responses` or `openai_chat` |
| `allowed_domains(settings)` | Other hosts the agent may reach; requests to them are not inspected |

Turn events are JSON objects; the harness reads four kinds: one `session` (a UUID), `message`
(assistant text; the last is the answer, a JSON object), one `completed` naming the model and carrying the
turn's token `usage` (`input_tokens` including cached input, `cached_input_tokens`,
`cache_write_input_tokens`, `output_tokens` including reasoning), and `error`. Without `usage` the
leaderboard has no tokens or cost for the run.
[`oracle_agent.py`](simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/oracle_agent.py)
is a complete adapter in about a hundred lines. It calls no model: for a task it has a bundled
example of, it delivers that design and then that binding, so
`funcad bench run -a oracle -t 3 -o runs/oracle` drives the whole loop without a login or any cost.
`bench doctor` runs it.

Three things an adapter has to respect:

- The directory it prepares (`turn.home`) is not the CLI's `$HOME`: the sandbox gives every turn its
  own empty `$HOME` and temporary directories. Point the CLI at `turn.home` with the CLI's own
  setting (an environment variable or an option).
- Copy session files out of `turn.home` with `private_copy` or `private_tree`. The CLI, and any
  command its model ran, could have left a link there to a file of the host.
- The endpoint named by `model_api` is inspected, and the CLI must accept the sandbox's certificate
  authority, which it finds in `SSL_CERT_FILE`, `NODE_EXTRA_CA_CERTS`, `REQUESTS_CA_BUNDLE` and
  `CURL_CA_BUNDLE`. A host named only by `allowed_domains` is reachable and nothing more is checked;
  `bench setup` and `bench doctor` name such hosts. Use it only for a model interface other than the
  three above, and say so when you publish results.
- A name the harness already uses (`kimi`, `codex`, `claude-code`, `cursor` and their aliases)
  cannot be an adapter's name.

The interface has been run end to end with the oracle, and the inspection of a declared endpoint
with a probe program in the sandbox; no third-party model agent has been connected through it yet.

### What `bench doctor` checks

On Linux and WSL2, without calling any model: the two environments import; the system's Python is there and user
namespaces work; a probe program inside
the sandbox can reach neither the network nor files it was not given; each agent's profile is accepted;
Codex's own sandbox starts inside ours without the login being read. With a FunCADBench checkout it
also evaluates a design that is known to pass, and takes the model-free oracle agent through a task
(an author turn, a reviewer turn and the evaluation). Those two take about seven minutes together;
`--quick` skips them.

### Long runs

- **Several machines.** `--shard 1/4` … `--shard 4/4` split the task list; `-t 1-10,25` selects tasks.
- **When a login or quota fails,** dispatching pauses and tasks already running finish their turn.
  Fix it and run the same command again.
- **One attempt per task.** To run a task again from the start, use a new output directory.
- **Inside a Slurm job.** Setup run inside a job writes profiles that are valid in that job only.
  Claude Code with a Claude login and Codex are for an ordinary machine outside Slurm; setup says so
  when it refuses them.

### How a run works

1. **Construction.** The author agent decomposes the task into required functions, builds the
   mechanism (any CAD tool; build123d is provided) and, for a task of your own, drafts its test
   template with the [template API](benchmark_templates/AUTHORING_API.md). It can build, preview,
   check and simulate drafts with the
   [author tools](simulation_ready_cad_workflow/validation_pipeline/slim_harness/AUTHOR_TOOLS.md).
2. **Preparation.** The harness imports the original STEP solids, builds collision geometry and
   checks parts, joints and supports.
3. **Review and binding.** A reviewer agent, in a session of its own, binds the template's
   operations and measurements to the actual parts of this design.
4. **Simulation.** PyChrono runs every trial; fixed expressions over measured signals decide each
   functional check, and the simulated motion is audited for interference.
5. **Feedback.** Results, failure evidence and the remaining budget go back to the author, who
   revises the design, adjusts allowed parameters (recorded, never silently), or finishes.

A run ends when it passes, when its budget is used up, when an agent login or quota needs you, or
when you stop it. Login, quota and connection failures are never returned to the author as design
defects.

### Budgets

| Tier (`--tier`) | Total active time | Per simulation | Tests per design | Parts |
|---|---|---|---|---|
| `light` | 1 h | 1 min | 2 | 10 |
| `medium` | 2 h | 3 min | 2 | 15 |
| `high` (default) | 3 h | 5 min | 5 | 20 |

`--budget-hours` and `--simulation-timeout` choose other limits. Active time counts the work of
agents, CAD, physics and audits, not waiting for a provider. Benchmark runs always use 3 h and 5 min.

### The sandbox

On Linux and WSL2 an agent turn sees the files of its own run and reaches its model service and nothing else, through
a proxy that inspects every request. Programs the agent wrote (CAD builds, simulations) run with no
network. Setup must configure the sandbox before an agent run can start on these platforms. [docs/security.md](docs/security.md) says what is enforced and what is not.

### More

- [docs/configuration.md](docs/configuration.md): every setup option, models, the reviewer, the
  dashboard, the layout of a project's files.
- `"$HOME/.funcad/envs/cad/bin/python" scripts/run_tests.py` runs the unit tests; its last line,
  `RESULT:`, says whether anything failed unexpectedly. The tests that need PyChrono run when
  `SIMREADY_TEST_CHRONO_PYTHON` points to `$HOME/.funcad/envs/chrono/bin/python` and are skipped
  otherwise.

## Citation

FunCADBench and FunCAD-Harness come from the paper *Can It Actually Work? Synthesizing Functional CAD
Mechanisms*. If you use either, please cite it:

```bibtex
@article{zhang2026funcad,
  title   = {Can It Actually Work? Synthesizing Functional CAD Mechanisms},
  author  = {Zhang, Wenqian and Huang, Yangyi and Xu, Zigeng and Liu, Weiyang and Liu, Zhen},
  journal = {arXiv preprint arXiv:2610.26861},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The bundled three.js build in the dashboard keeps its own MIT notice
(`dashboard/static/viewer3d.LICENSE.txt`).
