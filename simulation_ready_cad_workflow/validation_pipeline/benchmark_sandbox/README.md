# The sandbox

Everything a benchmark run executes that was written or chosen by a model runs in here: each agent turn,
and each program the evaluation starts from a delivered design or binding.

What it enforces:

- **Files.** A turn sees the files of its own task and the runtime it needs, read-only where it must not
  change them. It does not see other tasks, the Harness's records of the run, the user's home, or any
  login but the one its agent CLI needs.
- **Network.** Offline by default. An agent turn reaches its model service and nothing else, through a
  proxy that ends TLS and inspects every request: inference in the service's interface passes and, for a
  login, the renewal of its token and the list of models; other paths of those hosts, tools the provider
  would run (web search, code execution) and remote files or images are refused. Evaluation of a design
  and a binding has no network at all.
- **Processes.** Each run is its own process, user and network namespace and is stopped as a whole.

It is built on Anthropic's sandbox-runtime (a pinned release with the patches in `upstream_srt/`, applied
by `install_runtime.py`) and bubblewrap. `bench setup` installs both; nothing is changed outside the
installation directory.

| Part | File |
|---|---|
| Offline execution of evaluation programs | `formal_compute.py` |
| The launcher of a sandboxed process and its policy | `srt.py`, `policy.py` |
| The request inspection of the proxy | `upstream_srt/deepseek-inference-policy.mjs` |
| Model endpoints declared for inspection | `model_endpoints.py` |
| Withholding a login's values from a turn's record | `login_values.py` |
| The interface for an agent CLI of your own | `agent_adapter.py`, with `oracle_agent.py` as a complete example (FunCAD-Harness) |
| The build recipe of the runtime | `install_runtime.py`, `upstream_srt/README.md` |

How to set it up, what `bench doctor` checks, and how to connect your own agent CLI are described in the
README of FunCAD-Harness (https://github.com/thegenlab/fun-CAD-harness).
