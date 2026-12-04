# Security model

A harness run executes code written by an AI agent: the agent edits files and
runs commands during its turns, and the harness then builds the agent's CAD
source and runs its simulation callbacks. On Linux and WSL2 all of it runs
inside the sandbox that `bench setup` installs. Both platforms require the
sandbox to be configured before an agent can start.

**Native Windows free creation runs without a sandbox.** The agent and the
programs it writes have your access to files, processes and the network.
These runs carry an unsandboxed notice. All FunCADBench commands require Linux
or WSL2. See the [Windows guide](windows.md).

## What the sandbox enforces

- **Files.** An agent turn sees the files of its own project and the runtime it
  needs. It cannot read other projects, the harness's records of the run, your
  home directory, or any login except the one its own CLI needs. It cannot
  change the harness or the programs that judge its designs.
- **Network.** An agent turn reaches its model service and nothing else. The
  sandbox's proxy ends TLS and inspects every request. What passes is inference
  in the service's interface and, for a login, what the CLI needs to keep it
  working: the renewal of its token and the list of models. Other paths of those
  hosts, tools the provider would run (web search, code execution) and remote
  files or images are refused. Programs the agent wrote (CAD builds,
  simulations) run with no network.
- **The login in the record.** The agent's CLI has its login with it, so a model
  can print it. A Kimi or adapter turn whose output holds a secret value of its
  login is stopped and the value is withheld from the recorded events; Codex and
  Claude Code turns are guarded in their own ways (the Claude token never enters
  the sandbox).
- **Processes.** Each turn and each program is its own process, user and network
  namespace and is stopped as a whole. Simulations are bounded in time and memory.

## What it does not do

- It does not hide the agent's own login from the agent's CLI: the CLI needs it
  to call the model. A turn's private session files stay under the project's
  `worker_turns/<turn>/.benchmark-sandbox/`; do not publish that folder.
- A model endpoint you name yourself (`--api-base`, or an adapter's `model_api`)
  is inspected by its interface, not by its model: the sandbox cannot tell which
  model answers there.
- Hosts an agent adapter lists in `allowed_domains` without declaring them as a
  model endpoint are reachable without inspection; `bench setup` and
  `bench doctor` name them.

## The dashboard

The dashboard binds to `127.0.0.1` by default. It reads the saved records
of runs and can start, stop and resume runs when launched with `--enable-launch`.
Treat the printed action links as private. Do not publish it on a shared or public network: it shows everything
the runs recorded, including the agents' trajectories.

## Requirements of the host

The sandbox uses unprivileged user namespaces (bubblewrap). Where a system
refuses them for programs outside the system directories (Ubuntu 24.04 with
AppArmor does), setup stops and prints the one rule an administrator has to add;
nothing else needs elevated rights.

The machine provides `/usr/bin/python3`, with which the sandbox starts every
program, and CA certificates for the downloads of setup. Setup and every run are
done by an ordinary user; the sandbox refuses to run as root.
