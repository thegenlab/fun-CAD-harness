# Running FunCAD-Harness on Windows

## WSL2 (recommended)

WSL2 runs the Linux installation, including the sandbox for each agent and
every program it writes. Use this route for FunCADBench.

1. In an administrator PowerShell, install Ubuntu. Restart Windows if prompted,
   then open Ubuntu and create your Linux user.

   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl -l -v
   ```

   Check that `Ubuntu-24.04` shows **2** in the VERSION column. If it shows 1,
   run `wsl --set-version Ubuntu-24.04 2`. The PowerShell wrappers use the
   default distribution. Select this one with `wsl --set-default Ubuntu-24.04`.

2. In Ubuntu, clone into your Linux home directory. Keeping the checkout and
   workspace under `~/` gives CAD builds and the sandbox a Linux filesystem.
   Avoid `/mnt/c` for them.

   ```bash
   cd ~
   git clone https://github.com/thegenlab/fun-CAD-harness.git
   cd ~/funcad-harness
   ```

3. Install the standalone Linux build of your agent CLI inside Ubuntu. For Codex,
   check the [supported versions](../README.md#agents-and-reasoning-effort), download the
   x86-64 Linux binary from the [official releases](https://github.com/openai/codex/releases)
   and put it on your Linux `PATH` as `codex`. Start the login in Ubuntu:

   ```bash
   codex login
   ```

   Open the URL it prints in your Windows browser and complete the login in the
   WSL terminal. Check it with `codex login status`. The sandbox uses this Linux
   login. Run setup once per agent,
   replacing `codex` with `claude-code` or `kimi` as needed.

   ```bash
   python3 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup setup -a codex
   export PATH="$HOME/.funcad/bin:$PATH"
   funcad bench doctor
   ```

   If setup reports that Ubuntu blocked user namespaces, apply the specific
   administrator rule it prints inside Ubuntu, then repeat setup.

4. Start the GUI with the setup checkout as its workspace root:

   ```bash
   funcad-dashboard --workspace-root ~/funcad-harness --enable-launch --port 8765
   ```

   From Windows open the printed **New task** link. The server is reachable at
   `http://localhost:8765` (or your chosen port). Keep the path and the
   `#human=…` fragment for launch and queue controls. Stop the server with Ctrl+C.

5. To launch from Windows PowerShell, open the Linux checkout in PowerShell
   (for example `\\wsl.localhost\Ubuntu-24.04\home\YOUR_LINUX_USER\funcad-harness`).
   The wrappers use the native installation if present and otherwise call the
   launchers in `~/.funcad/bin` in the default WSL distribution. Use Linux paths
   for arguments passed to WSL. The GUI wrapper starts the server and opens the
   New task page in your Windows browser when it answers.

   ```powershell
   .\scripts\funcad.ps1 --help
   .\scripts\funcad-gui.ps1 --port 8765
   ```

   If you also have a native installation, use the Ubuntu terminal directly to
   select the WSL sandbox.

## Native Windows (free creation and GUI)

**No sandbox.** The agent and every program it writes run as your Windows
user, with access to your files and network. Use only a machine and an agent
you trust. Each run is marked unsandboxed in its saved state and in the GUI.

Install Git, Python 3.12 with the Windows Python launcher (`py`), and the agent
CLI you want to use. Log in to the agent on Windows. From the native checkout
in PowerShell:

```powershell
git clone https://github.com/thegenlab/fun-CAD-harness.git
cd funcad-harness
py -3.12 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup setup -a codex
py -3.12 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup doctor
```

Use `codex`, `claude-code` or `kimi` after `-a`. Omit `-a` to install just the
environments. Setup installs under `%USERPROFILE%\.funcad` by default. To use a
different directory set `$env:FUNCAD_HOME`, or pass `--home DIR` to setup and
doctor and set `FUNCAD_HOME` to that directory before using the wrappers.

```powershell
.\scripts\funcad.ps1 --worker-provider codex --reasoning high --tier light create --mode free --construction --reviewer-reasoning high --project cam_toy --task examples\tasks\cam_follower_toy.md
.\scripts\funcad-gui.ps1 --port 8765
```

The wrappers call `bin\funcad.cmd` and `bin\funcad-dashboard.cmd` under the
installation. You can call either launcher directly. Only your own free-creation
tasks and the GUI run here. All FunCADBench operations are refused, including
`bench run`, `bench batch`, `bench submit`, `setup --benchmark`,
`setup --evaluation-only` and local task evaluation. Use WSL2 for the benchmark.
