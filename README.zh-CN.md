<p align="center"><img src="assets/readme/logo.svg" width="84" alt="FunCAD"></p>

<h1 align="center">FunCAD-Harness</h1>

<p align="center"><b>让编码智能体设计 CAD 机构，用物理仿真检验机构能否真正工作。</b></p>

<p align="center">
  <a href="https://thegenlab.ai/funcad/"><img src="assets/readme/project.svg" height="30" alt="项目主页"></a>
  <a href="https://arxiv.org/abs/2610.26861"><img src="assets/readme/paper.svg" height="30" alt="论文"></a>
  <a href="https://thegenlab.ai/funcad/demo/"><img src="assets/readme/demo.svg" height="30" alt="演示"></a>
  <a href="https://github.com/thegenlab/fun-CAD-bench"><img src="assets/readme/benchmark.svg" height="30" alt="FunCADBench"></a>
  <a href="https://github.com/thegenlab/fun-CAD-harness"><img src="assets/readme/harness.svg" height="30" alt="FunCAD-Harness"></a>
  <a href="https://github.com/thegenlab/fun-CAD-bench-leaderboard"><img src="assets/readme/leaderboard.svg" height="30" alt="排行榜"></a>
</p>

[English](README.md)

## 项目简介

FunCAD-Harness 让编码智能体（Codex CLI、Claude Code、Kimi CLI 或你自己的智能体）根据文字任务编写 CAD 源码并生成 STEP 几何。Harness 将几何转换为 PyChrono 仿真，审核智能体将任务的功能测试绑定到这个设计。测量结果反馈给设计智能体，供下一轮修订，直到机构通过或预算用尽。是否通过由程序依据仿真结果判定。

```
任务 ─▶ 设计智能体 ─▶ CAD 源码 + STEP ─▶ Harness 准备几何
             ▲                                │
             │                                ▼
         反馈与证据 ◀── PyChrono 测试 ◀── 审核智能体绑定测试
```

- **自由设计**：描述一个机构需要实现的功能，让智能体从头设计。
- **运行基准**：在 [FunCADBench](https://github.com/thegenlab/fun-CAD-bench) 的 Harness 赛道上，按统一条件测试模型完成 46 项机构设计任务的表现。

在 Linux 和 WSL2 上，智能体及其编写的程序都在安装程序配置的沙箱中运行。智能体只能看到本次运行的文件，网络只能访问它的模型服务。

## 快速开始

准备一台 x86-64 Linux 主机、约 12 GB 磁盘空间，并先安装和登录一个智能体 CLI：[Kimi CLI](https://www.kimi.com/code)、[Codex CLI](https://github.com/openai/codex) 或 [Claude Code](https://docs.anthropic.com/en/docs/claude-code)。

```bash
git clone https://github.com/thegenlab/fun-CAD-harness.git
cd funcad-harness

# 用 Python 3.10 或更新版本安装环境、沙箱和智能体配置
python3 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup setup -a codex
export PATH="$HOME/.funcad/bin:$PATH"

funcad bench doctor            # 检查安装，无需调用模型
```

安装内容写入 `~/.funcad`，系统文件不变。每个智能体分别运行一次安装命令，`-a` 可选 `kimi`、`codex` 或 `claude-code`。

### 设计自己的机构

在文本文件中写明机构要做什么以及可测量的功能要求。[示例目录](examples/tasks)中有四个任务可供参考。

```bash
funcad --worker-provider codex --reasoning high --tier light \
    create --mode free --construction --reviewer-reasoning high \
    --project cam_toy --task examples/tasks/cam_follower_toy.md

funcad resume cam_toy          # 用剩余预算继续已停止的运行
```

命令持续运行，直到机构通过、预算用尽，或需要你处理登录或额度问题。项目写入当前目录的 `.runtime_runs/projects/cam_toy/`。要更改位置，在 `create` 前加上 `--workspace DIR`。

## 图形界面

进入安装时使用的 FunCAD-Harness 仓库根目录，启动看板：

```bash
funcad-dashboard --workspace-root . --enable-launch
```

打开终端打印的完整 **New task** 链接，保留末尾的 `#human=…`。在**新任务**页写下描述或载入示例，选择智能体和预算，然后选择**立即开始**或**加入队列**。当前看板启动的任务全部结束后，排队的任务会依次启动。请保持服务运行。在**运行监视器**中可以停止或继续任务，查看各版 CAD、智能体轨迹、仿真结果和运动回放。省略 `--enable-launch` 即可启动只读看板，此时可用 `--workspace-root DIR` 查看其他工作目录。默认端口为 8765。

![新任务页面：模式、任务描述、智能体、模型、预算与时长上限](docs/images/new-task-zh.png)

## Windows

推荐使用 **WSL2**，它提供完整的 Linux 沙箱，支持 FunCADBench。安装、智能体登录以及 PowerShell 启动脚本的用法见 [Windows 指南](docs/windows.md)。

**原生 Windows 没有沙箱。** 智能体及其编写的所有程序都以你的 Windows 用户身份运行，可以访问你的文件和网络。请使用可信的机器和智能体。原生 Windows 只提供自由设计和图形界面，每次运行都会标明未使用沙箱。所有 FunCADBench 命令均会被拒绝，包括本地评测。

## 运行 FunCADBench

在 Linux 或 WSL2 上，FunCADBench 的 Harness 赛道为每个模型的每项任务提供三小时活跃时间、一次尝试。测试由同一个模型在新会话中绑定。按照快速开始安装 `funcad` 后，注册一份[基准仓库](https://github.com/thegenlab/fun-CAD-bench)的本地副本：

```bash
git clone https://github.com/thegenlab/fun-CAD-bench.git ../funcadbench
funcad bench setup -a codex --benchmark ../funcadbench

funcad bench doctor           # 同时评测一个已知设计，并让无需模型的智能体完成一项任务
funcad bench run -a codex -m <model> -j 8 -o runs/my-model
funcad bench status runs/my-model
```

`-a` 指定已配置的智能体：`kimi`、`codex`、`claude-code` 或自定义智能体。中断后再次执行相同的 `bench run` 命令会跳过已结束的任务，继续未完成的任务。

### 内部双模型实验

在 `funcad bench run -a codex -m gpt-6.3-astra --reasoning high -o runs/mixed` 后加 `--internal-mixed`，每次绑定由新的 GPT-6 Astra Medium 会话完成。续跑时保留该参数。绑定限时不变，报告标为 `track: internal` 和 `protocol: internal-v2-mixed`，不能作为标准 v1 提交。续跑、汇总及导出时会逐题核对工作流与批次协议，发现冲突即停止。默认仍使用与构造方相同的模型和推理强度。

模板还可独立声明按工况和角色划分的 `STRUCTURE_MOTION`。绑定须用 `STRUCTURE_BODIES` 将角色映射到不同实体。除原有检查外，记录的运动也须满足声明。每个已完成的仿真步都会更新指定刚体相对初始姿态的最大偏移。转动需超过 0.01 rad，移动需满足转动要求或平移超过 0.00001 m。升降转动需在同一工况内同时满足转动和指定方向竖直位移超过 0.00001 m 的要求，两者可发生在不同步。未声明的模板保留原评审提示词。

### 提交到排行榜

```bash
funcad bench report runs/my-model --organization "My Lab"   # 生成 results.json 和 metadata.yaml
funcad bench submit runs/my-model -o submission            # 汇总设计、绑定、轨迹和计时记录
```

1. 将 `submission` 目录发布到可匿名下载的公共数据仓库，例如 Hugging Face 数据集、GitHub 仓库或 Release、Zenodo。把地址写入 `metadata.yaml` 的 `artifacts` 字段。排行榜通过链接访问你的仓库。
2. 向[排行榜仓库](https://github.com/thegenlab/fun-CAD-bench-leaderboard)提交拉取请求，在 `submissions/<yyyymm>_<model>_<agent>/` 下添加 `metadata.yaml` 和 `results.json`。

`--organization` 是排行榜展示的提交方名称。`results.json` 按任务分别保存设计者与审核者报告的输入、缓存输入、缓存写入、输出 token 用量。排行榜按论文方法，根据模型公开 API 价格计算设计者的费用，无需自行填写。

只发布 `submission` 目录。原始运行目录下的 `.benchmark-sandbox/` 含有智能体的私有会话文件。`bench submit` 会处理轮次、结果和计时记录中的敏感信息：运行、Harness、安装和用户目录分别替换为 `<RUN>`、`<HARNESS>`、`<FUNCAD_HOME>`、`~` 或 `/home/<USER>`，类似 `ip-10-0-0-5` 的主机名替换为 `<HOST>`，符合 API 密钥、令牌、私钥或邮箱格式的文本替换为 `<REDACTED:kind>`。提示词、智能体思考过程和输出、token 用量、会话 ID、设计和绑定保留原样。`redaction.json` 记录替换次数。发布前请通读提交内容，其他形式的姓名或秘密可能仍在其中。`--no-redact` 会保留全部原始记录。

---

## 详细说明

### 平台支持

| 平台 | 支持情况 |
|---|---|
| Linux x86-64 | 完整沙箱、自由设计、图形界面和 FunCADBench |
| WSL2（x86-64 Linux） | 完整 Linux 沙箱、自由设计、图形界面和 FunCADBench |
| 原生 Windows | 仅自由设计和图形界面。没有沙箱，不能使用 FunCADBench |
| macOS | 不支持 |
| Docker | 不支持。旧镜像已移除，请在 Linux 主机或 WSL2 上运行 |

### 系统要求

Linux x86-64 需要 `/usr/bin/python3` 和 CA 证书。每个并发任务预留 2 个 CPU 核心和 8 GiB 内存。沙箱使用非特权用户命名空间。如果系统限制此功能（例如启用了 AppArmor 的 Ubuntu 24.04），安装程序会打印管理员需要添加的规则。安装中断后可重新运行同一命令继续。

### 智能体与推理强度

| 智能体 | `bench setup -a` 和 `bench run -a` | `--worker-provider` | 推理强度 |
|---|---|---|---|
| Codex CLI（0.155.1 至 0.172.0） | `codex` | `codex` | `low` 至 `xhigh` |
| Claude Code | `claude-code` | `claude` | 使用 Claude 登录时仅限 `high` |
| Kimi CLI | `kimi` | `kimi` | K3 支持 `low`、`high` 和 `max` |
| Cursor CLI | `cursor` | `cursor` | 由模型名（`-m`）指定，`--reasoning` 对其无效 |

- `bench run` 默认使用 `high`，可用 `--reasoning` 更改；一次运行只用一种强度。
- 自由设计（`create`）时请按快速开始显式指定 `--reasoning` 和 `--reviewer-reasoning`。Claude Code 和 Kimi 不接受缺省的 `medium`，会拒绝该轮运行。
- 安装程序为智能体 CLI 创建私有副本，并将沙箱指向你的登录凭证。请使用官方独立安装程序。通过 npm 安装时，如命令是启动脚本，安装程序会给出提示并拒绝配置。
- 对 Cursor，安装程序还记录 `cursor-agent models` 输出的模型列表，每轮会检查所用模型。更新 CLI 后请重新运行 `bench setup -a cursor`。
- 使用 Claude 登录时，沙箱的网络策略只允许以 `high` 运行 `claude-fable-5-1`。要通过 Claude Code 使用其他模型，请配置自己的端点。

### 自定义模型端点

```bash
funcad bench setup -a codex --api-base https://host/v1 --api-key-file key.txt
```

指定 `--api-base` 和 `--api-key-file` 后，Codex 使用 OpenAI Responses 接口（`https://host/v1`），Claude Code 使用 Anthropic Messages 接口（`https://host`）。Kimi CLI 从自己的 `config.toml` 读取端点和密钥。沙箱按接口检查请求，仅放行推理，阻止访问同一主机的其他路径、服务端工具和远程文件或图像。

### 自定义智能体 CLI

通过一个 Python 适配器类描述 CLI 在沙箱中如何运行一轮，即可接入自定义智能体。

```bash
funcad bench setup -a my-agent --adapter my_package.my_adapter:MyAdapter \
    --adapter-path /path/to/the/directory/holding/my_package --account ~/.my-agent
funcad bench run -a my-agent -m my-model -t 3 -o runs/try
```

适配器继承 `CliAdapter`。[agent_adapter.py](simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/agent_adapter.py) 的文档字符串描述了接口契约。

| 方法 | 职责 |
|---|---|
| `setup(options)` | 配置新实例，记录 CLI 和登录凭证的位置 |
| `command(turn)` | 指定启动一轮所用的参数和环境 |
| `events(line, turn)` | 将 CLI 输出转换为轮次事件 |
| `prepare_home(turn)` | 在本轮的私有目录中准备登录环境 |
| `capture_session`、`restore_session` | 保存与恢复下一轮继续会话所需的文件 |
| `model_api(settings)` | 声明模型端点及接口，格式为 `{"kind": ..., "base_url": "https://host/path"}`，类型可为 `anthropic_messages`、`openai_responses` 或 `openai_chat` |
| `allowed_domains(settings)` | 声明其他允许访问的主机，其请求不受接口检查 |

轮次事件为 JSON 对象。Harness 读取 `session`（UUID）、`message`（助手文本，最后一条是 JSON 答案）、`completed`（模型名和 token 用量）及 `error`。用量字段为 `input_tokens`（含缓存输入）、`cached_input_tokens`、`cache_write_input_tokens` 和 `output_tokens`（含推理）。缺少用量时，排行榜无法统计 token 和费用。

[oracle_agent.py](simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/oracle_agent.py) 是约一百行的完整示例。对于附带示例的任务，它依次提交设计与绑定。用 `funcad bench run -a oracle -t 3 -o runs/oracle` 可在无需登录、无需模型调用的情况下走完整个流程。`bench doctor` 也使用它。

编写适配器时请注意：

- 沙箱给每轮分配独立的空 `$HOME` 和临时目录。请用 CLI 自己的环境变量或选项把它指向 `turn.home`。
- 用 `private_copy` 或 `private_tree` 从 `turn.home` 复制会话文件，其中可能有指向主机文件的链接。
- 对于 `model_api` 声明的端点，CLI 必须接受沙箱证书。证书路径在 `SSL_CERT_FILE`、`NODE_EXTRA_CA_CERTS` 和 `CURL_CA_BUNDLE` 中。仅列在 `allowed_domains` 中的主机只按名称放行；`bench setup` 和 `bench doctor` 会列出这些主机。仅在使用上述三种接口之外的模型接口时这样配置，并在发布结果时说明。
- 适配器不能使用现有名称及其别名：`kimi`、`codex`、`claude-code`、`cursor`。

接口已通过 oracle 端到端测试，声明端点的请求检查也用沙箱内的探针验证过。尚未用此接口接入第三方模型智能体。

### `bench doctor` 检查什么

在 Linux 或 WSL2 上，无需调用模型即可检查两个环境能否导入、系统 Python 和用户命名空间是否可用、沙箱内程序是否只能读取授权文件且无法访问网络、各智能体配置是否有效，以及 Codex 自身的沙箱能否在不读取登录凭证的情况下启动。配置了基准仓库后，还会评测一个已知可通过的设计，再用 oracle 完成设计、审核和评测。后两项共约七分钟，可用 `--quick` 跳过。

### 长时间运行

- **分散到多台机器**：用 `--shard 1/4` 至 `--shard 4/4` 切分任务列表；`-t 1-10,25` 选择任务。
- **登录或额度异常**：暂停分派，已在运行的任务会结束当前轮。处理问题后再次执行相同命令即可。
- **每项任务一次尝试**：从头重跑时请使用新的输出目录。
- **Slurm 作业**：在作业内运行安装程序写入的配置只对该作业有效。使用 Claude 登录的 Claude Code 与 Codex 需在 Slurm 外的普通主机上运行；安装程序会说明拒绝原因。

### 一次运行的流程

1. **设计**：设计智能体分解任务功能，使用 CAD 工具（附带 build123d）构建机构，并为自由设计任务通过[模板 API](benchmark_templates/AUTHORING_API.md)起草测试。它可以用[设计工具](simulation_ready_cad_workflow/validation_pipeline/slim_harness/AUTHOR_TOOLS.md)构建、预览、检查及仿真草稿。
2. **准备**：Harness 导入原始 STEP 实体，生成碰撞几何，检查零件、关节和支承。
3. **审核和绑定**：审核智能体在独立会话中将模板的操作和测量绑定到该设计的实际零件。
4. **仿真**：PyChrono 运行所有试验。程序对测量信号应用固定判据，确定各项功能是否通过，并检查仿真运动中的干涉。
5. **反馈**：将结果、失败证据和剩余预算交还设计智能体，以便修订设计、记录并调整允许修改的参数，或结束任务。

机构通过、预算用尽、登录或额度需要处理、手动停止，都会结束一次运行。登录、额度与连接故障单独记录，不计为设计缺陷。

### 预算

| 档位（`--tier`） | 总活跃时间 | 每次仿真 | 每个设计的测试数 | 零件数 |
|---|---|---|---|---|
| `light` | 1 小时 | 1 分钟 | 2 | 10 |
| `medium` | 2 小时 | 3 分钟 | 2 | 15 |
| `high`（默认） | 3 小时 | 5 分钟 | 5 | 20 |

`--budget-hours` 和 `--simulation-timeout` 可选择其他限制。活跃时间统计智能体、CAD、物理仿真和审计的工作时间，等待服务商的时间不计。基准固定为总活跃时间 3 小时，每次仿真 5 分钟。

### 沙箱

在 Linux 与 WSL2 上，智能体只能看到本次运行的文件，并通过检查每个请求的代理访问模型服务。智能体编写的程序（CAD 构建、仿真）无法访问网络。这些平台上的智能体运行需要已配置的沙箱。详细边界见[安全说明](docs/security.md)。

### 更多资料

- [配置说明](docs/configuration.md)介绍安装选项、模型、审核者、看板以及项目文件布局。
- 用 `"$HOME/.funcad/envs/cad/bin/python" scripts/run_tests.py` 运行单元测试，最后一行 `RESULT:` 表示是否出现非预期失败。设置 `SIMREADY_TEST_CHRONO_PYTHON` 指向 `$HOME/.funcad/envs/chrono/bin/python` 即可运行 PyChrono 测试；未设置时会跳过这些测试。

## 引用

FunCADBench 与 FunCAD-Harness 源自论文 *Can It Actually Work? Synthesizing Functional CAD Mechanisms*。如果使用了其中任何一个项目，请引用该论文：

```bibtex
@article{zhang2026funcad,
  title   = {Can It Actually Work? Synthesizing Functional CAD Mechanisms},
  author  = {Zhang, Wenqian and Huang, Yangyi and Xu, Zigeng and Liu, Weiyang and Liu, Zhen},
  journal = {arXiv preprint arXiv:2610.26861},
  year    = {2026}
}
```

## 许可证

本项目采用 MIT 许可证，见 [LICENSE](LICENSE)。看板附带的 three.js 保留自己的 MIT 声明（`dashboard/static/viewer3d.LICENSE.txt`）。
