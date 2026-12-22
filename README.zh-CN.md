# Prax Agent

**让 AI 对交付结果负责。**

Prax Agent 是一个开源编程智能体框架。在 Git 仓库里运行 `prax work`，用自然语言说明任务目标和权限。Prax 结合项目历史制定计划，调度 Codex 改代码并自测，再独立检查**哪些测试能证明你的要求已满足**。发现问题后，它会在授权和预算内返修，或报告未解决的问题和依据。

[English](README.md) · [工作原理](#工作原理) · [快速开始](#快速开始) · [实际评测](#实际评测) · [MIT](LICENSE)

> **2.1.0 是正式版，1.0 处于维护期。** 2.1 保留了直接调用模型的 `prax prompt` 和 `prax repl`、Prax Shift 托管、单次验证、定时调度与通知、技能与自定义 Agent、MCP 工具、记忆和内容写作流程。
>
> [1.0 中文文档](docs/v1/README.zh-CN.md) · [1.0 English](docs/v1/README.md) · [1.0 模型配置](docs/v1/getting-started.md)

## 工作原理

以一次允许修改代码、离线复验和返修的 `prax work` 任务为例。Prax 负责规划和验收，Codex 负责修改代码和自测。

![Prax Agent 架构图。用户明确目标和权限后，Prax 规划任务，Codex 执行。Prax 独立复核并在隔离副本中复验，根据证据、授权和预算决定交付、返修或暂停。](docs/assets/work-architecture.zh-CN.svg)

**复核者看什么？** 规划、执行和复核可以使用同一个模型，三个角色的上下文相互分开。复核者看到用户目标和当前代码，看不到执行器的自评。Prax 在隔离副本中运行选定的测试，核对断言与实际结果。如果发现没有运行任何用例，或所有用例都被跳过，就不会判定通过。

**失败后会怎样？** 有改前快照时，Prax 会用相同用例对照新旧代码。能归因于本次修改、仍在授权和预算内的问题可以返修。原本就存在的失败、无法判断归属的改动和缺失的证据会单独列出，供你决定下一步。

<details>
<summary><strong>上下文、权限和恢复</strong></summary>

- **模型与历史**　`prax work` 当前使用 Codex 执行。`PRAX_PLANNER_MODEL` 和 `PRAX_REVIEW_MODEL` 可分别指定规划和复核模型。Prax 可以检索本机可访问的 Prax、Codex、Claude Code、Gemini CLI 和部分 CodeBuddy 项目记录，再与当前代码核对。[跨工具接续](docs/conversation-handoff.md)依赖可读取的记录，无法访问模型内部记忆。
- **项目与网络**　旧会话不会授予本轮权限。只有明确要求时才会查阅其他项目，且只读。`--allow-network` 只影响执行器的项目网络访问。模型请求仍需联网。
- **测试隔离**　离线复验在 macOS 沙箱内使用独立工作副本、主目录和临时目录，禁止联网或写回原项目。沙箱不可用时会停止复验。这个限制不覆盖整个执行过程，请只在可信项目中运行。
- **时间与续跑**　带独立验收的离线修复可用 `PRAX_TASK_SECONDS=600` 限定整单时间，范围为 1–1800 秒，默认 1800 秒。返修和续跑共用原预算。其他任务仅在规划时使用这项配置。有效检查点可用 `prax work --resume <运行编号>` 接续，Prax 会重新核对工作区、授权和剩余预算。
- **平台与隐私**　目前已验证 macOS 小型 Python 项目。Maven 项目还需 Java、Maven 和本地依赖缓存。Linux、Windows 上的同等离线验收尚未验证。运行记录默认位于 `~/.local/share/prax/work/<项目标识>/.prax/runs/`，可能含有源码和业务数据，分享前请脱敏。

[核心理念](docs/CORE-PRINCIPLES.md)介绍了三层分工。环境运行时管理仓库与进程，自治控制器决定继续执行还是请人介入，证据层保存测试结果和交付记录。另见[仓库任务框架](docs/repository-harness.md)和[长期运行设计](docs/7x24-harness-architecture-evolution.md)。

</details>

## 快速开始

以下步骤适用于 **macOS、Git、Python 3.10+ 和已登录的 Codex CLI**。示例在 Python 3.12 和 pytest 9 上验证。未登录时先运行 `codex login`，默认配置沿用现有登录，无需另填 Prax API 密钥。

### 1. 安装 Prax Agent 2.1.0

使用 npm 时需要 Node.js。请在空目录中创建 Python 虚拟环境，供启动器和离线测试使用。

```bash
python3 -m venv .venv-prax
source .venv-prax/bin/activate
npm install --prefix "$VIRTUAL_ENV" --ignore-scripts --no-audit --no-fund praxagent@2.1.0
python -m pip install -r "$VIRTUAL_ENV/node_modules/praxagent/requirements.txt" 'pytest>=9'
export PATH="$VIRTUAL_ENV/node_modules/.bin:$PATH"
prax --version
```

也可以在 2.1.0 源码根目录的虚拟环境中运行 `python -m pip install '.[delivery]'`，或按[安装说明](docs/work.md#安装)使用 GitHub Release 提供的 wheel。

预期版本为 `prax 2.1.0`。保持虚拟环境激活，把项目的测试依赖装在同一环境里。独立复验不会联网下载依赖。

### 2. 交办第一项任务

下面两种方式任选其一。模型请求会消耗账户额度，可能包含必要源码和相关历史片段。请只在可信项目中使用，勿输入凭据或真实用户数据。

**在自己的项目里做只读分析**

进入已有提交的 Git 项目根目录。先用 `--check` 检查仓库、登录状态、模型配置和测试工具。它不调用模型，也不执行项目代码。确认环境无误后用 `--read-only` 启动只读会话。

```bash
prax work --check
prax work --read-only
```

如果项目没有可识别的 Python 或 Maven 测试环境，检查会提示无法独立验收。只读分析仍可使用。在 `Prax ›` 后整行输入以下需求。

> 只读分析最近一次提交，说明它改变了哪些用户可见的行为，哪些已有测试覆盖了这些行为，还有什么没测到。

运行时可以看到计划、正在查看的文件和命令结果。出现查询提示后，输入「进度」查看当前步骤。任务结束后，输入「退出」回到终端。

**让 Prax 修改代码并独立验收**

普通的 `prax work` 会按授权直接修改当前工作区。中断或验收失败后，改动也会保留。需要先审阅补丁、批准后再写回，请用 [`prax deliver`](docs/delivery.md)。

<details>
<summary><strong>动手试一试 · 在临时仓库修复「13 瓶水只算 1 箱」</strong></summary>

回到 Prax Agent 源码根目录，保持虚拟环境激活。用 Bash 或 Zsh 复制[订单示例](examples/investigation/order.py)到临时目录，切换到那里并创建一次本地提交。

```bash
demo="$(mktemp -d)" &&
cd examples/investigation &&
cp RULES.md order.py packing.py \
    test_packing.py "$demo/" &&
cd "$demo" &&
git init -q --template= &&
git add RULES.md order.py \
    packing.py test_packing.py &&
git -c user.name=Demo \
    -c user.email=demo@example.invalid \
    -c commit.gpgsign=false \
    commit -qm "Packing example"
```

先运行原有测试和订单示例。

```bash
python -B -m pytest -q \
    -p no:cacheprovider
python -B order.py
```

原有测试通过，但 `order.py` 显示 12 瓶和 13 瓶都只需 1 箱。按[装箱规则](examples/investigation/RULES.md)，每箱最多 12 瓶，不满一箱也要算一箱。在这个临时仓库启动 Prax。

```bash
prax work --check && prax work
```

在 `Prax ›` 后整行输入以下需求。

> 13 瓶水只算了 1 箱，按 RULES.md 应该是 2 箱。先复现再修复，保留零瓶和整箱行为。只改 packing.py 和 test_packing.py，保留原测试并补回归用例。允许运行离线测试、独立验收和范围内返修。不要提交或推送。

任务结束后输入「退出」，在临时目录重跑订单和测试。12 瓶应为 1 箱，13 瓶应为 2 箱。最后一条命令额外检查 5 个数量，全部符合预期时没有输出。

```bash
python -B order.py
python -B -m pytest -q \
    -p no:cacheprovider
python -B - <<'PY'
from packing import crates
counts = [0, 1, 12, 13, 24]
expected = [0, 1, 1, 2, 2]
actual = list(map(crates, counts))
assert actual == expected, actual
PY
```

</details>

### 3. 回看结果

在交办任务的项目根目录，依次查看最近一次的结论、执行过程、待处理问题和工作区改动。这些查询不会再次调用模型。

```bash
prax work --result
prax work --trace
prax work --findings
git status --short
git diff
```

`git diff` 不显示未跟踪文件的内容，请结合 `git status --short` 查看新增文件。

**交互模式下请看 `prax work --result` 的正文。** 输入「退出」返回 `0` 表示会话正常关闭，查询返回 `0` 表示读到了记录。用 `prax work "任务描述"` 单次交办修复或用 `--resume` 续跑时，退出码 `3` 表示尚未取得完整的独立确认。

## 实际评测

**如果补丁通过了隐藏检查，Prax 为什么还会要求人工复核？**

在一次 `more-itertools` 滚动窗口修复中，原有 4 项测试和 3 项隐藏检查全部通过，Prax 的独立验收却仍有 2 项失败。重新交办后，在项目外重跑的 226 项检查全部通过，但工作区有重叠改动，Prax 无法确认改动归属，仍返回 `3`。这次接续单独记录，首次交付结果保持不变。

下面是 2026-12-21 的两批 Beta 评测，每题限时 600 秒。外部检查由项目预先设定，在 Prax 之外运行。完整交付要求任务按时正常结束、Prax 验收与最终结论均确认完成，并通过外部检查。

| 统计项 | 回归任务 | 新题回放 |
| --- | ---: | ---: |
| 通过外部检查 | 18/20 | 19/20 |
| Prax 内部确认 | 14/20 | 11/20 |
| **完整交付** | **13/20** | **11/20** |
| 内部确认后外部检查未通过 | 1/14 | 0/11 |
| 整单超时 | 1/20 | 0/20 |
| 单题耗时中位数 | 295 秒 | 243 秒 |

回归任务有 9 道 Python 题和 11 道 Java 题。新题来自 5 个开源 Python 项目的历史修复，其中 18 题在编辑前报告了具体复现步骤。两批任务和判定条件不同，不能据此推算总体成功率或版本趋势。以上是本地封存记录的汇总，未公开原始会话。

在 [`python-dotenv` 的一次修复回放](docs/assets/work-replay.zh-CN.svg)中，原有 50 项测试都没发现注释解析错误。新增的 10 项回归测试中，有 4 项能在旧代码上复现问题。修复后，连同 Prax 独立补充的 11 项检查，71 项全部通过。

下一步重点是更早发现反例、逐项核对子测试结果，以及在续跑时分清上轮修改和其他人的编辑。[用自己的任务集做对比实验](docs/experiments.md) · [早期基准与口径](docs/BENCHMARKS.md)

## 文档与贡献

- **2.1.0**　[安装与交办](docs/work.md) · [审阅补丁后写回](docs/delivery.md) · [只读调查](docs/investigation.md) · [跨工具接续](docs/conversation-handoff.md) · [更新记录](CHANGELOG.md)
- **1.0 维护版**　[原版文档](docs/v1/README.zh-CN.md) · [Prax Shift（Claude 或 Codex）](docs/prax-shift-spec.md) · [单次验证](docs/verification-tasks.md) · [Codex 项目接入](docs/codex-project-install.md) · [定时调度](docs/schedule.md) · [周报草稿](docs/brief.md)

<details>
<summary><strong>1.0 技能案例 · 如何验收一份发布说明？</strong></summary>

[发布说明示例](https://github.com/PraxWorks/prax-agent/tree/8d1ece5b2513759fc63922334f4dd0678c034156/examples/release-notes-demo)使用 `prax prompt` 和 `release-notes` 技能。演示仓库在 `v0.1.0` 后有 13 条提交，其中一条只更新开发版本号，应该跳过。早期试跑暴露了工具未注册、新建文件时误用编辑工具、遗漏 issue 引用三个问题。

[验收脚本](https://github.com/PraxWorks/prax-agent/blob/8d1ece5b2513759fc63922334f4dd0678c034156/examples/release-notes-demo/assertions.sh)分 7 组检查。它要求 `CHANGELOG.md` 只包含一个 `[0.2.0]` 条目，首个小节列出破坏性变更，跳过版本号提交，保留 5 个 issue 引用，并生成非空公告。最后两组要求没有 `v0.2.0` 标签，且 Git 状态中只能出现 `CHANGELOG.md` 和 `docs/releases/` 下的改动（忽略 `.prax/`）。

脚本只检查结束时的状态。`replay.sh` 会清空并重建同目录下的 `sandbox/`，请在临时副本中运行。

</details>

欢迎提交可复现的问题和回归用例。请附上版本、运行环境、预期行为和脱敏后的实际结果。参见[贡献指南](CONTRIBUTING.md)。
