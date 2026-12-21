# Prax Work 2.0 Beta 1

在自己的 Git 仓库里输入需求，Prax 负责理解任务、展示计划、协调执行和验收。默认使用已登录的 Codex。规划、执行和复核使用分开的上下文，同一个模型可以承担多个角色。独立验收还会在隔离副本中运行实际测试。

**先在可信、可恢复的项目试用。** 执行器按授权直接修改工作区。验收没有通过时，修改也会保留。需要先看补丁、批准后才写回的用户可以用 [prax deliver](delivery.md)。Beta 当前验证了 macOS 上的小型 Python 项目。Maven 项目另需 Java、Maven 和本地依赖缓存。本版本没有验证 Windows 或 Linux 上的同等离线验收。

## 安装

准备 macOS、Git、Python 3.10 或以上版本和 Codex CLI。交付示例使用 Python 3.12 和 pytest 9。下面用本地候选包，在保存安装包的目录中操作。请选择一种安装方式，使用新虚拟环境，保留原项目的环境。

### Python 包

```bash
python3 -m venv .venv-prax
source .venv-prax/bin/activate
python -m pip install './prax-2.0.0b1-py3-none-any.whl[delivery]'
prax --version
```

已经下载此版本源码时，可以在源码根目录用 `python -m pip install '.[delivery]'` 安装。

### npm 包

需要 Node.js。用独立目录安装，避免覆盖已有命令。npm 启动器使用当前 Python 环境。

```bash
python3 -m venv .venv-prax
source .venv-prax/bin/activate
npm install --prefix "$VIRTUAL_ENV" --ignore-scripts --no-audit --no-fund ./praxagent-2.0.0-beta.1.tgz
python -m pip install -r "$VIRTUAL_ENV/node_modules/praxagent/requirements.txt" 'pytest>=9'
export PATH="$VIRTUAL_ENV/node_modules/.bin:$PATH"
prax --version
```

两种方式都应显示 `prax 2.0.0-beta.1`。更换终端后重新激活同一个虚拟环境，npm 用户也需恢复上述 PATH。项目测试依赖要安装在运行 Prax 的 Python 环境里，离线复验不会自动下载依赖。

## 配置并检查

使用已有的 Codex 登录。尚未登录时先在本机执行 `codex login`，按官方客户端提示完成。请勿把登录凭据放进需求或仓库。进入已有提交的 Git 项目根目录，运行以下命令。

```bash
prax work --check
prax work --help
```

检查会显示项目根目录、工作区状态、模型角色、登录状态和测试工具。它不调用模型，不检查账户额度，也不执行项目代码。如果根目录未识别到 Python 或 Maven 项目，检查会提示无法确认独立验收能力，此时仍可尝试只读分析。使用默认配置无需再为 Prax 填写 API 密钥。配置其他规划或复核模型时可用 `PRAX_PLANNER_MODEL`、`PRAX_REVIEW_MODEL` 指定用户级模型名称。执行仍使用 Codex。供应商可用性以实际请求为准。

## 第一次交办

```bash
prax work
```

在提示符下描述目标、必须保持的行为和允许的动作。下例适用于存在相应问题的项目。也可直接从命令行执行一条。

```bash
prax work --read-only "说明配置解析入口、已有测试和未覆盖的行为，只分析"
prax work "空值后的注释被当成了值。请复现并修复，保留带引号内容，新增回归测试，离线验收并在必要时返修。不提交、不推送。"
```

- 默认在当前仓库工作。使用 `--root "/path/to/project"` 可指定另一个 Git 工作区根目录。
- 开发联调需要请求明确授权且使用 `--allow-network`。这只影响执行器的项目网络访问。模型本身仍需连接服务。外部服务、UI 和设备测试不在离线验收能力范围内。
- Prax 会输出计划、实际操作、测试结果、验收结论和运行编号。部分步骤可能需要等待模型回复。按 Ctrl+C 中断，已有操作不会自动回滚。
- 带独立验收的离线修复可用 `PRAX_TASK_SECONDS=600` 限定整单预算。允许 1 到 1800 秒，默认 1800 秒。返修和续跑使用原预算。只读分析和未要求验收的任务仅在规划时使用这项配置。

## 回看和续跑

```bash
prax work --result
prax work --trace
prax work --findings
git status --short
git diff
```

前三个命令默认查看本项目最近一次任务，也可追加运行编号。它们不重新请求模型。Git 差异之外还需查看新建的未跟踪测试文件。可用 `prax work --resume 运行编号` 接续有有效检查点的离线修复，Prax 会检查授权、工作区、原复核模型和剩余预算。交互模式支持「状态」「过程」「结果」「发现」「续跑」「追查」和「退出」。

| 退出码 | 本次命令的含义 |
| --- | --- |
| 0 | 独立验收通过，或分析、环境检查、历史查询等操作本身完成。历史查询成功只表示读到了记录 |
| 1 | 执行器失败或连接中断 |
| 2 | 需要明确需求、检查权限、环境、可用模型或运行编号 |
| 3 | 未取得完整的独立确认。包括只改代码未授权测试、测试失败或证据不足 |
| 130 | 用户中断 |

Prax 从项目根目录的规范路径计算记录目录，日志保存在 `~/.local/share/prax/work/<项目标识>/.prax/runs/`。同名仓库不会共用记录，移动目录后会使用新标识。涉及历史交接时按当前请求选取线索，旧记录不能授予新的权限。模型可能收到提问、必要源码和相关历史片段。请将记录视作私有资料。

## 常见问题

- **版本不对**　运行 `command -v prax` 与 `python -m pip check`。检查是否仍优先调用旧的全局 npm 命令。
- **找不到 pytest**　先激活安装 Prax 的环境，再执行 `python -m pip install 'pytest>=9'`，确认项目依赖也可导入。
- **登录通过但规划失败**　先确认模型权限和网络连接。需要保留终端已配置的代理时可使用 `PRAX_KEEP_PROXY=1`。不要把代理凭据粘贴到对话。
- **测试通过仍待复核**　查看 `--result` 与 `--trace` 中缺失的目标、用例身份和版本变更。独立复核可以撤销错误关联，先前要求的测试仍会保留。
