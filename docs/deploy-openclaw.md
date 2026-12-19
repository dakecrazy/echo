# 部署：OpenClaw 机器上跑它自己的 Echo

**核心原则：一次下载 = 一个实例。每台机器各自 clone、各自 `~/.echo/`、各自配上游，机器之间零依赖。**

```
开发机（你的实例，仅开发用）             OpenClaw 机器（它自己的实例）
~/.echo/（各自的 profile/事件/KB）       ~/.echo/（那台自己的 profile/事件/KB）
自己配上游                               自己 clone → echo init → 自己配上游
本机前端指 127.0.0.1:8765               OpenClaw 指 127.0.0.1:8765
```

- 开发机只是开发用，**不扮演任何服务端角色**。
- 不存在"从另一台机器连过来共用一个 echo"的默认形态——集中部署是例外，见附录。

## 1. 在 OpenClaw 那台电脑上：安装

```bash
git clone https://github.com/dakecrazy/echo && cd echo

python3 -m echo init                                    # 问卷 → ~/.echo/profile.json（那台自己的）
printf 'ECHO_UPSTREAM_KEY=%s\n' '<上游key>' > ~/.echo/.env && chmod 600 ~/.echo/.env
export ECHO_UPSTREAM_BASE_URL=https://open.bigmodel.cn/api/coding/paas/v4   # 云端 GLM 示例
export ECHO_MODEL=glm-5.2

python3 -m echo serve                                   # 127.0.0.1:8765，回环无需鉴权
# Echo gateway listening on http://127.0.0.1:8765/v1  (host=127.0.0.1, auth=open)
```

上游可以是云端（最简，零本地依赖）或本机 OpenAI 兼容端点——echo 不关心，base_url + key 显式配置即可；不配会在请求时报 401/502，绝不静默换模型。

## 2. OpenClaw：provider 指向本机 echo

```json5
// ~/.openclaw/openclaw.json（json5）
{
  agents: { defaults: { model: { primary: "echo/glm-5.2" } } },
  models: {
    mode: "merge",
    providers: {
      echo: {
        baseUrl: "http://127.0.0.1:8765/v1",   // 本机回环，无鉴权
        api: "openai-completions",
        timeoutSeconds: 600,                    // REASON 最多 4 轮迭代，给足超时
        models: [{
          id: "glm-5.2",                        // 必须和 echo 的 ECHO_MODEL 一致；echo 不校验但会照传
          name: "Echo → glm-5.2",
          reasoning: false,                     // echo 只回传最终答案，不透传 reasoning_content
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 131072, maxTokens: 8192,
        }],
      },
    },
  },
}
```

或一条命令：`openclaw onboard --non-interactive --accept-risk --skip-health --auth-choice custom-api-key --custom-base-url "http://127.0.0.1:8765/v1" --custom-provider-id echo --custom-compatibility openai --custom-api-key none --custom-model-id glm-5.2`

## 3. Embedding 与 OpenClaw 自带记忆的关系

OpenClaw 机器上 OpenClaw 自己的 bge 是**它记忆检索的内件**，与 echo 无关，一行不改：

- echo M3 的 encoder **默认自己加载一份** bge-small（~30MB，无所谓）
- 想省冗余：echo 将支持 `encoder_model_path` 配置，直接指向 OpenClaw 已下载的那份权重文件——共的是**文件**，不是服务，零跨进程依赖
- 两边向量空间互相独立；如果将来要做"互搜对方的向量"（目前没有此需求），第一步是锁定并记录同一模型版本，而不是共享实例

## 4. 验证闭环

1. 本机：`curl -s http://127.0.0.1:8765/health` → `{"ok":true,...}`；`openclaw models` 能看到 `echo/glm-5.2`，发一条**不带工具**的普通问题。
2. `python3 -m echo stats`：`route` 为 HYBRID/REASON/RETRIEVE 而不是 PASSTHROUGH；`python3 -m echo audit` 为 OK。
3. 再发一条需要工具的请求（读文件、跑命令）：`stats` 里记为 PASSTHROUGH——预期行为，见下。

## 5. 预期行为与边界

- **OpenClaw 的 agent 轮次大多带工具 → echo 透传**，只记日志和成本；检索/推理只在无工具的问答轮生效。这不是缺陷，是 π₀ 的设计：动作请求不该被检索和改写。
- **流式（M0）**：透传臂是上游 SSE **字节级**透传（tool_calls 分片保真）；问答臂是最后一轮流式增量 + 合成 chunk。透传路径的 `echo` 元数据只在事件日志里，不注入上游字节。
- 数据是**那台机器上个人的一份**（`~/.echo/`），本机所有前端（OpenClaw 等）共用这一份——这正是把 echo 放在中间的原因。
- 会话：OpenClaw 不发 `X-Session-Id`，echo 用请求的 `user` 字段或前两条消息的哈希做会话键；同一 agent 的所有对话落进同一个会话——"24h 内重问"检测因此跨对话生效，这是想要的语义。
- 机器之间**不存在**数据同步；要带走一个实例 = rsync 那台的 `~/.echo/`。

## 6. 开机自启（可选）

Linux（systemd user unit，OpenClaw 机器）：

```ini
# ~/.config/systemd/user/echo.service
[Unit]
Description=Echo gateway (single-user model controller)
[Service]
WorkingDirectory=%h/echo
Environment=ECHO_MODEL=glm-5.2
Environment=ECHO_UPSTREAM_BASE_URL=https://open.bigmodel.cn/api/coding/paas/v4
ExecStart=/usr/bin/python3 -m echo serve --port 8765
Restart=always
[Install]
WantedBy=default.target
```

`systemctl --user enable --now echo`。macOS 用 launchd 同理（`python3 -m echo serve --port 8765`，WorkingDirectory 指那台机器自己的仓库目录）。

## 7. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| 上游 401 | `.env`/环境变量里的 key 过期或为空 | 更新 `~/.echo/.env`；echo 不会静默换模型 |
| 502 `echo_upstream_error` 含 507 | 本地上游内存不够加载模型 | 换小模型或腾内存；echo 不替你卸模型 |
| 超时 | REASON 多轮 + 大模型 | `timeoutSeconds` 调大，或 `ECHO_MAX_DEPTH=2` |
| 一切都是 PASSTHROUGH | OpenClaw 请求总带 tools | 正常；问答轮才会走检索/推理 |
| 8765 被占 | 本机其他服务占用同端口 | `echo serve --port 8901`，provider base_url 同步改 |

## 附录：跨机器共享一个实例（例外形态，默认不用）

仅当有意集中部署时，由**你指定的某台机器**做服务端（与开发机无关）：那台机器 `echo serve --host 0.0.0.0 --port 8765` 并**必须**设 `ECHO_API_KEY`（否则拒绝启动；`ECHO_ALLOW_INSECURE=1` 仅限可信局域网），客户端把 provider base_url 指到 `http://<那台IP>:8765/v1` + Bearer。`/health` 不鉴权，其余端点都要 `Authorization: Bearer ***`。

注意：这样所有客户端共用**同一份** `~/.echo/` 事件流与 KB——与"一次下载=一个实例"的单用户契约相悖，属于有意为之的例外；不要把端口暴露到公网。
