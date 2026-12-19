# 部署：让 OpenClaw（WSL）走 Echo

Echo 是一个独立进程，不是 OpenClaw 的插件。OpenClaw 只需要把一个**自定义 provider** 指到 echo 的 base_url；echo 再把请求转给任意 OpenAI 兼容模型（云端 GLM / DeepSeek / 本地 oMLX）。推荐拓扑：echo 跑在 Mac 上（和 KB、预测器数据在一起），OpenClaw 在 WSL 里通过局域网访问。

```
OpenClaw (WSL)  ──HTTP+Bearer──▶  Echo 网关 (Mac: 0.0.0.0:8765)  ──▶  上游模型（云端或本地）
```

## 1. Mac：初始化 + 启动（对局域网开放 + 鉴权）

```bash
cd ~/echo
python3 -m echo init                                        # 问卷 → ~/.echo/profile.json
printf 'ECHO_UPSTREAM_KEY=%s\n' '<上游key>' > ~/.echo/.env && chmod 600 ~/.echo/.env
export ECHO_UPSTREAM_BASE_URL=https://open.bigmodel.cn/api/coding/paas/v4   # 云端 GLM 示例
export ECHO_MODEL=glm-5.2
export ECHO_API_KEY='<随机串>'                               # 网关自己的 Bearer，和上游 key 无关
python3 -m echo serve --host 0.0.0.0 --port 8765
# LAN clients (OpenClaw on WSL etc.): base_url http://192.168.1.4:8765/v1  apiKey=<ECHO_API_KEY>
```

规则：`--host` 不是回环时**必须**设 `ECHO_API_KEY`，否则拒绝启动（`ECHO_ALLOW_INSECURE=1` 可强行，仅限可信局域网）。`/health` 不鉴权，其余端点都要 `Authorization: Bearer ***`。

本机验证：

```bash
curl -s http://127.0.0.1:8765/health                    # {"ok":true,...,"auth":"required"}
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765/v1/models    # 401
curl -s http://127.0.0.1:8765/v1/models -H "Authorization: Bearer $ECHO_API_KEY" | head -c 200
```

## 2. WSL：确认能到 Mac

```bash
curl -s http://192.168.1.4:8765/health        # 换成 Mac 的局域网 IP（Mac 上 ipconfig getifaddr en0）
```

不通时依次查：Mac 防火墙是否放行 python、WSL2 是否能访问局域网主机（NAT 模式默认可以）、IP 是否变了。

## 3. OpenClaw：配置 provider

方式 A，一条命令（官方 onboard 的自定义 provider 路径）：

```bash
export ECHO_API_KEY='<同上>'
openclaw onboard --non-interactive --accept-risk --skip-health \
  --auth-choice custom-api-key \
  --custom-base-url "http://192.168.1.4:8765/v1" \
  --custom-provider-id echo --custom-compatibility openai \
  --custom-api-key "$ECHO_API_KEY" \
  --custom-model-id glm-5.2
```

方式 B，写进 OpenClaw 配置（`~/.openclaw/openclaw.json`，json5）：

```json5
{
  env: { vars: { ECHO_API_KEY: "<同上>" } },
  agents: { defaults: { model: { primary: "echo/glm-5.2" } } },
  models: {
    mode: "merge",
    providers: {
      echo: {
        baseUrl: "http://192.168.1.4:8765/v1",
        apiKey: "${ECHO_API_KEY}",
        api: "openai-completions",
        timeoutSeconds: 600,             // REASON 最多 4 轮迭代，给足超时
        models: [{
          id: "glm-5.2",                 // 必须和 echo 上游一致；echo 不校验但会照传
          name: "Echo → glm-5.2",
          reasoning: false,              // echo 只回传最终答案，不透传 reasoning_content
          input: ["text"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow: 131072, maxTokens: 8192,
        }],
      },
    },
  },
}
```

## 4. 验证闭环

1. WSL：`openclaw models` 能看到 `echo/glm-5.2`，发一条**不带工具**的普通问题。
2. Mac：`python3 -m echo stats` 看到这一轮，`route` 为 HYBRID/REASON/RETRIEVE 而不是 PASSTHROUGH；`python3 -m echo audit` 为 OK。
3. 再发一条需要工具的请求（读文件、跑命令）：Mac 端 `stats` 里应记为 PASSTHROUGH——这是预期行为，见下。

## 5. 预期行为与边界

- **OpenClaw 的 agent 轮次大多带工具 → echo 透传**，只记日志和成本；检索/推理只在无工具的问答轮生效。这不是缺陷，是 π₀ 的设计：动作请求不该被检索和改写。
- **流式（M0）**：透传臂是上游 SSE **字节级**透传（tool_calls 分片保真）；问答臂是最后一轮流式增量 + 合成 chunk。透传路径的 `echo` 元数据只在事件日志里，不注入上游字节。
- Echo 的数据是**个人的**（你 Mac 上的 `~/.echo/`），Hermes 和 OpenClaw 共用同一份——这正是要把它放在中间的原因。
- 会话：OpenClaw 不发 `X-Session-Id`，echo 用请求的 `user` 字段或前两条消息的哈希做会话键；同一 agent 的所有对话落进同一个会话——"24h 内重问"检测因此跨对话生效，这是想要的语义。
- 不要把 8765 暴露到公网；局域网 + Bearer 是设计边界。

## 6. 开机自启（可选，macOS launchd）

```xml
<!-- ~/Library/LaunchAgents/ai.echo.gateway.plist -->
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>ai.echo.gateway</string>
  <key>WorkingDirectory</key><string>/Users/nhg/echo</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/python3</string><string>-m</string><string>echo</string>
    <string>serve</string><string>--host</string><string>0.0.0.0</string><string>--port</string><string>8765</string>
  </array>
  <key>EnvironmentVariables</key><dict>
    <key>ECHO_MODEL</key><string>glm-5.2</string>
    <key>ECHO_UPSTREAM_BASE_URL</key><string>https://open.bigmodel.cn/api/coding/paas/v4</string>
    <key>ECHO_API_KEY</key><string>...</string>
  </dict>
  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/tmp/echo.log</string><key>StandardErrorPath</key><string>/tmp/echo.err</string>
</dict></plist>
```

`launchctl load ~/Library/LaunchAgents/ai.echo.gateway.plist`。

## 7. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| 上游 401 | `.env`/环境变量里的 key 过期或为空 | 更新 `~/.echo/.env`；echo 不会静默换模型 |
| 502 `echo_upstream_error` 含 507 | 本地上游内存不够加载模型 | 换小模型或腾内存；echo 不替你卸模型 |
| 超时 | REASON 多轮 + 大模型 | `timeoutSeconds` 调大，或 `ECHO_MAX_DEPTH=2` |
| 一切都是 PASSTHROUGH | OpenClaw 请求总带 tools | 正常；问答轮才会走检索/推理 |
| WSL 连不上 | Mac IP 变了 / 防火墙 | 固定 DHCP 分配或用 Tailscale 名字 |

Hermes 接法相同：provider base_url 指到同一个地址即可。
