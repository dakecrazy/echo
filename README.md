# Echo — 单用户模型控制器

**MoM 骨架 × AuraDraft 素材 × 用户态。** 套在前端和任意 OpenAI 兼容模型（云端 GLM / DeepSeek / 本地 oMLX）之间的网关。对每个请求回答三个问题：

1. **怎么答** — 路由 RETRIEVE / REASON / HYBRID，深度 d∈{1,2,4}（继承 MoM，每臂贝叶斯线性预测器）
2. **引什么** — 引用你自己知识场里的材料（AuraDraft 索引，M2 接入）
3. **怎么说** — 风格信号从你的 soul profile 出（M4）

**一次下载 = 一个实例**：文件系统即身份（`~/.echo/`），移植 = rsync 该目录，删除 = `rm -rf ~/.echo/`。无 user_id、无 per-user 后验行、无共享基座学习。

## 30 秒跑通

```bash
git clone https://github.com/dakecrazy/echo && cd echo

# ① 初始化（问卷 = 先验注入；一路回车 = 冷启动 u=0）
python3 -m echo init

# ② 配上游（云端 GLM 示例；任何 OpenAI 兼容端点皆可）
printf 'ECHO_UPSTREAM_KEY=%s\n' '<你的key>' > ~/.echo/.env && chmod 600 ~/.echo/.env
export ECHO_UPSTREAM_BASE_URL=https://open.bigmodel.cn/api/coding/paas/v4
export ECHO_MODEL=glm-5.2

# ③ 起网关，前端把 base_url 指过来
python3 -m echo serve                # 默认 127.0.0.1:8765；给别的机器用加 --host 0.0.0.0（须配 ECHO_API_KEY）

python3 -m echo ask "用一句话解释什么是 contextual bandit" --session s1
# [route=REASON mode=live d=4 reason=insufficient prop=1.0 k_used=4 converged=True citations= ...]
python3 -m echo feedback <turn_id> ok|bad|confirm
python3 -m echo stats --oracle       # 路由分布 / 每臂成本与奖励 / 对照组
python3 -m echo audit                # 哈希链 + 不变量；违规 exit 1
python3 -m echo demo                 # mock 上游 6 轮端到端演示
```

上游 key 的读取优先级：`ECHO_UPSTREAM_KEY` 环境变量 > `~/.echo/.env` > `~/.omlx/settings.json`。**上游永远是显式配置**——不设 key/地址会在请求时报 401/502，绝不静默换模型。

## 流式（M0 已实现，字节级）

```
PASSTHROUGH / BASELINE → 上游 SSE 原始字节逐行透传（tool_calls 分片保真；echo 元数据只进事件日志）
REASON / HYBRID        → 仅最后一轮（t==d）流式增量，网关包成 chunk；终块带 usage + echo 元数据
RETRIEVE（0 token 直答）/ 空终稿 → 合成完整最小 SSE
```

事件日志在流结束后旁路写入，不阻塞流。t==d 是深度上限，流式不损失任何收敛机会。

## 里程碑

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | vendor MoM 核心 + init 问卷 + profile.json + 流式透传 + mock 6 轮 demo + audit OK | **完成**（56 测试） |
| M1 | u 特征（u_kb/u_flowing/声明先验 κ）进 x_raw → E50 离线裁决 | 待做 |
| M2 | tiktoken 三层索引（AuraDraft L1 档），kb 可插拔 | 待做 |
| M3 | bge-small 冻结 encoder：L0′ 稠密分簇 + dense 距离特征 → E52′ 裁决 | 待做 |
| M4 | style signal 渲染 → E51 A/B 裁决（净增益≈0 即挂账） | 待做 |

## 设计契约（改动须用户确认）

1. **单用户**：`~/.echo/` 即身份；无 user_id / per-user 后验 / 共享基座
2. **组装非 fork**：vendor MoM 稳定核心；kb 层可插拔（TF-IDF = L0 底座，AuraDraft = L1/L2）
3. **encoder 冻结只当量具**：只喂派生距离标量（30–60 维）进线性头；禁裸向量、禁 per-user LoRA；学习只在预测器层
4. **偏好裁决权只在反馈对账**：`ok/bad/confirm` + `thanks/reask` 隐式回填是唯一偏好证据源；分类永不判喜好
5. **问卷=先验注入**：强制二选一校准对（revealed），不做 Likert 自评；声明 = κ 伪计数 θ̂=(n·x̄+κ·θ_decl)/(n+κ)，只管到 n≈30
6. **特征三纪律**：n<3 门控置零 · τ=60d 时间衰减 · 冷启动 u=0 严格退化为 MoM v0
7. **KB 只给兴趣先验不给偏好**：affinity 双向学，encoder 只缩候选，assign 权在 L1/用户
8. **风格层排最后且可判死**：style 净增益≈0 即挂账（成本墙纪律）

## 数据目录

`~/.echo/`：`profile.json`（soul profile：声明先验+κ、统计后验，版本化）· `events.jsonl`（真源，哈希链）· `turns.jsonl`（投影）· `echo.db`（KB/会话/预测器）· `.env`（上游 key，gitignore）。

## 在别的电脑上用（OpenClaw 等）

每台机器**各自的实例**：那台机器自己 `git clone` → `echo init` → 配上游 → `echo serve`，OpenClaw 把 provider 指到 `http://127.0.0.1:8765/v1`。机器之间零依赖、数据互不相通。详见 [docs/deploy-openclaw.md](docs/deploy-openclaw.md)。

## 亲戚项目

- [model-of-models](https://github.com/dakecrazy/model-of-models)（MoM）：决策骨架的出处；echo vendor 其核心并保持行为一致
- AuraDraft（`kb_agent`）：知识场引擎（planets/aura），M2 起作为 kb 可插拔实现接入

## 设计沿革（原稿存档）

仓库最初的定位是"per-user 风格编码器"（见 `docs/architecture.md` 原稿）。2026-12 定稿修订：**per-user LoRA 被否决**（几百样本训不稳 + adapter 权重不可 diff/回滚），改为"冻结 encoder 只当量具、学习只在预测器层"；多用户假设收敛为**单用户实例**；encoder/风格层从 MVP 前置项降级为 M3/M4 裁决项。原稿保留作历史参考，与现状冲突处以本 README 与 `SKILL` 契约为准。

## v0 边界（诚实清单）

- style signal 尚未渲染注入（M4）；encoder 未接（M3）；kb 还是 TF-IDF（M2 换索引）
- REASON/HYBRID 流式只在最终轮增量——中间迭代不外泄（内部收敛检查需要完整稿）
- raw 透传路径的 echo 元数据只在事件日志里，不注入上游字节（保真优先）
- 上游流式 usage 缺失时如实记 0，不估算

测试：`python3 -m unittest discover -s tests`（56 个，mock 上游，不碰真模型）。

MIT
