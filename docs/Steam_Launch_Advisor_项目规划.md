# 项目规划：独立游戏上线策略顾问（Steam Indie Launch Advisor）

> 课程：SWE402 Data Mining（XMUM）｜个人作业
> 截止：**2027-01-03 23:59**（Moodle 提交）

---

## 0. 项目定位

面向**独立游戏开发者和小型发行商**：在游戏发售前输入游戏信息，系统预测它在 Steam 上的成功概率，找出拖后腿的因素，结合 Steamworks 官方规则生成一份可执行的上线计划，并帮你保存、导出、排进日程。

**贯穿全项目的原则：让每个部分的产出都成为下一部分的输入。**

```
EDA 发现 → 模型特征与解释（SHAP）→ Agent 决策分支 → 有针对性的检索 → 可执行动作 → 有数据支撑的评估
```

---

## 1. 数据方案（Task 2a / 2b）

### 1.1 结构化数据

- **首选**：Kaggle 上的 *Steam Games Dataset*（作者 FronkonGames，约 8–10 万款游戏，字段包括价格、发售日期、标签、类型、类别、支持语言、平台、成就数、截图和视频数量、开发商、发行商、评论数、估计拥有者数等）。
- **备选**：Kaggle 上的 *Steam Store Games (Clean dataset)*（作者 Nik Davis，约 2.7 万款，数据截至 2019 年）。
- 动手前请先下载，确认字段和许可。

### 1.2 目标变量

建议定义为二分类的"**是否成功**"：总评论数 ≥ N，并且好评率 ≥ 70%。

- 评论数是业界常用的销量代理指标，好评率代表口碑。
- N 的取值在 EDA 时根据分布确定（例如 500）。确定之后，成功样本大概只占 10% 左右，正好可以展示怎么处理类别不平衡。
- 报告里要写清楚这样定义的理由。

### 1.3 ⚠️ 防止数据泄漏（重要加分点）

- 只能使用**发售前就知道的特征**。
- 必须剔除的字段：评论数、拥有者数、游玩时长、峰值在线人数、推荐数、Metacritic 评分、DLC 数量（DLC 一般在发售后才出）。
- **按时间划分数据集**：用较早年份的游戏训练，最近一年的游戏测试，模拟"预测未来新游戏"的真实场景。

### 1.4 特征工程

| 类别 | 特征 |
|---|---|
| 定价 | 价格、价格区间、是否免费、是否抢先体验 |
| 内容 | 前 50 个标签和全部类型做多热编码、标签数量、简介长度 |
| 本地化 | 支持的语言数量、是否支持中文、日文、俄文等 |
| 平台 | 是否支持 Windows、Mac、Linux，是否支持手柄 |
| 商店页 | 截图数量、是否有预告片、成就数量 |
| 时间 | 发售月份、星期几、是否在节假日或大促附近 |
| 团队 | 开发商**此前**发过几款游戏（按时间顺序计算，避免泄漏）、是否自己发行 |
| 挖掘衍生 | 所属的聚类编号，即"市场细分" |

### 1.5 EDA 与数据挖掘

- **数据质量**：缺失值、重复游戏、异常价格、测试条目或成人内容的过滤。
- **可视化**：成功率在价格、标签、语言数、发售月份上的分布，以及相关性热力图。
- **关联规则**（用 mlxtend 的 Apriori 算法）：找出"哪些标签组合 → 成功"，看 lift 值。例如 {Roguelike, Deckbuilding} → 成功。
- **聚类**：对标签做 TF-IDF 后用 KMeans 聚类，划分 6–10 个"市场细分"，并用 PCA 或 UMAP 画成二维图。
- **这些结果会被系统用上**：聚类编号作为模型特征，也作为 Agent 的上下文；关联规则作为 Agent 的一个参考依据。

---

## 2. 预测模型（Task 2b）

| 步骤 | 做法 |
|---|---|
| 候选模型 | Logistic Regression（基线）、Random Forest、LightGBM 或 XGBoost，可选再加一个 MLP |
| 不平衡处理 | `class_weight` 或 `scale_pos_weight`，与 SMOTE 做对比 |
| 评估 | 分层交叉验证加时间切分的测试集；主要指标 **PR-AUC 和 F1**，辅助看 ROC-AUC，并画混淆矩阵 |
| 调参 | Optuna 或 RandomizedSearchCV |
| 阈值 | 按业务代价选分类阈值，同时做**概率校准**，让 Agent 拿到的概率是可信的 |
| 可解释性 | 用 **SHAP** 看全局特征重要性，再对单条样本给出前几个影响因素 |
| 保存 | 用 joblib 把**预处理流程和模型一起**保存成一个文件，另存一份 `model_meta.json`（特征列表、阈值、版本、指标） |

### `POST /predict` 返回示例

```json
{
  "success_probability": 0.31,
  "label": "at_risk",
  "segment": "Roguelike Deckbuilder",
  "top_factors": [
    {"feature": "num_languages", "value": 1, "impact": -0.12},
    {"feature": "price", "value": 19.99, "impact": -0.07},
    {"feature": "has_trailer", "value": true, "impact": 0.04}
  ],
  "similar_successful_games": ["Game A", "Game B", "Game C"]
}
```

"相似的成功游戏"用 k 近邻在数据集里找。这个功能实现成本低，但演示效果很好。

---

## 3. RAG 管道（Task 2c）

### 3.1 文档集合（约 20–40 篇）

- **Steamworks 官方文档**：定价、折扣规则、季节性大促、Steam 新品节（Next Fest）、愿望单、"即将推出"页面、商店页面资源、抢先体验、本地化、标签、发售流程、平台可见度规则等。
- Valve 官方的年度回顾和数据分享博文。
- 可选：GDC 公开演讲的整理稿、本地化行业报告。
- 保存为 Markdown，并记下元数据：来源 URL、标题、章节、抓取日期。报告里要注明来源和抓取日期。

### 3.2 技术选型

| 环节 | 方案 |
|---|---|
| 预处理 | HTML 转 Markdown，去掉导航栏和页脚，去重，统一格式 |
| 切块 | 先按标题层级切，再按长度递归切；每块约 500 token，重叠约 15%（做对比实验） |
| 向量化 | Gemini 或 OpenAI 的 embedding 模型（以作业时的最新型号为准） |
| 向量库 | **MongoDB**：Docker 里使用 `mongodb/mongodb-atlas-local` 镜像，本地就支持向量搜索。业务数据和向量放在同一个数据库，架构更简洁，也是报告里可以写的设计决策 |
| 框架 | Haystack 加 `mongodb-atlas-haystack` 集成 |
| 检索 | 向量检索取 top-k，可选再加关键词检索做混合检索，并按文档类别过滤 |
| 生成 | 提示词要求只依据检索到的内容回答，每句话标 `[1][2]` 引用；找不到答案时明确回答"文档中没有相关信息" |

### 3.3 评估（重点下功夫）

- 准备 **20 道测试题**，每题标注标准答案和来源段落，其中包括 **3 道文档里查不到答案的题**。
- 检索指标：Hit Rate@3、Hit Rate@5、MRR。
- 回答指标：正确性、忠实度、引用准确率，用 LLM 评委打分，再人工抽查一部分。
- **对比实验表**：chunk 大小（300 / 500 / 800）× top-k（3 / 5），说明最终为什么这样选。

---

## 4. Agent 工作流（Task 2d，15 分，核心）

**框架**：LangGraph，与 FastAPI 集成。

### 4.1 工具

| 工具 | 类型 | 作用 |
|---|---|---|
| `predict_game_success` | 预测 | 调用 `/predict` |
| `search_steam_docs` | 检索 | 调用 RAG 管道 |
| `find_similar_games` | 辅助 | 返回相似的成功案例 |
| `save_launch_plan` | 动作 | 把上线计划写入 MongoDB |
| `generate_pdf_report` | 动作 | 导出 PDF 版上线计划书 |
| `create_launch_calendar` | 动作 | 生成 `.ics` 日程（商店页上线、Next Fest、发售日、首发折扣） |

### 4.2 流程图

```
用户消息
  → [意图识别] ── 纯规则问题 ──→ 只调用 RAG 回答
  │
  └─ 评估游戏 → [信息抽取] → 必要字段缺失？──是──→ 反问用户
                              │否
                              ↓
                       predict_game_success
                              ↓
              [根据 SHAP 因素生成检索问题]（每个负面因素对应一条检索）
                              ↓
                  search_steam_docs（可能多次）+ find_similar_games
                              ↓
               [按风险分支]  高概率 → 优化型计划
                             低概率 → 风险整改型计划
                              ↓
                   ⏸ 人工确认（LangGraph interrupt）
                              ↓
          save_launch_plan → generate_pdf_report / create_launch_calendar
```

### 4.3 加分设计

- **前端实时展示推理过程**：每一步调用了哪个工具、输入是什么、输出了什么，通过 SSE 流式推送。
- **人在回路**：执行动作前，先在前端让用户点"确认"。
- **容错**：工具调用失败时重试或降级；检索不到内容时如实告诉用户。

---

## 5. 系统架构与部署（Task 2e）

### 5.1 架构

```
[Streamlit 前端] ──HTTP/SSE──> [FastAPI 后端]
                                 ├── /predict    → 模型（joblib）
                                 ├── /ask        → RAG（Haystack）──> MongoDB 向量集合
                                 ├── /agent/*    → LangGraph Agent ──> 调用以上工具
                                 └── /history, /reports
                                         │
                                 [MongoDB atlas-local] ←→ 托管 LLM API（Gemini/OpenAI）
```

### 5.2 后端接口

| 接口 | 说明 |
|---|---|
| `POST /predict` | 预测成功概率、SHAP 因素、细分、相似游戏 |
| `POST /ask` | RAG 问答（带引用） |
| `POST /agent/chat` | Agent 对话（流式） |
| `POST /agent/confirm` | 用户确认后执行动作 |
| `GET /history` | 历史请求与计划 |
| `GET /reports/{id}` | 下载 PDF / `.ics` |
| `GET /health` | 健康检查 |

FastAPI 自动生成的 `/docs` 页面就是接口文档。

### 5.3 MongoDB 集合

`requests`、`predictions`、`agent_runs`（含完整工具调用记录）、`launch_plans`、`doc_chunks`（向量）。

### 5.4 前端（Streamlit，多页面）

1. **Agent 对话**：主页面，右侧显示推理轨迹，计划生成后有"确认"按钮。
2. **游戏评估表单**：直接调用预测接口。
3. **规则问答**：直接调用 RAG 接口，展示引用来源。
4. **历史记录**：查看已保存的计划，下载 PDF 和 `.ics` 文件。
5. **市场洞察**：展示 EDA 结论，比如聚类图和关联规则。

### 5.5 Docker

- 前端、后端各写一个 Dockerfile。模型文件直接打进后端镜像；后端启动时如果发现向量库为空，就自动导入文档。
- `docker-compose.yml` 使用 `image:` 指向 **Docker Hub 上的镜像**（不是本地 build），配置 healthcheck、`depends_on` 和数据卷。
- 提供 `.env.example`；把 `.env` 写进 `.gitignore`，**源码中不能出现任何密钥**。
- **在一台干净的电脑上从零实测一次**。

---

## 6. 项目目录

```
steam-launch-advisor/
├── notebooks/
│   └── steam_eda_modeling.ipynb      # Task 2a + 2b（保留所有输出）
├── data/                             # 原始数据（不提交，README 里写下载方式）
├── docs_corpus/                      # 清洗后的 Steamworks 文档 .md
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI 入口
│   │   ├── routers/                  # predict / ask / agent / history
│   │   ├── ml/                       # 加载模型、SHAP、相似游戏
│   │   ├── rag/                      # 导入、检索、生成
│   │   ├── agent/                    # LangGraph 图、工具
│   │   ├── db/                       # MongoDB 连接
│   │   └── schemas.py                # Pydantic 数据模型
│   ├── models/                       # pipeline.joblib, model_meta.json
│   ├── eval/                         # RAG 测试题和评估脚本
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py
│   ├── pages/
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## 7. 时间表（2026-12-10 → 2027-01-03）

| 日期 | 任务 | 产出 |
|---|---|---|
| 12/10–12/13 | 下载数据、确认字段、定义目标变量、EDA、关联规则、聚类 | Notebook 前半部分 |
| 12/14–12/17 | 特征工程、3 个模型对比、调参、SHAP、保存模型 | Notebook 完成，`/predict` 可用 |
| 12/18–12/21 | 收集文档、导入 MongoDB、RAG、20 题评估 | `/ask` 可用，评估表 |
| 12/22–12/26 | LangGraph Agent、工具、人工确认、写库 | `/agent` 可用 |
| 12/27–12/29 | Streamlit 前端、Docker 化、推送到 Docker Hub、干净环境实测 | 能一条命令启动 |
| 12/30–01/01 | 写报告（架构图、评估、批判性评价） | PDF 报告 |
| 01/02 | 录演示视频、写 README、检查仓库里没有密钥 | 视频 |
| 01/03 | 缓冲，提交 | ✅ |

圣诞节和元旦假期的时间请按自己的情况调整，**至少留 1 天缓冲**。

---

## 8. 报告结构（对应评分表，Task 1 共 40 分）

1. **问题与目标（5 分）**：独立游戏数量多、竞争激烈，开发者缺少数据支撑的决策。
2. **数据来源与适用性（5 分）**：两类数据的来源、规模、许可，以及为什么适合这个问题。
3. **挖掘发现与模型结果（10 分）**：关键 EDA 结论、关联规则、聚类、模型对比表；**重点写 SHAP 因素如何驱动 Agent 去检索和决策**。
4. **系统架构（10 分）**：架构图，并说明设计决策，比如为什么用 MongoDB 同时存数据和向量、为什么用 LangGraph、为什么加人工确认。
5. **批判性评价（10 分）**：用实测数据说话。比如元数据对"成功"的预测能力有上限（很多影响因素不在数据里）、幸存者偏差、LLM 幻觉案例及应对、Steam 规则更新后知识库会过时、API 成本和延迟，以及未来改进方向。

---

## 9. 演示视频脚本（≤ 10 分钟）

| 时间 | 内容 |
|---|---|
| 0:00–1:00 | 问题背景和架构图 |
| 1:00–2:00 | `docker compose up` 一键启动，展示 `/docs` 接口文档 |
| 2:00–7:00 | **主线演示**：输入"像素风 Roguelike 卡牌游戏，定价 $19.99，只有英文，计划 10 月发售" → 预测结果 0.31 → SHAP 显示语言数量和价格拖后腿 → Agent 检索本地化和定价规则 → 生成整改计划 → 用户点确认 → 写入数据库、生成 PDF 和 `.ics` 日程。再演示一次"缺少信息时 Agent 会反问" |
| 7:00–8:30 | 规则问答（带引用），以及一个文档里查不到的问题（系统回答"不知道"） |
| 8:30–10:00 | 历史记录、MongoDB 里的数据、简要总结 |

---

## 10. 风险与预案

| 风险 | 预案 |
|---|---|
| 数据集字段和预期不符 | 第一天就确认字段，必要时换备选数据集 |
| 元数据预测能力弱（PR-AUC 不高） | 正常现象，在报告里如实分析，把重点放在可解释性和整体链路上 |
| LLM API 额度或费用 | 优先用 Gemini 免费额度，开发时缓存结果 |
| atlas-local 镜像体积大、启动慢 | 提前测试；实在不行就换成 Chroma 存向量，MongoDB 只存业务数据 |
| 演示时 Agent 不稳定 | 把温度设为 0，给 Agent 准备固定的演示用例，并提前演练 |

---

## 11. 提交清单

- [ ] 封面页 + 评分表（文件名 `学号_SWE402_Assignment`）
- [ ] Jupyter Notebook（Task 2a + 2b，保留所有单元格输出）
- [ ] 完整源码（ZIP 或 GitHub 链接，含 Dockerfile、docker-compose.yml、README，**无密钥**）
- [ ] Docker Hub 前端、后端镜像链接（公开仓库）
- [ ] PDF 报告
- [ ] 演示视频（≤ 10 分钟）或链接

---

> **提醒**：这是个人作业，请先查看课程对 AI 辅助的规定。核心代码和报告应由自己理解并完成。
