# AI Course Platform

基于 **AWDP (Adaptive Weight Differential Privacy)** 与多 **AI** 技术融合的高校课程差异化与个性化服务系统。

## 项目概述

本项目针对当前高校同专业课程设置趋同、内容更新滞后于行业前沿、选修空间窄且无法匹配学生兴趣/职业规划、教师个性化指导缺失等核心痛点，融合知识图谱、自然语言处理（NLP）、生成式人工智能（AIGC）、自适应权重差分隐私（AWDP）、大语言模型（LLM）等技术，构建 **"特色化-动态化-个性化"** 高校课程服务体系。

### 核心创新

| 创新点             | 技术方案                             | 解决问题       |
| ------------------ | ------------------------------------ | -------------- |
| 🏛️ 特色课程资源图谱 | BERT-NER + 关系抽取 + Neo4j 知识图谱 | 课程设置趋同   |
| 🔄 动态内容生成     | Llama-3-7B 微调 + Stable Diffusion   | 课程内容滞后   |
| 🎯 个性化推荐       | TextCNN + LDA + 协同过滤             | 选修空间窄     |
| 🔒 隐私保护推荐     | AWDP 自适应权重差分隐私              | 数据安全风险   |
| 🤖 智能辅导         | LLM 虚拟助教 + GPT-4o Mini           | 个性化指导缺失 |

## 技术栈

```
┌─────────────────────────────────────────────────────┐
│                    AI Course Platform                 │
├──────────┬──────────┬──────────┬──────────┬──────────┤
│ Knowledge│   NLP &  │  Content │  Privacy │ Virtual  │
│  Graph   │   NER    │  Gen.    │  (AWDP)  │ Assistant│
├──────────┼──────────┼──────────┼──────────┼──────────┤
│  Neo4j   │ BERT-NER │ Llama-3- │  Opacus  │  LLM +   │
│  py2neo  │ TextCNN  │   7B     │  AWDP    │  RAG     │
│          │  LDA     │Stable    │  Algo.   │          │
│          │  HanLP   │Diffusion │          │          │
├──────────┴──────────┴──────────┴──────────┴──────────┤
│                   PyTorch + FastAPI                    │
│              HuggingFace Transformers                  │
└─────────────────────────────────────────────────────┘
```

## 系统架构

### 四维知识图谱

```
高校 ───开设───→ 特色课程 ───适配───→ 行业需求
  │                  │                    │
  └───包含───→ 学科优势    ←──对接── 企业招聘
  │                                          
学生画像 ───匹配───→ 特色课程 ───满足───→ 职业规划
```

### 数据流架构

```
数据采集层
  ├── 高校学科报告 / 科研成果 / 校企项目文档
  ├── 行业白皮书 / 企业招聘需求
  └── 学生兴趣问卷 / 学习行为数据
       ↓
文本预处理层
  ├── HanLP 停用词去除
  ├── spaCy 词性标注与归一化
  └── BERT-NER 实体抽取 + BERT 关系抽取
       ↓
核心引擎层
  ├── 知识图谱模块 (Neo4j) ─── 特色课程资源图谱
  ├── 推荐系统模块 (PyTorch) ─ 协同过滤 + TextCNN
  ├── 内容生成模块 (Llama-3-7B) ─ 动态课程讲义
  └── 虚拟助教模块 (LLM+RAG) ─ 智能答疑辅导
       ↓
隐私保护层
  └── AWDP 自适应权重差分隐私
       ↓
服务输出层
  ├── RESTful API (FastAPI)
  └── Web 前端
```

## 项目结构

```
ai-course-platform/
├── src/                           # 源代码
│   ├── knowledge_graph/           # 知识图谱模块
│   ├── ner_relation_extraction/   # NER & 关系抽取
│   ├── content_generation/        # 动态内容生成
│   ├── recommendation/            # 个性化推荐系统
│   ├── privacy_awdp/              # 自适应权重差分隐私
│   ├── virtual_assistant/         # 虚拟助教
│   ├── text_analysis/             # 文本分析工具
│   └── utils/                     # 通用工具
├── configs/                       # 配置文件
├── data/                          # 数据目录
├── docs/                          # 文档
├── tests/                         # 测试用例
├── scripts/                       # 实用脚本
├── requirements.txt               # Python 依赖
├── setup.py                       # 安装配置
└── README.md                      # 本文件
```

## 快速开始

### 环境要求

- Python 3.10+
- Neo4j 5.x (知识图谱数据库)
- CUDA 11.8+ (推荐, 用于 GPU 加速)

### 安装

```bash
# 克隆仓库
git clone https://github.com/luxiaofeng/ai-course-platform.git
cd ai-course-platform

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 安装项目本身 (开发模式)
pip install -e .
```

### 配置

编辑 `configs/config.yaml` 配置文件:

```yaml
neo4j:
  uri: bolt://localhost:7687
  user: neo4j
  password: your_password

model:
  llm: meta-llama/Llama-3-7B
  ner: bert-base-chinese
  textcnn: textcnn-chinese

privacy:
  awdp:
    epsilon: 8.0
    delta: 1e-5
    adaptive: true
```

### 运行

```bash
# 启动知识图谱服务
python -m src.knowledge_graph.service

# 启动推荐系统
python -m src.recommendation.service

# 启动 API 服务
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## 模块说明

### 1. 知识图谱 (Knowledge Graph)

- **技术**: Neo4j, py2neo, BERT-NER
- **功能**: 构建高校-特色课程-行业需求-学生画像四维图谱
- **入口**: `src/knowledge_graph/`

### 2. NER & 关系抽取

- **技术**: BERT-NER, BERT 关系抽取
- **功能**: 抽取学科实体与课程-行业关系
- **入口**: `src/ner_relation_extraction/`

### 3. 动态内容生成

- **技术**: Llama-3-7B 微调版, Stable Diffusion
- **功能**: 自动生成/更新课程讲义与配套示意图
- **入口**: `src/content_generation/`

### 4. 个性化推荐系统

- **技术**: TextCNN, LDA, 协同过滤, PyTorch
- **功能**: 学生画像-课程精准匹配推荐
- **入口**: `src/recommendation/`

### 5. 隐私保护 (AWDP)

- **技术**: 自适应权重差分隐私
- **功能**: 对学习行为、职业规划等隐私数据动态脱敏
- **入口**: `src/privacy_awdp/`

### 6. 虚拟助教

- **技术**: LLM + 教育领域知识图谱 RAG
- **功能**: 智能答疑、薄弱点定位、资源推送
- **入口**: `src/virtual_assistant/`

## 中期进度

- [x] 项目立项与文献调研
- [ ] 知识图谱 Schema 设计与实现
- [ ] NER 模型训练与实体抽取
- [ ] 推荐系统原型开发
- [ ] AWDP 隐私保护算法实现
- [ ] 内容生成模块开发
- [ ] 系统集成与 API 开发
- [ ] 测试与部署

## 研究团队

| 成员        | 角色       | 职责               |
| ----------- | ---------- | ------------------ |
| 陆潇锋      | 项目负责人 | 算法设计、系统开发 |
| 李杨 (教授) | 指导教师   | 学术指导、资源支持 |

## 许可证

本项目基于 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。
