# AI Course Platform

A **University Course Differentiation and Personalized Service System** integrating **AWDP (Adaptive Weight Differential Privacy)** and multiple AI technologies.

## Overview

This project addresses critical pain points in higher education: homogenized curricula across the same major, content lagging behind industry frontiers, narrow elective options failing to match student interests/career plans, and the absence of personalized guidance. By integrating Knowledge Graphs, Natural Language Processing (NLP), AIGC, Adaptive Weight Differential Privacy (AWDP), and Large Language Models (LLM), the system constructs a **"Characteristic-Dynamic-Personalized"** university course service framework.

### Key Innovations

| Innovation | Technical Approach | Problem Solved |
|-----------|-------------------|----------------|
| 🏛️ Characteristic Course Resource Graph | BERT-NER + Relation Extraction + Neo4j KG | Curriculum Homogenization |
| 🔄 Dynamic Content Generation | Fine-tuned Llama-3-7B + Stable Diffusion | Outdated Course Content |
| 🎯 Personalized Recommendation | TextCNN + LDA + Collaborative Filtering | Narrow Elective Options |
| 🔒 Privacy-Preserving Recommendation | AWDP Adaptive Weight DP | Data Security Risks |
| 🤖 Intelligent Tutoring | LLM Virtual Assistant + GPT-4o Mini | Lack of Personalized Guidance |

## Tech Stack

```
┌──────────────────────────────────────────────────────┐
│                    AI Course Platform                  │
├──────────┬──────────┬──────────┬──────────┬───────────┤
│ Knowledge│   NLP &  │  Content │  Privacy │  Virtual  │
│  Graph   │   NER    │  Gen.    │  (AWDP)  │ Assistant │
├──────────┼──────────┼──────────┼──────────┼───────────┤
│  Neo4j   │ BERT-NER │ Llama-3- │  Opacus  │   LLM +   │
│  py2neo  │ TextCNN  │   7B     │  AWDP    │   RAG     │
│          │  LDA     │Stable    │  Algo.   │           │
│          │  HanLP   │Diffusion │          │           │
├──────────┴──────────┴──────────┴──────────┴───────────┤
│                   PyTorch + FastAPI                     │
│              HuggingFace Transformers                   │
└──────────────────────────────────────────────────────┘
```

## System Architecture

### Four-Dimensional Knowledge Graph

```
University ──offers──→ Course ──matches──→ Industry Demand
     │                    │                      │
     └───includes→ Discipline Strength           │
                          │                      │
                    ←──connects── Job Listings───┘
      │                                          
Student Profile ──matches──→ Course ──satisfies──→ Career Path
```

## Project Structure

```
ai-course-platform/
├── src/                           # Source code
│   ├── knowledge_graph/           # Knowledge Graph module
│   ├── ner_relation_extraction/   # NER & Relation Extraction
│   ├── content_generation/        # Dynamic content generation
│   ├── recommendation/            # Personalized recommendation
│   ├── privacy_awdp/              # Adaptive Weight DP
│   ├── virtual_assistant/         # Virtual teaching assistant
│   ├── text_analysis/             # Text analysis utilities
│   └── utils/                     # Common utilities
├── configs/                       # Configuration files
├── data/                          # Data directory
├── docs/                          # Documentation
├── tests/                         # Test cases
├── scripts/                       # Utility scripts
├── requirements.txt               # Python dependencies
├── setup.py                       # Installation config
└── README.md                      # This file
```

## Quick Start

### Prerequisites

- Python 3.10+
- Neo4j 5.x (Knowledge graph database)
- CUDA 11.8+ (recommended for GPU acceleration)

### Installation

```bash
# Clone Repository
git clone https://github.com/luxiaofeng/ai-course-platform.git
cd ai-course-platform

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install project (development mode)
pip install -e .
```

### Configuration

Edit `configs/config.yaml`:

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

### Running

```bash
# Start knowledge graph service
python -m src.knowledge_graph.service

# Start recommendation service
python -m src.recommendation.service

# Start API server
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## Module Descriptions

### 1. Knowledge Graph
- **Tech**: Neo4j, py2neo, BERT-NER
- **Function**: Build university-course-industry-student four-dimensional graph
- **Entry**: `src/knowledge_graph/`

### 2. NER & Relation Extraction
- **Tech**: BERT-NER, BERT Relation Extraction
- **Function**: Extract academic entities and course-industry relationships
- **Entry**: `src/ner_relation_extraction/`

### 3. Dynamic Content Generation
- **Tech**: Fine-tuned Llama-3-7B, Stable Diffusion
- **Function**: Auto-generate/update course materials and illustrations
- **Entry**: `src/content_generation/`

### 4. Personalized Recommendation
- **Tech**: TextCNN, LDA, Collaborative Filtering, PyTorch
- **Function**: Student profile-course matching recommendation
- **Entry**: `src/recommendation/`

### 5. Privacy Protection (AWDP)
- **Tech**: Adaptive Weight Differential Privacy
- **Function**: Dynamic desensitization of learning behavior and career data
- **Entry**: `src/privacy_awdp/`

### 6. Virtual Assistant
- **Tech**: LLM + Education Knowledge Graph RAG
- **Function**: Intelligent Q&A, weak point identification, resource recommendation
- **Entry**: `src/virtual_assistant/`

## Mid-term Progress

- [x] Project initiation and literature review
- [ ] Knowledge Graph schema design & implementation
- [ ] NER model training & entity extraction
- [ ] Recommendation system prototype
- [ ] AWDP privacy algorithm implementation
- [ ] Content generation module development
- [ ] System integration & API development
- [ ] Testing & deployment

## Research Team

| Member | Role | Responsibilities |
|--------|------|-----------------|
| Xiaofeng Lu | Project Lead | Algorithm design, system development |
| Prof. Yang Li | Advisor | Academic guidance, resource support |

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
