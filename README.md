# 🛡️ Telco Cyber Chat

### AI-Powered Telecom Cybersecurity Assistant

**Turning Telecom Cybersecurity Knowledge into Intelligent Insights.**

Telco Cyber Chat is an AI-powered cybersecurity assistant designed to explore, analyze, and retrieve knowledge about telecommunications security threats, vulnerabilities, and best practices.

By combining **Data Engineering, Automated Data Ingestion, Retrieval-Augmented Generation (RAG), and Multi-Agent AI**, the project builds and maintains a knowledge base from heterogeneous telecom cybersecurity sources.

Going beyond traditional RAG, the chatbot incorporates **Agentic Context Engineering (ACE)** to support iterative context refinement and more structured information processing.

🎥 [Watch the Project Demo](https://drive.google.com/file/d/1ptNzcHwFv3UyKZ1GuXe6Go_dIOI9RWMu/view)

---

## ✨ Key Features

- **Autonomous Data Ingestion:** Two specialized AI agents automate daily web scraping and PDF document processing.
- **Multi-Source Data Collection:** Gathers cybersecurity knowledge from diverse telecom and security sources.
- **Hybrid Information Retrieval:** Combines dense and sparse embeddings for semantic search and exact technical matching.
- **Multi-Agent RAG Architecture:** Integrates ReAct and Self-Ask with Search workflows for intelligent query processing.
- **Neural Reranking:** Improves retrieval relevance by prioritizing the most relevant documents.
- **Agentic Context Engineering:** Uses a context playbook and iterative refinement to improve the context available to agents.
- **Conversational AI:** Enables users to explore telecom cybersecurity knowledge through natural language queries.

## 🤖 AI Agents & Automated Data Ingestion

One of the core components of this project is the development of **two specialized AI agents** that automate the collection and processing of cybersecurity knowledge.

### 🌐 1. Web Scraping & Data Ingestion Agent

An AI agent responsible for **daily web scraping and automated data ingestion** from online telecom cybersecurity sources.

**Responsibilities:**

- Collects updated cybersecurity information from relevant websites.
- Automates recurring web-scraping operations.
- Extracts and processes newly available information.
- Feeds collected data into the knowledge-base ingestion pipeline.

### 📄 2. PDF Document Processing Agent

A second AI agent dedicated to processing **PDF documents stored in Google Drive**.

**Responsibilities:**

- Accesses PDF documents stored in Google Drive.
- Extracts and processes document content.
- Prepares extracted information for indexing.
- Integrates processed content into the knowledge base.

Together, these agents reduce manual data collection and document-processing tasks while supporting the continuous enrichment of the cybersecurity knowledge base.

## 🌍 Data Sources

The knowledge base combines structured and unstructured information from leading telecom and cybersecurity organizations.

| Source | Domain |
|---|---|
| MITRE ATT&CK Mobile | Mobile threat intelligence |
| Nokia | Telecommunications |
| Huawei | Telecommunications |
| Ericsson | Telecommunications |
| Cisco | Networking and security |
| VARIoT | IoT security |
| GSMA | Mobile telecommunications |
| ETSI | Telecommunications standards |
| P1sec | Cybersecurity research |

## ⚙️ Data Engineering & Knowledge Base

The ingestion pipeline integrates multiple technologies to collect, extract, transform, and index cybersecurity information.

| Component | Technology | Purpose |
|---|---|---|
| Web Scraping | BeautifulSoup, Playwright | Web content extraction |
| HTTP Requests | Requests | Data collection |
| PDF Parsing | LlamaParse | Document extraction |
| Document Processing | LlamaIndex | Document and node processing |
| Embeddings | BGE-M3 | Dense and sparse representations |
| Vector Database | Qdrant Cloud | Vector storage and retrieval |

### 🔎 Hybrid Vector Search with BGE-M3

The project uses **BGE-M3** to generate both dense and sparse embeddings, enabling two complementary retrieval approaches:

- **Dense Retrieval:** Captures semantic relationships and contextual meaning.
- **Sparse Retrieval:** Matches exact terms, technical keywords, CVEs, product names, and protocol identifiers.

Both representations are stored in **Qdrant Cloud**, in a collection named `Telco_CyberChat`, supporting hybrid information retrieval.

## 🧠 Multi-Agent Chatbot Architecture

The chatbot is built around a graph-based multi-agent RAG architecture orchestrated with **LangGraph**.

Specialized agents collaborate to analyze user queries, retrieve relevant information, refine search results, and generate context-aware responses.

### 🔄 Agent Workflow

- **Orchestrator:** Coordinates the execution and interaction of specialized agents.
- **ReAct Agent:** Uses a reasoning-and-action loop to investigate queries and retrieve relevant information.
- **Self-Ask with Search Agent:** Decomposes complex questions into follow-up questions and retrieves additional information when needed.
- **Neural Reranker:** Re-evaluates retrieved documents and prioritizes the most relevant context.
- **LLM:** Generates the final response using the refined retrieved information.

### 🖼️ Architecture Diagram

![LangGraph Multi-Agent Chatbot Architecture](docs/images/langgraph-chatbot-architecture.webp)

## 🔄 Agentic Context Engineering (ACE)

Beyond conventional prompt engineering, Telco Cyber Chat incorporates **Agentic Context Engineering**, an approach to managing and continuously refining the context used by AI agents.

Rather than relying exclusively on a fixed prompt, the architecture uses a **Context Playbook** that can be loaded, refined, and updated through an iterative process.

### 🧩 The ACE Workflow

- **Generator Agent:** Produces an initial trajectory based on the user's query and available context.
- **Reflector Agent:** Evaluates the generated trajectory and identifies areas for improvement.
- **Curator Agent:** Extracts useful insights and incorporates updates into the context playbook.
- **Context Updates:** Enriches the playbook with accumulated insights for subsequent interactions.

This iterative process aims to make the assistant's context more structured, reusable, and adaptable to complex telecom cybersecurity queries.

### 🖼️ Agentic Context Engineering Diagram

![Agentic Context Engineering](docs/images/agentic-context-engineering.webp)

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Collection | BeautifulSoup, Playwright, Requests |
| Document Processing | LlamaParse, LlamaIndex |
| AI / LLM | LangChain, LangGraph |
| Embeddings | BGE-M3 |
| Reranking | Neural Reranker |
| Vector Database | Qdrant Cloud |
| Observability & Deployment | LangSmith |
| Database | PostgreSQL |
| API Server | Uvicorn |
| Containerization | Docker |
| Communication | HTTPS |

## 🔬 End-to-End Application Workflow

The complete workflow connects automated data collection, knowledge-base construction, intelligent retrieval, and conversational AI.

1. **Data Collection:** Gather cybersecurity information from online sources and PDF documents stored in Google Drive.
2. **Automated Ingestion:** Specialized AI agents automate web scraping and document processing.
3. **Data Processing:** Extract, prepare, and transform collected information.
4. **Embedding Generation:** Generate dense and sparse embeddings using BGE-M3.
5. **Knowledge Storage:** Store vector representations in Qdrant Cloud.
6. **User Interaction:** Receive natural language queries through the web interface.
7. **Agent Orchestration:** Coordinate ReAct and Self-Ask with Search workflows using LangGraph.
8. **Context Refinement:** Rerank retrieved documents and leverage Agentic Context Engineering.
9. **Response Generation:** Generate context-aware answers using the LLM.

## 🎯 Project Objectives

- Build an automated and continuously enriched telecom cybersecurity knowledge base.
- Reduce manual data collection and document-processing operations.
- Explore the integration of autonomous AI agents into data engineering workflows.
- Implement hybrid information retrieval for domain-specific cybersecurity knowledge.
- Develop a multi-agent RAG assistant for telecom cybersecurity question answering.
- Apply Agentic Context Engineering for context management and iterative refinement.

