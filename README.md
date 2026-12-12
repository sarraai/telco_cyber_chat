# 📡 Telco Cyber Chat – AI-Powered Telecom Cybersecurity Assistant

An intelligent, AI-powered cybersecurity assistant designed to make telecommunications security knowledge more accessible through **Retrieval-Augmented Generation (RAG)** and a **multi-agent architecture**.

The project aims to help telecom operators, cybersecurity professionals, and IT specialists understand emerging threats, investigate vulnerabilities, and obtain context-aware security recommendations across different telecommunications technologies and vendors.

By combining heterogeneous cybersecurity data sources with advanced retrieval and language models, Telco Cyber Chat transforms fragmented technical information into actionable knowledge.

## 🎯 Project Objectives

- Develop an AI-powered assistant specialized in telecommunications cybersecurity.
- Aggregate cybersecurity intelligence from multiple telecom vendors and authoritative sources.
- Retrieve accurate, relevant, and context-aware information.
- Provide insights into telecom vulnerabilities, threats, affected products, and mitigation strategies.
- Improve access to cybersecurity knowledge and support security decision-making.

## 🏗️ Architecture Overview

The solution combines data ingestion, preprocessing, knowledge indexing, hybrid retrieval, and multi-agent orchestration.

### 1. Data Collection & Integration

The knowledge base integrates both structured and unstructured cybersecurity information.

**Structured data sources:**
- MITRE ATT&CK – Mobile attack techniques and threat intelligence.
- Nokia – Product security bulletins and vulnerability advisories.
- Huawei – Security advisories and vulnerability information.
- Ericsson – Product security advisories.
- Cisco – Security advisories and notifications.
- VARIoT – IoT vulnerability information.

**Unstructured data sources:**
- GSMA – Telecom security guidelines and white papers.
- ETSI – Telecommunications standards and technical specifications.
- P1sec – Telecom cybersecurity research and technical reports.

### 2. Data Processing & Preparation

Different processing workflows are implemented to handle heterogeneous data formats.

- Web scraping and API-based data collection.
- Data cleaning, deduplication, and normalization.
- Structured data exploration and feature selection.
- PDF parsing and document preprocessing.
- Text chunking and metadata extraction.
- Transformation into retrieval-ready knowledge nodes.

### 3. Knowledge Representation & Vector Storage

The project uses a hybrid retrieval strategy combining semantic understanding with exact keyword matching.

- **LlamaIndex:** Knowledge ingestion, node creation, and indexing.
- **BGE-M3:** Hybrid dense and sparse embeddings.
- **Qdrant:** Vector database for storing and retrieving embedded knowledge.

This approach supports semantic retrieval while preserving important technical identifiers such as CVE numbers, product names, and vulnerability references.

### 4. Multi-Agent RAG Architecture

The chatbot uses a graph-based multi-agent architecture to coordinate specialized tasks.

The architecture includes:
- Retrieval agents to identify relevant cybersecurity knowledge.
- Reranking mechanisms to improve retrieval relevance.
- Generation agents to produce context-aware responses.
- Agent orchestration to coordinate the workflow and improve response quality.

### 5. Deployment & User Interaction

The solution includes a web-based interface and a backend API to support user interactions.

The documented deployment architecture incorporates:
- LangGraph for agent workflow orchestration.
- LangSmith for tracing, monitoring, and deployment.
- Docker for containerized deployment.
- HTTPS-based communication between the frontend and backend.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Web Scraping | BeautifulSoup, Playwright |
| Data Processing | Python, Pandas |
| Document Parsing | LlamaParse |
| RAG Framework | LlamaIndex |
| Embeddings | BGE-M3 |
| Vector Database | Qdrant |
| Agent Orchestration | LangGraph |
| Monitoring & Tracing | LangSmith |
| Deployment | Docker |
| API Communication | HTTPS |

## 🔄 High-Level Workflow

1. Collect cybersecurity information from telecom vendors and security organizations.
2. Process structured and unstructured data.
3. Clean, normalize, and transform information into knowledge nodes.
4. Generate hybrid embeddings using BGE-M3.
5. Store the indexed knowledge in Qdrant.
6. Receive a user's cybersecurity question.
7. Retrieve and rerank relevant knowledge.
8. Generate a context-aware response through the multi-agent RAG workflow.
9. Return the response through the web interface.

## 💡 Key Features

- Domain-specific telecom cybersecurity knowledge.
- Integration of structured and unstructured data.
- Hybrid semantic and keyword-based retrieval.
- Multi-agent RAG orchestration.
- Vulnerability and threat intelligence exploration.
- Context-aware security recommendations.
- Extensible architecture for integrating additional cybersecurity sources.

## 🚀 Future Improvements

Potential extensions include:
- Integrating continuously updated threat intelligence feeds.
- Automating ingestion and indexing workflows.
- Expanding support for telecom-specific incident analysis.
- Adding automated vulnerability risk assessment.
- Improving retrieval evaluation and response quality.
- Integrating additional specialized agents.

## 📚 Project Documentation

This repository accompanies a project focused on the design and implementation of an AI-powered cybersecurity assistant for telecommunications environments.

The architecture and methodology are documented in the accompanying project report.


