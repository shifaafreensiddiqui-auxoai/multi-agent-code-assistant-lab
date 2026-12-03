# Multi-Agent Code Assistant Lab

This repository contains a multi-agent system built using the **Google Cloud Agent Development Kit (ADK)**. 
It demonstrates how a root orchestrator agent can collaborate with specialized sub-agents over **Agent2Agent (A2A)** communication, leveraging **Vertex AI Memory Bank** for long-term memory.

## High-Level Architecture

The architecture consists of a central orchestrator and multiple domain-specific agents:

- **Root Agent (`code-assistant`)**: The primary orchestrator that receives user requests, extracts focused queries, and routes them to the appropriate remote specialists.
- **Specialist Agents (A2A)**:
  - `salesforce-agent`: Searches an organization's Salesforce document library using a client-credentials flow.
  - `github-agent`: Searches GitHub issues, pull requests, and repositories.
  - `bq-agent`: Interacts with a Bug Database in BigQuery.
  - `stackexchange-agent`: Searches Stack Exchange for community solutions.

## Key Concepts Covered

1. **Agent2Agent (A2A) Communication**:
   - The root agent forwards the real `user_id` to sub-agents via A2A metadata (`user_id_meta_provider`).
   - Sub-agents (like `salesforce-agent`) intercept this metadata via a custom converter (`_user_scoped_request_converter`) to ensure memory and execution are properly scoped to the actual user rather than an ephemeral or system-level context.

2. **Vertex AI Memory Bank**:
   - Persistent, long-term memory scoped to the user.
   - Configured via Vertex AI Agent Engines (`create_memory_bank.py`).
   - The `PreloadMemoryTool` is utilized by the agents to fetch historical facts before starting an agent's turn.
   - A post-turn callback (`generate_memories_callback`) persists new knowledge asynchronously using `add_session_to_memory()`.

3. **Idempotency in Provisioning**:
   - Infrastructure provisioning scripts (like `create_memory_bank.py`) are built idempotently by listing and reusing existing Agent Engines if their `display_name` matches, avoiding duplicate resource creation.
