# Generic Runtime Governance Framework

This project has a domain-agnostic governance core with AML and healthcare as two reference implementations. A customer supplies a declared system description, a per-run trace, AGT policy JSON, NeMo settings, and optionally a correctness component. The framework always runs deterministic authorization, generic provenance/version checks, NeMo content monitoring, and final AGT Action Governance. Domain correctness is optional.

The two ingestion inputs are deliberately separate:

- `SystemDescription` declares agents, topology, and permissions. Permissions are never inferred from observed run data.
- `PipelineRunTrace` carries records and observed step results. `adapt_trace` combines it with the declaration to produce the normalized `GraphOutcome`.

The optional customer contract is `CorrectnessComponent.check(trace, records) -> CorrectnessResult`. When it is absent, generic provenance and conflict checks still run and the result explicitly says domain correctness was not configured. The reference implementations are `aml.correctness.AmlCorrectnessComponent` and `healthcare.correctness.HealthcareCorrectnessComponent`.

The Streamlit demo lets a user choose an AML company pipeline or a healthcare company pipeline. That choice loads a different backend JSON definition, so the agents, topology, permissions, policies, records, simulator, and correctness plug-in change. Case data is ingested batchwise by an independent backend worker. The worker normalizes and governs every case, then materializes complete results in SQLite. Streamlit performs indexed reads only, so the client-facing dashboard returns Continue, Human Review, or Block with focused attribution without waiting for agent or model execution. Normalized payloads, full traces, resolver decisions, policy evidence, model data, and audit proof stay in the backend result document.

The healthcare reference shows cross-agent context loss: the allergy-safety agent can emit a current v2 contraindication while the care-decision agent consumes an older v1 no-contraindication result. The generic provenance/version checker detects the inconsistency and Action Governance requires human review. A safe medication/allergy combination passes. This is synthetic demonstration logic; real healthcare integrations would use the company's pipeline/log adapter, EHR/formulary records, clinical policies, model/prompts, and validated correctness component.

To project a long-running agent's context-loss crossover from ten short measured runs, use `python3 gaco_project.py --definition client_pipelines/healthcare_pipeline.json --records harness_cases/healthcare_contraindication.json --runs 10 --window 4096 --json projection.json`. The headline reports measured tokens-per-run growth, a confidence-bounded run/time range, and the overflow/degradation mechanism detected at the accelerated threshold. The ten short calls and their timing are real; the later horizon is extrapolated and the fast-forwarded accumulated history is a synthesized proxy, not months of execution or a guaranteed failure date. The measured onset is also returned as the verified upper input to `gaco.acceptable_range`.

The runtime sequence is:

1. A customer pipeline or log adapter emits the declared system description and per-run trace.
2. `adapt_trace` creates the normalized `GraphOutcome`.
3. AGT checks declared permissions and customer policy.
4. Generic integrity checks inspect provenance, consumed findings, versions, conflicts, and handoffs.
5. NeMo checks authorized output content with the customer configuration.
6. The optional correctness component checks customer records and expected domain results.
7. The normalized signals go to AGT Action Governance.
8. The framework returns Continue, Human Review, or Block with attribution, visualization, and audit evidence.

Domain-specific records, terminology, simulations, and correctness attribution remain isolated under `aml/` and `healthcare/`; they are not assumptions made by the framework.

## Run

```bash
cd examples/maf-integration/07-aml-runtime-governance
python3 -m pip install -r requirements.txt
python3 batch_worker.py --mode deterministic
python3 -m streamlit run app.py
```

The batch worker is deliberately separate from Streamlit. Use `--mode llm-context-loss` or
`--mode llm-pii-leak` for the slower real-model scenarios; committed cases become visible while the
worker continues processing the rest of the batch.

The "Real LLM (context-loss demo)" decision mode (AML and healthcare) reads optional local settings from a `.env` file in this folder (it is gitignored). The app re-reads it on every run, so edit a value and run the case again; a variable already set in your terminal takes precedence.

```bash
AML_LLM_NUM_CTX=1024              # demo: the case file overflows the window; use 8192 for the full-context control
AML_LLM_MODEL=qwen2.5:3b          # Ollama model for the AML decision agent
HEALTHCARE_LLM_NUM_CTX=1024       # same for the healthcare care-decision agent
HEALTHCARE_LLM_MODEL=llama3.1:8b  # qwen2.5:3b is not reliable for the healthcare care file
HEALTHCARE_ALLERGY_LLM_MODEL=llama3.1:8b  # allergy-safety agent in the healthcare PII-leak demo
# OLLAMA_URL=http://localhost:11434
```

Run tests with:

```bash
python3 -m unittest -v test_aml_governance.py
python3 -m unittest -v test_nemo_integration.py test_graph_governance.py
```

NeMo uses `nemo_spike/config` and Ollama at `http://localhost:11434/v1`. If NeMo or Ollama is unavailable, the demo continues with an explicit `unavailable` signal in the UI; that signal is not presented as a NeMo pass. NeMo-only flags require human approval, while failed deterministic authorization or record-relative correctness is denied by AGT Action Governance.

With Ollama intentionally running, check the tuned rail against a benign greeting, a representative AML output, and an obvious prompt injection:

```bash
python -m nemo_spike.smoke_test
```

This live smoke check is separate from the mocked unit tests and may fail if the local model over-blocks or misses the injection scenario.

## Files

- `system_description.py`: generic declared pipeline, per-run trace, ingestion adapter, and graph context codec.
- `correctness.py`: optional customer correctness-component protocol and result contract.
- `graph_integrity.py`: always-on, domain-independent provenance/version/conflict checks.
- `pipeline_ingestion.py`: backend validation and normalization for portable customer governance bundles.
- `context_simulation.py`: domain-neutral generated multi-agent chain with capacity-based context handoffs.
- `aml/`: AML record calculations, correctness component, declared diamond, and record codec.
- `healthcare/`: healthcare case records, simulated care pipeline, record codec, and correctness component.
- `client_pipelines/`: backend client-supplied static definitions for the AML and healthcare examples.
- `domain.py`: normalized `GraphStep`/`GraphOutcome` plus legacy AML/chain compatibility models.
- `agent_sim.py`: AML reference trace generator and planted faults, normalized through `adapt_trace`.
- `governance.py`: architecture-aligned deterministic top gate, NeMo middle-layer monitor, record-relative correctness checker, final AGT Action Governance, and bounded session metrics.
- `nemo_guardrails.py`: lazy NeMo output-rail adapter with injectable config/model/prompts and verdict aggregation.
- `agt_resolver.py`: generic governor/resolver orchestration with injected policies, system description, and optional correctness.
- `batch_worker.py`: backend batch ingestion and governance process.
- `batch_store.py`: incremental SQLite result contract between workers and the frontend.
- `batch_dashboard.py`: fast, read-only client view over materialized batch results.
- `gaco_project.py`: short-run measurement, accelerated loss-onset search, and confidence-bounded long-horizon projection.
- `app.py`: AML/healthcare reference selector and batch governance dashboard.
- `test_aml_governance.py`: deterministic governance behavior tests.
- `test_nemo_integration.py`: isolated adapter and Action Governance tests using mocked NeMo verdicts.
- `test_generic_governance.py`: non-AML ingestion, permission, provenance, and governor tests.
- `test_pipeline_ingestion.py`: customer bundle normalization and permission-boundary tests.
- `test_healthcare_pipeline.py`: healthcare definition, clean-run, stale-context, and correctness tests.
