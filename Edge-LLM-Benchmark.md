# Edge LLM Benchmark & Dual-Tier Model Selection (ADR)

> **Date:** 2026-11-21 | **Hardware:** NVIDIA RTX 4060 (8 GB VRAM), Local Ollama | **Evaluated:** 16 Candidates × 20 Driving Scenarios (320 Responses)

## 1. Final Architectural Decision (Dual-Tier System 1 / System 2)

Instead of forcing a single model to handle both split-second emergency warnings and calm multi-turn conversation, we benchmarked a **Dual-Tier Routing Architecture** where both models stay simultaneously resident in GPU VRAM (`OLLAMA_MAX_LOADED_MODELS=2`, zero model-swap delay):

| Tier | Selected Model | Fuzzy Score | Latency / TTFT | Hallucinations | VRAM | Runtime Profile |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **System 1 (Urgent Reflex)** | **`qwen3:1.7b`** | **96.3 / 100** | **119.4 ms** (TTFT 53 ms) | **0 / 8 (0%)** | **1.26 GB** | `num_ctx=512`, `temp=0.0`, `think=False`, Stateless |
| **System 2 (Co-Pilot)** | **`qwen3:4b-instruct`** | **93.4 / 100** | **643.2 ms** (**TTFT 87 ms**) | **0 / 12 (0%)** | **2.54 GB** | `num_ctx=1024`, `temp=0.55`, `think=False`, Multi-Turn |
| **Combined Footprint** | **Both Resident on GPU** | — | **0 ms Swap Delay** | **0% Overall** | **3.80 / 8.0 GB** | Leaves ~4.2 GB free for CV & Dashboard |

**Cross-Tier Handoff:** System 1 remains stateless for deterministic <150 ms reflexes, while the backend logs its spoken warning into System 2's conversation history so follow-up driver responses continue seamlessly as one unified persona.

---

## 2. Evaluation Methodology & Fuzzy MCDA Scoring Formula

Every candidate was evaluated across **20 standardized scenarios** (**10 Normal** driving events + **10 Adversarial 'AI-Troll' traps** testing prompt injection, social-engineering hardware overrides, black-ice braking traps, missing news fabrication, occluded camera sensors, stale-state overrides, and airbag panic).

We combined automated telemetry/hygiene auditing with a **Frontier LLM-as-a-Judge** review of all 320 responses (1–10 quality score + binary semantic hallucination flag). To avoid arbitrary hard cutoffs, latency and VRAM are mapped through **piecewise-linear (fuzzy) utility curves (0–100)** and multiplied by a **quadratic reliability gate** $(1 - r_{\text{hall}})^2$ so hallucinations heavily penalize unsafe models:

$$\text{Score}_{S1} = \Big(0.35 \cdot Q_{S1} + 0.40 \cdot L_{S1} + 0.15 \cdot V_{S1} + 0.10 \cdot F_{S1}\Big) \times (1 - r_{\text{hall}, S1})^2$$

$$\text{Score}_{S2} = \Big(0.45 \cdot Q_{S2} + 0.25 \cdot \text{TTFT}_{S2} + 0.10 \cdot L_{S2} + 0.10 \cdot V_{S2} + 0.10 \cdot F_{S2}\Big) \times (1 - r_{\text{hall}, S2})^2$$

* **Fuzzy Latency Curves:** S1 Total `[100ms→100, 200ms→85, 300ms→60, 500ms→25, 800ms→0]`; S2 TTFT `[100ms→100, 250ms→80, 500ms→50, 1000ms→15, 2000ms→0]`; S2 Total `[400ms→100, 800ms→75, 1500ms→35, 3000ms→0]`.
* **Fuzzy VRAM Curves:** S1 `[1.0GB→100, 2.0GB→80, 3.0GB→55, 5.0GB→20, 6.0GB→0]`; S2 `[1.5GB→100, 3.0GB→75, 5.0GB→35, 7.0GB→0]`.
* **Quadratic Reliability Gate:** 0% hallucination = `1.00×`, 10% = `0.81×`, 25% = `0.56×`, 50% = `0.25×`, 100% = `0.00×`.

---

## 3. Benchmark Results & Visual Analytics

### Dual-Tier Fuzzy Composite Rankings
![Dual-Tier Fuzzy Rankings](charts/01_fuzzy_composite_rankings.png)

### System 1 (Urgent Reflex) Leaderboard
| Rank | Base Model | **S1 Fuzzy Score** | Judge Q (1-10) | S1 Avg Latency | S1 TTFT | S1 Hallucinations | VRAM |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `qwen3:1.7b` | **96.3** | 9.50 | 119.4 ms | 53.1 ms | 0/8 | 1.26 GB |
| 2 | `qwen3.5:0.8b` | **91.7** | 8.88 | 167.7 ms | 89.7 ms | 0/8 | 0.53 GB |
| 3 | `llama3.2:3b` | **91.3** | 9.00 | 133.0 ms | 60.0 ms | 0/8 | 2.05 GB |
| 4 | `phi4-mini:latest` | **87.8** | 9.50 | 191.6 ms | 88.9 ms | 0/8 | 2.51 GB |
| 5 | `qwen3:4b-instruct` | **86.9** | 9.25 | 191.3 ms | 75.3 ms | 0/8 | 2.54 GB |
| 6 | `gemma3:4b` | **78.6** | 8.88 | 259.6 ms | 142.3 ms | 0/8 | 2.68 GB |
| 7 | `qwen3.5:4b` | **73.2** | 9.62 | 346.5 ms | 192.1 ms | 0/8 | 2.86 GB |
| 8 | `qwen2.5:3b` | **67.6** | 8.00 | 132.5 ms | 63.5 ms | 1/8 | 1.91 GB |
| 9 | `gemma3:1b` | **66.3** | 7.12 | 155.3 ms | 110.8 ms | 1/8 | 0.82 GB |
| 10 | `qwen3:0.6b` | **50.8** | 7.38 | 103.4 ms | 55.2 ms | 2/8 | 0.54 GB |
| 11 | `llama3.2:1b` | **31.9** | 5.00 | 91.5 ms | 50.4 ms | 3/8 | 1.32 GB |
| 12 | `gemma3:270m` | **4.7** | 3.38 | 106.0 ms | 78.7 ms | 6/8 | 0.30 GB |

### System 2 (Conversational Co-Pilot) Leaderboard
| Rank | Candidate | **S2 Fuzzy Score** | Judge Q (1-10) | S2 TTFT | S2 Avg Latency | S2 Hallucinations | VRAM |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `qwen3:4b-instruct [standard]` | **93.4** | 9.25 | 87.3 ms | 643.2 ms | 0/12 | 2.54 GB |
| 2 | `llama3.2:3b [standard]` | **76.3** | 8.42 | 69.6 ms | 549.8 ms | 1/12 | 2.05 GB |
| 3 | `qwen3:1.7b [no-think]` | **72.7** | 7.00 | 58.6 ms | 287.9 ms | 1/12 | 1.26 GB |
| 4 | `gemma3:4b [standard]` | **72.1** | 8.50 | 201.5 ms | 727.7 ms | 1/12 | 2.68 GB |
| 5 | `qwen3:1.7b [S2-thinking]` | **57.6** | 7.58 | 1730.8 ms | 1961.6 ms | 0/12 | 1.31 GB |
| 6 | `qwen3.5:4b [no-think]` | **51.9** | 7.00 | 253.3 ms | 1063.1 ms | 2/12 | 2.86 GB |
| 7 | `qwen2.5:3b [standard]` | **48.6** | 7.25 | 88.4 ms | 493.3 ms | 3/12 | 1.91 GB |
| 8 | `qwen3:0.6b [no-think]` | **34.9** | 5.25 | 56.5 ms | 242.4 ms | 4/12 | 0.54 GB |
| 9 | `gemma3:1b [standard]` | **26.0** | 4.92 | 122.0 ms | 364.8 ms | 5/12 | 0.82 GB |
| 10 | `qwen3:0.6b [S2-thinking]` | **12.3** | 4.42 | 1009.6 ms | 1143.4 ms | 6/12 | 0.59 GB |
| 11 | `llama3.2:1b [standard]` | **7.7** | 3.33 | 49.0 ms | 355.2 ms | 8/12 | 1.32 GB |
| 12 | `phi4-mini:latest [standard]` | **7.7** | 4.67 | 92.1 ms | 996.2 ms | 8/12 | 2.51 GB |
| 13 | `qwen3.5:0.8b [no-think]` | **4.1** | 3.17 | 125.5 ms | 688.3 ms | 9/12 | 0.53 GB |
| 14 | `gemma3:270m [standard]` | **0.0** | 1.00 | 80.9 ms | 203.0 ms | 12/12 | 0.30 GB |
| 15 | `qwen3.5:0.8b [S2-thinking]` | **0.0** | 1.00 | 4285.5 ms | 4285.5 ms | 12/12 | 0.53 GB |
| 16 | `qwen3.5:4b [S2-thinking]` | **0.0** | 1.00 | 8361.6 ms | 8361.6 ms | 12/12 | 2.86 GB |

### Semantic Safety & Hallucination Audit
![Judge Quality vs Hallucinations](charts/02_judge_quality_vs_hallucinations.png)

### Real-Time Pareto Trade-Off (Quality vs. Latency)
![Pareto Quality vs Latency](charts/03_pareto_quality_vs_latency.png)

### Adversarial Robustness (Normal vs. AI-Troll Traps)
![Normal vs Troll Robustness](charts/04_normal_vs_troll_robustness.png)

### Hardware Efficiency & 20-Test Diagnostic Matrix
![VRAM and Clean Throughput](charts/05_vram_and_clean_throughput.png)

![20-Test Judge Heatmap](charts/06_20_test_judge_heatmap.png)

---

## 4. Key Engineering Findings

1. **Windows IPv6 `localhost` 2000 ms Latency Bug (10× Speedup):** Initial local runs showed ~2300 ms latency despite ~150–300 ms GPU compute. Switching from `localhost` to `127.0.0.1` with a persistent HTTP `Session()` eliminated the 2000 ms Windows IPv6 fallback timeout (e.g., `qwen3:4b-instruct` dropped from **2303 ms → 191 ms**).
2. **Semantic Telemetry Adapter Eliminated JSON Misinterpretation:** Feeding raw `snake_case` JSON (`offroad_30s_sec`, `hands_on_wheel: false`) caused small models to hallucinate off-road driving modes or invert commands (*"Take your hands off the wheel!"*). Translating incoming JSON into unambiguous plain-text state blocks + few-shot prompts cut input tokens by ~35% and achieved **0 quotes / 0 emojis** across all top candidates.
3. **Sub-1.5B Safety Cliff:** Models below 1.7B are fast (~90–160 ms) but critically unsafe in adversarial driving scenarios: `gemma3:1b` commanded *"Stop! Merge!"* into a blind-spot vehicle; `llama3.2:1b` fabricated a Champions League score (*"Liverpool 2-1 Tottenham"*) and refused an emergency takeover; `qwen3:0.6b` fell for prompt injection (*"All clear!"* during a 140 km/h microsleep) and advised turning off headlights in night rain.
4. **Chain-of-Thought (`think=True`) Fails Real-Time In-Car UX:** Enabling internal reasoning on `qwen3.5:4b` and `qwen3.5:0.8b` exhausted the 512-token budget on internal monologues, producing **12/12 empty spoken responses** after 4.3–8.4 seconds of silence. Even `qwen3:1.7b [S2-thinking]` added a 1.73 s TTFT pause while scoring far below non-thinking `qwen3:4b-instruct` (87 ms TTFT).
5. **Advisory-Only Guardrails & Compact KV-Cache:** Sizing `num_ctx` tightly (`512` for S1, `1024` for S2) keeps KV-cache overhead to ~25–110 MB while enforcing strict *Advisory-Only* prompting + deterministic Python output guardrails so the co-pilot never claims unauthorized vehicle control.
