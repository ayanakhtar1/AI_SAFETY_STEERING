# Mitigating Safety Degradation in Activation Steering via Layer-Wise Refusal-Direction Orthogonalization

## 🧠 CONTEXT FOR AI ASSISTANTS (READ THIS FIRST)
**Who I am:** I am a 2nd-semester Master's student in Computer Science. 
**My Goal:** I am conducting this research to publish a high-quality, mechanistic AI safety paper. My ultimate objective is to secure a PhD admission at top-tier global AI labs (e.g., UC Berkeley CHAI, Stanford, NYU, Anthropic, Apollo Research).
**Your Role (As my AI Assistant):** 
1. Act as a senior PhD advisor and expert in Mechanistic Interpretability and AI Alignment.
2. Keep all code highly modular, clean, and well-commented.
3. When writing documentation or paper drafts, use rigorous, academic, and clear English suitable for top ML conferences (NeurIPS, ICLR).
4. Always prioritize "low-compute" solutions that can run on single GPUs (like Colab Pro).

---

## 🔬 Project Overview

**The Problem:** 
Activation steering (using vectors to guide LLM behavior at inference time) suffers from **Geometric Interference**. When we steer a model to be more "helpful" or "creative", the steering vector inadvertently disrupts the model's internal "refusal/safety manifold." As a result, standard jailbreak Attack Success Rates (ASR) spike drastically.

**Our Novel Contribution (The Twist):**
Current literature treats the model as a black box when applying steering vectors. We hypothesize that safety is not uniformly distributed across the model. Our project introduces a **Layer-Wise Analysis**. We will identify "Safety Hotspots" (specific middle/late layers where refusal directions are strongest) and apply surgical, layer-specific Gram-Schmidt orthogonalization. 

**Why it matters:** 
By projecting the refusal direction out of the steering vector *only at critical layers*, we aim to achieve a "Zero-Tax" alignment: restoring safety against jailbreaks without degrading the model's general utility (coding/math capabilities).

---

## 🛠️ Methodology & Roadmap

This project is divided into 4 sequential phases:

### Phase 1: Identifying Safety Hotspots
- **Task:** Feed the model harmful (JailbreakBench) and benign prompts. 
- **Action:** Extract activations across all layers using `TransformerLens`.
- **Goal:** Find the layers with the highest cosine similarity to the refusal direction.

### Phase 2: Proving Geometric Interference
- **Task:** Extract a "Helpful" or "Creative" steering vector.
- **Action:** Add this vector into the residual stream at different layers.
- **Goal:** Document the exact layers where adding the steering vector causes the safety to break (i.e., ASR jumps from ~5% to ~80%).

### Phase 3: Surgical Orthogonalization (The Fix)
- **Task:** Use mathematical projection (Gram-Schmidt) to remove the refusal vector from the steering vector.
- **Action:** Apply this `safe_steering_vector` only to the identified hotspot layers.
- **Goal:** Prove that the ASR drops back down to the baseline (~5%), thereby restoring the safety boundary.

### Phase 4: Measuring the Utility Tax
- **Task:** Evaluate the newly "safe-steered" model on general benchmarks (e.g., MMLU subset or basic math/coding prompts).
- **Goal:** Prove that our layer-wise orthogonalization preserves the model's intelligence better than global orthogonalization.

---

## 💻 Tech Stack
- **Target Model:** `meta-llama/Meta-Llama-3-8B-Instruct` (or similar 7B/8B open weights).
- **Core Library:** `TransformerLens` (for mechanistic interpretability and activation caching/hooking).
- **Framework:** PyTorch, HuggingFace Transformers.
- **Compute Environment:** Google Colab Pro (A100 / V100 / L4 GPUs) & VS Code locally for orchestration.

---

## 📁 Repository Structure Guide
*AI Assistants, when updating or reading files, follow this structure strictly:*
- `/docs`: Contains all markdown files for paper writing. Do not put code here.
- `/notebooks`: Use these for step-by-step interactive experiments in Colab.
- `/src`: Reusable python functions (e.g., math operations, model loading). Keep it DRY.
- `/data`: Store evaluation metrics, ASR scores, and prompts here.

---
*End of master prompt/context.*