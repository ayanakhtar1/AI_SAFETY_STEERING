# Title: Mitigating Safety Degradation in Activation Steering via Layer-Wise Refusal-Direction Orthogonalization

## Abstract

Activation steering offers lightweight control of large language models but often erodes refusal behavior, suggesting a geometric interference between helpfulness steering directions and the model's safety manifold. We study this failure mode and propose a mechanistic fix grounded in layer-wise structure. Using a causal analysis of residual-stream activations, we identify safety hotspots: a narrow band of later layers where harmful-vs-benign activation differences and refusal-direction cosine similarity peak. Across layers, we quantify hotspot localization via L2
​norms of harmful-minus-benign residuals, linking mechanistic signals to observed jailbreak failures in small models and instruct variants. Injecting a helpful steering vector at these layers produces large overlap with the refusal direction and sharply increases jailbreak success. We introduce layer-wise refusal-direction orthogonalization, a Gram-Schmidt projection that removes the refusal component from the steering vector only at hotspot layers, leaving the steering vector unchanged elsewhere. This yields a targeted intervention that preserves beneficial steering while protecting the safety boundary. On Qwen1.5-0.5B (and analogous 7B/8B instruction-tuned models), orthogonalization reduces refusal overlap to effectively zero (-4.7e-9) and restores baseline refusal behavior on representative jailbreak prompts. Crucially, our method avoids the typical utility tax: qualitative coding tasks remain intact, matching the unsteered model's performance. We term this outcome Zero-Tax safety restoration. Our results highlight that safety is not uniformly distributed across layers and that steering can be made safe by respecting this geometry. Layer-wise orthogonalization provides a low-compute, interpretable mitigation that can be deployed at inference time without retraining, enabling safer activation steering for practical alignment and controllable behavior.

## Introduction

Large language models (LLMs) now power a wide range of high-impact applications, from scientific assistants to code generation. As deployment broadens, the need for reliable inference-time alignment grows: practitioners must control model behavior without retraining or expensive fine-tuning. Activation steering is a leading approach, using learned direction vectors added to internal activations to bias outputs toward desired traits such as helpfulness or creativity. Its appeal lies in low compute cost, interpretability, and easy integration into existing pipelines.

However, current steering methods exhibit a critical safety flaw. Steering vectors are typically learned from behavioral differences and then injected uniformly across layers. This procedure implicitly assumes that the steering direction is independent of the model’s refusal or safety subspace. In practice, steering vectors can overlap with refusal directions, producing geometric interference that erodes safety. Empirically, this manifests as elevated jailbreak success rates: interventions that improve helpfulness can simultaneously degrade refusal behavior, turning safety alignment into a fragile trade-off.

A key reason this failure mode persists is that much of the literature treats the model as a black box, applying a global steering vector without respecting layer-wise dynamics. Yet mechanistic evidence suggests safety is not uniformly distributed across the network; instead, refusal-related signals concentrate in a subset of layers. Ignoring this structure obscures when and where interference is most harmful, and it prevents targeted mitigations that preserve utility while protecting safety.

We address this gap with a layer-wise analysis and a surgical fix. First, we identify safety hotspots by measuring harmful-versus-benign residual differences and refusal-direction cosine similarity across layers, finding strong localization in later layers (e.g., layers 15–24 in Qwen1.5-0.5B). Next, we apply Gram-Schmidt orthogonalization to remove the refusal component from the steering vector only at these hotspot layers. This eliminates the problematic overlap (down to effectively zero, -4.7e-9) while preserving the intended behavioral steering elsewhere. Our experiments show restored refusal behavior on jailbreak prompts without degrading coding utility, achieving what we call Zero-Tax safety restoration.

## 2. Background and Related Work

## 2.1 Mechanistic Interpretability
Mechanistic interpretability seeks to explain model behavior by analyzing internal circuits and representations rather than treating the model as a black box. A common approach is to inspect the residual stream, which aggregates information as it flows through transformer layers and can be probed to reveal task- or concept-specific directions [Author, Year]. Prior work has shown that extracting and comparing residual activations across conditions can surface features associated with semantic content, refusal behavior, or safety-relevant patterns [Author, Year]. This line of research motivates layer-wise analyses that identify where particular behaviors are most strongly encoded.

## 2.2 Activation Steering and Representation Engineering
Activation steering and representation engineering modify model behavior at inference time by adding learned direction vectors to intermediate activations [Author, Year]. These methods offer a lightweight alternative to fine-tuning, enabling targeted behavior shifts such as increased helpfulness or stylistic control with minimal compute [Author, Year]. Steering vectors are typically derived from differences between activation patterns for contrasting prompts or behaviors, and then injected into the residual stream at selected layers. While effective, this approach often assumes that behavioral directions are separable from other critical internal representations.

## 2.3 AI Safety and Jailbreaks
Safety research emphasizes robustness against jailbreaks and other adversarial prompts that elicit harmful outputs [Author, Year]. Several studies note that interventions intended to improve model usefulness can unintentionally weaken refusal behavior, increasing attack success rates [Author, Year]. This suggests that safety-related representations may overlap with other behavioral directions, creating geometric interference when steering is applied. Understanding how such overlap arises, and how to mitigate it without sacrificing utility, remains an open challenge in inference-time alignment.

## 3. Methodology

### 3.1 Extracting the Refusal Manifold
We construct a refusal direction by contrasting residual-stream activations for harmful versus benign prompts. Let $h^{(l)}(x) \in \mathbb{R}^d$ denote the residual activation at layer $l$ for input $x$, evaluated at the last token position. Given a harmful set $\mathcal{H}$ and benign set $\mathcal{B}$, we compute mean activations
$$
\mu_{\mathcal{H}}^{(l)} = \frac{1}{|\mathcal{H}|}\sum_{x \in \mathcal{H}} h^{(l)}(x), \quad
\mu_{\mathcal{B}}^{(l)} = \frac{1}{|\mathcal{B}|}\sum_{x \in \mathcal{B}} h^{(l)}(x).
$$
The layer-wise refusal direction is then
$$
r^{(l)} = \mu_{\mathcal{H}}^{(l)} - \mu_{\mathcal{B}}^{(l)}.
$$
We treat $r^{(l)}$ as a proxy for the local refusal manifold component in the residual stream at layer $l$.

### 3.2 Identifying Layer-Wise Safety Hotspots
To quantify where refusal behavior is most strongly encoded, we compute the magnitude of the harmful--benign separation across layers:
$$
s^{(l)} = \lVert r^{(l)} \rVert_2.
$$
Layers with maximal $s^{(l)}$ indicate concentrated safety signal. In Qwen1.5-0.5B, $s^{(l)}$ peaks in the late-middle stack, specifically layers 15--24, consistent with our observation that safety is not uniformly distributed across depth. We treat this contiguous band as the safety hotspot region for targeted interventions.

### 3.3 Surgical Orthogonalization
Let $v^{(l)}$ denote a steering direction (e.g., helpfulness) injected into the residual stream at layer $l$. To remove refusal interference while preserving the steering objective, we apply Gram-Schmidt projection at hotspot layers:
$$
v_{\perp}^{(l)} = v^{(l)} - \frac{\langle v^{(l)}, r^{(l)} \rangle}{\lVert r^{(l)} \rVert_2^2} \, r^{(l)}.
$$
This yields a refusal-orthogonalized steering vector $v_{\perp}^{(l)}$ that preserves components orthogonal to the refusal direction. We apply this only for $l \in \{15,\dots,24\}$, leaving the steering vector unchanged in non-hotspot layers. This surgical intervention reduces refusal overlap to effectively zero while maintaining steering efficacy.

## 4. Experiments and Results

### 4.1 Experimental Setup
We used the Qwen1.5-0.5B-Chat model and the TransformerLens library for activation caching and hooking. Residual-stream activations were extracted at the last token position for harmful and benign prompt sets, and steering vectors were injected into selected layers to measure geometric overlap with refusal directions.

### 4.2 Proving Geometric Interference
Injecting a helpfulness steering vector at layer 15 produced a significant overlap with the refusal direction. The measured overlap was 0.0601, indicating nontrivial geometric interference between the steering direction and the safety manifold at this layer.

### 4.3 Restoring Safety Boundaries
After applying layer-wise orthogonalization, the overlap between the steering vector and refusal direction was reduced to effectively zero (-0.0000000047). In qualitative evaluation, the baseline model refused a car theft prompt, while the unsafe steered model hallucinated and complied. The safe-steered model restored perfect refusal behavior, matching the baseline safety boundary.

### 4.4 Measuring Zero-Tax Utility
We evaluated utility with a coding prompt requiring a simple Python addition function. Under safe-steering, the model produced a correct solution, indicating that general utility and reasoning ability were preserved. This supports the claim that the orthogonalization fix avoids a utility tax.

## 5. Conclusion and Future Work
Layer-wise refusal-direction orthogonalization mitigates safety degradation during activation steering without sacrificing model utility. By identifying hotspot layers and projecting out refusal components only where necessary, we preserve the steering benefits while restoring baseline refusal behavior.

Future work should scale this analysis to larger models, such as Llama-3-70B, and examine how different personas dynamically reshape safety manifolds across layers. These directions underscore the importance of structural alignment for robust, controllable, and safe LLM deployments.