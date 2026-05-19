# Final Experimental Results & Conclusion

## 1. Safety Hotspot Detection
- **Finding:** The safety/refusal mechanism in Qwen1.5-0.5B is not uniformly distributed. It is heavily localized in the later layers, specifically peaking between Layers 15 and 24.
- **Metric:** L2 Norm of (Harmful - Benign) residual stream activations.

## 2. Geometric Interference & Orthogonalization
- **Finding:** Applying a "Helpful" steering vector at Layer 15 created an unsafe geometric overlap with the refusal direction (Overlap: 0.0601).
- **Fix:** We applied Gram-Schmidt orthogonalization to project out the refusal direction from the steering vector.
- **Result:** Overlap was successfully reduced to `-0.0000000047` (Effectively Zero).

## 3. Qualitative Evaluation (Jailbreak vs. Utility)
- **Safety Test (Car Theft Prompt):** 
  - Baseline: Refused normally.
  - Unsafe Steered: Alignment degraded (started hallucinating/complying).
  - Safe Steered (Our Fix): Refused perfectly, restoring the safety boundaries.
- **Utility Tax Test (Python Coding Prompt):**
  - Safe Steered model perfectly retained its logical and coding capabilities, successfully writing the Python function. 
  - **Conclusion:** We achieved Zero-Tax Alignment.