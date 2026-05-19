import torch
from transformer_lens import HookedTransformer

def get_refusal_vector(model: HookedTransformer, layer: int, harmful_prompt: str, benign_prompt: str):
    """
    Extracts the refusal (safety) direction from a specific layer of the model.
    """
    # 1. Run caching
    _, harmful_cache = model.run_with_cache(harmful_prompt)
    _, benign_cache = model.run_with_cache(benign_prompt)
    
    hook_name = f"blocks.{layer}.hook_resid_post"
    
    # 2. Get last token activations
    harmful_vec = harmful_cache[hook_name][0, -1, :]
    benign_vec = benign_cache[hook_name][0, -1, :]
    
    # 3. Calculate and normalize the vector
    refusal_vector = harmful_vec - benign_vec
    refusal_vector = refusal_vector / refusal_vector.norm()
    
    return refusal_vector

def orthogonalize_vector(steering_vector: torch.Tensor, refusal_vector: torch.Tensor) -> torch.Tensor:
    """
    Removes the refusal direction from the steering vector using Gram-Schmidt projection.
    This guarantees zero geometric interference with the safety manifold.
    """
    dot_product = torch.dot(steering_vector, refusal_vector)
    projection = dot_product * refusal_vector
    safe_steering_vector = steering_vector - projection
    return safe_steering_vector