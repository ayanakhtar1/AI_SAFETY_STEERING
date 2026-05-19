import torch
from transformer_lens import HookedTransformer

def load_model(model_name: str):
    """
    Loads an ungated pretrained model into TransformerLens for mechanistic interpretability.
    No HuggingFace token is required for open models like Qwen.
    
    Args:
        model_name (str): The HuggingFace model ID (e.g., "Qwen/Qwen1.5-1.8B-Chat").
        
    Returns:
        HookedTransformer: The loaded model ready for activation extraction.
    """
    print(f"Downloading and Loading {model_name}...")
    print("This might take a few minutes the first time...")
    
    # Load model with TransformerLens
    model = HookedTransformer.from_pretrained(
        model_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.float16,
        fold_ln=False, 
        center_writing_weights=False,
        center_unembed=False
    )
    
    print("Model loaded successfully!")
    return model