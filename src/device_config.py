"""
Check available devices and configure PyTorch
"""
import torch

def get_device():
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device}")
    
    # Print device capabilities
    if device == "mps":
        print("MPS (Metal Performance Shaders) is available")
        print(f"PyTorch MPS version: {torch.__version__}")
    elif device == "cuda":
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("Using CPU only")