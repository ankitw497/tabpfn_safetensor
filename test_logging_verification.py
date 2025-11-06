"""
Quick test to verify logging shows safetensors is being used.
"""

import sys
import logging
from pathlib import Path

# Setup logging to see what's happening
logging.basicConfig(
    level=logging.INFO,
    format='%(name)s - %(levelname)s - %(message)s'
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tabpfn import TabPFNClassifier
from sklearn.datasets import load_iris

print("\n" + "="*70)
print("Testing Safetensors Loading with Logging")
print("="*70 + "\n")

# Test 1: Explicit safetensors path
print("1. Loading explicit .safetensors file:")
print("-" * 70)
safetensors_path = (
    Path(__file__).parent / 
    "model_safetensors" / 
    "tabpfn-v2-classifier-finetuned-zk73skhh.safetensors"
)

clf1 = TabPFNClassifier(model_path=str(safetensors_path), device="cpu")
X, y = load_iris(return_X_y=True)
clf1.fit(X[:100], y[:100])
pred1 = clf1.predict(X[100:])
print(f"✅ Predictions made: {pred1[:5]}\n")

# Test 2: .ckpt path that should auto-detect safetensors
print("2. Loading .ckpt file (auto-detects if .safetensors exists in same dir):")
print("-" * 70)
print("   Note: model_checkpoint has only .ckpt, model_safetensors has both")
ckpt_path = (
    Path(__file__).parent / 
    "model_checkpoint" / 
    "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
)

clf2 = TabPFNClassifier(model_path=str(ckpt_path), device="cpu")
clf2.fit(X[:100], y[:100])
pred2 = clf2.predict(X[100:])
print(f"✅ Predictions made: {pred2[:5]}\n")

# Test 3: Regular .ckpt without safetensors version
print("3. Loading .ckpt file without safetensors version:")
print("-" * 70)
ckpt_only_path = (
    Path(__file__).parent / 
    "model_checkpoint" / 
    "tabpfn-v2-classifier.ckpt"
)

clf3 = TabPFNClassifier(model_path=str(ckpt_only_path), device="cpu")
clf3.fit(X[:100], y[:100])
pred3 = clf3.predict(X[100:])
print(f"✅ Predictions made: {pred3[:5]}\n")

print("="*70)
print("✅ All tests completed successfully!")
print("="*70)
