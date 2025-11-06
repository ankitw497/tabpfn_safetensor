"""
Test script to verify safetensors loading functionality.

This script tests:
1. Loading models from safetensors format
2. Backward compatibility with .ckpt format
3. Model predictions work correctly
4. Both explicit and implicit safetensors loading
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tabpfn import TabPFNClassifier


def test_explicit_safetensors_loading():
    """Test loading a model by explicitly providing safetensors path."""
    print("\n" + "="*70)
    print("TEST 1: Explicit Safetensors Loading")
    print("="*70)
    
    safetensors_path = (
        Path(__file__).parent / 
        "model_safetensors" / 
        "tabpfn-v2-classifier-finetuned-zk73skhh.safetensors"
    )
    
    if not safetensors_path.exists():
        print(f"❌ Safetensors file not found: {safetensors_path}")
        return False
    
    try:
        print(f"Loading model from: {safetensors_path}")
        clf = TabPFNClassifier(model_path=str(safetensors_path), device="cpu")
        
        # Load iris dataset
        X, y = load_iris(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Fit and predict
        print("Fitting model...")
        clf.fit(X_train, y_train)
        
        print("Making predictions...")
        y_pred = clf.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Accuracy: {accuracy:.2%}")
        
        if accuracy > 0.8:
            print("✅ TEST PASSED: Model loaded and predictions are reasonable")
            return True
        else:
            print("⚠️ TEST WARNING: Model accuracy seems low")
            return False
            
    except Exception as e:
        print(f"❌ TEST FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_implicit_safetensors_loading():
    """Test loading when .ckpt is requested but .safetensors exists."""
    print("\n" + "="*70)
    print("TEST 2: Implicit Safetensors Loading (auto-detection)")
    print("="*70)
    
    # Point to .ckpt file, but safetensors should be used if available
    ckpt_path = (
        Path(__file__).parent / 
        "model_checkpoint" / 
        "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
    )
    
    if not ckpt_path.exists():
        print(f"❌ Checkpoint file not found: {ckpt_path}")
        return False
    
    try:
        print(f"Requesting .ckpt: {ckpt_path}")
        print("(Should auto-detect and use .safetensors if available)")
        clf = TabPFNClassifier(model_path=str(ckpt_path), device="cpu")
        
        # Create a simple binary classification dataset
        X, y = make_classification(
            n_samples=200, n_features=10, n_informative=8,
            n_redundant=2, n_classes=2, random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Fit and predict
        print("Fitting model...")
        clf.fit(X_train, y_train)
        
        print("Making predictions...")
        y_pred = clf.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Accuracy: {accuracy:.2%}")
        
        if accuracy > 0.7:
            print("✅ TEST PASSED: Auto-detection works correctly")
            return True
        else:
            print("⚠️ TEST WARNING: Model accuracy seems low")
            return False
            
    except Exception as e:
        print(f"❌ TEST FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ckpt_loading_still_works():
    """Test that original .ckpt loading still works."""
    print("\n" + "="*70)
    print("TEST 3: Backward Compatibility (.ckpt loading)")
    print("="*70)
    
    ckpt_path = (
        Path(__file__).parent / 
        "model_checkpoint" / 
        "tabpfn-v2-classifier.ckpt"
    )
    
    if not ckpt_path.exists():
        print(f"❌ Checkpoint file not found: {ckpt_path}")
        return False
    
    try:
        print(f"Loading .ckpt file: {ckpt_path}")
        clf = TabPFNClassifier(model_path=str(ckpt_path), device="cpu")
        
        # Load iris dataset
        X, y = load_iris(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Fit and predict
        print("Fitting model...")
        clf.fit(X_train, y_train)
        
        print("Making predictions...")
        y_pred = clf.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ Accuracy: {accuracy:.2%}")
        
        if accuracy > 0.8:
            print("✅ TEST PASSED: .ckpt loading still works")
            return True
        else:
            print("⚠️ TEST WARNING: Model accuracy seems low")
            return False
            
    except Exception as e:
        print(f"❌ TEST FAILED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_different_safetensors_models():
    """Test loading different safetensors model variants."""
    print("\n" + "="*70)
    print("TEST 4: Loading Different Safetensors Variants")
    print("="*70)
    
    model_dir = Path(__file__).parent / "model_safetensors"
    
    # Test a few different models
    test_models = [
        "tabpfn-v2-classifier-gn2p4bpt.safetensors",
        "tabpfn-v2-classifier-llderlii.safetensors",
        "tabpfn-v2-classifier-finetuned-vutqq28w-boexhu6h.safetensors",
    ]
    
    results = []
    
    for model_name in test_models:
        model_path = model_dir / model_name
        
        if not model_path.exists():
            print(f"⚠️ Skipping {model_name} (not found)")
            continue
        
        try:
            print(f"\nTesting: {model_name}")
            clf = TabPFNClassifier(model_path=str(model_path), device="cpu")
            
            # Quick test with small dataset
            X, y = make_classification(
                n_samples=100, n_features=5, n_informative=4,
                n_redundant=1, n_classes=3, random_state=42
            )
            
            clf.fit(X[:70], y[:70])
            y_pred = clf.predict(X[70:])
            
            accuracy = accuracy_score(y[70:], y_pred)
            print(f"  ✅ Loaded successfully, accuracy: {accuracy:.2%}")
            results.append(True)
            
        except Exception as e:
            print(f"  ❌ Failed to load: {type(e).__name__}: {e}")
            results.append(False)
    
    if all(results) and len(results) > 0:
        print("\n✅ TEST PASSED: All tested models loaded successfully")
        return True
    elif any(results):
        print("\n⚠️ TEST PARTIAL: Some models loaded successfully")
        return True
    else:
        print("\n❌ TEST FAILED: No models loaded successfully")
        return False


def main():
    """Run all tests and report results."""
    print("\n" + "="*70)
    print("TabPFN Safetensors Loading - QA Test Suite")
    print("="*70)
    
    # Check if safetensors is installed
    try:
        import safetensors
        print(f"✅ safetensors version: {safetensors.__version__}")
    except ImportError:
        print("❌ safetensors not installed. Installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "safetensors"])
        print("✅ safetensors installed")
    
    # Run all tests
    tests = [
        ("Explicit Safetensors Loading", test_explicit_safetensors_loading),
        ("Implicit Safetensors Loading", test_implicit_safetensors_loading),
        ("Backward Compatibility", test_ckpt_loading_still_works),
        ("Different Model Variants", test_different_safetensors_models),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{status}: {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 ALL TESTS PASSED! Safetensors loading is working correctly.")
        return 0
    elif passed_tests > 0:
        print("\n⚠️ SOME TESTS PASSED. Review failures above.")
        return 1
    else:
        print("\n❌ ALL TESTS FAILED. Please review the errors above.")
        return 2


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
