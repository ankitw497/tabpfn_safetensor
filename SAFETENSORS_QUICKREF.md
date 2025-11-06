# Quick Reference: Using SafeTensors with TabPFN

## For End Users

### Do Nothing!
Your existing code works without any changes. The system automatically uses safetensors when available.

### Explicit SafeTensors Loading (Optional)
```python
from tabpfn import TabPFNClassifier

# Load directly from safetensors
clf = TabPFNClassifier(
    model_path="path/to/model.safetensors",
    device="cpu"  # or "cuda"
)

# Use as normal
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)
```

## For Developers

### File Structure Required
For each model, you need:
```
model-name.safetensors       # Model weights (tensors)
model-name_config.json       # Model configuration
```

The naming convention is important:
- Config filename MUST be: `{model_stem}_config.json`
- Example: `tabpfn-v2-classifier.safetensors` → `tabpfn-v2-classifier_config.json`

### Config JSON Structure
```json
{
  "max_num_classes": 10,
  "emsize": 128,
  "nlayers": 12,
  "nhead": 4,
  "max_num_features": 85,
  "num_buckets": 1000,
  ... (all model hyperparameters)
}
```

The config should NOT include:
- `state_dict` (weights are in .safetensors file)
- `architecture_name` (optional, defaults to "base")

### Directory Organization

**Option 1: Separate directories** (current setup)
```
project/
├── model_checkpoint/
│   └── model.ckpt
└── model_safetensors/
    ├── model.safetensors
    └── model_config.json
```

**Option 2: Same directory** (recommended for production)
```
project/
└── models/
    ├── model.ckpt              # Fallback
    ├── model.safetensors       # Preferred
    └── model_config.json       # Required for safetensors
```

### Auto-Detection Behavior

```python
# If you request model.ckpt:
clf = TabPFNClassifier(model_path="path/to/model.ckpt")

# The system checks:
# 1. Does path/to/model.safetensors exist?
# 2. Does path/to/model_config.json exist?
# 3. Is safetensors package installed?
# If YES to all → uses safetensors
# If NO to any → uses .ckpt file
```

## Converting Models

Use the provided notebook to convert .ckpt to safetensors:

```python
# See: checkpoint_converter.ipynb

from checkpoint_converter import CheckpointConverter

converter = CheckpointConverter(
    input_folder="model_checkpoint",
    output_folder="model_safetensors"
)
converter.convert_all_files()
```

## Testing Your Implementation

### Basic Test
```python
from tabpfn import TabPFNClassifier
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)

clf = TabPFNClassifier(
    model_path="path/to/your/model.safetensors"
)
clf.fit(X[:100], y[:100])
preds = clf.predict(X[100:])

print(f"✅ Predictions: {preds[:5]}")
```

### Verify Format Used
```python
import logging
logging.basicConfig(level=logging.INFO)

# Run your code - you'll see logs like:
# INFO - Loading model from safetensors format: ...
# INFO - Successfully loaded model from safetensors with 81 tensors
```

## Common Issues & Solutions

### Issue 1: "Config file not found"
**Error**: `FileNotFoundError: Config file not found: model_config.json`

**Solution**: Ensure config file follows naming convention:
```python
# If model is: tabpfn-v2-classifier.safetensors
# Config must be: tabpfn-v2-classifier_config.json
```

### Issue 2: "safetensors is not installed"
**Error**: `ImportError: safetensors is not installed`

**Solution**: Install safetensors:
```bash
pip install safetensors
```

### Issue 3: Model loads from .ckpt instead of .safetensors
**Reason**: Files not in same directory

**Solution**: Put both files in the same directory:
```bash
# Move safetensors files to same directory as .ckpt
cp model_safetensors/*.safetensors model_checkpoint/
cp model_safetensors/*_config.json model_checkpoint/
```

### Issue 4: "Architecture 'xyz' not found"
**Error**: `ValueError: Architecture 'xyz' not found in ARCHITECTURES registry`

**Solution**: Check config.json for `architecture_name` field. Should be "base" for TabPFN v2.

## Performance Tips

### Memory Optimization
SafeTensors can memory-map files for lower RAM usage:
```python
# Automatically handled by the implementation
# No special configuration needed
```

### Loading Speed
SafeTensors is typically faster for loading. If you have both formats:
```bash
# Keep both for flexibility
model.ckpt           # ~500 MB
model.safetensors    # ~450 MB (typically smaller)
model_config.json    # ~5 KB
```

## Production Deployment

### Recommended Setup
1. **Convert all models to safetensors**
2. **Keep .ckpt as fallback** (optional)
3. **Deploy both formats** to ensure compatibility

### Security Benefits
- No pickle vulnerabilities
- No arbitrary code execution
- Safe for untrusted model sources
- Validated format before loading

### Deployment Checklist
- [ ] Convert .ckpt to .safetensors
- [ ] Verify config.json exists and is valid
- [ ] Test loading with safetensors
- [ ] Test fallback to .ckpt works
- [ ] Update deployment documentation
- [ ] Add safetensors to requirements.txt

## API Reference

### New/Modified Functions

#### `load_model_from_safetensors()`
```python
def load_model_from_safetensors(
    *,
    safetensors_path: Path,
    config_path: Path,
    cache_trainset_representation: bool = True,
) -> tuple[Architecture, Loss, ArchitectureConfig]:
    """
    Loads model from safetensors format.
    
    Args:
        safetensors_path: Path to .safetensors file
        config_path: Path to config JSON file
        cache_trainset_representation: Whether to cache representations
        
    Returns:
        (model, criterion, config) tuple
    """
```

#### `load_model()` - Enhanced
```python
def load_model(
    *,
    path: Path,
    cache_trainset_representation: bool = True,
) -> tuple[Architecture, Loss, ArchitectureConfig]:
    """
    Loads model from .ckpt or .safetensors format.
    
    Auto-detects format and uses safetensors if available.
    
    Args:
        path: Path to checkpoint (.ckpt or .safetensors)
        cache_trainset_representation: Whether to cache representations
        
    Returns:
        (model, criterion, config) tuple
    """
```

## Environment Variables

No new environment variables required. All configuration is automatic.

## Logging

Set log level to see loading details:
```python
import logging
logging.getLogger('tabpfn.model_loading').setLevel(logging.INFO)
```

Log messages include:
- Which format is being used (safetensors vs checkpoint)
- File paths being loaded
- Number of tensors loaded
- Any fallback behavior

## FAQs

**Q: Do I need to change my code?**
A: No, existing code works without changes.

**Q: What if safetensors isn't installed?**
A: Code automatically falls back to .ckpt loading.

**Q: Can I force .ckpt loading?**
A: Yes, uninstall safetensors or ensure no .safetensors file exists.

**Q: Which format should I use in production?**
A: SafeTensors is recommended for security and performance.

**Q: Are predictions identical between formats?**
A: Yes, both formats produce identical results.

**Q: How do I verify which format is being used?**
A: Enable INFO logging to see load messages.

## Support

For issues or questions:
1. Check logs with `logging.basicConfig(level=logging.INFO)`
2. Verify file naming conventions
3. Run test suite: `python test_safetensors_loading.py`
4. Review `SAFETENSORS_IMPLEMENTATION.md` for details

## Version Information

- **TabPFN Version**: 2.x
- **SafeTensors Version**: ≥0.4.0
- **Python Version**: ≥3.8
- **Implementation Date**: 2025-01-04
