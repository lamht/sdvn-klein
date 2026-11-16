
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/content/SDVN-training-colab-flux/ai-toolkit"

echo "========================================"
echo " AI Toolkit - Disable Torch Compile"
echo "========================================"

cd "$ROOT"

# --------------------------------------------------
# 1. Backup
# --------------------------------------------------

BACKUP="$ROOT/.backup_before_disable_compile_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP"

FILES=(
    "jobs/process/BaseSDTrainProcess.py"
    "toolkit/config_modules.py"
    "toolkit/memory_management/manager_modules.py"
)

for FILE in "${FILES[@]}"; do
    if [[ -f "$ROOT/$FILE" ]]; then
        mkdir -p "$BACKUP/$(dirname "$FILE")"
        cp -a "$ROOT/$FILE" "$BACKUP/$FILE"
    fi
done

echo "[OK] Backup: $BACKUP"

# --------------------------------------------------
# 2. Disable compile in YAML configs
# --------------------------------------------------

while IFS= read -r -d '' CFG; do
    echo "[INFO] Patching: $CFG"

    sed -i -E \
        's/^([[:space:]]*compile:[[:space:]]*)true/\1false/I' \
        "$CFG"

    sed -i -E \
        's/^([[:space:]]*block_compile:[[:space:]]*)true/\1false/I' \
        "$CFG"

done < <(
    find "$ROOT/output" -type f \
        \( -name 'config.yaml' -o -name 'config.yml' \) \
        -print0 2>/dev/null || true
)

# --------------------------------------------------
# 3. Patch BaseSDTrainProcess.py
# --------------------------------------------------

python3 - <<'PY'
from pathlib import Path

f = Path("jobs/process/BaseSDTrainProcess.py")

if not f.exists():
    print("[WARN] BaseSDTrainProcess.py not found")
else:
    text = f.read_text()
    old = text

    # Replace whole model compilation with eager execution.
    text = text.replace(
        "self.sd.unet = torch.compile(",
        "self.sd.unet = torch._dynamo.disable("
    )

    # Replace block compilation with eager execution.
    text = text.replace(
        "block_list[i] = torch.compile(",
        "block_list[i] = torch._dynamo.disable("
    )

    if text != old:
        f.write_text(text)
        print("[OK] BaseSDTrainProcess.py patched")
    else:
        print("[INFO] No matching compile calls found")
PY

# --------------------------------------------------
# 4. Patch CPU offload Linear
# --------------------------------------------------

python3 - <<'PY'
from pathlib import Path

f = Path("toolkit/memory_management/manager_modules.py")

if not f.exists():
    raise FileNotFoundError(f)

text = f.read_text()

old = '''        def _mm_forward(x, *args, **kwargs):
            # ensure we only use expected signature (Linear: x)
'''

new = '''        @torch.compiler.disable
        def _mm_forward(x, *args, **kwargs):
            # ensure we only use expected signature (Linear: x)
'''

if old in text:
    text = text.replace(old, new, 1)
    f.write_text(text)
    print("[OK] CPU offload _mm_forward excluded from Dynamo")
elif new in text:
    print("[INFO] CPU offload patch already applied")
else:
    raise RuntimeError("Cannot locate _mm_forward. No changes made.")
PY

# --------------------------------------------------
# 5. Validate Python syntax
# --------------------------------------------------

echo "[INFO] Checking Python syntax..."

python3 - <<'PY'
import py_compile

files = [
    "jobs/process/BaseSDTrainProcess.py",
    "toolkit/config_modules.py",
    "toolkit/memory_management/manager_modules.py",
]

for file in files:
    try:
        py_compile.compile(file, doraise=True)
        print("[OK]", file)
    except Exception as e:
        raise SystemExit(f"[ERROR] {file}: {e}")
PY

# --------------------------------------------------
# 6. Runtime environment
# --------------------------------------------------

export TORCHDYNAMO_SUPPRESS_ERRORS=1

# Do not disable gradient checkpointing.
# Do not disable CUDA.
# Do not disable CPU offload.

# --------------------------------------------------
# 7. Verify
# --------------------------------------------------

echo
echo "========================================"
echo " REMAINING COMPILE CALLS"
echo "========================================"

grep -RniE 'torch\.compile[[:space:]]*\(' \
    "$ROOT" \
    --include='*.py' \
    --exclude-dir=ui \
    --exclude-dir=node_modules \
    --exclude-dir=.git \
    --exclude-dir=.backup_before_disable_compile* \
    2>/dev/null || true

echo
echo "========================================"
echo " PATCH STATUS"
echo "========================================"

grep -n -A3 'def _mm_forward' \
    "$ROOT/toolkit/memory_management/manager_modules.py"

echo
echo "[OK] Patch completed."
echo "[INFO] Gradient checkpointing: preserved"
echo "[INFO] CPU offload: preserved"
echo "[INFO] CUDA: preserved"
echo "[INFO] Backup: $BACKUP"
echo
echo "IMPORTANT: Restart training process."
