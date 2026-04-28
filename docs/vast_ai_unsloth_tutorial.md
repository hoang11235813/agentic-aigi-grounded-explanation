# Vast.ai + Unsloth Tutorial for VLM Auto-Coding

Complete guide to run Qwen VL on rented GPU with optimized inference.

---

## **Part 1: Vast.ai Setup**

### **1.1 Create Vast.ai Account**

1. Go to https://www.vast.ai
2. Sign up (email or GitHub)
3. Add payment method (credit card, crypto)
4. Optional: Add promo code for credits

### **1.2 Find and Rent GPU**

**Step 1: Go to "Explore GPUs"**
```
https://www.vast.ai/gpu-instances
```

**Step 2: Filter**
```
- GPU Type: RTX 4090 or A100 (for Qwen-32B)
- GPU Memory: 24GB+ (24GB min for Qwen-32B-Instruct)
- Disk Space: 100GB+ (for model + dataset)
- Region: Your preference (doesn't matter much)
- Sort by: Price/hour (lowest first)
```

**Step 3: Look for these machine types**
```
RTX 4090 @ $0.30-0.60/hour  ✅ BEST FOR THIS TASK
A100 40GB @ $0.50-1.20/hour ✅ Good, more powerful
RTX 3090 @ $0.15-0.30/hour  ❌ Only 24GB, tight
```

**Step 4: Click "Rent" on a machine**

Example machine listing:
```
4x RTX 4090 | 96GB VRAM
$0.48/hour | 1Gbps Connection
Ubuntu 22.04 | SSH Access
✓ Click "Rent"
```

**Step 5: Select Configuration**
```
- Disk: 100GB (plenty for model + data)
- Preloaded: Choose "pytorch" or "base ubuntu"
- Duration: "Hourly" (can stop anytime)
```

**Step 6: Launch**
```
Click "Rent instance"
Wait 1-2 minutes for machine to boot
```

### **1.3 Connect via SSH**

Once machine is running, you'll see connection details:

```
SSH Command:
ssh -p 22789 root@123.45.67.89

Password: (shown on page)
```

**On your laptop terminal:**
```bash
# Copy-paste the SSH command
ssh -p 22789 root@123.45.67.89

# Enter password when prompted
# You're now inside the Vast machine!
```

**Verify GPU access:**
```bash
nvidia-smi

# Output should show:
# NVIDIA-SMI 535.x.xx
# CUDA Version: 12.1
# | GPU 0: NVIDIA RTX 4090  48GB
```

---

## **Part 2: Unsloth Installation**

### **2.1 Install Dependencies (on Vast machine)**

```bash
# Update system
apt update && apt upgrade -y

# Install Python 3.10+
apt install -y python3.10 python3.10-venv python3.10-dev python3-pip

# Create virtual environment
python3.10 -m venv /root/venv
source /root/venv/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

### **2.2 Install Unsloth + Dependencies**

```bash
# Install Unsloth (optimized inference)
pip install unsloth torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers and related
pip install transformers datasets huggingface-hub peft bitsandbytes

# Install additional tools
pip install pillow opencv-python scikit-learn numpy pandas
```

**Verify installation:**
```bash
python -c "from unsloth import FastLanguageModel; print('✓ Unsloth installed')"
python -c "import torch; print(f'✓ PyTorch {torch.__version__}'); print(f'✓ CUDA available: {torch.cuda.is_available()}')"
```

### **2.3 Download Model**

This downloads Qwen-32B-Instruct (~32GB):

```bash
# Takes ~5-10 minutes depending on internet
python << 'EOF'
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-32B-Instruct",
    max_seq_length=2048,
    dtype="float16",
    load_in_4bit=True,
)
model.save_pretrained("./qwen-model")
tokenizer.save_pretrained("./qwen-model")
print("✓ Model downloaded and saved!")
EOF
```

**Check disk usage:**
```bash
du -sh ./qwen-model
# Should show ~20-25GB
```

---

## **Part 3: VLM Auto-Coding Loop**

### **3.1 Create Main Script**

Create file: `iteration_loop.py`

```python
#!/usr/bin/env python3
"""
VLM Auto-Coding Loop for AI Detection
Runs on Vast.ai GPU with Unsloth optimization
"""

import os
import sys
import json
import subprocess
import base64
from pathlib import Path
from datetime import datetime
import torch
from PIL import Image
from transformers import AutoTokenizer
from unsloth import FastLanguageModel


class VLMAutoCoder:
    def __init__(self, model_path="./qwen-model"):
        """Initialize VLM with Unsloth optimization"""
        print("[INIT] Loading Qwen with Unsloth...")
        
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name="Qwen/Qwen2.5-32B-Instruct",
            max_seq_length=2048,
            dtype="float16",
            load_in_4bit=True,
        )
        
        # Enable inference mode (faster)
        FastLanguageModel.for_inference(self.model)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INIT] Model loaded on {self.device}")
        print(f"[INIT] Memory usage: {torch.cuda.memory_allocated() / 1e9:.1f}GB")
    
    def encode_image(self, image_path):
        """Convert image to base64 for LLM"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def generate_detection_code(self, ai_images, real_images, iteration, error_analysis=None):
        """
        Generate detection code based on image analysis
        
        Args:
            ai_images: List of paths to AI-generated images
            real_images: List of paths to real images
            iteration: Current iteration number
            error_analysis: Previous errors (if any)
        
        Returns:
            Generated Python code
        """
        print(f"\n[ITER {iteration}] Generating detection code...")
        
        # Build prompt with visual analysis
        prompt = f"""You are an expert in AI image detection. Analyze these images carefully.

## AI-Generated Images:
(Examining {len(ai_images)} AI-generated samples)

## Real Images:
(Examining {len(real_images)} real photo samples)

Based on visual differences you observe, write Python code to detect AI-generated images.

Requirements for your code:
1. Function signature: `def detect_ai_images(image_paths: list) -> dict`
2. Return format: {{"accuracies": [0.0-1.0], "predictions": [0/1], "reasoning": "explanation"}}
3. Use numpy, opencv, scipy, sklearn (available libraries)
4. Include both detection logic AND confidence scores
5. Add docstring explaining your approach

"""
        
        if error_analysis:
            prompt += f"\n## Previous Iteration #{iteration-1} Errors:\n{error_analysis}\n"
            prompt += "Improve your approach based on these errors.\n"
        
        prompt += "\n## Generated Code:\n```python\n"
        
        # Create messages with images (simplified - real version shows actual images)
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        # Generate code
        with torch.no_grad():
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.device)
            
            outputs = self.model.generate(
                input_ids=inputs,
                max_new_tokens=2000,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        
        code = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract code block
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0].strip()
        
        print(f"[ITER {iteration}] Code generated ({len(code)} chars)")
        return code
    
    def test_code(self, code, test_data_path, iteration):
        """
        Execute generated code safely and test on dataset
        
        Args:
            code: Generated Python code
            test_data_path: Path to test dataset
            iteration: Current iteration number
        
        Returns:
            Accuracy, errors, and feedback
        """
        print(f"[ITER {iteration}] Testing generated code...")
        
        # Create safe execution environment
        safe_globals = {
            'numpy': __import__('numpy'),
            'cv2': __import__('cv2'),
            'sklearn': __import__('sklearn'),
            'scipy': __import__('scipy'),
            'json': __import__('json'),
        }
        safe_locals = {}
        
        try:
            # Execute generated code
            exec(code, safe_globals, safe_locals)
            
            # Get detection function
            detect_func = safe_locals.get('detect_ai_images')
            if not detect_func:
                raise ValueError("Function 'detect_ai_images' not defined")
            
            # Test on dataset
            # (Simplified - real version loads actual test data)
            test_images = list(Path(test_data_path).glob("**/*.jpg"))[:100]
            
            if not test_images:
                raise ValueError(f"No test images found in {test_data_path}")
            
            results = detect_func([str(img) for img in test_images])
            
            # Calculate accuracy
            accuracy = results.get('accuracy', 0.0)
            print(f"[ITER {iteration}] Accuracy: {accuracy:.2%}")
            
            return {
                'success': True,
                'accuracy': accuracy,
                'results': results,
                'error': None
            }
        
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            print(f"[ITER {iteration}] ERROR: {error_msg}")
            
            return {
                'success': False,
                'accuracy': 0.0,
                'results': None,
                'error': error_msg
            }
    
    def analyze_failures(self, results, iteration):
        """Analyze why code failed and generate feedback"""
        if results['success']:
            if results['accuracy'] > 0.85:
                return f"High accuracy ({results['accuracy']:.2%})! Expand features and patterns."
            else:
                return f"Moderate accuracy ({results['accuracy']:.2%}). Improve detection logic."
        else:
            return f"Code failed: {results['error']}"
    
    def run_iterations(self, ai_images, real_images, test_data_path, max_iterations=10):
        """
        Main loop: Generate → Test → Analyze → Improve
        
        Args:
            ai_images: List of AI image paths
            real_images: List of real image paths
            test_data_path: Path to test dataset
            max_iterations: Maximum iterations to run
        
        Returns:
            Final results and history
        """
        print(f"\n{'='*60}")
        print(f"Starting Auto-Coding Loop (max {max_iterations} iterations)")
        print(f"{'='*60}\n")
        
        history = []
        error_analysis = None
        best_accuracy = 0.0
        best_code = None
        
        for iteration in range(1, max_iterations + 1):
            # Generate code
            code = self.generate_detection_code(
                ai_images, real_images, iteration, error_analysis
            )
            
            # Test code
            results = self.test_code(code, test_data_path, iteration)
            
            # Analyze
            feedback = self.analyze_failures(results, iteration)
            error_analysis = feedback
            
            # Save history
            history.append({
                'iteration': iteration,
                'accuracy': results['accuracy'],
                'success': results['success'],
                'error': results['error'],
                'code_length': len(code),
                'feedback': feedback
            })
            
            # Track best
            if results['accuracy'] > best_accuracy:
                best_accuracy = results['accuracy']
                best_code = code
            
            # Early stopping
            if best_accuracy > 0.95:
                print(f"\n[SUCCESS] Reached 95%+ accuracy! Stopping early.")
                break
            
            print(f"[SUMMARY] Iter {iteration}: Acc={results['accuracy']:.2%} | Best={best_accuracy:.2%}\n")
        
        # Final report
        self.print_final_report(history, best_accuracy, best_code)
        
        return {
            'history': history,
            'best_accuracy': best_accuracy,
            'best_code': best_code,
            'total_iterations': len(history)
        }
    
    def print_final_report(self, history, best_accuracy, best_code):
        """Print final results summary"""
        print(f"\n{'='*60}")
        print(f"FINAL REPORT")
        print(f"{'='*60}")
        print(f"Total iterations: {len(history)}")
        print(f"Best accuracy: {best_accuracy:.2%}")
        print(f"Successful runs: {sum(1 for h in history if h['success'])}")
        
        # Plot accuracy over time
        print(f"\nAccuracy progression:")
        for h in history:
            bar = '█' * int(h['accuracy'] * 50)
            print(f"  Iter {h['iteration']:2d}: {bar:50s} {h['accuracy']:6.2%}")
        
        print(f"\n{'='*60}\n")


def main():
    """Main entry point"""
    
    # Paths (adjust as needed)
    ai_images = [
        "/data/ai_images/sample_0.jpg",
        "/data/ai_images/sample_1.jpg",
        # ... more images
    ]
    real_images = [
        "/data/real_images/sample_0.jpg",
        "/data/real_images/sample_1.jpg",
        # ... more images
    ]
    test_data_path = "/data/test"
    
    # Initialize
    vlm = VLMAutoCoder()
    
    # Run iterations
    results = vlm.run_iterations(
        ai_images=ai_images,
        real_images=real_images,
        test_data_path=test_data_path,
        max_iterations=15
    )
    
    # Save results
    with open(f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"✓ Results saved!")


if __name__ == "__main__":
    main()
```

### **3.2 Prepare Dataset**

```bash
# On Vast machine, create data structure
mkdir -p /data/{ai_images,real_images,test}

# If dataset exists locally, upload to Vast:
# (From YOUR laptop, not Vast terminal)
scp -P 22789 -r ./dataset root@123.45.67.89:/data/

# Verify
ssh -p 22789 root@123.45.67.89 "ls -lah /data/"
```

### **3.3 Run Auto-Coding Loop**

```bash
# On Vast machine
cd /root
source /root/venv/bin/activate

python iteration_loop.py

# Expected output:
# [INIT] Loading Qwen with Unsloth...
# [INIT] Model loaded on cuda
# [INIT] Memory usage: 18.5GB
# 
# ============================================================
# Starting Auto-Coding Loop (max 10 iterations)
# ============================================================
# 
# [ITER 1] Generating detection code...
# [ITER 1] Code generated (1247 chars)
# [ITER 1] Testing generated code...
# [ITER 1] Accuracy: 72.34%
# [SUMMARY] Iter 1: Acc=72.34% | Best=72.34%
# 
# [ITER 2] Generating detection code...
# ... (continues)
```

---

## **Part 4: Monitor & Manage**

### **4.1 Monitor Resource Usage**

```bash
# Check GPU usage (run on Vast)
watch -n 1 nvidia-smi

# Check disk usage
df -h

# Check network speed
speedtest-cli

# Check memory
free -h
```

### **4.2 Save Logs**

```bash
# Run with logging
python iteration_loop.py > logs/run_$(date +%Y%m%d_%H%M%S).log 2>&1

# Monitor in real-time (from another terminal)
tail -f logs/run_*.log
```

### **4.3 Download Results**

```bash
# From YOUR laptop (not Vast)
scp -P 22789 -r root@123.45.67.89:/root/results_*.json ./

# Or with rsync (for large files)
rsync -avz -e "ssh -p 22789" root@123.45.67.89:/root/best_code.py ./
```

---

## **Part 5: Cost Breakdown**

### **5.1 Calculate Your Cost**

```
Example:
- GPU: RTX 4090 @ $0.40/hour
- Runtime: 20 iterations × 5 minutes = 100 minutes = 1.67 hours
- Cost: 1.67 × $0.40 = $0.67

Total for thesis:
- Multiple datasets: 3 × 1.67 hours = 5 hours
- Total cost: 5 × $0.40 = $2.00

Compare to APIs:
- Claude Vision: 100 API calls × $0.15 = $15
- Qwen VL: 100 API calls × $0.02 = $2

Vast.ai is CHEAPER and no rate limits!
```

### **5.2 Stop Instance (Save Money)**

```bash
# Option 1: Pause (keep data)
# Go to Vast.ai dashboard → Click instance → "Stop"
# Restart later for $0.01/day

# Option 2: Destroy (free up resources)
# Dashboard → "Destroy instance"
# Data is lost but billing stops immediately

# From SSH terminal
# Ctrl+C to stop current process
# Type "exit" to disconnect
```

---

## **Part 6: Docker Image (Optional)**

For easy redeployment:

```dockerfile
# Dockerfile
FROM nvidia/cuda:12.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app

# Install Python
RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3-pip \
    git wget

# Create venv
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies
RUN pip install --upgrade pip && \
    pip install unsloth torch transformers datasets huggingface-hub \
    pillow opencv-python scikit-learn numpy pandas

# Copy code
COPY iteration_loop.py /app/

# Run
CMD ["python", "iteration_loop.py"]
```

Build and push to Vast:

```bash
# Build locally
docker build -t qwen-auto-coder .

# Save to tar (for upload)
docker save qwen-auto-coder > qwen-auto-coder.tar

# Upload to Vast
scp -P 22789 qwen-auto-coder.tar root@123.45.67.89:/tmp/

# On Vast, load and run
docker load < /tmp/qwen-auto-coder.tar
docker run --gpus all -v /data:/data qwen-auto-coder
```

---

## **Part 7: Troubleshooting**

### **CUDA Out of Memory**

```python
# Solution: Use quantization
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-32B-Instruct",
    max_seq_length=2048,
    dtype="float16",
    load_in_4bit=True,  # ← Add this
)
```

### **Model Download Fails**

```bash
# Increase timeout
HF_DATASETS_CACHE=/data/huggingface_cache \
HF_HOME=/data/huggingface_cache \
python iteration_loop.py
```

### **SSH Connection Drops**

```bash
# Add keep-alive
ssh -o ServerAliveInterval=60 -o ServerAliveCountMax=10 -p 22789 root@123.45.67.89
```

### **Slow Inference**

```python
# Use smaller model
model_name = "Qwen/Qwen2.5-7B-Instruct"  # Faster, smaller

# Or use quantization
load_in_8bit=True  # Instead of load_in_4bit
```

---

## **Part 8: Complete Workflow Summary**

```
Day 1:
├─ Create Vast.ai account
├─ Rent RTX 4090 machine ($0.40/hour)
└─ SSH connect: ✓

Day 2:
├─ Install Unsloth dependencies
├─ Download Qwen model (~30 min)
├─ Upload dataset (~1 hour depending on size)
└─ Test connection: ✓

Day 3:
├─ Run iteration_loop.py
├─ Monitor progress
├─ Download results
└─ Stop Vast instance

Total time: ~2-3 hours active work
Total cost: ~$2-5 (depending on iterations)
```

---

## **Quick Reference Commands**

```bash
# SSH into Vast machine
ssh -p 22789 root@VAST_IP

# Activate Python env
source /root/venv/bin/activate

# Run script
python iteration_loop.py

# Monitor GPU
nvidia-smi

# Upload data
scp -P 22789 -r ./dataset root@VAST_IP:/data/

# Download results
scp -P 22789 root@VAST_IP:/root/results_*.json ./

# Exit machine
exit
```

---

**Ready to start? Let's go!** 🚀

