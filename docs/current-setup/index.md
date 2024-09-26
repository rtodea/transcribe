# Installation

## System wide

1. CUDA
2. Python 3.11
3. `ffmpeg`

### CUDA

#### Identify if your laptop is supported

For example, if your graphics card is NVIDIA RTX 4000.

According to [CUDA GPUs](https://developer.nvidia.com/cuda-gpus#compute):

![alt text](img/nvidia-gpus.png)

it is supported.

#### Install the CUDA Toolkit?

1. Go to [CUDA Downloads page](https://developer.nvidia.com/cuda-downloads)
2. Pick the correct system configuration: Windows, `x86_64`, `11`, `exe(local)`
3. Wait for the download to finish (3 GiB)
4. Run `cuda_12.6.1_560.94_windows.exe`

### Python 3.11

According to [PyTorch: _Get Started_](https://pytorch.org/get-started/locally/)

![alt text](img/warning-python-311-supported-only.png)

### `ffmpeg`

On Windows, in an Administrator terminal:

```ps
winget install ffmpeg
```

## Pyton Setup

### Creating a `venv` inside `.venv`

![Add Virtual Env](img/add-python-interpreter.png)

### Installing `torch` inside `.venv`

1. Open terminal from PyCharm 
2. Make sure this terminal is inside `.venv` by checking `(.venv) ` at the beginning of the line
3. Run command
    ```bash
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 
    ```
4. Wait for the download to finish (2.5 GiB takes a while depending on your speed)
5. Install all the other dependencies:
   ```bash
   pip install -r requirements.txt
   ```
