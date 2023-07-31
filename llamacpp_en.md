## Deploy and Quantize Models Using llama.cpp

This wiki will walk you through the detailed steps of model quantization and local deployment using the [llama.cpp tool](https://github.com/ggerganov/llama.cpp). Windows users may need to install a compiler such as cmake. **For quick local deployment, it is recommended to use the instruction-fine-tuned Alpaca-2 model. If possible, use the 6-bit or 8-bit models for better results.** The following instructions use the Chinese Alpaca-2-7B model as an example. Before running, ensure that:

1. Your system has the `make` (built-in for MacOS/Linux) or `cmake` (needs to be installed on Windows) compiler tool
2. It is recommended to use Python 3.10 or above to compile and run this tool

### Step 1: Clone and Compile llama.cpp

1. (Optional) If you have downloaded an old repository, it is recommended to pull the latest code with `git pull` and clean it with `make clean`
2. Pull the latest code from the llama.cpp repository

```bash
$ git clone https://github.com/ggerganov/llama.cpp
```

3. Compile the llama.cpp project to generate the `./main` (for inference) and `./quantize` (for quantization) binary files.

```bash
$ make
```

- **Windows/Linux users**: It is recommended to compile with [BLAS (or cuBLAS if you have a GPU)](https://github.com/ggerganov/llama.cpp#blas-build) to speed up prompt processing. See [llama.cpp#blas-build](https://github.com/ggerganov/llama.cpp#blas-build) for reference.

- **macOS users**: No additional steps required. llama.cpp is optimized for ARM NEON and has BLAS enabled by default. For M-series chips, it is recommended to use Metal for GPU inference to significantly improve speed. To do this, change the compilation command to `LLAMA_METAL=1 make`. See [llama.cpp#metal-build](https://github.com/ggerganov/llama.cpp#metal-build) for reference.

### Step 2: Generate a Quantized Version of the Model

Convert the full model weights (either `.pth` format or huggingface `.bin` format) to GGML's FP16 format, generating a file at `zh-models/7B/ggml-model-f16.bin`. Further quantize the FP16 model to a 4-bit model, generating a quantized model file at `zh-models/7B/ggml-model-q4_0.bin`. The performance comparison of different quantization methods can be found at the end of this wiki.

```bash
$ python convert.py zh-models/7B/
$ ./quantize ./zh-models/7B/ggml-model-f16.bin ./zh-models/7B/ggml-model-q4_0.bin q4_0
```

### Step 3: Load and Start the Model

Since the Alpaca-2 launched by this project uses the instruction template of Llama-2-chat, please first copy `scripts/llama-cpp/chat.sh` of this project to the root directory of llama.cpp. The content of the `chat.sh` file is as follows, and the chat template and some default parameters are nested inside, which can be modified according to the actual situation.

- GPU Inference: If compiled with Metal, just specify `-ngl 1`; if compiled with cuBLAS, specify the offload layers, e.g., `-ngl 40` means offloading 40 layers of model parameters to GPU

```bash
#!/bin/bash

# temporary script to chat with Chinese Alpaca-2 model
# usage: ./chat.sh alpaca2-ggml-model-path your-first-instruction

SYSTEM='You are a helpful assistant. 你是一个乐于助人的助手。'
FIRST_INSTRUCTION=$2

./main -m $1 \
--color -i -c 4096 -t 8 --temp 0.5 --top_k 40 --top_p 0.9 --repeat_penalty 1.1 -eps 1e-5 \
--in-prefix-bos --in-prefix ' [INST] ' --in-suffix ' [/INST]' -p \
"[INST] <<SYS>>
$SYSTEM
<</SYS>>

$FIRST_INSTRUCTION [/INST]"
```

Start chatting with the following command.

```bash
$ chmod +x chat.sh
$ ./chat.sh zh-models/7B/ggml-model-q4_0.bin '请列举5条文明乘车的建议'
```

After the `>` prompt, enter your prompt. Use `cmd/ctrl+c` to interrupt output, and use `\` at the end of the line for multiline input. For help and parameter descriptions, execute the `./main -h` command. Here are some common parameters:

```
-c Controls the length of the context. The larger the value, the longer the conversation history it can refer to (default: 512)
-ins Enables the instruction mode for ChatGPT-like conversation
-f Specifies the prompt template. For the alpaca model, load prompts/alpaca.txt
-n Controls the maximum length of the reply generated (default: 128)
-b Controls the batch size (default: 512), can be slightly increased
-t Controls the number of threads (default: 8), can be slightly increased
--repeat_penalty Controls the severity of the penalty for repeated text in the generated reply
--temp Temperature coefficient. The lower the value, the less randomness in the reply, and vice versa
--top_p, --top_k Control the parameters related to decoding sampling
```

For a more detailed official description, please refer to: [https://github.com/ggerganov/llama.cpp/tree/master/examples/main](https://github.com/ggerganov/llama.cpp/tree/master/examples/main)

### Quantization Method and Inference Speed

The table below provides related statistics for different quantization methods for reference. The inference model is the Chinese-LLaMA-2-7B, and the test device is the M1 Max chip (8 performance cores, 2 efficiency cores). It reports both CPU speed (8 threads) and GPU speed, in units of ms/tok. The reported speed is the `eval time`, i.e., the speed at which the model generates responses. For more information about quantization parameters, please refer to the [llama.cpp quantization table](https://github.com/ggerganov/llama.cpp#quantization).

Key findings:

- The default quantization method is q4_0, which is the fastest but has the greatest loss
- The speed is highest when the number of threads `-t` is equal to the number of physical cores. Exceeding this slows down the speed (on M1 Max, changing from 8 to 10 makes it three times slower)
- If your machine resources are sufficient and you do not have a stringent speed requirement, you can use q8_0 or Q6_K, which are very close to the performance of the F16 model

#### Chinese-LLaMA-2-7B

|           |    F16 |  Q4_0 |  Q4_1 |  Q4_K |  Q5_0 |  Q5_1 |  Q5_K |  Q6_K |  Q8_0 |
| --------- | -----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| PPL       |  8.640 | 8.987 | 9.175 | 8.836 | 8.730 | 8.776 | 8.707 | 8.671 | 8.640 |
| Size      | 12.91G | 3.69G | 4.08G | 3.92G | 4.47G | 4.86G | 4.59G | 5.30G | 6.81G |
| CPU Speed |    117 |    39 |    44 |    43 |    48 |    51 |    50 |    54 |    65 |
| GPU Speed |     53 |    17 |    18 |    20 |     x |     x |    25 |    26 |     x |

