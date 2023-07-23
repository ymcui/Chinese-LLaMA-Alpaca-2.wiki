## 使用llama.cpp量化部署

以[llama.cpp工具](https://github.com/ggerganov/llama.cpp)为例，介绍模型量化并在本地部署的详细步骤。Windows则可能需要cmake等编译工具的安装。**本地快速部署体验推荐使用经过指令精调的Alpaca-2模型，有条件的推荐使用6-bit或者8-bit模型，效果更佳。** 下面以中文Alpaca-2-7B模型为例介绍，运行前请确保：

1. 系统应有`make`（MacOS/Linux自带）或`cmake`（Windows需自行安装）编译工具
2. 建议使用Python 3.10以上编译和运行该工具


### Step 1: 克隆和编译llama.cpp

1. （可选）如果已下载旧版仓库，建议`git pull`拉取最新代码，并执行`make clean`进行清理
1. 拉取最新版llama.cpp仓库代码

```bash
git clone https://github.com/ggerganov/llama.cpp
```

2. 对llama.cpp项目进行编译，生成`./main`（用于推理）和`./quantize`（用于量化）二进制文件。

```bash
make
```

- Windows/Linux用户：**推荐与[BLAS（或cuBLAS如果有GPU）一起编译](https://github.com/ggerganov/llama.cpp#blas-build)**，可以提高prompt处理速度，参考：[llama.cpp#blas-build](https://github.com/ggerganov/llama.cpp#blas-build)

- macOS用户：无需额外操作，llama.cpp已对ARM NEON做优化，并且已自动启用BLAS。
  - **M系列芯片推荐**：使用Metal启用GPU推理，显著提升速度。只需将编译命令改为：`LLAMA_METAL=1 make`，参考[llama.cpp#metal-build](https://github.com/ggerganov/llama.cpp#metal-build)


###  Step 2: 生成量化版本模型

检查模型合并阶段的输出目录（注意需要选择生成`.pth`格式模型），要包含以下三个文件：

```
llama.cpp/zh-models/7B/
   - consolidated.00.pth
   - params.json
   - tokenizer.model
```

将上述`.pth`模型权重转换为GGML的FP16格式，生成文件路径为`zh-models/7B/ggml-model-f16.bin`。进一步对FP16模型进行4-bit量化，生成量化模型文件路径为`zh-models/7B/ggml-model-q4_0.bin`。不同量化方法的性能对比见本Wiki最后部分。

```bash
$ python convert.py zh-models/7B/
$ ./quantize ./zh-models/7B/ggml-model-f16.bin ./zh-models/7B/ggml-model-q4_0.bin q4_0
```

### Step 3: 加载并启动模型

运行`./main`二进制文件，`-m`命令指定GGML格式模型。以下是命令示例（并非最优参数）。

```bash
./main -m zh-models/7B/ggml-model-q4_0.bin --color -f prompts/alpaca-2.txt -ins -c 4096 --temp 0.2 -n 256 --repeat_penalty 1.1
```
- GPU推理：通过Metal编译则只需指定`-ngl 1`；cuBLAS编译需要指定offload层数，例如`-ngl 40`表示offload 40层模型参数到GPU

在提示符 `>` 之后输入你的prompt，`cmd/ctrl+c`中断输出，多行信息以`\`作为行尾。如需查看帮助和参数说明，请执行`./main -h`命令。下面介绍一些常用的参数：

```
-c 控制上下文的长度，值越大越能参考更长的对话历史（默认：512）
-ins 启动类ChatGPT对话交流的instruction运行模式
-f 指定prompt模板，alpaca模型请加载prompts/alpaca.txt
-n 控制回复生成的最大长度（默认：128）
-b 控制batch size（默认：512），可适当增加
-t 控制线程数量（默认：8），可适当增加
--repeat_penalty 控制生成回复中对重复文本的惩罚力度
--temp 温度系数，值越低回复的随机性越小，反之越大
--top_p, top_k 控制解码采样的相关参数
```

更详细的官方说明请参考：[https://github.com/ggerganov/llama.cpp/tree/master/examples/main](https://github.com/ggerganov/llama.cpp/tree/master/examples/main)


### 关于量化方法选择及推理速度

下表给出了不同量化方法的相关统计数据供参考。推理模型为中文Alpaca-2-7B，测试设备为M1 Max芯片（8x性能核心，2x能效核心），分别汇报CPU速度（8线程）和GPU速度，单位为ms/tok。速度方面报告的是`eval time`，即模型回复生成的速度。更多关于量化参数的介绍可参考[llama.cpp量化统计表](https://github.com/ggerganov/llama.cpp#quantization)。

相关结论：

- 默认的量化方法为q4_0，虽然速度最快但损失也较大
- 线程数`-t`与物理核心数一致时速度最快，超过之后速度反而变慢（M1 Max上从8改到10之后耗时变为3倍）
- 机器资源够用且对速度要求不是那么苛刻的情况下可以使用q8_0或Q6_K，非常接近F16模型的效果

#### Alpaca-2-7B

|           |  F16 | Q2_K | Q3_K_S | Q3_K_M<br/>(Q3_K) | Q3_K_L | Q4_0 | Q4_1 | Q4_K_S | Q4_K_M<br/>(Q4_K) | Q5_0 | Q5_1 | Q5_K_S | Q5_K_M<br/>(Q5_K) | Q6_K | Q8_0 |
| --------- | ---: | ---: | -----: | ----------------: | -----: | ---: | ---: | -----: | ----------------: | ---: | ---: | -----: | ----------------: | ---: | ---: |
| PPL       |      |      |        |                   |        |      |      |        |                   |      |      |        |                   |      |      |
| Size      |      |      |        |                   |        |      |      |        |                   |      |      |        |                   |      |      |
| CPU Speed |      |      |        |                   |        |      |      |        |                   |      |      |        |                   |      |      |
| GPU Speed |      |      |        |                   |        |      |      |        |                   |      |      |        |                   |      |      |

