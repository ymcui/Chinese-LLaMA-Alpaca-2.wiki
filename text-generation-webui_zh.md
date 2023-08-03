## 使用text-generation-webui进行推理

用于运行大模型(如LLaMA, lama.cpp等)的gradio web UI。

### Step 1: 安装text-generation-webui
text-generation-webui目前支持Windows/Linux/macOS/WSL系统，请参考[webui installation](https://github.com/oobabooga/text-generation-webui#installation)选择适合自身环境的安装方式

### Step 2: 准备模型权重
将下载后的chinese-alpaca-2完整版权重([下载地址](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2#%E5%AE%8C%E6%95%B4%E6%A8%A1%E5%9E%8B%E4%B8%8B%E8%BD%BD))或者之前已执行了`merge_llama2_with_chinese_lora_low_mem.py`脚本将LoRA([下载地址](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2#lora%E6%A8%A1%E5%9E%8B%E4%B8%8B%E8%BD%BD))与原版Llama-2([下载地址](https://huggingface.co/meta-llama/Llama-2-7b-hf))合并后的完整版权重放到text-generation-webui models文件夹下，目录文件如下所示
```bash
>>> ls models/chinese-alpaca-2-7b
config.json
generation_config.json
pytorch_model-00001-of-00002.bin
pytorch_model-00002-of-00002.bin
pytorch_model.bin.index.json
special_tokens_map.json
tokenizer_config.json
tokenizer.json
tokenizer.model
```
### Step 3: 加载模型并启动webui
运行以下命令：
```bash
python server.py --model chinese-alpaca-2-7b --chat
```
在打开的网页中，依次选择`Chat setting`-> `Instruction template`，在`Instruction template`中下拉选择`Llama-v2`，并将Context输入框中的`Answer the questions.`提示语替换为`You are a helpful assistant. 你是一个乐于助人的助手。`，最后回到Text generation界面，在`input`输入框中输入你的指令，即可与chinese-alpaca-2对话了。

更详细的官方说明请参考[webui using docs](https://github.com/oobabooga/text-generation-webui/tree/main/docs)。如果遇到安装或者运行问题还请到原repo下提问，该流程已在[commit-id 32a2bbe](https://github.com/oobabooga/text-generation-webui/commit/32a2bbee4ae9e9bcf26c6b10d0386168a42d9f14)下跑通。
