## 使用text-generation-webui进行推理

用于运行大模型(如LLaMA, lama.cpp等)的gradio web UI。

### Step 1: 安装text-generation-webui
text-generation-webui目前支持Windows/Linux/macOS/WSL系统，请参考[webui installation](https://github.com/oobabooga/text-generation-webui?tab=readme-ov-file#how-to-install)

### Step 2: 准备模型权重
text-generation-webui目前支持**huggingface**、**gguf**等格式的模型。
#### huggingface格式

将下载后的chinese-alpaca-2完整版权重([下载地址](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2#%E5%AE%8C%E6%95%B4%E6%A8%A1%E5%9E%8B%E4%B8%8B%E8%BD%BD))或者之前已执行了`merge_llama2_with_chinese_lora_low_mem.py`脚本将LoRA([下载地址](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2#lora%E6%A8%A1%E5%9E%8B%E4%B8%8B%E8%BD%BD))与原版Llama-2([下载地址](https://huggingface.co/meta-llama/Llama-2-7b-hf))合并后的完整版权重放到text-generation-webui models文件夹下，目录文件如下所示
```
text-generation-webui
├── models
│   ├── chinese-alpaca-2-7b
│   │   ├── config.json
│   │   ├── generation_config.json
│   │   ├── pytorch_model-00001-of-00002.bin
│   │   ├── pytorch_model-00002-of-00002.bin
│   │   ├── pytorch_model.bin.index.json
│   │   ├── special_tokens_map.json
│   │   ├── tokenizer_config.json
│   │   └── tokenizer.model
```
#### gguf格式
如果是gguf格式，可作为一个单独的文件直接放在模型中。相应权重可从[完整模型下载 GGUF](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2?tab=readme-ov-file#完整模型下载)下载，然后重命名，文件目录如下
```
text-generation-webui
└── models
    └── chinese-alpaca-2-7b-q4_k-im.gguf
```
### Step 3: 加载模型并启动webui

运行以下命令：
```bash
python server.py
```

打开的网页在`model`中选择你要聊天的模型，webui会按照模型格式选择对应的加载方式。然后依次选择`Parameters`-> `Instruction template`，在`Instruction template`中下拉选择`Llama-v2`，并将Context输入框中的`Answer the questions.`提示语替换为`You are a helpful assistant. 你是一个乐于助人的助手。`，最后回到`chat`界面中并输入你的指令，即可与chinese-alpaca-2对话了。

更详细的官方说明请参考[webui using docs](https://github.com/oobabooga/text-generation-webui/wiki)。如果遇到安装或者运行问题还请到原repo下提问，该流程已在[commit-id 837bd88](https://github.com/oobabooga/text-generation-webui/commit/837bd888e4cf239094d9b1cabcc342266fee11c0)下跑通。
