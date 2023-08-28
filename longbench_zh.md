## LongBench推理脚本

[LongBench](https://github.com/THUDM/LongBench/)是一个多任务、中英双语、针对大语言模型**长文本理解能力**的评测基准，由六大类、二十个不同的任务组成，覆盖了多个长文本应用场景。本项目在LongBench上测试了相关模型效果。

接下来将介绍LongBench数据集的预测方法。

### 环境与数据准备

#### 环境配置

按照官方的`requirements.txt`配置环境。相关文件已被复制到本项目的`scripts/longbench`目录下：

```bash
pip install -r scripts/longbench/requirements.txt
```

#### 数据准备

在python中执行如下命令下载数据集并存放于`data_path`目录：

```python
data_path="path/to/longbench_data"
from datasets import load_dataset
import os
datasets = ["hotpotqa", "2wikimqa", "musique", "dureader", "narrativeqa", "qasper", "multifieldqa_en", \
    "multifieldqa_zh", "gov_report", "qmsum", "vcsum", "trec", "nq", "triviaqa", "lsht", "passage_count", \
    "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]

for dataset in datasets:
    data = load_dataset('THUDM/LongBench', dataset)
    data.save_to_disk(os.path.join(data_path, dataset))
```


### 运行预测脚本

运行以下脚本进行推理：
```bash
model_path=path/to/chinese_llama2_or_alpaca2
data_path=path/to/longbench_data
output_path=path/to/output_dir
data_class=zh
gpus=0
max_length=15872

cd scripts/longbench
python pred_llama2.py \
    --model_path ${model_path} \
    --data_path ${data_path} \
    --predict_on ${data_class} \
    --output_dir ${output_dir} \
    --max_length ${max_length} \
    --gpus ${gpus} \
    --alpha auto
```

#### 参数说明

* `model_path`：待评测模型所在目录（**完整**的Chinese-LLaMA-2或Chinese-Alpaca-2模型，非LoRA）
* `data_path`：LongBench数据目录
* `predict_on`: 指定待预测的任务，可以为`en`，`zh`，`code`，或它们的组合，以逗号分隔，如`en,zh,code`
* `output_dir`：评测结果的输出目录
* `max_length`：指令的最大长度。注意此长度不包括system prompt以及任务相关prompt在内。  
* `gpus`：如需指定特定的GPU，请使用此参数，如`0,1`。
* `alpha`： NTK上下文扩展方法系数。一般设为`待处理文本长度 / 模型上下文长度 * 2 - 1`。或更方便地设为auto即可。



待模型运行结束后，`${output_dir}/pred/`下将生成各对应任务的预测文件（jsonl格式）。执行以下命令计算效果指标：
```bash
python eval.py --output_dir ${output_dir}
```

结果存放在`${output_dir}/result.json`。json文件中的字段与`${output_dir}/pred/`下的预测文件一一对应，例如在中文任务上测试（`--predict_on zh`) Chinese-Alpaca-2-7B，结果为：
```json
{
    "vcsum": 8.72,
    "lsht": 21.75,
    "multifieldqa_zh": 32.81,
    "dureader": 11.84,
    "passage_retrieval_zh": 4.5
}
```