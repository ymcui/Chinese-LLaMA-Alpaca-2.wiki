## Inference Script for LongBench

[LongBench](https://github.com/THUDM/LongBench/) is a benchmark for bilingual, multitask, and comprehensive assessment of **long context understanding** capabilities of large language models. This project tested the performance of the relevant models on the LongBench dataset.

In the following, we will introduce the prediction method for the LongBench dataset.

### Preparation

#### Environment setup

Set up the environment according to `requirements.txt`, which has been copied to `scripts/longbench`:

```bash
pip install -r scripts/longbench/requirements.txt
```

#### Dataset Preparation

Run the following code in python to download and store datasets to `data_path`:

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


### Runing the Evaluation Script

Run the following script:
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

#### Arguments

* `model_path`: Path to the model to be evaluated (the **full** Chinese-LLaMA-2 model or Chinese-Alpaca-2 model, not LoRA).
* `data_path`：Path to the LongBench data.
* `predict_on`: The tasks to predict. Possible values are `en`，`zh`，`code` or their combination such as `en,zh,code`.
* `output_dir`：Output directory of the predictions and logs.
* `max_length`：Max length of the instructions. Notice that the lengths of system prompt and task-related prompt is not included.
* `gpus`：Specify GPUs with this argument, such as `0,1`.
* `alpha`： The scaling factor of NTK method, usually set to `sequence_length / mdoel_context_length * 2 - 1`, or simply set to `auto`.



When the script has finished running, the prediction files are stored under `${output_dir}/pred/`. Run the following command to compute metrics: 
```bash
python eval.py --output_dir ${output_dir}
```

The metrics are stored in `${output_dir}/result.json`. For example, the results of Chinese-Alpaca-2-7B on Chinese tasks (`--predict_on zh`) are:
```json
{
    "vcsum": 8.72,
    "lsht": 21.75,
    "multifieldqa_zh": 32.81,
    "dureader": 11.84,
    "passage_retrieval_zh": 4.5
}
```