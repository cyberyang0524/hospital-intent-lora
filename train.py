# train_lora.py
import json, os
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
from config import BASE_MODEL as MODEL_NAME, LORA_DIR

MAX_SEQ_LEN = 256   # 实际样本很短（system+query+JSON 约 80 token），256 足够且不浪费显存

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=False,     # V100 (sm70) 无 bf16/4bit 硬件支持；1.7B fp16 权重约 3.4GB，32GB 下余量充足
    dtype=None,             # 自动推断为 float16
)
# 训练与推理使用基座模型自带的同一 chat template。

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    # 只挂 attention+MLP 线性层，不含 lm_head：任务输出空间极小，训 head 反而破坏原始词表分布
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

def load_jsonl(path):
    """直接用标准 json 读 jsonl，绕开 datasets 4.x 的 json loader 兼容 bug
    兼容两种格式：{"messages": [...]} 或直接的 [...]"""
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        messages = rec["messages"] if isinstance(rec, dict) else rec
        rows.append({"messages": messages})
    return Dataset.from_list(rows)

train_ds = load_jsonl(os.environ.get("TRAIN_PATH", "data/train.jsonl"))
val_ds   = load_jsonl("data/val.jsonl")

def formatting(ex):
    return {"text": tokenizer.apply_chat_template(
        ex["messages"], tokenize=False, add_generation_prompt=False,
        enable_thinking=False,
    )}
train_ds = train_ds.map(formatting, remove_columns=train_ds.column_names)
val_ds   = val_ds.map(formatting,   remove_columns=val_ds.column_names)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=SFTConfig(
        # V100-32GB 单卡 + 1.7B fp16 + grad ckpt：权重 3.4GB，激活余量充足
        # batch=8 x accum=2 -> 有效 16，约 16 step/epoch，小数据下梯度噪声更小
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        warmup_ratio=0.1,           # 总步数很少，0.05 只够 1-2 步，无效
        num_train_epochs=4,         # 模板数据高度重复，1.7B 比 0.6B 更容易记住模板
        learning_rate=1e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        optim="adamw_torch",        # 0.6B/1.7B 规模下 8bit 优化器收益有限，torch 版更快更稳
        fp16=True,                  # V100 不支持 bf16，用 fp16 混合精度
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=10,              # 原 50/100 超出总步数，评估与存档都不会触发
        save_strategy="steps",
        save_steps=10,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        output_dir=LORA_DIR,
        report_to="none",
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

trainer.train()
model.save_pretrained(LORA_DIR)
tokenizer.save_pretrained(LORA_DIR)

