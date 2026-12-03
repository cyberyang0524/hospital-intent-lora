# export_model.py — 把训练好的 LoRA 合并成独立模型导出
# 用法:
#   python export_model.py                  # 合并后导出为完整 HF 模型（safetensors）
#   python export_model.py --gguf q4_k_m    # 额外导出 GGUF（llama.cpp/Ollama 可用）
import argparse
from unsloth import FastLanguageModel
from config import BASE_MODEL, LORA_DIR

OUT_DIR = f"out/{BASE_MODEL.rstrip('/').split('/')[-1]}-intent-merged"
MAX_SEQ_LEN = 256

def export(gguf_quant: str = None):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=LORA_DIR,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=False,   # V100 不支持 4bit
        dtype=None,
    )
    # unsloth 的 save_pretrained_merged 会自动执行 merge_and_unload
    # 合并并保存为完整模型（safetensors 格式，无需再挂 LoRA）
    model.save_pretrained_merged(
        OUT_DIR,
        tokenizer,
        save_method="merged_16bit",   # 16bit 全量权重
    )
    print(f"合并模型已导出到: {OUT_DIR}")
    print("推理方式: 直接用 transformers/unsloth 加载该目录，无需 adapter。")

    if gguf_quant:
        gguf_dir = f"{OUT_DIR}-gguf"
        model.save_pretrained_gguf(
            gguf_dir,
            tokenizer,
            quantization_method=gguf_quant,   # 如 "q4_k_m"、"q8_0"、"f16"
        )
        print(f"GGUF 已导出到: {gguf_dir}（量化: {gguf_quant}）")
        print("可用于 llama.cpp / Ollama 部署。")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=str, default=None,
                    choices=["q4_k_m", "q5_k_m", "q8_0", "f16"],
                    help="同时导出 GGUF 并指定量化格式")
    args = ap.parse_args()
    export(args.gguf)

