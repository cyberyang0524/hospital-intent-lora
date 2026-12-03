# predict.py — 训练完成后加载 LoRA 做推理 / 测试集评估
# 用法:
#   python predict.py                          # 交互式单条测试
#   python predict.py --eval                   # 跑 test.jsonl 并输出准确率报告
#   python predict.py --query "四维彩超预约"    # 单条查询
import json, argparse, warnings
from unsloth import FastLanguageModel
from transformers.utils import logging as hf_logging
warnings.filterwarnings("ignore", message="Both `max_new_tokens`")
hf_logging.set_verbosity_error()  # 压掉重复的 generation 参数警告
from collections import Counter
from config import (INTENT_TO_CODE, CODE_TO_INTENT, SYSTEM_PROMPT,
                    is_explicit_human_transfer, is_pure_chitchat,
                    CHITCHAT_AS_CROSS_CUTTING)

from config import BASE_MODEL, LORA_DIR  # 可通过环境变量 BASE_MODEL / LORA_DIR 覆盖
MAX_SEQ_LEN = 256
MAX_NEW_TOKENS = 16

VALID_CODES = set(INTENT_TO_CODE.values())

# ---- 加载模型 ----
def load_model(base: bool = False):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL if base else LORA_DIR,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=False,   # V100 不支持 4bit
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer

# ---- 单条预测 ----
def generate_response(model, tokenizer, query: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None, top_p=None,  # 贪心解码，保证结果可复现
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text

def parse_intent(text: str):
    """严格解析完整 JSON；无效输出返回 None，与合法 ZZ 区分。"""
    try:
        value = json.loads(text.strip())
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict) and set(value) == {"intent"} and value["intent"] in VALID_CODES:
        return value["intent"]
    return None

def predict(model, tokenizer, query: str, use_rules=True):
    """返回 (编码或 None, 来源, 原始输出)。"""
    if use_rules and is_explicit_human_transfer(query):
        return "EE", "human_rule", None
    if use_rules and CHITCHAT_AS_CROSS_CUTTING and is_pure_chitchat(query):
        return "FF", "chitchat_rule", None
    raw = generate_response(model, tokenizer, query)
    return parse_intent(raw), "model", raw

# ---- 评估结果落盘 ----
def save_report(base, test_path, total, correct, per_class, confusions, bad_outputs, samples, use_rules):
    import os, datetime
    os.makedirs("logs", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = "base" if base else "lora"

    report = {
        "timestamp": ts,
        "model_type": model_type,
        "test_path": test_path,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / max(total, 1), 4),
        "use_rules": use_rules,
        "model_outputs": sum(s["source"] == "model" for s in samples),
        "valid_model_outputs": sum(s["source"] == "model" and s["pred"] is not None for s in samples),
        "per_class": {
            code: {"correct": c, "total": n, "acc": round(c / max(n, 1), 4)}
            for code, (c, n) in sorted(per_class.items())
        },
        "confusions": [{"gold": g, "pred": p, "count": n} for (g, p), n in confusions.most_common()],
        "bad_outputs": bad_outputs,
        "samples": samples,  # 逐条: query / gold / pred / 是否正确
    }
    rule_mode = "rules" if use_rules else "model_only"
    detail_path = f"logs/eval_{model_type}_{rule_mode}_{ts}.json"
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 追加历史汇总，便于跨版本对比
    history_path = "logs/eval_history.jsonl"
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": ts, "model_type": model_type, "use_rules": use_rules,
            "test_path": test_path,
            "total": total, "correct": correct, "accuracy": report["accuracy"],
            "per_class": report["per_class"],
        }, ensure_ascii=False) + "\n")

    print(f"\n评估明细已保存: {detail_path}")
    print(f"历史汇总已追加: {history_path}")

# ---- 测试集评估 ----
def evaluate(model, tokenizer, test_path="data/test.jsonl", base=False, use_rules=True):
    total, correct = 0, 0
    per_class = {}          # intent -> [正确数, 总数]
    bad_outputs = []        # 解析失败的样例
    confusions = Counter()  # (gold, pred) 混淆对
    samples = []            # 逐条预测记录
    for line in open(test_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        # 兼容两种格式: 直接是 messages 数组, 或 {"messages": [...]} 包装
        messages = rec if isinstance(rec, list) else rec["messages"]
        query = messages[1]["content"]
        gold_code = json.loads(messages[2]["content"])["intent"]
        pred, source, raw = predict(model, tokenizer, query, use_rules)
        ok = pred == gold_code
        total += 1
        correct += ok
        samples.append({"query": query, "gold": gold_code, "pred": pred,
                        "correct": ok, "source": source, "raw": raw})
        per_class.setdefault(gold_code, [0, 0])
        per_class[gold_code][1] += 1
        per_class[gold_code][0] += ok
        if not ok:
            confusions[(gold_code, pred)] += 1
            if source == "model" and pred is None:
                bad_outputs.append({"query": query, "gold": gold_code, "raw": raw})
    print(f"\n总体准确率: {correct}/{total} = {correct / max(total, 1):.2%}")
    model_samples = [s for s in samples if s["source"] == "model"]
    valid = sum(s["pred"] is not None for s in model_samples)
    print(f"模型输出格式合格率: {valid}/{len(model_samples)} = {valid / max(len(model_samples), 1):.2%}")
    print("\n各类别 (gold -> [正确/总数]):")
    for code, (c, n) in sorted(per_class.items()):
        name = CODE_TO_INTENT.get(code, code)
        print(f"  {code} ({name}): {c}/{n} = {c / max(n, 1):.2%}")
    if confusions:
        print("\n主要混淆对 (gold -> pred, 次数):")
        for (g, p), n in confusions.most_common(10):
            print(f"  {g} -> {p}: {n}")
    if bad_outputs:
        print(f"\n输出解析失败（预测为 ZZ）的样例 {len(bad_outputs)} 条:")
        for b in bad_outputs[:10]:
            print(f"  [{b['gold']}] {b['query']} -> {b['raw']!r}")

    save_report(base, test_path, total, correct, per_class, confusions, bad_outputs, samples, use_rules)

# ---- 主入口 ----
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="评估 test.jsonl")
    ap.add_argument("--base", action="store_true", help="评估未微调的基座模型（训练前基线）")
    ap.add_argument("--query", type=str, default=None, help="单条查询测试")
    ap.add_argument("--no-rules", action="store_true", help="仅评估模型，关闭前置规则")
    args = ap.parse_args()

    model, tokenizer = load_model(base=args.base)

    if args.query:
        code, source, raw = predict(model, tokenizer, args.query, not args.no_rules)
        print(f"query: {args.query}\n  -> {code} ({CODE_TO_INTENT.get(code, 'invalid')}, {source})")
    elif args.eval:
        evaluate(model, tokenizer, base=args.base, use_rules=not args.no_rules)
    else:
        # 默认进入交互模式
        print("输入 query 进行测试，空行退出：")
        while True:
            try:
                q = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            code, source, raw = predict(model, tokenizer, q, not args.no_rules)
            print(f"  -> {code} ({CODE_TO_INTENT.get(code, 'invalid')}, {source})")

