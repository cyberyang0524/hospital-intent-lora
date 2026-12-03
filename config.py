# config.py
"""意图体系：7 类路由 + 可选的 chitchat 横切层"""

# ---- 模型配置（可用环境变量覆盖，无需改代码） ----
# BASE_MODEL:  基座模型本地路径
# LORA_DIR:    LoRA 适配器输出/加载目录（默认按基座模型名自动生成，避免不同版本互相覆盖）
import os
BASE_MODEL = os.environ.get(
    "BASE_MODEL", "models/Qwen3-1.7B"
)
LORA_DIR = os.environ.get(
    "LORA_DIR",
    f"out/{os.path.basename(BASE_MODEL.rstrip('/'))}-intent-lora",
)


# ---- 最终路由层编码（不透明双字母，避免语义干扰小模型） ----
INTENT_TO_CODE = {
    "appointment":    "AA",   # 预约/改约/取消/查号源
    "medical_consult":"BB",   # 导诊 + 药品咨询 + 健康科普（三合一）
    "info_query":     "CC",   # 位置 + 政策 + 报告查询（三合一）
    "complaint":      "DD",   # 投诉
    "human_transfer": "EE",   # 转人工（规则优先 + 模型兜底）
    "chitchat":       "FF",   # 闲聊/引导（可切换为横切层）
    "unknown":        "ZZ",   # 无法归类 → 澄清
}
CODE_TO_INTENT = {v: k for k, v in INTENT_TO_CODE.items()}

# ---- 旧 11 类 → 新 7 类的映射（用于转换已有标注数据） ----
OLD_TO_NEW = {
    "appointment":    "appointment",
    "location":       "info_query",
    "triage":         "medical_consult",
    "policy":         "info_query",
    "report":         "info_query",
    "complaint":      "complaint",
    "human_transfer": "human_transfer",
    "medication":     "medical_consult",
    "health_consult": "medical_consult",
    "chitchat":       "chitchat",
    "unknown":        "unknown",
}

# ---- 是否把 chitchat 作为独立路由类 ----
# False = 7 类路由（默认，模型输出 FF）
# True  = 6 类路由 + 前置横切引导层（chitchat 不进模型，不参与训练）
CHITCHAT_AS_CROSS_CUTTING = False

# ---- 训练时模型输出的 system prompt ----
SYSTEM_PROMPT = (
    "你是医院客服意图路由器。编码规则：AA=预约、改约、取消或查询个人预约；"
    "BB=症状、导诊、用药或健康咨询；CC=医院服务、位置、费用、政策、检查流程或报告查询；"
    "DD=投诉；EE=要求转人工；FF=纯闲聊；ZZ=意图不明。"
    "若同时要求转人工，优先 EE。只输出合法 JSON，格式为 "
    '{"intent":"<code>"}。不要输出解释、前缀或额外字段。'
)

# ---- 显式转人工规则（在模型之前短路） ----
import re
HUMAN_TRANSFER_PATTERNS = [
    r"转人工", r"人工客服", r"找真人", r"接人工",
    r"真人服务", r"人工服务", r"不要机器人", r"跟人说话",
]
_HUMAN_RE = re.compile("|".join(HUMAN_TRANSFER_PATTERNS))

def is_explicit_human_transfer(query: str) -> bool:
    return bool(_HUMAN_RE.search(query))

# ---- chitchat 横切层规则（仅在 CHITCHAT_AS_CROSS_CUTTING=True 时使用） ----
CHITCHAT_PATTERNS = [
    r"^(你好|您好|hi|hello|嗨|哈喽)[呀啊！!。.]?$",
    r"^(谢谢|感谢|多谢|谢了)[呀啊！!。.]?$",
    r"^(再见|拜拜|bye|回头见)[呀啊！!。.]?$",
    r"你是(机器人|真人|人工|AI|ai)",
    r"^(在吗|在不在|有人吗)$",
]
_CHITCHAT_RE = re.compile("|".join(CHITCHAT_PATTERNS), re.IGNORECASE)

def is_pure_chitchat(query: str) -> bool:
    """只在 CHITCHAT_AS_CROSS_CUTTING=True 时使用"""
    return bool(_CHITCHAT_RE.search(query.strip()))

