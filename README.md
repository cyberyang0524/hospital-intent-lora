# Hospital intent routing with Qwen3 and LoRA

Code for a seven-class hospital customer-service intent router. The classes are appointment, medical consultation, information query, complaint, human transfer, chitchat, and unknown.

## Data

No question-level dataset or evaluation record is published here. Supply your own labeled JSONL with one object per line:

```json
{"query":"<user question>","intent":"appointment","group_id":"<source group>"}
```

Use a distinct `group_id` for independent questions and a shared `group_id` for variants of the same underlying question. Keep a separately collected, de-identified real-user test set for final evaluation.

```bash
python prepare_data.py --input /private/path/labeled.jsonl
pip install -r requirements.txt -c constraints.txt
python train.py
python predict.py --eval --no-rules
python predict.py --eval
```

Set `BASE_MODEL` and `LORA_DIR` to local paths if needed. The training script expects `data/train.jsonl` and `data/val.jsonl`; evaluation expects `data/test.jsonl`.

## Research status

This repository contains reusable code only. Evaluate on an independent, de-identified real-user test set before drawing conclusions about performance in practice.

