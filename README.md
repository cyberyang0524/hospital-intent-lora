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

The [experiment summary](EXPERIMENT_20261203.md) reports aggregate results from a 2026-12-03 V100 run. The private test set had 94 items. The augmented 1.7B LoRA model scored 88/94; the baseline LoRA model scored 84/94. These results do not establish real-world generalization.

