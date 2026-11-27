"""Run the TrustAI reading-comprehension baseline locally."""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

MODEL_NAME = "ernie-3.0-base-zh"
MAX_LENGTH = 512
STRIDE = 512
RATIONALE_RATIO = 0.096
TSV_SAFE = str.maketrans("\t\r\n", "   ")


def read_examples(path):
    content = path.read_text(encoding="utf-8-sig").strip()
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        decoded = [json.loads(line) for line in content.splitlines() if line.strip()]
    if isinstance(decoded, dict):
        decoded = decoded.get("data", [decoded])
    if not isinstance(decoded, list) or not decoded:
        raise ValueError(f"No evaluation records in {path}")
    seen = set()
    for row in decoded:
        identifier = str(row["id"])
        if not identifier.strip() or any(c in identifier for c in "\t\r\n"):
            raise ValueError(f"Invalid ID: {identifier!r}")
        if identifier in seen:
            raise ValueError(f"Duplicate ID: {identifier}")
        seen.add(identifier)
        if not all(isinstance(row[key], str) and row[key].strip() for key in ("context", "question")):
            raise ValueError(f"{identifier}: expected non-empty context and question")
        tokens = row["sent_token"]
        if not isinstance(tokens, list) or not tokens or not all(isinstance(t, str) and t for t in tokens):
            raise ValueError(f"{identifier}: invalid sent_token")
    return decoded


def original_word_offsets(row):
    cursor = 0
    offsets = []
    for word in row["sent_token"]:
        start = row["context"].find(word, cursor)
        if start < 0:
            raise ValueError(f"{row['id']}: cannot align token {word!r} at or after character {cursor}")
        cursor = start + len(word)
        offsets.append((start, cursor))
    return offsets


def rank_words(word_offsets, context_tokens, count):
    """Split each model token's attribution across overlapping competition tokens."""
    scores = [0.0] * len(word_offsets)
    touched = set()
    first = 0
    for start, end, score in context_tokens:
        while first < len(word_offsets) and word_offsets[first][1] <= start:
            first += 1
        last = first
        while last < len(word_offsets) and word_offsets[last][0] < end:
            last += 1
        if first < last:
            share = float(score) / (last - first)
            for index in range(first, last):
                scores[index] += share
                touched.add(index)
    if not touched:
        raise ValueError("No competition tokens overlap the selected model window")
    return sorted(touched, key=lambda index: (-scores[index], index))[:count]


def choose_span(context, feature, label, probabilities):
    positions = [
        (index, offset[0], offset[1])
        for index, (kind, offset) in enumerate(zip(feature["token_type_ids"], feature["offset_mapping"]))
        if kind == 1 and offset is not None and offset[1] > offset[0]
    ]
    if not positions:
        raise ValueError("No context tokens in model window")
    offsets = {index: (start, end) for index, start, end in positions}
    start_prob, end_prob = probabilities
    start, end = map(int, label.reshape(-1))
    if start not in offsets or end not in offsets or start > end:
        indices = list(offsets)
        start, end = max(
            ((s, e) for index, s in enumerate(indices) for e in indices[index:index + 30] if e < s + 30),
            key=lambda span: float(start_prob[span[0]]) * float(end_prob[span[1]]),
        )
    start_char, end_char = offsets[start][0], offsets[end][1]
    answer = context[start_char:end_char]
    confidence = float(start_prob[start]) * float(end_prob[end])
    return answer, confidence, positions


def predict(args, paddle, baseline, tokenizer, model):
    from trustai.interpretation.token_level import AttentionInterpreter

    rows = read_examples(args.data)
    if args.limit is not None:
        rows = rows[:args.limit]
    interpreter = AttentionInterpreter(model, predict_fn=baseline.attention_predict_fn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output, paddle.no_grad():
        for index, row in enumerate(rows, 1):
            offsets = original_word_offsets(row)
            features = baseline.prepare_validation_features([row], tokenizer, STRIDE, MAX_LENGTH)
            best = None
            for feature in features:
                batch = tuple(paddle.to_tensor([feature[key]], dtype="int64") for key in ("input_ids", "token_type_ids"))
                result = interpreter(batch)[0]
                answer, confidence, positions = choose_span(row["context"], feature, result.pred_label, result.pred_proba)
                if best is None or confidence > best[0]:
                    tokens = [(start, end, result.attributions[pos]) for pos, start, end in positions]
                    best = confidence, answer, tokens
            if best is None:
                raise ValueError(f"{row['id']}: tokenizer produced no model window")
            _, answer, tokens = best
            count = math.ceil(len(offsets) * RATIONALE_RATIO)
            rationale = rank_words(offsets, tokens, count)
            output.write(f"{row['id']}\t{answer.translate(TSV_SAFE)}\t{','.join(map(str, rationale))}\n")
            if index == 1 or index % 100 == 0 or index == len(rows):
                print(f"Predicted {index}/{len(rows)}", flush=True)
    temporary.replace(args.output)


def pack(args):
    rows = read_examples(args.data)
    if len(rows) != args.expected:
        raise ValueError(f"Expected {args.expected} evaluation records, found {len(rows)}")
    by_id = {str(row["id"]): row for row in rows}
    seen = set()
    for line_no, line in enumerate(args.predictions.read_text(encoding="utf-8").split("\n"), 1):
        if line == "" and line_no == len(rows) + 1:
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"Line {line_no}: expected three tab-separated fields")
        identifier, answer, rationale = fields
        if identifier not in by_id or identifier in seen:
            raise ValueError(f"Line {line_no}: unexpected or duplicate ID {identifier!r}")
        row = by_id[identifier]
        if not answer or answer not in row["context"].translate(TSV_SAFE):
            raise ValueError(f"{identifier}: answer is not an extract from context")
        indices = [int(item) for item in rationale.split(",")]
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(row["sent_token"]) for i in indices):
            raise ValueError(f"{identifier}: invalid rationale indices")
        seen.add(identifier)
    if seen != by_id.keys():
        raise ValueError(f"Missing IDs: {len(by_id.keys() - seen)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(args.predictions, arcname="mrc_rationale.txt")
    temporary.replace(args.output)
    print(f"Validated {len(seen)} predictions and wrote {args.output}")


def run_model(args):
    import numpy as np
    import paddle
    from paddlenlp.datasets import MapDataset, load_dataset
    from paddlenlp.transformers import ErnieForQuestionAnswering, ErnieTokenizer

    competitions = Path(__file__).resolve().parent / "TrustAI" / "competitions"
    sys.path.insert(0, str(competitions))
    import mrc_utils as baseline

    paddle.set_device(args.device)
    random.seed(42)
    np.random.seed(42)
    paddle.seed(42)
    source = str(args.model_dir) if args.command == "predict" else MODEL_NAME
    if args.command == "predict" and not args.model_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {args.model_dir}")
    if args.command == "train" and args.model_dir.exists() and any(args.model_dir.iterdir()):
        raise FileExistsError(f"Choose an empty checkpoint directory: {args.model_dir}")
    tokenizer = ErnieTokenizer.from_pretrained(source)
    model = ErnieForQuestionAnswering.from_pretrained(source, return_dict=False)

    if args.command == "predict":
        predict(args, paddle, baseline, tokenizer, model)
        return
    if args.command == "check":
        from trustai.interpretation.token_level import AttentionInterpreter

        text = "北京是中国的首都。"
        row = {"id": "check", "question": "中国的首都是哪里？", "context": text, "sent_token": list(text)}
        feature, = baseline.prepare_validation_features([row], tokenizer, STRIDE, MAX_LENGTH)
        batch = tuple(paddle.to_tensor([feature[key]], dtype="int64") for key in ("input_ids", "token_type_ids"))
        with paddle.no_grad():
            result, = AttentionInterpreter(model, predict_fn=baseline.attention_predict_fn)(batch)
        assert len(result.attributions) == len(feature["input_ids"])
        assert np.isfinite(result.attributions).all()
        print(f"Device {paddle.get_device()}, ERNIE forward and Attention hook passed.")
        return

    train, dev = load_dataset("dureader_robust", splits=["train", "dev"])
    if args.smoke:
        train, dev = MapDataset(train.data[:32]), MapDataset(dev.data[:16])
    baseline.training_mrc_model(
        model, tokenizer, train, dev, batch_size=args.batch_size,
        epochs=1 if args.smoke else 3, learning_rate=1e-5, warmup_proportion=0.1,
        max_seq_length=MAX_LENGTH, doc_stride=STRIDE, weight_decay=0.01, save_dir=str(args.model_dir),
    )
    if not args.model_dir.is_dir() or not any(args.model_dir.iterdir()):
        # A short run can score zero on dev, so the official best-F1 loop may save nothing.
        model.save_pretrained(str(args.model_dir))
        tokenizer.save_pretrained(str(args.model_dir))
    print(f"Checkpoint available at {args.model_dir}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "train", "predict"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--device", default="gpu:0")
        if command != "check":
            subparser.add_argument("--model-dir", type=Path, required=True)
        if command == "train":
            subparser.add_argument("--batch-size", type=positive_int, default=12)
            subparser.add_argument("--smoke", action="store_true")
        if command == "predict":
            subparser.add_argument("--data", type=Path, required=True)
            subparser.add_argument("--output", type=Path, required=True)
            subparser.add_argument("--limit", type=positive_int)
    packing = commands.add_parser("pack")
    packing.add_argument("--data", type=Path, required=True)
    packing.add_argument("--predictions", type=Path, required=True)
    packing.add_argument("--output", type=Path, required=True)
    packing.add_argument("--expected", type=positive_int, default=4366)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args)
    else:
        run_model(args)


if __name__ == "__main__":
    main()
