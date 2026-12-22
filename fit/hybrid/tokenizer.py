"""Unicode Thai BPE with explicit, reversible byte fallback for unseen characters."""

import argparse
import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from fit.hybrid.prepare import atomic, audit, clean, digest_of, files, records


def texts(root, budget, *, control_path=None):
    from fit.hybrid.paths import poll_hybrid_cancel

    size = 0
    seen = set()
    for _, batch in records(files(root), {}):
        if poll_hybrid_cancel(control_path, None):
            return
        for raw, score in batch:
            result = clean(raw, score)
            if result is None:
                continue
            text = result[0]
            digest = digest_of(text)
            if digest in seen or int.from_bytes(digest[:4], "big") % 10000 < 1500:
                continue
            seen.add(digest)
            yield text
            size += len(text.encode())
            if size >= budget:
                return


def train(root, out, budget, *, control_path=None, progress_cb=None):
    from fit.hybrid.paths import poll_hybrid_cancel

    out.mkdir(exist_ok=True, parents=True)
    if (out / "tokenizer.json").exists():
        raise FileExistsError(out / "tokenizer.json")
    if poll_hybrid_cancel(control_path, out):
        return {"cancelled": True}
    if progress_cb:
        progress_cb({"phase": "tokenizer", "phase_label": "Training Hybrid Tokenizer", "message": "Collecting Thai sample…", "indeterminate": True})
    tok = Tokenizer(models.BPE(unk_token="<|unk|>", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Split(
        Regex(r"[ก-ฺเ-๎]+|[a-zA-Z]+|[0-9๐-๙]{1,3}|\s+|[^\sก-ฺเ-๎a-zA-Z0-9๐-๙]+"), behavior="isolated"
    )
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    alphabet = [chr(c) for c in [*range(32, 127), *range(0xE01, 0xE5C), 9, 10, 13]]
    trainer = trainers.BpeTrainer(
        vocab_size=32512,
        min_frequency=3,
        max_token_length=24,
        initial_alphabet=alphabet,
        limit_alphabet=1800,
        show_progress=False,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
    )
    tok.train_from_iterator(texts(root, budget, control_path=control_path), trainer)
    if poll_hybrid_cancel(control_path, out):
        return {"cancelled": True}
    obj = json.loads(tok.to_str())
    vocab = obj["model"]["vocab"]
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    tok = Tokenizer.from_str(json.dumps(obj, ensure_ascii=False))
    report = audit(tok)
    print(report, flush=True)
    atomic(out / "audit.json", report)
    probe = "สวัสดี 🧬𒀀 Ελληνικά\tกรุงเทพฯ\r\nไทย123"
    if not report["passed"] or tok.decode(tok.encode(probe).ids) != probe:
        raise ValueError("Failed Unicode audit")
    tok.save(str(out / "tokenizer.json"))
    return {"cancelled": False, "audit": report, "tokenizer": str(out / "tokenizer.json")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=int, default=128_000_000)
    from fit.hybrid.activity import track

    args = p.parse_args()
    with track(args.out, "tokenizer", "cpu"):
        train(**vars(args))
