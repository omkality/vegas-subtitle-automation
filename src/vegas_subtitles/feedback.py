"""Use confirmed subtitle corrections in a new local GigaAM training snapshot."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory
import wave

from .audio import extract_row
from .corpus import load_rows, unwrap_speaker_stars
from .dataset import write_reviewed_split
from .evaluation import fingerprint
from .training_text import gigaam_label


def recording_key(source: str) -> str:
    # Re-edits can reference the same replay from different folders.
    return PureWindowsPath(source).name.casefold()


def prepare_feedback_training(
    base: Path, corpus: Path, feedback: list[Path], output: Path
) -> dict:
    """Keep the original validation manifest and compile only new, reviewed train rows."""
    if output.exists():
        raise ValueError("Feedback training destination must be new")
    if not feedback:
        raise ValueError("Supply at least one feedback file")

    original_train = load_rows(base / "train.jsonl")
    validation = load_rows(base / "validation.jsonl")
    if not original_train or not validation:
        raise ValueError("A base with reviewed train and validation rows is required")
    groups_by_recording = defaultdict(set)
    held_recordings = set()
    for row in json.loads(corpus.read_bytes())["items"]:
        for span in row["spans"]:
            key = recording_key(span["path"])
            groups_by_recording[key].add(row["group"])
            if row["split"] != "train":
                held_recordings.add(key)
    held_groups = {row["group"] for row in validation}

    skipped = Counter()
    candidates = {}
    feedback_hashes = []
    for source in feedback:
        contents = source.read_bytes()
        feedback_hashes.append(hashlib.sha256(contents).hexdigest())
        package = json.loads(contents)
        if package["schema"] != 1:
            raise ValueError("Unsupported feedback schema")
        for edit in package["items"]:
            text = unwrap_speaker_stars(edit["text"])
            normalized = gigaam_label(text)
            if normalized["text"] == gigaam_label(unwrap_speaker_stars(edit["before"]))["text"]:
                skipped["no_spoken_text_change"] += 1
                continue
            if (edit.get("text_reviewed") is not True or edit.get("alignment_reviewed") is not True
                    or edit.get("coverage") != "full" or edit.get("speaker") not in {"self", "friend"}):
                skipped["needs_audio_or_text_review"] += 1
                continue
            if "*" in text or not normalized["supported"]:
                skipped["needs_spoken_russian_label"] += 1
                continue
            recording = recording_key(edit["source"])
            groups = groups_by_recording[recording]
            if recording in held_recordings or groups & held_groups or len(groups) > 1:
                skipped["reserved_recording"] += 1
                continue
            start, end = float(edit["start"]), float(edit["end"])
            stream = edit["stream"]
            if (not recording or type(stream) is not int or stream < 0
                    or not math.isfinite(start) or not math.isfinite(end)
                    or start < 0 or not .35 <= end - start <= 20):
                raise ValueError("Invalid reviewed source span")
            key = (recording, stream, round(start * 16000), round(end * 16000))
            if key in candidates:
                skipped["superseded_feedback"] += 1
            candidates[key] = (edit, text, normalized, start, end,
                               next(iter(groups), f"feedback:{recording}"))

    output.parent.mkdir(parents=True, exist_ok=True)
    added = []
    with TemporaryDirectory(prefix=".feedback-", dir=output.parent) as temp:
        staging = Path(temp)
        seen_audio = {row["audio_sha256"] for row in original_train + validation}
        seen_ids = {row["id"] for row in original_train + validation}
        accepted_ends = {}
        for key, (edit, text, normalized, start, end, group) in sorted(candidates.items()):
            source_key = key[:2]
            if start < accepted_ends.get(source_key, 0) - .08:
                skipped["overlapping_feedback"] += 1
                continue
            ident = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
            if ident in seen_ids:
                skipped["already_in_base"] += 1
                continue
            relative = Path("audio") / f"{ident}.wav"
            audio = staging / relative
            span = {"path": edit["source"], "stream": edit["stream"], "rate": 1,
                    "source_start": start, "source_end": end}
            extract_row({"candidate": True, "spans": [span]}, audio)
            with wave.open(str(audio), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            if abs(duration - (end - start)) > .05:
                raise ValueError(f"Original audio does not cover the reviewed boundaries: {ident}")
            sha = fingerprint(audio)
            if sha in seen_audio:
                skipped["duplicate_audio"] += 1
                audio.unlink()
                continue
            seen_audio.add(sha)
            seen_ids.add(ident)
            accepted_ends[source_key] = end
            added.append({
                "id": ident, "audio": relative.as_posix(), "audio_sha256": sha,
                "duration": duration, "text": text, "speaker": edit["speaker"],
                "group": group, "project": edit["project"], "split": "train",
                "label_source": "explicit_human_review", "alignment_reviewed": True,
                "gigaam_normalization": normalized, "feedback_source_span": span,
            })

        if not added:
            return {"added": 0, "skipped": dict(skipped), "output": None}

        for row in original_train + validation:
            source = (base / row["audio"]).resolve()
            if not source.is_relative_to(base.resolve()) or fingerprint(source) != row["audio_sha256"]:
                raise ValueError(f"Base audio path or checksum mismatch: {row['id']}")
            target = staging / row["audio"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        for name in ("validation.jsonl", "validation.tsv"):
            shutil.copyfile(base / name, staging / name)
        usable = write_reviewed_split(staging, "train", original_train + added)
        summary = {
            "added": len(added), "skipped": dict(skipped), "train": usable,
            "validation": len(validation), "feedback_sha256": feedback_hashes,
            "output": str(output), "validation_manifest_sha256": fingerprint(staging / "validation.jsonl"),
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return summary
