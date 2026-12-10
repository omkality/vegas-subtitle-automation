import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from vegas_subtitles.evaluation import fingerprint, from_reviewed
from vegas_subtitles.feedback import prepare_feedback_training
from vegas_subtitles.finetune import verify_inputs
from vegas_subtitles.training_text import gigaam_label


def write_wave(path, sample):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(sample.to_bytes(2, "little") * 16000)


class FeedbackTrainingTests(unittest.TestCase):
    def test_confirmed_edits_extend_train_and_preserve_frozen_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            for i, split in enumerate(("train", "validation"), 1):
                audio = f"audio/{split}.wav"
                write_wave(base / audio, i)
                row = dict(id=split, audio=audio, audio_sha256=fingerprint(base / audio),
                           duration=1, text="мимо", speaker="self", project=split,
                           group=split, split=split, label_source="explicit_human_review",
                           alignment_reviewed=True, gigaam_normalization=gigaam_label("мимо"))
                (base / (split + ".jsonl")).write_text(json.dumps(row) + "\n", encoding="utf-8")
            (base / "validation.tsv").write_text("frozen", encoding="utf-8")
            from_reviewed(base / "validation.jsonl", root / "validation")

            corpus = root / "corpus.json"
            corpus.write_text(json.dumps({"items": [
                {"group": "held", "split": "holdout", "spans": [{"path": r"D:\old\HELD.mkv"}]},
            ]}), encoding="utf-8")
            edit = dict(project="recent", source=r"D:\video\new.mkv", start=4, end=5,
                        stream=0, speaker="friend", before="мне", text="вот три яблока",
                        text_reviewed=True, alignment_reviewed=True, coverage="full")
            feedback = root / "feedback.json"
            feedback.write_text(json.dumps({"schema": 1, "items": [
                {**edit, "text": "одно яблоко"},
                edit,
                {**edit, "start": 10, "end": 11, "text": "МНЕ!"},
                {**edit, "start": 12, "end": 13, "text": "ABC 12"},
                {**edit, "start": 14, "end": 15, "coverage": "cut_end"},
                {**edit, "source": r"D:\moved\held.mkv"},
            ]}), encoding="utf-8")

            with patch("vegas_subtitles.feedback.extract_row", side_effect=lambda _, p: write_wave(p, 3)) as extract:
                report = prepare_feedback_training(base, corpus, [feedback], root / "next")
                repeated = prepare_feedback_training(root / "next", corpus, [feedback], root / "again")

            self.assertEqual(report["added"], 1)
            self.assertEqual(report["skipped"], {
                "superseded_feedback": 1, "no_spoken_text_change": 1,
                "needs_spoken_russian_label": 1, "needs_audio_or_text_review": 1,
                "reserved_recording": 1,
            })
            self.assertEqual(repeated["added"], 0)
            self.assertFalse((root / "again").exists())
            self.assertEqual(extract.call_count, 1)
            self.assertEqual((root / "next/validation.jsonl").read_bytes(),
                             (base / "validation.jsonl").read_bytes())
            usable, held = verify_inputs(root / "next", root / "validation/set.json")
            self.assertEqual([row["text"] for row in usable], ["мимо", "вот три яблока"])
            self.assertEqual(len(held), 1)
