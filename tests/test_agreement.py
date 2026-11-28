"""Unit tests for the ASR agreement rule (Step 6)."""

import unittest

from src.asr.agreement import (
    ACCEPTED,
    DIFFICULT,
    MANUAL_REVIEW,
    compare_transcripts,
    explain_status,
)

SENTENCE = "هذا نص عربي طويل إلى حد ما لاختبار قاعدة الاتفاق بين نظامي التعرف على الكلام"


class TestAgreementRule(unittest.TestCase):
    def test_identical_transcripts_are_accepted(self):
        result = compare_transcripts(SENTENCE, SENTENCE)
        self.assertEqual(result["status"], ACCEPTED)
        self.assertEqual(result["decision_reason"], "identical")
        self.assertEqual(result["final_transcript"], SENTENCE)
        self.assertEqual(result["cer"], 0.0)
        self.assertEqual(result["word_diff_count"], 0)

    def test_diacritics_only_difference_is_accepted(self):
        result = compare_transcripts("مَرْحَبًا بِكُمْ", "مرحبا بكم")
        self.assertEqual(result["status"], ACCEPTED)
        # Normalized forms are equal, so the raw transcript A is kept as final.
        self.assertEqual(result["final_transcript"], "مَرْحَبًا بِكُمْ")

    def test_small_word_difference_needs_manual_review(self):
        result = compare_transcripts("قال الرجل هذا الكلام امس", "قال الرجل هذا الكلام اليوم")
        self.assertEqual(result["status"], MANUAL_REVIEW)
        self.assertEqual(result["decision_reason"], "few_word_differences")
        self.assertEqual(result["word_diff_count"], 1)
        self.assertEqual(result["final_transcript"], "")

    def test_three_word_differences_still_manual_review(self):
        result = compare_transcripts("واحد اثنان ثلاثة اربعة خمسة ستة سبعة", "واحد xx ثلاثة yy خمسة zz سبعة")
        self.assertEqual(result["word_diff_count"], 3)
        self.assertEqual(result["status"], MANUAL_REVIEW)

    def test_many_word_differences_are_difficult(self):
        result = compare_transcripts(
            "واحد اثنان ثلاثة اربعة خمسة ستة",
            "شيء مختلف تماما عن النص الاول",
        )
        self.assertEqual(result["status"], DIFFICULT)
        self.assertEqual(result["decision_reason"], "very_different")
        self.assertEqual(result["word_diff_count"], 6)

    def test_both_empty_is_difficult(self):
        result = compare_transcripts("", "")
        self.assertEqual(result["status"], DIFFICULT)
        self.assertEqual(result["decision_reason"], "empty_transcripts")

    def test_one_empty_with_short_other_is_manual_review(self):
        result = compare_transcripts("", "كلمتان")
        self.assertEqual(result["word_diff_count"], 1)
        self.assertEqual(result["status"], MANUAL_REVIEW)

    def test_cer_tolerance_accepts_near_identical_text(self):
        # Same words, one extra letter in a long transcript -> CER well below 2 %.
        result = compare_transcripts(SENTENCE, SENTENCE + "ا")
        self.assertLess(result["cer"], 0.02)
        self.assertEqual(result["status"], ACCEPTED)

    def test_cer_threshold_is_configurable(self):
        a = "كلمة واحدة فقط هنا"
        b = "كلمة واحدة فقط هناء"
        strict = compare_transcripts(a, b, cer_threshold=0.0)
        relaxed = compare_transcripts(a, b, cer_threshold=0.10)
        self.assertEqual(strict["status"], MANUAL_REVIEW)
        self.assertEqual(relaxed["status"], ACCEPTED)

    def test_review_fields_are_initialised(self):
        result = compare_transcripts(SENTENCE, SENTENCE)
        self.assertEqual(result["annotation_source"], "auto")
        self.assertFalse(result["human_modified"])
        self.assertEqual(result["reviewed_by"], "")
        self.assertIn(result["status"], explain_status(result))

    def test_word_diff_count_handles_insertions(self):
        result = compare_transcripts("كلمة اخرى", "كلمة اخرى جديدة تماما")
        self.assertEqual(result["word_diff_count"], 2)


if __name__ == "__main__":
    unittest.main()
