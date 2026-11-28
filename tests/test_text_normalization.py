"""Unit tests for Arabic text normalization (Step 6)."""

import unittest

from src.asr.text_normalization import normalize_arabic, tokenize


class TestArabicNormalization(unittest.TestCase):
    def test_removes_diacritics(self):
        self.assertEqual(normalize_arabic("مَرْحَبًا"), "مرحبا")

    def test_removes_tatweel(self):
        self.assertEqual(normalize_arabic("مـــرحبا"), "مرحبا")

    def test_unifies_hamza_forms(self):
        self.assertEqual(normalize_arabic("أحمد إبراهيم آدم"), "احمد ابراهيم ادم")

    def test_ta_marbuta_to_ha(self):
        self.assertEqual(normalize_arabic("مدرسة"), "مدرسه")

    def test_alef_maqsura_to_ya(self):
        self.assertEqual(normalize_arabic("مصطفى"), "مصطفي")

    def test_removes_punctuation(self):
        self.assertEqual(normalize_arabic("مَرْحَبًا، كَيْفَ حَالُكَ؟"), "مرحبا كيف حالك")

    def test_removes_latin_punctuation(self):
        self.assertEqual(normalize_arabic("قال: \"نعم\"!"), "قال نعم")

    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_arabic("عام ٢٠٢٤"), "عام 2024")

    def test_collapses_whitespace(self):
        self.assertEqual(normalize_arabic("  كلمة    أخرى \n"), "كلمه اخري")

    def test_handles_none_and_empty(self):
        self.assertEqual(normalize_arabic(None), "")
        self.assertEqual(normalize_arabic(""), "")

    def test_is_idempotent(self):
        raw = "الأَعْرَابُ يَقُولُونَ: «إِنَّا آمَنَّا» — ١٢٣!"
        once = normalize_arabic(raw)
        self.assertEqual(normalize_arabic(once), once)

    def test_tokenize(self):
        self.assertEqual(tokenize("مَرْحَبًا، بالعالم!"), ["مرحبا", "بالعالم"])


if __name__ == "__main__":
    unittest.main()
