import tempfile
import unittest
from pathlib import Path

from sentiment_lite.cli import DEFAULT_DATA, load_dataset, main
from sentiment_lite.features import char_ngrams, word_features
from sentiment_lite.model import NaiveBayes, cross_validate


class TestFeatures(unittest.TestCase):
    def test_word_features_prefix(self):
        self.assertEqual(word_features("تطبيق سريع"), ["w:تطبيق", "w:سريع"])

    def test_char_ngrams_pad_words(self):
        grams = char_ngrams("اب", low=2, high=3)
        self.assertIn("c:_ا", grams)
        self.assertTrue(all(gram.startswith("c:") for gram in grams))

    def test_normalization_applied(self):
        self.assertEqual(word_features("إصدار"), word_features("اصدار"))


class TestModel(unittest.TestCase):
    def setUp(self):
        self.samples = load_dataset(DEFAULT_DATA)
        self.model = NaiveBayes().train(self.samples)

    def test_dataset_shape(self):
        labels = {label for _, label in self.samples}
        self.assertEqual(labels, {"positive", "negative"})
        self.assertGreaterEqual(len(self.samples), 100)

    def test_predicts_clear_positive(self):
        self.assertEqual(self.model.predict("التطبيق ممتاز وسريع وحبيته جدا"), "positive")

    def test_predicts_clear_negative(self):
        self.assertEqual(self.model.predict("تطبيق سيء وبطيء ومش شغال خالص"), "negative")

    def test_confidence_between_half_and_one(self):
        label, confidence = self.model.predict_with_confidence("خدمة ممتازة")
        self.assertEqual(label, "positive")
        self.assertGreaterEqual(confidence, 0.5)
        self.assertLessEqual(confidence, 1.0)

    def test_empty_text_still_returns_label(self):
        self.assertIn(self.model.predict(""), {"positive", "negative"})

    def test_bad_label_rejected(self):
        with self.assertRaises(ValueError):
            NaiveBayes().train([("نص", "محايد")])

    def test_empty_training_rejected(self):
        with self.assertRaises(ValueError):
            NaiveBayes().train([])

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            restored = NaiveBayes.load(path)
        text = "التطبيق سريع وممتاز"
        self.assertEqual(restored.predict(text), self.model.predict(text))


class TestCrossValidation(unittest.TestCase):
    def test_accuracy_is_measured(self):
        report = cross_validate(load_dataset(DEFAULT_DATA), folds=5)
        self.assertEqual(report["folds"], 5)
        self.assertGreater(report["accuracy"], 0.75)
        self.assertLessEqual(report["accuracy"], 1.0)

    def test_too_many_folds_rejected(self):
        with self.assertRaises(ValueError):
            cross_validate([("نص", "positive")], folds=5)


class TestCli(unittest.TestCase):
    def test_train_then_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = str(Path(tmp) / "model.json")
            self.assertEqual(main(["--model", model_path, "train"]), 0)
            self.assertEqual(main(["--model", model_path, "predict", "تطبيق سيء جدا"]), 0)

    def test_predict_without_model(self):
        self.assertEqual(main(["--model", "/tmp/no-such-model.json", "predict", "نص"]), 2)

    def test_bad_dataset_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.tsv"
            path.write_text("سطر من غير تصنيف\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
