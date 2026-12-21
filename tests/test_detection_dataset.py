import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from dataset import DetectionDataset


class DetectionDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.annotation_dir = root / "annotations"
        self.annotation_dir.mkdir()
        self.image_dir = root / "images"
        self.config = OmegaConf.create(
            {
                "dataset": {
                    "annotations_test": str(self.annotation_dir),
                    "dataset_test": str(self.image_dir),
                    "targets": ["fist", "no_gesture", "timeout"],
                    "one_class": False,
                },
            }
        )

    def load_dataset(self, gesture, annotations, transform=None):
        (self.annotation_dir / f"{gesture}.json").write_text(json.dumps(annotations), encoding="utf-8")
        image_directory = self.image_dir / gesture
        image_directory.mkdir(parents=True)
        for name in annotations:
            Image.new("RGB", (80, 40)).save(image_directory / f"{name}.jpg")
        return DetectionDataset(self.config, "test", transform=transform)

    def test_null_united_boxes_use_individual_hands(self):
        dataset = self.load_dataset(
            "fist",
            {
                "example": {
                    "bboxes": [[0.125, 0.25, 0.25, 0.25], [0.625, 0.5, 0.25, 0.25]],
                    "labels": ["fist", "no_gesture"],
                    "united_bbox": None,
                    "united_label": None,
                },
            },
        )

        _, target = dataset[0]
        np.testing.assert_array_equal(target["boxes"], [[10, 10, 30, 20], [50, 20, 70, 30]])
        np.testing.assert_array_equal(target["labels"], [0, 1])

    def test_united_boxes_keep_combined_gesture_and_other_hands(self):
        dataset = self.load_dataset(
            "timeout",
            {
                "example": {
                    "bboxes": [[0.125, 0.25, 0.125, 0.25], [0.625, 0.5, 0.25, 0.25]],
                    "labels": ["timeout", "no_gesture"],
                    "united_bbox": [[0.125, 0.25, 0.375, 0.5], None],
                    "united_label": ["timeout", None],
                },
            },
        )

        _, target = dataset[0]
        np.testing.assert_array_equal(target["boxes"], [[10, 10, 40, 30], [50, 20, 70, 30]])
        np.testing.assert_array_equal(target["labels"], [2, 1])

    def test_missing_united_boxes_in_mixed_annotations(self):
        per_hand = {"bboxes": [[0.125, 0.25, 0.25, 0.25]], "labels": ["fist"]}
        dataset = self.load_dataset(
            "fist",
            {
                "missing": per_hand,
                "present": {**per_hand, "united_bbox": [None], "united_label": [None]},
            },
        )

        self.assertEqual(len(dataset), 2)
        for index in range(len(dataset)):
            _, target = dataset[index]
            np.testing.assert_array_equal(target["boxes"], [[10, 10, 30, 20]])
            np.testing.assert_array_equal(target["labels"], [0])

    def test_transformed_labels_are_long_tensors(self):
        def transform(image, bboxes, class_labels):
            return {"image": image, "bboxes": bboxes, "class_labels": np.asarray(class_labels, dtype=np.int32)}

        dataset = self.load_dataset(
            "fist",
            {
                "example": {
                    "bboxes": [[0.125, 0.25, 0.25, 0.25]],
                    "labels": ["fist"],
                    "united_bbox": [None],
                    "united_label": [None],
                },
            },
            transform=transform,
        )

        _, target = dataset[0]
        self.assertEqual(target["labels"].dtype, torch.long)
        self.assertEqual(target["labels"].tolist(), [0])
