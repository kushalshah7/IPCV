"""OCR module for license plate text extraction using EasyOCR."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import cv2
import easyocr

from config.settings import (
    OCR_ALLOWLIST,
    OCR_GPU,
    OCR_LANGUAGES,
    OCR_MIN_CONFIDENCE,
    OCR_MIN_TEXT_LENGTH,
)


class OCRReader:
    """Reads and cleans license plate text from cropped plate images."""

    def __init__(
        self,
        languages: list[str] = OCR_LANGUAGES,
        use_gpu: bool = OCR_GPU,
        min_confidence: float = OCR_MIN_CONFIDENCE,
        min_text_length: int = OCR_MIN_TEXT_LENGTH,
        allowlist: str = OCR_ALLOWLIST,
    ) -> None:
        self.reader = easyocr.Reader(languages, gpu=use_gpu)
        self.min_confidence = float(min_confidence)
        self.min_text_length = int(min_text_length)
        self.allowlist = allowlist

    @staticmethod
    def preprocess(plate_img: Any) -> Any:
        """Preprocess plate image for OCR: grayscale + thresholding."""
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        # OTSU thresholding works well for varying lighting.
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return thresh

    def clean_text(self, text: str) -> str:
        """Normalize OCR output: uppercase, no spaces/noise."""
        text = text.upper().replace(" ", "")
        text = re.sub(rf"[^\w{self.allowlist}]", "", text)
        # Keep only alphanumeric characters for plate formatting robustness.
        text = re.sub(r"[^A-Z0-9]", "", text)
        return text

    def read_plate(self, plate_img: Any) -> str:
        """Read a single plate image and return formatted text, or empty string."""
        if plate_img is None or getattr(plate_img, "size", 0) == 0:
            return ""

        processed = self.preprocess(plate_img)
        results = self.reader.readtext(processed, detail=1)

        best_text = ""
        best_score = 0.0

        for _, text, conf in results:
            score = float(conf)
            if score < self.min_confidence:
                continue

            cleaned = self.clean_text(str(text))
            if len(cleaned) < self.min_text_length:
                continue

            if score > best_score:
                best_score = score
                best_text = cleaned

        return best_text

    def read_plate_multiframe(self, plate_images: list[Any]) -> str:
        """Run OCR across multiple frames and return majority-voted plate text."""
        texts: list[str] = []
        for img in plate_images:
            text = self.read_plate(img)
            if text:
                texts.append(text)

        if not texts:
            return ""

        vote = Counter(texts).most_common(1)
        return vote[0][0] if vote else ""
