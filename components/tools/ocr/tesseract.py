# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local Tesseract adapter for the RGB OCR tool."""

import csv
import io
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass

from components.tools.ocr.read_text_ocr import Layout, OCRWord

_PAGE_SEGMENTATION = {"block": "6", "line": "7", "sparse": "11"}
_LINE_FIELDS = ("page_num", "block_num", "par_num", "line_num")


@dataclass(frozen=True)
class TesseractOCR:
    """An OCR backend with a configured executable and language data."""

    executable: str
    language: str = "eng"

    @classmethod
    def discover(cls, language: str = "eng") -> "TesseractOCR":
        """Find Tesseract and verify loadable recognition data."""
        executable = shutil.which("tesseract")
        if executable is None:
            raise RuntimeError("Install Tesseract and add it to PATH.")
        engine = cls(executable, language)
        # Listing languages alone does not ensure their trained data can load.
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(buffer, format="PNG")
        tuple(engine.recognize(buffer.getvalue(), "block"))
        return engine

    def recognize(self, png: bytes, layout: Layout) -> Iterator[OCRWord]:
        """Run local OCR and decode Tesseract output into backend-neutral words."""
        try:
            completed = subprocess.run(
                [
                    self.executable,
                    "stdin",
                    "stdout",
                    "-l",
                    self.language,
                    "--psm",
                    _PAGE_SEGMENTATION[layout],
                    "tsv",
                ],
                input=png,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "Tesseract timed out. Try a smaller image region."
            ) from exc
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        if completed.returncode:
            raise RuntimeError(
                f"Tesseract failed with exit code {completed.returncode}. {stderr[:400]}".strip()
            )
        # Tesseract can exit successfully after loading only part of a language combination.
        for line in stderr.splitlines():
            if line.startswith("Failed loading language "):
                raise RuntimeError(
                    f"Tesseract could not load all requested languages: {line[:400]}"
                )
        try:
            output = completed.stdout.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Tesseract returned invalid UTF-8 in OCR TSV at byte {exc.start}."
            ) from exc
        return words_from_tsv(output)


def words_from_tsv(tsv: str) -> Iterator[OCRWord]:
    """Parse Tesseract TSV without treating literal OCR characters as escapes."""
    records = csv.reader(
        io.StringIO(tsv, newline=None), delimiter="\t", quoting=csv.QUOTE_NONE
    )
    fields = {"level", "left", "top", "width", "height", "conf", "text", *_LINE_FIELDS}
    try:
        header = next(records, [])
        if not fields.issubset(header) or len(header) != len(set(header)):
            raise ValueError(
                "Expected unique word confidence and bounding box fields in OCR TSV."
            )
        for values in records:
            if not values:
                continue
            line = records.line_num
            if len(values) != len(header):
                raise ValueError(
                    f"Expected a complete word record or layout row in OCR TSV at line {line} "
                    f"with {len(header)} tab-separated fields."
                )
            row = dict(zip(header, values))
            if row["level"] in {"1", "2", "3", "4"}:
                continue
            if row["level"] != "5":
                raise ValueError(f"Expected level 1 to 5 in OCR TSV at line {line}.")

            try:
                confidence = float(row["conf"]) / 100
                y, x, height, width = (
                    int(row[key]) for key in ("top", "left", "height", "width")
                )
            except ValueError as exc:
                raise ValueError(
                    f"Expected numeric confidence and bounds for an OCR word at line {line}."
                ) from exc
            if not row["text"].strip():
                continue
            yield OCRWord(
                row["text"],
                confidence,
                (y, x, y + height, x + width),
                tuple(row[key] for key in _LINE_FIELDS),
            )
    except csv.Error as exc:
        raise ValueError(
            f"Could not parse OCR TSV at line {records.line_num}. Try a smaller image region."
        ) from exc
