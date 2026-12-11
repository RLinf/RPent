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

"""Contracts for Tesseract TSV parsing and decoder errors."""

import csv
import subprocess

import pytest

from components.tools.ocr.tesseract import TesseractOCR, words_from_tsv

HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
WORD = "5\t1\t1\t1\t1\t1\t4\t5\t10\t6\t92.5\t"


def test_tsv_ignores_layout_rows_and_keeps_literal_word_text():
    word = r'  "O0I1l" °C 中文 C:\labels  '
    record = list(
        words_from_tsv(
            "\r\n".join([HEADER, "1\t1\t0\t0\t0\t0\t0\t0\t20\t20\t-1\t", WORD + word])
        )
    )[0]
    assert record.text == word
    assert record.box_rc == (5, 4, 11, 14)
    assert record.line_id == ("1", "1", "1", "1")
    assert record.confidence == pytest.approx(0.925)


def test_tsv_accepts_reordered_columns_without_optional_word_number():
    header = " ".join(
        [
            "text",
            "conf",
            "left",
            "top",
            "width",
            "height",
            "level",
            "line_num",
            "par_num",
            "block_num",
            "page_num",
        ]
    ).replace(" ", "\t")
    record = list(words_from_tsv(header + "\nO0\t91\t1\t2\t3\t4\t5\t9\t5\t2\t1"))[0]
    assert record.text == "O0"
    assert record.line_id == ("1", "2", "5", "9")


def test_tsv_header_only_is_valid_empty_output():
    assert list(words_from_tsv(HEADER + "\n")) == []


@pytest.mark.parametrize("level", ("", "0", "6", "word", "x" * 1000))
def test_tsv_malformed_level_is_not_empty_output(level):
    with pytest.raises(
        ValueError, match="Expected level 1 to 5 in OCR TSV at line 2"
    ) as exc:
        list(words_from_tsv(HEADER + "\n" + level + WORD[1:] + "O0"))
    assert len(str(exc.value)) < 100


@pytest.mark.parametrize(
    "row",
    [
        "1\t1\t0",
        WORD.removesuffix("\t"),
        WORD + '"quoted\tambiguous"',
        WORD + "unknown\tO0",
    ],
)
def test_tsv_rejects_short_or_extra_columns(row):
    with pytest.raises(
        ValueError, match="OCR TSV at line 2 with 12 tab-separated fields"
    ):
        list(words_from_tsv(HEADER + "\n" + row))


def test_tsv_rejects_duplicate_columns():
    with pytest.raises(ValueError, match="Expected unique"):
        list(words_from_tsv(HEADER + "\ttext\n"))


def test_tsv_parser_failure_does_not_expose_large_word():
    with pytest.raises(
        ValueError, match="Could not parse OCR TSV.*smaller image region"
    ) as exc:
        list(words_from_tsv(HEADER + "\n" + WORD + "x" * (csv.field_size_limit() + 1)))
    assert len(str(exc.value)) < 100


def test_tesseract_invalid_utf8_reports_output_boundary(monkeypatch):
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, HEADER.encode() + b"\n\xff", b"")

    monkeypatch.setattr("components.tools.ocr.tesseract.subprocess.run", run)
    with pytest.raises(
        ValueError, match="Tesseract returned invalid UTF-8 in OCR TSV at byte"
    ):
        TesseractOCR("/local/tesseract").recognize(b"", "block")
