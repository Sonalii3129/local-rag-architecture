import pytest

from rag.chunking import chunk_markdown, load_folder


def test_sections_become_chunks_with_their_title():
    chunks = chunk_markdown("# Guide\n\nIntro.\n\n## Setup\nDo this.", "guide.md")
    assert [(c.section, c.text) for c in chunks] == [
        ("Guide", "Intro."),
        ("Guide > Setup", "Do this."),
    ]


def test_long_section_splits_without_losing_text():
    paragraphs = [f"p{i} " + "word " * 40 for i in range(6)]
    chunks = chunk_markdown("# T\n" + "\n\n".join(paragraphs), "t.md", max_words=100)
    assert len(chunks) == 3
    assert " ".join(c.text for c in chunks).split() == " ".join(paragraphs).split()
    assert len({c.id for c in chunks}) == 3


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="No markdown"):
        load_folder(tmp_path)
