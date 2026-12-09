from ragplatform.processing.chunking import chunk_markdown, recursive_split, split_sections

DOC = """# Plans and Billing

Intro paragraph about plans.

## Refund policy

Annual plans can be refunded within 14 days.

### Monthly plans

Monthly payments are not refundable.

## Failed payments

""" + ("We retry the charge three times over seven days. " * 40)


def test_sections_track_heading_path():
    sections = dict(split_sections(DOC))
    assert "Overview" in sections
    assert "Refund policy" in sections
    assert "Refund policy > Monthly plans" in sections
    assert sections["Refund policy"].startswith("Annual plans")


def test_recursive_split_respects_size_on_word_boundaries():
    text = "word " * 500
    pieces = recursive_split(text, 100)
    assert all(len(p) <= 100 for p in pieces)
    assert all(not p.startswith(" ") and not p.endswith(" ") for p in pieces)
    assert "".join(p.replace(" ", "") for p in pieces) == "word" * 500


def test_chunks_have_overlap_contextual_header_and_stable_ids():
    chunks = chunk_markdown("plans-and-billing", "Plans and Billing", DOC, size=300, overlap=60)
    long_section = [c for c in chunks if c.section == "Failed payments"]
    assert len(long_section) > 1
    # overlap: the start of chunk n+1 repeats the end of chunk n
    first, second = long_section[0].text, long_section[1].text
    assert second[:30] in first
    assert all(c.embed_text.startswith(f"Plans and Billing > {c.section}") for c in chunks)
    assert chunks[0].chunk_id == "plans-and-billing::000"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.char_count <= 300 + 60 for c in chunks)
