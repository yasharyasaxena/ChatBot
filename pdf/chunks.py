"""Token-based, Markdown-aware splitting shared by indexing and the benchmark."""
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from pdf.retrieval_config import INDEX

MARKDOWN_DIR = "markdown_files"


def metadata_prefix(doc):
    meta = doc.metadata
    source = re.sub(r"[-_]+", " ", Path(meta["source"]).stem)
    headings = [meta[h] for h in ("H1", "H2", "H3") if meta.get(h)]
    return " | ".join([source, *headings])[:INDEX.metadata_chars]


def compact(text):
    return re.sub(r"\s+", "", text)


def corpus(markdown_dir=MARKDOWN_DIR):
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#","H1"),("##","H2"),("###","H3")],
                                          strip_headers=False)
    return {p.stem + ".pdf": splitter.split_text(p.read_text(encoding="utf8"))
            for p in sorted(Path(markdown_dir).glob("*.md"))}


def make_parents(sections, length, minimum, maximum, overlap):
    """Pack adjacent headings up to a soft minimum. Overlap only inside long sections."""
    if not 0 < minimum <= maximum or not 0 <= overlap < maximum:
        raise ValueError("Invalid parent limits")
    splitter = RecursiveCharacterTextSplitter(chunk_size=maximum, chunk_overlap=overlap,
                                              length_function=length)
    result = []
    for src, docs in sections.items():
        cursor = 0
        pending = []
        groups = []
        for doc in docs:
            merged = "\n\n".join(d.page_content for d in [*pending,doc])
            if pending and length(merged) > maximum:
                groups.append(pending)
                pending = []
            pending.append(doc)
            if length(merged) >= minimum and (len(pending)>1 or length(doc.page_content)>=minimum):
                groups.append(pending)
                pending = []
        if pending:
            groups.append(pending)
        for group in groups:
            raw = "\n\n".join(d.page_content for d in group)
            meta = {"source":src}
            for h in ("H1","H2","H3"):
                headings = [d.metadata[h] for d in group if h in d.metadata]
                if headings:
                    meta[h] = " -> ".join(headings)
            text = compact(raw)
            end = 0
            for part in ([raw] if length(raw)<=maximum else splitter.split_text(raw)):
                piece = compact(part)
                if not piece:
                    continue
                start = text.rfind(piece, 0, end+len(piece))
                if start < 0 or start> end or length(part)>maximum:
                    raise ValueError(f"Invalid parent boundary in {src}")
                end = start+len(piece)
                pid = f"{src}_{minimum}_{maximum}_{overlap}_{cursor+start}"
                result.append((pid, Document(page_content=part, metadata=dict(meta, parent_id=pid,
                               start=cursor+start, end=cursor+end))))
            if end != len(text):
                raise ValueError(f"Uncovered tail in {src}")
            cursor += len(text)
    return result


def token_chunks(parents, tokenizer, size=INDEX.child_max, overlap=INDEX.child_overlap):
    """Split original parent text without decoding or rewriting token strings."""
    if not 0 <= overlap < size:
        raise ValueError("Token overlap must be nonnegative and smaller than size")

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                             length_function=length)
    children = []
    for pid, parent in parents:
        for j, doc in enumerate(splitter.split_documents([parent])):
            if length(doc.page_content) > size:
                raise ValueError(f"Token budget exceeded for {pid}")
            doc.metadata["child_id"] = f"{pid}_mpnet_{size}_{overlap}_child_{j}"
            children.append(doc)
    return children


def chunk_documents(markdown_dir=MARKDOWN_DIR, *, tokenizer):
    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    parents = make_parents(corpus(markdown_dir), length, INDEX.parent_target,
                           INDEX.parent_max, INDEX.parent_overlap)
    return token_chunks(parents, tokenizer), parents


def indexed_documents(children, encoder):
    """Embed metadata and text together. Keep unmodified passages in the payload."""
    for child in children:
        text = metadata_prefix(child) + "\n\n" + child.page_content
        if len(encoder.tokenizer.encode(text, truncation=False)) > encoder.max_seq_length:
            raise ValueError(f"Embedding token limit exceeded for {child.metadata['child_id']}")
        yield Document(page_content=text, metadata={**child.metadata, "original_text": child.page_content})
