"""Generate a standalone dataset with the native RAGAS synthesizers."""
import hashlib
import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.run_config import RunConfig
from ragas.testset.synthesizers.generate import TestsetGenerator
from ragas.testset.transforms.default import default_transforms_for_prechunked
from ragas.testset.transforms.base import Extractor
from ragas.testset.transforms.engine import Parallel
from ragas.testset.transforms.extractors import EmbeddingExtractor, NERExtractor, SummaryExtractor
from ragas.testset.transforms.extractors.llm_based import ThemesExtractor

from pdf.legacy_chunks import chunk_documents
from eval.references import annotate, save


class RagasChatOllama(ChatOllama):
    def _chat_params(self, messages, stop=None, **kwargs):
        # Ragas embeds the output schema before examples and any nested repair input.
        # Plain JSON mode also permits null, arrays and objects with missing fields.
        if messages and "format" not in kwargs:
            _, marker, tail = messages[-1].text.partition(
                "following schema as specified in JSON Schema:"
            )
            if marker:
                try:
                    schema, _ = json.JSONDecoder().raw_decode(tail.lstrip())
                except json.JSONDecodeError:
                    logging.getLogger(__name__).warning("Could not decode Ragas output schema")
                else:
                    if isinstance(schema, dict) and schema.get("type") == "object":
                        if schema.get("title") == "ConceptCombinations":
                            combinations = schema["properties"]["combinations"]
                            combinations["minItems"] = 1
                            combinations["maxItems"] = 5
                            combinations["items"]["minItems"] = 2
                            combinations["items"]["maxItems"] = 4
                        if schema.get("title") == "PersonaThemesMapping":
                            # Ragas looks up every mapping key by exact persona name.
                            _, marker, raw = tail.rpartition("\ninput: ")
                            if marker:
                                data, _ = json.JSONDecoder().raw_decode(raw.lstrip())
                                names = [p["name"] for p in data["personas"]]
                                if names and data["themes"]:
                                    schema["properties"]["mapping"] = {
                                        "type": "object",
                                        "properties": {
                                            name: {
                                                "type": "array",
                                                "maxItems": min(5, len(data["themes"])),
                                                "items": {"type": "string", "enum": data["themes"]},
                                            }
                                            for name in names
                                        },
                                        "required": names,
                                        "additionalProperties": False,
                                    }
                        kwargs["format"] = schema
        return super()._chat_params(messages, stop=stop, **kwargs)


@dataclass
class CachedSummaryExtractor(SummaryExtractor):
    model_name: str = ""
    cache_dir: Path = Path(".eval-cache/summaries")

    async def extract(self, node):
        content = node.get_property("page_content")
        identity = f"v1\0{self.model_name}\0{self.prompt.instruction}\0{content}"
        path = self.cache_dir / hashlib.sha256(identity.encode()).hexdigest()
        if path.exists():
            summary = path.read_text(encoding="utf-8").strip()
            if summary:
                return self.property_name, summary

        for attempt in range(3):
            try:
                _, summary = await super().extract(node)
                if not summary or not summary.strip():
                    raise OutputParserException("Empty summary")
                break
            except OutputParserException:
                if attempt == 2:
                    if not content or not content.strip():
                        raise
                    logging.getLogger(__name__).warning(
                        "No usable summary after 3 attempts for chunk %s. Using source text.",
                        path.name[:12],
                    )
                    return self.property_name, content.strip()

        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(summary.strip().encode())
        Path(temp.name).replace(path)
        return self.property_name, summary.strip()


class CachedExtractor(Extractor):
    def __init__(self, inner, model):
        super().__init__(name=inner.name, filter_nodes=inner.filter_nodes)
        self.inner = inner
        self.model = model

    async def extract(self, node):
        inner = self.inner
        if isinstance(inner, EmbeddingExtractor):
            source = node.get_property(inner.embed_property_name)
            settings = inner.embed_property_name
        else:
            source = node.get_property("page_content")
            settings = [
                inner.prompt.instruction, inner.max_token_limit,
                getattr(inner, "max_num_entities", None),
                getattr(inner, "max_num_themes", None),
            ]
        key = json.dumps(["v1", self.model, settings, source]).encode()
        path = Path(".eval-cache") / inner.property_name / hashlib.sha256(key).hexdigest()
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, list):
                return inner.property_name, value
        except (FileNotFoundError, json.JSONDecodeError):
            pass

        name, value = await inner.extract(node)
        if value is not None:
            data = json.dumps(value, allow_nan=False).encode()
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(path)
        return name, value


def sample_chunks(chunks):
    limit = int(os.getenv("EVAL_MAX_CHUNKS", "50"))
    if limit < 0:
        raise SystemExit("EVAL_MAX_CHUNKS must be nonnegative (0 uses all chunks).")
    if not limit or limit >= len(chunks):
        return chunks
    seed = int(os.getenv("EVAL_SAMPLE_SEED", "42"))
    indices = random.Random(seed).sample(range(len(chunks)), limit)
    print(f"Sampling {limit} of {len(chunks)} chunks (seed {seed}).")
    return [chunks[i] for i in sorted(indices)]


def build_generator():
    provider = os.getenv("EVAL_PROVIDER", "gemini").strip().lower()
    if provider == "ollama":
        from langchain_huggingface import HuggingFaceEmbeddings

        model = os.getenv("EVAL_OLLAMA_MODEL") or os.getenv("LLM_MODEL_NAME", "qwen2.5:3b")
        embedding_model = os.getenv("EVAL_OLLAMA_EMBEDDING_MODEL")
        embeddings = (
            OllamaEmbeddings(model=embedding_model)
            if embedding_model
            else HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        )
        generator = TestsetGenerator.from_langchain(
            llm=RagasChatOllama(model=model, temperature=0, format="json", num_ctx=8192),
            embedding_model=embeddings,
        )
        workers = int(os.getenv("EVAL_MAX_WORKERS", "1"))
        if workers < 1:
            raise SystemExit("EVAL_MAX_WORKERS must be positive.")
        embedding_id = f"ollama/{embedding_model}" if embedding_model else f"hf/{embeddings.model_name}"
        return generator, f"ollama/{model}", embedding_id, RunConfig(max_workers=workers, timeout=600)
    if provider != "gemini":
        raise SystemExit("EVAL_PROVIDER must be gemini or ollama.")

    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in .env for test generation.")

    model = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash-lite")
    embedding_id = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    generator = TestsetGenerator.from_langchain(
        llm=ChatGoogleGenerativeAI(
            model=model,
            response_mime_type="application/json",
            google_api_key=key,
            temperature=0,
        ),
        embedding_model=GoogleGenerativeAIEmbeddings(
            model=embedding_id,
            google_api_key=key,
        ),
    )
    return generator, model, f"gemini/{embedding_id}", None


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Native RAGAS testset generator")
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("testset.generated.csv"))
    args = parser.parse_args()
    if args.size < 1 or args.output.suffix.lower() != ".csv":
        parser.error("Provide a positive --size and a CSV output file")
    if args.output.exists():
        parser.error("Choose a new --output to preserve the existing dataset")
    load_dotenv()
    chunks, _ = chunk_documents()
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    if not chunks:
        raise SystemExit("No usable Markdown chunks found in markdown_files/.")

    chunks = sample_chunks(chunks)
    generator, model, embedding_id, run_config = build_generator()
    transforms = default_transforms_for_prechunked(generator.llm, generator.embedding_model)
    for i, transform in enumerate(transforms):
        if isinstance(transform, SummaryExtractor):
            transforms[i] = CachedSummaryExtractor(
                llm=generator.llm, filter_nodes=transform.filter_nodes, model_name=model
            )
        elif isinstance(transform, Parallel):
            for j, inner in enumerate(transform.transformations):
                if isinstance(inner, EmbeddingExtractor):
                    transform.transformations[j] = CachedExtractor(inner, embedding_id)
                elif isinstance(inner, (ThemesExtractor, NERExtractor)):
                    transform.transformations[j] = CachedExtractor(inner, model)
    testset = generator.generate_with_chunks(
        chunks=chunks, testset_size=args.size, transforms=transforms, run_config=run_config
    )
    rows = annotate(testset.to_pandas().to_dict("records"), chunks)
    save(args.output, rows)
    print(testset.to_pandas().head())


if __name__ == "__main__":
    main()
