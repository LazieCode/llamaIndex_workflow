import os
import sys
import argparse
from pathlib import Path

# LlamaIndex core
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter

# OpenAI LLM + Embeddings integrations
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv
import os

def ensure_api_key():
    """Ensure OPENAI_API_KEY is available."""
    # Load .env if present
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it first, e.g.:\n"
            "  export OPENAI_API_KEY=your_api_key_here"
        )


def load_documents(pdf_path: Path):
    """Load and parse the given PDF into LlamaIndex documents.

    Args:
        pdf_path: Path to the PDF file.
    Returns:
        List of Document objects.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = SimpleDirectoryReader(input_files=[str(pdf_path)])
    documents = reader.load_data()
    return documents


def build_index_from_pdf(pdf_path: Path, chunk_size: int = 1024):
    """Build a vector index from a PDF file.

    Args:
        pdf_path: Path to the PDF.
        chunk_size: Character chunk size for splitting.
    Returns:
        (index, query_engine)
    """
    # Configure LLM + Embeddings
    Settings.llm = OpenAI(model="gpt-3.5-turbo")
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

    # Load and chunk
    documents = load_documents(pdf_path)
    nodes = SentenceSplitter(chunk_size=chunk_size).get_nodes_from_documents(documents)

    # Create vector index and query engine
    vector_index = VectorStoreIndex(nodes)
    query_engine = vector_index.as_query_engine()
    return vector_index, query_engine

def print_response(resp):
    print(len(resp.source_nodes))

    print("Source Nodes")
    print("="*50)

    for i, node in enumerate(resp.source_nodes):
        print(f"Node {i+1}: ")
        print(f"Score: {node.score}")
        print(f"Text: {node.text}")
        print(f"Metadata: {node.metadata}")
        print("-"*50)

def interactive_loop(query_engine):
    """Simple REPL for querying the engine."""
    print("RAG ready. Ask questions about the PDF. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", ":q"}:
            print("Goodbye!")
            break
        resp = query_engine.query(q)
        print_response(resp)
        print(f"\nAssistant: {resp}\n")


def main():
    parser = argparse.ArgumentParser(description="RAG over text.pdf using LlamaIndex")
    parser.add_argument(
        "--pdf",
        type=str,
        default="text.pdf",
        help="Path to the PDF (default: text.pdf in project root)",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Optional one-shot question to ask without starting REPL",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1024,
        help="SentenceSplitter chunk size (default: 1024)",
    )
    args = parser.parse_args()

    ensure_api_key()

    project_root = Path(__file__).resolve().parent
    pdf_path = (project_root / args.pdf).resolve()

    vector_index, query_engine = build_index_from_pdf(pdf_path, chunk_size=args.chunk_size)

    # print_embeddings(vector_index, query_engine)

    if args.ask:
        resp = query_engine.query(args.ask)
        print(resp)
    else:
        interactive_loop(query_engine)


if __name__ == "__main__":
    main()


# for agentic rag example: https://vizuara.substack.com/p/vizuara-ai-agents-bootcamp-day-7

