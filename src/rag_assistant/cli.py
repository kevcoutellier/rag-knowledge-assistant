"""Command-line interface: rag ingest / rag ask / rag eval."""

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(help="RAG Knowledge Assistant CLI", no_args_is_help=True)
console = Console()


@app.command()
def ingest(path: Path = typer.Argument(..., exists=True, help="File or directory to ingest")):
    """Load, chunk and index documents into ChromaDB."""
    from .ingest import chunk_documents, load_documents
    from .vectorstore import index_documents

    with console.status("Loading documents..."):
        docs = load_documents(path)
    if not docs:
        console.print("[red]No supported documents found (.pdf, .md, .txt)[/red]")
        raise typer.Exit(1)
    with console.status(f"Chunking and indexing {len(docs)} documents..."):
        indexed = index_documents(chunk_documents(docs))
    console.print(f"[green]✓[/green] {len(docs)} documents → {indexed} chunks indexed")


@app.command()
def ask(question: str = typer.Argument(..., help="Your question")):
    """Ask a question against the indexed knowledge base."""
    from .graph import ask as run_ask

    with console.status("Thinking..."):
        result = run_ask(question)
    console.print(Panel(result["answer"], title="Answer", border_style="cyan"))
    if result["sources"]:
        console.print("[dim]Sources:[/dim]", ", ".join(result["sources"]))
    console.print(
        f"[dim]grounded={result['grounded']} rewrites={result['rewrites']}[/dim]"
    )


@app.command("eval")
def eval_cmd(
    dataset: Path = typer.Argument(..., exists=True, help="JSONL with question/ground_truth"),
    output: Path = typer.Option(Path("eval/results"), help="Output directory"),
):
    """Run RAGAS evaluation against a QA dataset."""
    import sys

    sys.path.insert(0, "eval")
    from evaluate import run_evaluation  # type: ignore

    run_evaluation(dataset, output)


if __name__ == "__main__":
    app()
