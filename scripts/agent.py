"""
Doc-reading agent that answers questions using documentation from a GitHub repository.

The agent loads documentation files from a local repo clone and uses them as
context to answer user questions, simulating an AI agent that can navigate
and process repository documentation.
"""

import os
import time
from pathlib import Path

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import FunctionTool, ListSortOrder, ToolSet
from azure.core.credentials import AccessToken
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

REPO_PATH = Path(os.environ["REPO_PATH"])
MAX_DOC_CHARS = 60_000  # stay within token limits


class _ApiKeyCredential:
    """Wraps an API key as a TokenCredential for AgentsClient."""

    def __init__(self, key: str):
        self._key = key

    def get_token(self, *scopes, **kwargs):
        return AccessToken(self._key, int(time.time()) + 86_400)


def read_doc(relative_path: str) -> str:
    """Read a documentation file from the repository.

    Args:
        relative_path: Path relative to the repo root (e.g. 'sdk/storage/azure-storage-blob/README.md').
    """
    full_path = REPO_PATH / relative_path
    if not full_path.is_file():
        return f"Error: file not found at {relative_path}"
    try:
        text = full_path.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS] + "\n\n... [truncated]"
        return text
    except Exception as exc:
        return f"Error reading {relative_path}: {exc}"


def list_docs(directory: str = "") -> str:
    """List documentation files (.md) under a repo directory.

    Args:
        directory: Directory relative to the repo root. Defaults to root.
    """
    directory = directory or ""
    target = (REPO_PATH / directory).resolve()
    if not target.is_dir() or not str(target).startswith(str(REPO_PATH.resolve())):
        return f"Error: directory not found or outside repo at {directory}"
    results = []
    try:
        for p in sorted(target.rglob("*.md")):
            if p.is_file():
                results.append(str(p.relative_to(REPO_PATH)))
            if len(results) >= 200:
                results.append("... (truncated, too many files)")
                break
    except PermissionError:
        pass
    return "\n".join(results) if results else "No documentation files found."


def get_agents_client() -> AgentsClient:
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    credential = _ApiKeyCredential(api_key) if api_key else DefaultAzureCredential()
    return AgentsClient(
        endpoint=os.environ["PROJECT_ENDPOINT"],
        credential=credential,
        credential_scopes=["https://cognitiveservices.azure.com/.default"],
        api_version="2025-03-01-preview",
    )


def _build_toolset() -> ToolSet:
    functions = FunctionTool([read_doc, list_docs])
    toolset = ToolSet()
    toolset.add(functions)
    return toolset


def create_doc_agent(client: AgentsClient):
    """Create an agent equipped with doc-reading tools."""
    toolset = _build_toolset()
    client.enable_auto_function_calls(toolset)

    agent = client.create_agent(
        model=os.environ["MODEL_DEPLOYMENT_NAME"],
        name="doc-reader-agent",
        instructions=(
            "You are a documentation expert for the Azure SDK for Python repository. "
            "Use the provided tools to read and navigate repository documentation files. "
            "When answering questions:\n"
            "1. First use list_docs to discover relevant files if you don't know the path.\n"
            "2. Use read_doc to read the actual content of documentation files.\n"
            "3. Base your answers only on the documentation content you retrieve.\n"
            "4. Cite the file path when referencing specific documentation.\n"
            "5. If you cannot find the answer in the docs, say so clearly."
        ),
        toolset=toolset,
    )
    return agent


def query_agent(client: AgentsClient, agent, query: str, max_retries: int = 3) -> str:
    """Send a query to the agent and return the text response."""
    from azure.core.exceptions import HttpResponseError

    for attempt in range(max_retries):
        try:
            thread = client.threads.create()
            client.messages.create(
                thread_id=thread.id, role="user", content=query
            )
            run = client.runs.create_and_process(
                thread_id=thread.id, agent_id=agent.id
            )
        except HttpResponseError as exc:
            if attempt < max_retries - 1:
                wait = 30 * (attempt + 1)
                print(f"  HTTP error ({exc.error}), retrying in {wait}s...")
                time.sleep(wait)
                continue
            return f"[Agent HTTP error: {exc.message}]"
        if run.status == "failed":
            err = str(run.last_error)
            if "rate_limit" in err and attempt < max_retries - 1:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited, retrying in {wait}s...")
                time.sleep(wait)
                continue
            return f"[Agent run failed: {run.last_error}]"
        break

    messages = client.messages.list(
        thread_id=thread.id, order=ListSortOrder.ASCENDING
    )
    # Return the last assistant message
    for msg in reversed(list(messages)):
        if msg.role == "assistant" and msg.text_messages:
            return msg.text_messages[-1].text.value
    return "[No response from agent]"


if __name__ == "__main__":
    client = get_agents_client()
    agent = create_doc_agent(client)
    print(f"Agent created: {agent.name} (ID: {agent.id})")

    try:
        while True:
            q = input("\nQuestion (or 'quit'): ")
            if q.strip().lower() in ("quit", "exit", "q"):
                break
            print("\n" + query_agent(client, agent, q))
    finally:
        client.delete_agent(agent.id)
        print("Agent cleaned up.")
