import os
import sys
import datetime
from vybz.agent import Agent
from vybz.context_engine import CodeBase
import vybz.ui as ui
from vybz.services.context import ContextAssembler
from pathlib import Path
from typing import List, Optional, Any

from vybz.provider import Provider


def get_models(provider: Provider, client: Any) -> List[str]:
    """
    Retrieves a list of available model names from the provider.

    Args:
        provider: The LLM provider instance.
        client: An initialized provider client.

    Returns:
        List[str]: A list of model identifiers.

    Raises:
        RuntimeError: If the API call fails.
    """
    try:
        return provider.list_models(client)
    except Exception as e:
        raise RuntimeError(f"Failed to fetch models: {str(e)}") from e

def generate_and_continuous_log(
    provider: Provider,
    client: Any,
    model_id: str,
    agent: Agent,
    intent: str,
    codebase: Optional[CodeBase] = None,
    log_file_path: str = "interaction_log.txt"
) -> str:
    """
    Generates content via the provider, streams response to stdout,
    and continuously appends output to a specific log file with timestamps.

    Args:
        provider: The LLM provider instance.
        client: Configured provider client instance.
        model_id: Target model ID.
        agent: The Agent instance defining the persona.
        intent: User input prompt/intent.
        codebase: Optional CodeBase snapshot to inject into the LLM context.
        log_file_path: Path to the log file. Created if non-existent.

    Returns:
        The complete generated text response.

    Raises:
        IOError: If file operations fail.
        Exception: If the API call fails.
    """
    log_path = Path(log_file_path)
    timestamp_iso = datetime.datetime.now().isoformat()
    timestamp_display = datetime.datetime.now().strftime("%H:%M:%S")

    # Delegate System Prompt construction to Shared Service
    sys_instructions = ContextAssembler.build_system_instruction(agent, codebase)

    # Render UI Header (Visual Only)
    ui.render_header(
        agent_name=agent.get_identity(),
        model_id=model_id,
        intent=intent,
        timestamp=timestamp_display
    )
    ui.print_system("Stream initialized...")


    # Header emphasizes Agent Identity and Intent, not the boilerplate system prompt
    raw_header = (
        f"\n\n{'='*60}\n"
        f"TIMESTAMP: {timestamp_iso}\n"
        f"MODEL:     {model_id}\n"
        f"AGENT:     {agent.get_identity()}\n"
        f"INTENT:    {intent}\n"
        f"{'='*60}\n"
        f"RESPONSE:\n"
    )

    full_response = []

    try:
        # Ensure parent directory exists
        if not log_path.parent.exists():
            log_path.parent.mkdir(parents=True, exist_ok=True)

        # Open file in append mode. We keep it open during the stream to ensure
        # "continuous" appending as chunks arrive.
        with open(log_path, "a", encoding="utf-8") as f:
            # Write metadata header to log
            f.write(raw_header)

            # Execute generation with streaming via provider
            for chunk_text in provider.generate_stream(
                client=client,
                model=model_id,
                contents=intent,
                system_instruction=sys_instructions,
            ):
                # Echo to Standard Out via UI (Styled)
                ui.stream_chunk(chunk_text)

                # Append to Log File immediately
                f.write(chunk_text)

                # Accumulate for return
                full_response.append(chunk_text)

            # Trailing newline for log file readability
            f.write("\n")
            print() # Trailing newline for stdout

    except Exception as e:
        error_msg = f"Failed during generation/logging: {str(e)}"
        ui.print_error(error_msg)

        # Attempt to log the error if file system is accessible
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(error_msg)
        except IOError:
            pass
        raise e

    return "".join(full_response)
