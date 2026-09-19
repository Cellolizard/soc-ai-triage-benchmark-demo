"""Format safe explanations for recorded run failures."""


def failure_message(code: str, stage_id: str, exception_type: str) -> str:
    """Return a readable explanation without exposing provider response data.

    Args:
        code: Stable failure code stored in the run record.
        stage_id: Identifier of the failed execution stage.
        exception_type: Safe exception class name stored in the run record.

    Returns:
        A concise explanation for the CLI or dashboard.
    """
    if code == "provider_max_tokens_exceeded":
        return (
            "TypeSafe rejected the request with max_tokens_exceeded. The request included "
            "the configured full SOP context; no shorter-context retry was attempted."
        )
    return f"Run failed at {stage_id}: {code} ({exception_type})."
