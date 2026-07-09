"""
LLM integration for sentence correction.

Uses Groq API via OpenAI-compatible SDK.

All network / API errors are caught and returned as human-readable strings
so the calling layer never has to deal with raw exceptions.
"""

import logging

import config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful assistant that corrects sign-language-interpreted text. "
    "The user will give you a raw sequence of letters and partial words captured "
    "from ASL hand signs. Your job is to:\n"
    "1. Fix spelling and grammar.\n"
    "2. Infer the intended sentence.\n"
    "3. Return ONLY the corrected sentence — no explanation, no extra text.\n\n"
    "Examples:\n"
    "Input: i am go school\n"
    "Output: I am going to school.\n\n"
    "Input: helo how r u\n"
    "Output: Hello, how are you?\n\n"
    "Input: plese hlp me\n"
    "Output: Please help me."
)


def _correct_with_groq(
    sentence: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
) -> tuple[str, bool]:
    """Call the Groq API via OpenAI-compatible SDK."""
    from openai import (
        OpenAI,
        AuthenticationError,
        RateLimitError,
        APITimeoutError,
        APIConnectionError,
        APIError,
    )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=config.GROQ_BASE_URL,
            timeout=timeout,
        )
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Correct this sign-language-interpreted text:\n{sentence}",
                },
            ],
        )

        corrected = response.choices[0].message.content.strip()
        logger.info("Groq correction: '%s' → '%s'", sentence, corrected)
        return corrected, True

    except AuthenticationError:
        msg = "Groq API authentication failed. Check your API key in config.py."
        logger.error(msg)
        return msg, False

    except RateLimitError:
        msg = "Groq API rate limit reached. Please wait and try again."
        logger.warning(msg)
        return msg, False

    except APITimeoutError:
        msg = "Groq API request timed out. Check your internet connection."
        logger.warning(msg)
        return msg, False

    except APIConnectionError:
        msg = "Cannot connect to Groq API. Check your internet connection."
        logger.warning(msg)
        return msg, False

    except APIError as exc:
        msg = f"Groq API error: {exc}"
        logger.error(msg)
        return msg, False

    except Exception as exc:
        msg = f"Unexpected error calling Groq API: {exc}"
        logger.exception(msg)
        return msg, False


def correct_sentence(
    sentence: str,
    api_key: str = "",
    model: str = "",
    max_tokens: int = 0,
    timeout: float = 0,
) -> tuple[str, bool]:
    """Send *sentence* to an LLM for grammar / spelling correction.

    Uses Groq API.

    Parameters
    ----------
    sentence : str
        Raw sentence captured from sign-language prediction.
    api_key : str
        Override API key (auto-detected if empty).
    model : str
        Override model name (auto-detected if empty).
    max_tokens : int
        Maximum response length (auto-detected if 0).
    timeout : float
        Request timeout in seconds (auto-detected if 0).

    Returns
    -------
    tuple[str, bool]
        ``(corrected_sentence, success)`` — on failure the first element
        contains a user-friendly error message.
    """
    sentence = sentence.strip()
    if not sentence:
        return "No sentence to correct.", False

    groq_key = api_key or config.GROQ_API_KEY
    if groq_key:
        logger.info("Using Groq API for sentence correction")
        return _correct_with_groq(
            sentence,
            api_key=groq_key,
            model=model or config.GROQ_MODEL,
            max_tokens=max_tokens or config.GROQ_MAX_TOKENS,
            timeout=timeout or config.GROQ_TIMEOUT,
        )

    msg = "No LLM API key configured. Set GROQ_API_KEY in config.py."
    logger.warning(msg)
    return msg, False
