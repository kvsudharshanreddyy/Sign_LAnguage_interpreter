"""
LLM integration for sentence correction via the Grok API (xAI).

Uses the OpenAI-compatible SDK pointed at https://api.x.ai/v1.
All network / API errors are caught and returned as human-readable strings
so the calling layer never has to deal with raw exceptions.
"""

import logging

from openai import OpenAI, AuthenticationError, RateLimitError, APITimeoutError, APIConnectionError, APIError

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


def correct_sentence(
    sentence: str,
    api_key: str = "",
    model: str = config.GROK_MODEL,
    max_tokens: int = config.GROK_MAX_TOKENS,
    timeout: float = config.GROK_TIMEOUT,
) -> tuple[str, bool]:
    """Send *sentence* to Grok for grammar / spelling correction.

    Parameters
    ----------
    sentence : str
        Raw sentence captured from ASL prediction.
    api_key : str
        xAI API key.  Falls back to ``config.GROK_API_KEY`` if empty.
    model : str
        Grok model identifier.
    max_tokens : int
        Maximum response length.
    timeout : float
        Request timeout in seconds.

    Returns
    -------
    tuple[str, bool]
        ``(corrected_sentence, success)`` — on failure the first element
        contains a user-friendly error message.
    """
    key = api_key or config.GROK_API_KEY
    if not key:
        msg = "Grok API key is not configured. Please set it in config.py."
        logger.warning(msg)
        return msg, False

    sentence = sentence.strip()
    if not sentence:
        return "No sentence to correct.", False

    try:
        client = OpenAI(
            api_key=key,
            base_url=config.GROK_BASE_URL,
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
        logger.info("LLM correction: '%s' → '%s'", sentence, corrected)
        return corrected, True

    except AuthenticationError:
        msg = "Grok API authentication failed. Check your API key in config.py."
        logger.error(msg)
        return msg, False

    except RateLimitError:
        msg = "Grok API rate limit reached. Please wait and try again."
        logger.warning(msg)
        return msg, False

    except APITimeoutError:
        msg = "Grok API request timed out. Check your internet connection."
        logger.warning(msg)
        return msg, False

    except APIConnectionError:
        msg = "Cannot connect to Grok API. Check your internet connection."
        logger.warning(msg)
        return msg, False

    except APIError as exc:
        msg = f"Grok API error: {exc}"
        logger.error(msg)
        return msg, False

    except Exception as exc:
        msg = f"Unexpected error calling Grok API: {exc}"
        logger.exception(msg)
        return msg, False
