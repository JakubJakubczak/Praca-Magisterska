import logging
from functools import wraps


# Set active model identifier once; it will be appended to generated artifact names.
MODEL_NAME = "resnet"

def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)

    return logger


def model_suffix() -> str:
    return f"_{MODEL_NAME}"


def with_model_suffix(stem: str, extension: str) -> str:
    return f"{stem}{model_suffix()}{extension}"


def log_call(logger: logging.Logger):
    """
    Decorator that logs before calling the function.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.info(f"Calling: {func.__name__} | args={args} | kwargs={kwargs}")
            return func(*args, **kwargs)
        return wrapper
    return decorator