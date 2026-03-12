import time
import inspect
from functools import wraps


def time_operation_duration_in_seconds(operation_name: str):
    """Time function in seconds.
    
    Args:
    ----
        operation_name: str - name of the operation being timed.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            all_params = dict(bound.arguments)
            logger = all_params.get("logger")
            try:
                start = time.time()
                result = func(*args, **kwargs)
                end = time.time()
                logger.info(f"{operation_name} took {end - start} seconds.")
            except Exception as e:
                logger.error(e)
                raise e

            return result
        return wrapper
    return decorator
