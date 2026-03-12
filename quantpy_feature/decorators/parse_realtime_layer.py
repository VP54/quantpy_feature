from typing import Callable
import inspect


def parse_current_layer(func: Callable):
    """Parse data coming into calculation.

    If there is a current_layer parameter specified, first parse data
    in order to normalize data for feature calculation.
    
    Args:
    ----
        func: Callable
    
    """
    sig = inspect.signature(func)

    def get_params(sig, *args, **kwargs):
        """Get params from function."""
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        return params

    def wrapper(*args, **kwargs):
        params = get_params(sig, *args, **kwargs)
        print(f"params: {params}")
        
        result = func(*args, **kwargs)
        return result

    return wrapper
