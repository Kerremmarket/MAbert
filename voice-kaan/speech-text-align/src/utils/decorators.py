import warnings

# Decorators
def deprecated(message: str):
    def decorator(func):
        def wrapper(*args, **kwargs):
            warnings.simplefilter('always', DeprecationWarning)
            warnings.warn(message, DeprecationWarning)
            return func(*args, **kwargs)
        return wrapper
    return decorator

def testing_phase(message: str):
    def decorator(func):
        def wrapper(*args, **kwargs):
            warnings.simplefilter('always', UserWarning)  # Use UserWarning for custom warnings
            warnings.warn(message, UserWarning)
            return func(*args, **kwargs)
        return wrapper
    return decorator