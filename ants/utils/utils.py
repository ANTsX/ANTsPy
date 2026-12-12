__all__ = [
    'set_itk_default_threader', 'get_itk_default_threader',
    'set_itk_max_num_threads', 'get_itk_max_num_threads',
    'set_itk_default_num_threads', 'get_itk_default_num_threads',
]


from typing import Literal
from ants.internal import get_lib_fn


def set_itk_default_threader(threader: Literal['pool', 'platform', 'TBB']) -> None:
    """
    Sets the default threading library to be used when ants is calling ITK
    functions that support threading.

    The default threading library can be set via the environmental variable
    ``ITK_GLOBAL_DEFAULT_THREADER`` before ants is imported or via
    this function before the respective operation starts.

    Parameters
    ----------
    threader : string, one of {'pool', 'platform', 'TBB'}
        The threading library to be used by default.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_default_threader()
    'pool'
    >>> ants.set_itk_default_threader('platform')
    >>> ants.get_itk_default_threader()
    'platform'
    >>> ants.set_itk_default_threader('TBB')
    >>> ants.get_itk_default_threader()
    'TBB'
    >>> ants.set_itk_default_threader('pool')
    >>> ants.get_itk_default_threader()
    'pool'
    """
    itk_mapping = {'pool': 'Pool', 'platform': 'Platform', 'TBB': 'TBB'}
    if threader not in itk_mapping:
        raise ValueError(f"Got {threader}, but only {list(itk_mapping)} is allowed")

    libfn = get_lib_fn('setGlobalDefaultThreader')
    libfn(itk_mapping[threader])


def get_itk_default_threader() -> Literal['pool', 'platform', 'TBB', 'unknown']:
    """
    Gets the default threading library set to be used when ants is calling ITK
    functions that support threading.

    Returns
    -------
    threader : string, one of {'pool', 'platform', 'TBB', 'unknown'}
        The threading library set to be used by default.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_max_num_threads()
    20
    """
    libfn = get_lib_fn('getGlobalDefaultThreader')
    result = libfn()
    itk_mapping = {'Pool': 'pool', 'Platform': 'platform', 'TBB': 'TBB', 'Unknown': 'unknown'}
    return itk_mapping.get(result, result)


def set_itk_max_num_threads(num_threads: int) -> None:
    """
    Sets the maximum number of threads that can be used when ants is calling
    ITK functions that support threading. Calling `set_itk_default_num_threads`
    with a larger number, will clamp it to this value.

    Parameters
    ----------
    num_threads : int
        The maximum number of threads that can be used.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_max_num_threads()
    128
    >>> ants.get_itk_default_num_threads()
    20
    >>> ants.set_itk_max_num_threads(12)
    >>> ants.get_itk_default_num_threads()
    12
    >>> ants.set_itk_max_num_threads(18)
    >>> ants.get_itk_default_num_threads()
    12
    >>> ants.set_itk_default_num_threads(15)
    >>> ants.get_itk_max_num_threads()
    18
    >>> ants.get_itk_default_num_threads()
    15
    """
    libfn = get_lib_fn('setGlobalMaximumNumberOfThreads')
    libfn(num_threads)


def get_itk_max_num_threads() -> int:
    """
    Gets the maximum number of threads ants is currently set to be able to use
    when using ITK functions that support threaded operations.

    Returns
    -------
    num_threads : int
        The current number of maximum threads usable.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_max_num_threads()
    128
    """
    libfn = get_lib_fn('getGlobalMaximumNumberOfThreads')
    return libfn()


def set_itk_default_num_threads(num_threads: int) -> None:
    """
    Sets the default number of threads to be used when ants is calling ITK
    functions that support threading.

    The number of threads can be set via the environmental variable
    ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`` before ants is imported or via
    this function before the respective operation starts.

    It is clamped to `[1, GlobalMaximumNumberOfThreads]` (set via
    `set_itk_max_num_threads`) so be sure to check
    `get_itk_default_num_threads` for the actual default used.

    Parameters
    ----------
    num_threads : int
        The number of threads to use by default.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_default_num_threads()
    20
    >>> ants.set_itk_default_num_threads(4)
    >>> ants.get_itk_default_num_threads()
    4
    """
    libfn = get_lib_fn('setGlobalDefaultNumberOfThreads')
    libfn(num_threads)


def get_itk_default_num_threads() -> int:
    """
    Gets the default number of threads ants is currently set to use when using
    ITK functions that support threaded operations.

    Returns
    -------
    num_threads : int
        The current number of default threads to use.

    Examples
    --------
    >>> import ants
    >>> ants.get_itk_default_num_threads()
    20
    """
    libfn = get_lib_fn('getGlobalDefaultNumberOfThreads')
    return libfn()
