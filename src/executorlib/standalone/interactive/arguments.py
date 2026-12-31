from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from typing import Any


def get_future_objects_from_input(args: tuple, kwargs: dict):
    """
    Check the input parameters if they contain future objects and which of these future objects are executed

    Args:
        args (tuple): function arguments
        kwargs (dict): function keyword arguments

    Returns:
        list, boolean: list of future objects and boolean flag if all future objects are already done
    """
    future_lst = []

    def find_future(arg: Any, parents: tuple = ()):
        if isinstance(arg, Future):
            future_lst.append(arg)
        elif isinstance(arg, (list, tuple, dict)) and not _is_in(arg, parents):
            for el in arg.values() if isinstance(arg, dict) else arg:
                find_future(arg=el, parents=(*parents, arg))

    find_future(arg=args)
    find_future(arg=kwargs)

    return future_lst


def check_list_of_futures_is_done(future_lst: list[Future]) -> bool:
    """
    Check if all future objects in the list of future objects are done

    Args:
        future_lst (list): list of future objects

    Returns:
        bool: True if all future objects in the list of future objects are done, False otherwise
    """
    return len([future for future in future_lst if future.done()]) == len(future_lst)


def get_exception_lst(future_lst: list[Future]) -> list:
    """
    Get list of exceptions raised by the future objects in the list of future objects

    Args:
        future_lst (list): list of future objects

    Returns:
        list: list of exceptions raised by the future objects in the list of future objects, with a CancelledError for
              each cancelled future object. Returns empty list if no exception was raised.
    """
    exception_lst = [get_exception(future_obj=f) for f in future_lst]
    return [excp for excp in exception_lst if excp is not None]


def get_exception(future_obj: Future) -> BaseException | None:
    """
    Get the exception of a future object without waiting for the future object to complete

    Args:
        future_obj (Future): future object

    Returns:
        BaseException: exception raised by the future object, CancelledError if the future object was cancelled and None
                       if the future object is not done yet or completed successfully.
    """
    if not future_obj.done():
        return None
    try:
        return future_obj.exception()
    except CancelledError as error:
        return error


def check_exception_was_raised(future_obj: Future) -> bool:
    """
    Check if exception was raised by future object or the future object was cancelled

    Args:
        future_obj (Future): future object

    Returns:
        bool: True if exception was raised or the future object was cancelled, False otherwise
    """
    return get_exception(future_obj=future_obj) is not None


def update_futures_in_input(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """
    Evaluate future objects in the arguments and keyword arguments by calling future.result()

    Args:
        args (tuple): function arguments
        kwargs (dict): function keyword arguments

    Returns:
        tuple, dict: arguments and keyword arguments with each future object in them being evaluated
    """

    def get_result(arg: Any) -> Any:
        return arg.result() if isinstance(arg, Future) else arg

    args = tuple([convert_nested(arg=arg, convert=get_result) for arg in args])
    kwargs = {
        key: convert_nested(arg=value, convert=get_result)
        for key, value in kwargs.items()
    }
    return args, kwargs


def convert_nested(arg: Any, convert: Callable, parents: tuple = ()) -> Any:
    """
    Apply a function to an argument, or to each element if the argument is a list, tuple or dictionary, which can be
    nested.

    Args:
        arg (Any): function argument
        convert (Callable): function to convert a single element, it returns the same object if there is nothing to do
        parents (tuple): containers around the argument, a container which contains itself is not followed again

    Returns:
        Any: converted argument, a list, tuple or dictionary without any converted element is returned unchanged
    """
    if _is_in(arg, parents):
        return arg
    elif isinstance(arg, dict):
        value_dict = {
            k: convert_nested(arg=v, convert=convert, parents=(*parents, arg))
            for k, v in arg.items()
        }
        return arg if all(value_dict[k] is v for k, v in arg.items()) else value_dict
    elif isinstance(arg, (list, tuple)):
        value_lst = [
            convert_nested(arg=el, convert=convert, parents=(*parents, arg))
            for el in arg
        ]
        if all(new is old for new, old in zip(value_lst, arg, strict=True)):
            return arg
        elif isinstance(arg, list):
            return value_lst
        else:  # _make() is the constructor of a namedtuple
            return getattr(arg, "_make", tuple)(value_lst)
    else:
        return convert(arg)


def _is_in(arg: Any, parents: tuple) -> bool:
    return any(arg is parent for parent in parents)
