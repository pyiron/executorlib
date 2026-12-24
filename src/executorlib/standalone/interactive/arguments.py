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

    def find_future_in_list(lst):
        for el in lst:
            if isinstance(el, Future):
                future_lst.append(el)
            elif isinstance(el, list):
                find_future_in_list(lst=el)
            elif isinstance(el, dict):
                find_future_in_list(lst=el.values())

    find_future_in_list(lst=args)
    find_future_in_list(lst=kwargs.values())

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

    def get_result(arg: list[Future] | Future) -> Any:
        if isinstance(arg, Future):
            return arg.result()
        elif isinstance(arg, list):
            return [get_result(arg=el) for el in arg]
        elif isinstance(arg, dict):
            return {k: get_result(arg=v) for k, v in arg.items()}
        else:
            return arg

    args = tuple([get_result(arg=arg) for arg in args])
    kwargs = {key: get_result(arg=value) for key, value in kwargs.items()}
    return args, kwargs
