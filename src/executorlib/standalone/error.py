import pickle
import traceback

import cloudpickle


def backend_write_error_file(error: Exception, apply_dict: dict) -> None:
    """
    Write an error to a file if specified in the apply_dict.

    Args:
        error (Exception): The error to be written.
        apply_dict (dict): Dictionary containing additional parameters.

    Returns:
        None
    """
    error_log_file = apply_dict.get("error_log_file")
    if error_log_file is not None:
        with open(error_log_file, "a") as f:
            f.write("function: " + str(apply_dict["fn"]) + "\n")
            f.write("args: " + str(apply_dict["args"]) + "\n")
            f.write("kwargs: " + str(apply_dict["kwargs"]) + "\n")
            traceback.print_exception(error, file=f)


def get_serializable_error(error: Exception) -> Exception:
    """
    Return the error if it can be transferred to another process. Exceptions with a custom __init__() can often be
    serialized, but not loaded again, so both steps are tested.

    Args:
        error (Exception): The error raised during the execution of the function.

    Returns:
        Exception: The error itself or a PicklingError which contains the type and the message of the error as text.
    """
    try:
        cloudpickle.loads(cloudpickle.dumps(error))
    except BaseException as reason:  # loading can also raise e.g. SystemExit
        return get_pickling_error(reason=reason, original=error)
    return error


def get_pickling_error(
    reason: BaseException, original: Exception | None = None
) -> pickle.PicklingError:
    """
    Describe why a return value or an exception cannot be serialized. Only text is included, so the returned error can
    always be serialized.

    Args:
        reason (BaseException): The error raised during the serialization.
        original (Exception, optional): The exception which cannot be serialized, None for a return value.

    Returns:
        pickle.PicklingError: The error to be sent instead of the return value or the exception.
    """
    reason_str = _format_error(error=reason)
    if original is not None:
        return pickle.PicklingError(
            f"The function raised an exception which cannot be serialized ({reason_str}): "
            f"{_format_error(error=original)}"
        )
    return pickle.PicklingError(
        f"The return value of the function cannot be serialized: {reason_str}"
    )


def _format_error(error: BaseException) -> str:
    return "".join(traceback.format_exception_only(error)).strip()
