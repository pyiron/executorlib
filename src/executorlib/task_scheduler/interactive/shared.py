import contextlib
import os
import queue
import time
from concurrent.futures import Future
from concurrent.futures._base import PENDING

from executorlib.standalone.interactive.communication import (
    ExecutorlibSocketError,
    SocketInterface,
)
from executorlib.standalone.serialize import _serialize_funct_with_tracker


def execute_task_dict(
    task_dict: dict,
    future_obj: Future,
    interface: SocketInterface,
    cache_directory: str | None = None,
    cache_key: str | None = None,
    error_log_file: str | None = None,
) -> bool:
    """
    Execute the task in the task_dict by communicating it via the interface.

    Args:
        task_dict (dict): task submitted to the executor as dictionary. This dictionary has the following keys
                          {"fn": Callable, "args": (), "kwargs": {}, "resource_dict": {}}
        future_obj (Future): A Future representing the given call.
        interface (SocketInterface): socket interface for zmq communication
        cache_directory (str, optional): The directory to store cache files. Defaults to "executorlib_cache".
        cache_key (str, optional): By default the cache_key is generated based on the function hash, this can be
                                  overwritten by setting the cache_key.
        error_log_file (str): Name of the error log file to use for storing exceptions raised by the Python functions
                              submitted to the Executor.

    Returns:
        bool: True if the task was submitted successfully, False otherwise.
    """
    if not future_obj.done() and future_obj.set_running_or_notify_cancel():
        if error_log_file is not None:
            task_dict["error_log_file"] = error_log_file
        if cache_directory is None:
            return _execute_task_without_cache(
                interface=interface, task_dict=task_dict, future_obj=future_obj
            )
        else:
            return _execute_task_with_cache(
                interface=interface,
                task_dict=task_dict,
                cache_directory=cache_directory,
                cache_key=cache_key,
                future_obj=future_obj,
            )
    else:
        return True


def task_done(future_queue: queue.Queue):
    """
    Mark the current task as done in the current queue.

    Args:
        future_queue (queue): Queue of task dictionaries waiting for execution.
    """
    with contextlib.suppress(ValueError):
        future_queue.task_done()


def reset_task_dict(future_obj: Future, future_queue: queue.Queue, task_dict: dict):
    """
    Reset the task dictionary for resubmission to the queue.

    Args:
        future_obj (Future): A Future representing the given call.
        future_queue (queue): Queue of task dictionaries waiting for execution.
        task_dict (dict): task submitted to the executor as dictionary. This dictionary has the following keys
                          {"fn": Callable, "args": (), "kwargs": {}, "resource_dict": {}}

    Returns:
        bool: True if the task was submitted successfully, False otherwise.
    """
    future_obj._state = PENDING
    task_done(future_queue=future_queue)
    future_queue.put(task_dict | {"future": future_obj})


def _execute_task_without_cache(
    interface: SocketInterface, task_dict: dict, future_obj: Future
) -> bool:
    """
    Execute the task in the task_dict by communicating it via the interface.

    Args:
        interface (SocketInterface): socket interface for zmq communication
        task_dict (dict): task submitted to the executor as dictionary. This dictionary has the following keys
                          {"fn": Callable, "args": (), "kwargs": {}, "resource_dict": {}}
        future_obj (Future): A Future representing the given call.

    Returns:
        bool: True if the task was submitted successfully, False otherwise.
    """
    try:
        output = interface.send_and_receive_dict(input_dict=task_dict)
    except Exception as e:
        future_obj.set_exception(exception=e)
    else:
        if "result" in output:
            future_obj.set_result(output["result"])
        elif isinstance(output["error"], ExecutorlibSocketError):
            return False
        else:
            future_obj.set_exception(exception=output["error"])
    return True


def _execute_task_with_cache(
    interface: SocketInterface,
    task_dict: dict,
    future_obj: Future,
    cache_directory: str,
    cache_key: str | None = None,
) -> bool:
    """
    Execute the task in the task_dict by communicating it via the interface using the cache in the cache directory.

    Args:
        interface (SocketInterface): socket interface for zmq communication
        task_dict (dict): task submitted to the executor as dictionary. This dictionary has the following keys
                          {"fn": Callable, "args": (), "kwargs": {}, "resource_dict": {}}
        future_obj (Future): A Future representing the given call.
        cache_directory (str): The directory to store cache files.
        cache_key (str, optional): By default the cache_key is generated based on the function hash, this can be
                                  overwritten by setting the cache_key.
    """
    from executorlib.standalone.hdf import dump, get_cache_files, get_output

    task_key, data_dict, serialize_exception, class_tracker_map = (
        _serialize_funct_with_tracker(
            fn=task_dict["fn"],
            fn_args=task_dict["args"],
            fn_kwargs=task_dict["kwargs"],
            resource_dict=task_dict.get("resource_dict", {}),
            cache_key=cache_key,
        )
    )
    if serialize_exception is not None:
        future_obj.set_exception(exception=serialize_exception)
    else:
        file_name = os.path.abspath(os.path.join(cache_directory, task_key + "_o.h5"))
        exec_flag = False
        if file_name in get_cache_files(cache_directory=cache_directory):
            try:
                exec_flag, no_error_flag, result = get_output(
                    file_name=file_name,
                    class_tracker_map=class_tracker_map,
                )
            except Exception as e:
                # Fail only the current task, never the worker thread, e.g. when the
                # cache file is damaged.
                future_obj.set_exception(exception=e)
                return True
        if not exec_flag:
            time_start = time.time()
            try:
                output = interface.send_and_receive_dict(input_dict=task_dict)
            except Exception as e:
                future_obj.set_exception(exception=e)
                return True
            if "result" in output:
                data_dict["output"] = output["result"]
                data_dict["runtime"] = time.time() - time_start
                try:
                    dump(file_name=file_name, data_dict=data_dict)
                except Exception as e:
                    future_obj.set_exception(exception=e)
                else:
                    future_obj.set_result(output["result"])
            elif isinstance(output["error"], ExecutorlibSocketError):
                return False
            else:
                future_obj.set_exception(exception=output["error"])
        elif no_error_flag:
            future_obj.set_result(result)
        else:
            future_obj.set_exception(exception=result)
    return True
