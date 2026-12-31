import contextlib
import os
import queue
import subprocess
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from time import sleep
from typing import Any

from executorlib.standalone.command import get_cache_execute_command
from executorlib.standalone.hdf import get_cache_files, get_output, get_queue_id
from executorlib.standalone.serialize import _serialize_funct_with_tracker
from executorlib.task_scheduler.file.spawner_subprocess import subprocess_terminate


class FutureItem:
    def __init__(self, file_name: str, selector: int | str | None = None):
        """
        Initialize a FutureItem object.

        Args:
            file_name (str): The name of the file.
            selector (int | str, optional): The selector to select a specific part of the result. Defaults to None.

        """
        self._file_name = file_name
        self._selector = selector

    def result(self) -> Any:
        """
        Get the result of the future item.

        Returns:
            str: The result of the future item.

        """
        exec_flag, no_error_flag, result = get_output(file_name=self._file_name)
        if exec_flag and no_error_flag:
            if self._selector is not None:
                return result[self._selector]
            else:
                return result
        elif exec_flag:
            raise result
        else:
            return self.result()

    def done(self) -> bool:
        """
        Check if the future item is done.

        Returns:
            bool: True if the future item is done, False otherwise.

        """
        return get_output(file_name=self._file_name)[0]


def execute_tasks_h5(
    future_queue: queue.Queue,
    execute_function: Callable,
    executor_kwargs: dict,
    terminate_function: Callable | None = None,
    validate_function: Callable | None = None,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
    disable_dependencies: bool = False,
    pmi_mode: str | None = None,
    wait: bool = True,
    refresh_rate: float = 0.01,
) -> None:
    """
    Execute tasks stored in a queue using HDF5 files.

    Args:
        future_queue (queue.Queue): The queue containing the tasks.
        executor_kwargs (dict): A dictionary of executor arguments required by the task. With the following keys:
                              - cores (int): number of MPI cores to be used for each function call
                              - cwd (str/None): current working directory where the parallel python task is executed
        execute_function (Callable): The function to execute the tasks.
        terminate_function (Callable): The function to terminate the tasks.
        validate_function (Callable): The function to validate the tasks.
        pysqa_config_directory (str, optional): path to the pysqa config directory (only for pysqa based backend).
        backend (str, optional): name of the backend used to spawn tasks.
        disable_dependencies (boolean): Disable resolving future objects during the submission.
        pmi_mode (str): PMI interface to use (OpenMPI v5 requires pmix) default is None (Flux only)
        wait (bool): Whether to wait for the completion of all tasks before shutting down the executor.
        refresh_rate (float): The rate at which to refresh the result. Defaults to 0.01.

    Returns:
        None

    """
    memory_dict: dict = {}
    process_dict: dict = {}
    cache_dir_dict: dict = {}
    file_name_dict: dict = {}
    duplicate_dict: dict = {}
    status_check_dict: dict = {}
    class_tracker_dict: dict[str, dict[str, Any]] = {}
    while True:
        task_dict = None
        with contextlib.suppress(queue.Empty):
            task_dict = future_queue.get_nowait()
        if task_dict is not None and "shutdown" in task_dict and task_dict["shutdown"]:
            _shutdown_executor(
                wait=wait and task_dict["wait"],
                cancel_futures=task_dict.get("cancel_futures", False),
                memory_dict=memory_dict,
                process_dict=process_dict,
                duplicate_dict=duplicate_dict,
                cache_dir_dict=cache_dir_dict,
                status_check_dict=status_check_dict,
                class_tracker_dict=class_tracker_dict,
                terminate_function=terminate_function,
                validate_function=validate_function,
                pysqa_config_directory=pysqa_config_directory,
                backend=backend,
                refresh_rate=refresh_rate,
            )
            future_queue.task_done()
            future_queue.join()
            break
        elif task_dict is not None:
            try:
                task_args, task_kwargs, future_wait_key_lst = _convert_args_and_kwargs(
                    task_dict=task_dict,
                    memory_dict=memory_dict,
                    file_name_dict=file_name_dict,
                    duplicate_dict=duplicate_dict,
                )
                task_resource_dict, cache_key, cache_directory, error_log_file = (
                    _get_task_input(
                        task_resource_dict=task_dict["resource_dict"].copy(),
                        executor_kwargs=executor_kwargs,
                    )
                )
                task_key, data_dict, serialize_exception, class_tracker_map = (
                    _serialize_funct_with_tracker(
                        fn=task_dict["fn"],
                        fn_args=task_args,
                        fn_kwargs=task_kwargs,
                        resource_dict=task_resource_dict,
                        cache_key=cache_key,
                    )
                )
                data_dict["error_log_file"] = error_log_file
                _replace_cancelled_future(
                    task_key=task_key,
                    memory_dict=memory_dict,
                    duplicate_dict=duplicate_dict,
                )
                if (
                    task_key in memory_dict
                    and memory_dict[task_key].done()
                    and task_key not in duplicate_dict
                ):
                    if (
                        memory_dict[task_key].cancelled()
                        and task_key in process_dict
                        and terminate_function == subprocess_terminate
                    ):
                        # Without its entry the process could no longer be terminated. A job in
                        # a queuing system keeps running, the new task is attached to it again.
                        subprocess_terminate(task=process_dict[task_key])
                    # The previous task with the same key already finished, but was not yet
                    # removed by _refresh_memory_dict(). Handle the new task like a new
                    # submission, rather than as a duplicate which is never resolved.
                    _remove_finished_task(
                        task_key=task_key,
                        memory_dict=memory_dict,
                        process_dict=process_dict,
                        status_check_dict=status_check_dict,
                        class_tracker_dict=class_tracker_dict,
                    )
                if serialize_exception is not None:
                    task_dict["future"].set_exception(serialize_exception)
                elif task_key not in memory_dict:
                    if os.path.join(
                        cache_directory, task_key + "_o.h5"
                    ) not in get_cache_files(cache_directory=cache_directory):
                        file_name = os.path.join(cache_directory, task_key + "_i.h5")
                        if not disable_dependencies:
                            task_dependent_lst = [
                                process_dict[k]
                                for k in future_wait_key_lst
                                if k in process_dict
                            ]
                        else:
                            if len(future_wait_key_lst) > 0:
                                task_dict["future"].set_exception(
                                    ValueError(
                                        "Future objects are not supported as input if disable_dependencies=True."
                                    )
                                )
                                continue
                            task_dependent_lst = []
                        try:
                            process_dict[task_key] = execute_function(
                                command=get_cache_execute_command(
                                    file_name=file_name,
                                    cores=task_resource_dict["cores"],
                                    backend=backend,
                                    exclusive=task_resource_dict.get(
                                        "exclusive", False
                                    ),
                                    openmpi_oversubscribe=task_resource_dict.get(
                                        "openmpi_oversubscribe", False
                                    ),
                                    pmi_mode=pmi_mode,
                                ),
                                file_name=file_name,
                                data_dict=data_dict,
                                task_dependent_lst=task_dependent_lst,
                                resource_dict=task_resource_dict,
                                config_directory=pysqa_config_directory,
                                backend=backend,
                                cache_directory=cache_directory,
                            )
                        except Exception as e:
                            task_dict["future"].set_exception(e)
                            memory_dict[task_key] = task_dict["future"]
                            continue
                    file_name = os.path.join(cache_directory, task_key + "_o.h5")
                    file_name_dict[task_key] = file_name
                    queue_id = get_queue_id(file_name=file_name)
                    if queue_id is not None:
                        process_dict[task_key] = queue_id
                    memory_dict[task_key] = task_dict["future"]
                    cache_dir_dict[task_key] = cache_directory
                    class_tracker_dict[task_key] = class_tracker_map
                elif memory_dict[task_key] != task_dict["future"]:
                    if task_key not in duplicate_dict:
                        duplicate_dict[task_key] = []
                    duplicate_dict[task_key].append(task_dict["future"])
            except Exception as e:
                # Fail only the current task, never the scheduler thread, e.g. when
                # one of the input futures of this task failed before submission.
                if not task_dict["future"].done():
                    task_dict["future"].set_exception(e)
            finally:
                future_queue.task_done()
        else:
            memory_dict = _refresh_memory_dict(
                memory_dict=memory_dict,
                cache_dir_dict=cache_dir_dict,
                process_dict=process_dict,
                duplicate_dict=duplicate_dict,
                status_check_dict=status_check_dict,
                class_tracker_dict=class_tracker_dict,
                terminate_function=terminate_function,
                validate_function=validate_function,
                pysqa_config_directory=pysqa_config_directory,
                backend=backend,
                refresh_rate=refresh_rate,
            )


def _check_task_output(
    task_key: str,
    future_obj: Future,
    cache_directory: str,
    queue_id: int | subprocess.Popen | None = None,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
    validate_function: Callable | None = None,
    status_check_dict: dict | None = None,
    duplicate_dict: dict | None = None,
    class_tracker_dict: dict[str, dict[str, Any]] | None = None,
) -> Future:
    """
    Check the output of a task and set the result of the future object if available.

    If the output file is missing and the task is running on a queuing system backend, this also
    detects jobs which died without producing output (e.g. walltime TIMEOUT, OOM, NODE_FAIL or an
    external scancel) by periodically querying the job status via pysqa and fails the future
    instead of leaving it pending forever.

    Args:
        task_key (str): The key of the task.
        future_obj (Future): The future object associated with the task.
        cache_directory (str): The directory where the HDF5 files are stored.
        queue_id (int, subprocess.Popen, optional): The queuing system ID of the task, if submitted via pysqa,
            or the process, if executed as subprocess.
        pysqa_config_directory (str, optional): path to the pysqa config directory.
        backend (str, optional): name of the backend used to spawn tasks ["slurm", "flux"].
        status_check_dict (dict): Dictionary tracking when each task's job status was last queried,
            used to throttle calls to the queuing system.
        duplicate_dict (dict): The dictionary mapping task keys to their associated duplicate future objects.
    Returns:
        Future: The updated future object.

    """
    file_name = os.path.join(cache_directory, task_key + "_o.h5")
    # Check the process before the file: the output file is written before the process exits, so a
    # process which already exited without an output file is never going to write one.
    exit_code = queue_id.poll() if isinstance(queue_id, subprocess.Popen) else None
    if not os.path.exists(file_name) and exit_code is not None:
        exec_flag, no_error_flag, result = (
            True,
            False,
            RuntimeError(
                f"executorlib: subprocess for task {task_key} terminated with exit code "
                f"{exit_code} without producing output."
            ),
        )
    elif not os.path.exists(file_name):
        if (
            backend is None
            or queue_id is None
            or validate_function is None
            or not validate_function(
                task_key=task_key,
                file_name=file_name,
                queue_id=queue_id,
                pysqa_config_directory=pysqa_config_directory,
                backend=backend,
                status_check_dict=status_check_dict,
            )
        ):
            return future_obj
        exec_flag, no_error_flag, result = (
            True,
            False,
            RuntimeError(
                f"executorlib: queue job {queue_id} for task {task_key} terminated without "
                "producing output (timeout, out-of-memory, node failure or cancellation)."
            ),
        )
    else:
        class_tracker_map = (
            class_tracker_dict.get(task_key) if class_tracker_dict is not None else None
        )
        exec_flag, no_error_flag, result = get_output(
            file_name=file_name,
            class_tracker_map=class_tracker_map,
        )
    if status_check_dict is not None:
        status_check_dict.pop(task_key, None)
    if class_tracker_dict is not None and exec_flag:
        class_tracker_dict.pop(task_key, None)
    _update_future(
        future_obj=future_obj,
        exec_flag=exec_flag,
        no_error_flag=no_error_flag,
        result=result,
    )
    if duplicate_dict is not None and task_key in duplicate_dict:
        for duplicate_future in duplicate_dict[task_key]:
            _update_future(
                future_obj=duplicate_future,
                exec_flag=exec_flag,
                no_error_flag=no_error_flag,
                result=result,
            )
        del duplicate_dict[task_key]
    return future_obj


def _remove_finished_task(
    task_key: str,
    memory_dict: dict,
    process_dict: dict,
    status_check_dict: dict,
    class_tracker_dict: dict[str, dict[str, Any]] | None = None,
) -> None:
    """
    Remove the bookkeeping of a finished task, so a new task with the same key can be submitted.

    Args:
        task_key (str): The key of the finished task.
        memory_dict (dict): The dictionary mapping task keys to their associated future objects.
        process_dict (dict): The dictionary mapping task keys to process handles or queue IDs.
        status_check_dict (dict): The dictionary mapping task keys to the last time their queuing
            system job status was queried.
        class_tracker_dict (dict, optional): The dictionary mapping task keys to deterministic
            dynamic class tracker maps.
    """
    del memory_dict[task_key]
    process_dict.pop(task_key, None)
    status_check_dict.pop(task_key, None)
    if class_tracker_dict is not None:
        class_tracker_dict.pop(task_key, None)


def _replace_cancelled_future(
    task_key: str, memory_dict: dict, duplicate_dict: dict
) -> None:
    """
    Replace a cancelled future object by a duplicate which is still waiting for the same task, so the task is neither
    terminated nor forgotten while its result is still needed.

    Args:
        task_key (str): The key of the task.
        memory_dict (dict): The dictionary mapping task keys to their associated future objects, updated in place.
        duplicate_dict (dict): The dictionary mapping task keys to their associated duplicate future objects, updated
            in place.
    """
    if (
        task_key in duplicate_dict
        and task_key in memory_dict
        and memory_dict[task_key].cancelled()
    ):
        active_lst = [f for f in duplicate_dict.pop(task_key) if not f.cancelled()]
        if len(active_lst) > 0:
            memory_dict[task_key] = active_lst[0]
        if len(active_lst) > 1:
            duplicate_dict[task_key] = active_lst[1:]


def _update_future(
    future_obj: Future, exec_flag: bool, no_error_flag: bool, result: Any
) -> None:
    """
    Update the future object with the result of the task execution, unless the user already cancelled it.

    Args:
        future_obj (Future): The future object to be updated.
        exec_flag (bool): Flag indicating whether the task has been executed.
        no_error_flag (bool): Flag indicating whether the task execution resulted in an error.
        result (Any): The result of the task execution.
    """
    if exec_flag and future_obj.set_running_or_notify_cancel():
        if no_error_flag:
            future_obj.set_result(result)
        else:
            future_obj.set_exception(result)


def _convert_args_and_kwargs(
    task_dict: dict,
    memory_dict: dict,
    file_name_dict: dict,
    duplicate_dict: dict | None = None,
) -> tuple[list, dict, list]:
    """
    Convert the arguments and keyword arguments in a task dictionary to the appropriate types.

    Args:
        task_dict (dict): The task dictionary containing the arguments and keyword arguments.
        memory_dict (dict): The dictionary mapping future objects to their associated task keys.
        file_name_dict (dict): The dictionary mapping task keys to their corresponding file names.
        duplicate_dict (dict, optional): The dictionary mapping task keys to their associated duplicate future objects.

    Returns:
        Tuple[list, dict, list]: A tuple containing the converted arguments, converted keyword arguments, and a list of future wait keys.

    Raises:
        Exception: The exception of an input future which already failed, so the dependent task fails as well.

    """
    if duplicate_dict is None:
        duplicate_dict = {}
    future_wait_key_lst: list = []
    task_args = [
        _convert_future(
            arg=arg,
            memory_dict=memory_dict,
            file_name_dict=file_name_dict,
            duplicate_dict=duplicate_dict,
            future_wait_key_lst=future_wait_key_lst,
        )
        for arg in task_dict["args"]
    ]
    task_kwargs = {
        key: _convert_future(
            arg=arg,
            memory_dict=memory_dict,
            file_name_dict=file_name_dict,
            duplicate_dict=duplicate_dict,
            future_wait_key_lst=future_wait_key_lst,
        )
        for key, arg in task_dict["kwargs"].items()
    }
    return task_args, task_kwargs, future_wait_key_lst


def _convert_future(
    arg: Any,
    memory_dict: dict,
    file_name_dict: dict,
    duplicate_dict: dict,
    future_wait_key_lst: list,
) -> Any:
    """
    Convert a single argument, replacing future objects by FutureItem objects or their results.

    Args:
        arg (Any): The argument to convert.
        memory_dict (dict): The dictionary mapping task keys to their associated future objects.
        file_name_dict (dict): The dictionary mapping task keys to their corresponding file names.
        duplicate_dict (dict): The dictionary mapping task keys to their associated duplicate future objects.
        future_wait_key_lst (list): List of task keys the current task depends on, extended in place.

    Returns:
        Any: The converted argument.

    Raises:
        Exception: The exception of the input future, if it already failed.

    """
    if not isinstance(arg, Future):
        return arg
    if hasattr(arg, "_future") and hasattr(arg, "_selector"):
        selector = arg._selector
        future = arg._future
    else:
        selector = None
        future = arg
    if future.done():
        exception = CancelledError() if future.cancelled() else future.exception()
        if exception is not None:
            raise exception
    for k, v in memory_dict.items():
        if k in file_name_dict and (future == v or future in duplicate_dict.get(k, [])):
            future_wait_key_lst.append(k)
            return FutureItem(file_name=file_name_dict[k], selector=selector)
    return arg.result()


def _refresh_memory_dict(
    memory_dict: dict,
    cache_dir_dict: dict,
    process_dict: dict,
    duplicate_dict: dict | None = None,
    status_check_dict: dict | None = None,
    class_tracker_dict: dict[str, dict[str, Any]] | None = None,
    terminate_function: Callable | None = None,
    validate_function: Callable | None = None,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
    refresh_rate: float = 0.01,
) -> dict:
    """
    Refresh memory dictionary

    Args:
        memory_dict (dict): dictionary with task keys and future objects
        cache_dir_dict (dict): dictionary with task keys and cache directories
        process_dict (dict): dictionary with task keys and process reference.
        duplicate_dict (dict): dictionary with task keys and duplicate future objects.
        status_check_dict (dict): dictionary with task keys and the last time their queuing system
            job status was queried, used to throttle detection of jobs that died without output.
        terminate_function (callable): The function to terminate the tasks.
        validate_function (callable): The function to validate the tasks.
        pysqa_config_directory (str): path to the pysqa config directory (only for pysqa based backend).
        backend (str): name of the backend used to spawn tasks.
        refresh_rate (float): The rate at which to refresh the result. Defaults to 0.01.

    Returns:
        dict: Updated memory dictionary
    """
    if duplicate_dict is None:
        duplicate_dict = {}
    for key in list(duplicate_dict):
        _replace_cancelled_future(
            task_key=key, memory_dict=memory_dict, duplicate_dict=duplicate_dict
        )
    # The user can cancel a future at any time, also after the loop above. Such a task is
    # kept until the next refresh, as long as duplicates are waiting for it.
    cancelled_lst = [
        key
        for key, value in memory_dict.items()
        if value.cancelled() and key not in duplicate_dict
    ]
    _cancel_processes(
        process_dict={k: v for k, v in process_dict.items() if k in cancelled_lst},
        terminate_function=terminate_function,
        pysqa_config_directory=pysqa_config_directory,
        backend=backend,
    )
    if status_check_dict is not None:
        for key in cancelled_lst:
            status_check_dict.pop(key, None)
    if class_tracker_dict is not None:
        for key in cancelled_lst:
            class_tracker_dict.pop(key, None)
    memory_updated_dict = {
        key: _check_task_output(
            task_key=key,
            future_obj=value,
            cache_directory=cache_dir_dict[key],
            queue_id=process_dict.get(key),
            pysqa_config_directory=pysqa_config_directory,
            backend=backend,
            validate_function=validate_function,
            status_check_dict=status_check_dict,
            duplicate_dict=duplicate_dict,
            class_tracker_dict=class_tracker_dict,
        )
        for key, value in memory_dict.items()
        if key not in cancelled_lst and (value.cancelled() or not value.done())
    }
    if len(memory_updated_dict) == len(memory_dict):
        sleep(refresh_rate)
    return memory_updated_dict


def _cancel_processes(
    process_dict: dict,
    terminate_function: Callable | None = None,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
):
    """
    Cancel processes

    Args:
        process_dict (dict): dictionary with task keys and process reference.
        terminate_function (callable): The function to terminate the tasks.
        pysqa_config_directory (str): path to the pysqa config directory (only for pysqa based backend).
        backend (str): name of the backend used to spawn tasks.
    """
    if terminate_function is not None and terminate_function == subprocess_terminate:
        for task in process_dict.values():
            terminate_function(task=task)
    elif terminate_function is not None and backend is not None:
        for queue_id in process_dict.values():
            terminate_function(
                queue_id=queue_id,
                config_directory=pysqa_config_directory,
                backend=backend,
            )


def _get_task_input(
    task_resource_dict: dict, executor_kwargs: dict
) -> tuple[dict, str | None, str, str | None]:
    """
    Merge per-task resource requirements with executor defaults and extract scheduling metadata.

    Executor-level kwargs fill in any keys not already present in the per-task resource dict.
    The special keys ``cache_key``, ``cache_directory``, and ``error_log_file`` are popped from
    the merged dict and returned separately so callers do not forward them to the backend.

    Args:
        task_resource_dict (dict): Per-task resource dict from the submitted future, modified in place.
        executor_kwargs (dict): Executor-level defaults (e.g. cores, cwd, cache_directory).

    Returns:
        Tuple[dict, Optional[str], str, Optional[str]]:
            - merged resource dict (without scheduling-only keys)
            - cache_key (str or None)
            - cache_directory (str, absolute path)
            - error_log_file (str or None)
    """
    task_resource_dict.update(
        {k: v for k, v in executor_kwargs.items() if k not in task_resource_dict}
    )
    cache_key = task_resource_dict.pop("cache_key", None)
    cache_directory = os.path.abspath(task_resource_dict.pop("cache_directory"))
    error_log_file = task_resource_dict.pop("error_log_file", None)
    return task_resource_dict, cache_key, cache_directory, error_log_file


def _cancel_futures(future_dict: dict, duplicate_dict: dict | None = None):
    """
    Cancel all pending futures in the dictionaries.

    Args:
        future_dict (dict): Mapping of task keys to Future objects. Already-done futures are
            skipped; pending ones are cancelled.
        duplicate_dict (dict): Mapping of task keys to lists of duplicate Future objects.
    """
    future_lst = list(future_dict.values())
    for duplicate_lst in (duplicate_dict or {}).values():
        future_lst += duplicate_lst
    for value in future_lst:
        if not value.done():
            value.cancel()


def _shutdown_executor(
    wait: bool,
    cancel_futures: bool,
    memory_dict: dict,
    process_dict: dict,
    cache_dir_dict: dict,
    duplicate_dict: dict | None = None,
    status_check_dict: dict | None = None,
    class_tracker_dict: dict[str, dict[str, Any]] | None = None,
    terminate_function: Callable | None = None,
    validate_function: Callable | None = None,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
    refresh_rate: float = 0.01,
):
    """
    Shut down the file-based executor, optionally waiting for or cancelling pending tasks.

    The four combinations of ``wait`` / ``cancel_futures`` mirror the semantics of
    concurrent.futures.Executor.shutdown():

    * wait=True, cancel_futures=False  – poll until all tasks finish.
    * wait=True, cancel_futures=True   – cancel pending futures then wait for running ones.
    * wait=False, cancel_futures=True  – cancel everything immediately without blocking.
    * wait=False, cancel_futures=False – detach tasks and mark futures cancelled.

    Args:
        wait (bool): Whether to block until all outstanding tasks have resolved.
        cancel_futures (bool): Whether to cancel futures that have not yet started.
        memory_dict (dict): Mapping of task keys to their Future objects.
        process_dict (dict): Mapping of task keys to process handles or queue IDs.
        duplicate_dict (dict): Mapping of task keys to lists of duplicate Future objects.
        cache_dir_dict (dict): Mapping of task keys to the cache directory for each task.
        status_check_dict (dict): Mapping of task keys to the last time their queuing system job
            status was queried, used to throttle detection of jobs that died without output.
        validate_function (Callable, optional): Function used to validate the tasks.
        terminate_function (Callable, optional): Function used to terminate running processes.
        pysqa_config_directory (str, optional): Path to the pysqa config directory.
        backend (str, optional): Name of the backend ("slurm", "flux", or None for subprocess).
        refresh_rate (float): Polling interval in seconds when waiting for tasks. Defaults to 0.01.
    """
    if wait and not cancel_futures:
        while len(memory_dict) > 0:
            memory_dict = _refresh_memory_dict(
                memory_dict=memory_dict,
                cache_dir_dict=cache_dir_dict,
                process_dict=process_dict,
                duplicate_dict=duplicate_dict,
                status_check_dict=status_check_dict,
                class_tracker_dict=class_tracker_dict,
                terminate_function=terminate_function,
                validate_function=validate_function,
                pysqa_config_directory=pysqa_config_directory,
                backend=backend,
                refresh_rate=refresh_rate,
            )
    elif wait and cancel_futures:
        _cancel_futures(future_dict=memory_dict, duplicate_dict=duplicate_dict)
        while len(memory_dict) > 0:
            memory_dict = _refresh_memory_dict(
                memory_dict=memory_dict,
                cache_dir_dict=cache_dir_dict,
                process_dict=process_dict,
                duplicate_dict=duplicate_dict,
                status_check_dict=status_check_dict,
                class_tracker_dict=class_tracker_dict,
                terminate_function=terminate_function,
                validate_function=validate_function,
                pysqa_config_directory=pysqa_config_directory,
                backend=backend,
                refresh_rate=refresh_rate,
            )
    elif cancel_futures:  # wait is False
        _cancel_processes(
            process_dict=process_dict,
            terminate_function=terminate_function,
            pysqa_config_directory=pysqa_config_directory,
            backend=backend,
        )
        _cancel_futures(future_dict=memory_dict, duplicate_dict=duplicate_dict)
    else:  # wait is False and cancel_futures is False
        memory_dict = _refresh_memory_dict(
            memory_dict=memory_dict,
            cache_dir_dict=cache_dir_dict,
            process_dict=process_dict,
            duplicate_dict=duplicate_dict,
            status_check_dict=status_check_dict,
            class_tracker_dict=class_tracker_dict,
            terminate_function=terminate_function,
            validate_function=validate_function,
            pysqa_config_directory=pysqa_config_directory,
            backend=backend,
            refresh_rate=refresh_rate,
        )
        # The future objects are detached so mark them as cancelled even though the processes are
        # not terminated. This is to prevent the main process from waiting indefinitely for the results.
        _cancel_futures(future_dict=memory_dict, duplicate_dict=duplicate_dict)
