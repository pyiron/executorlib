import os
from subprocess import CalledProcessError

from pandas import DataFrame
from pysqa import QueueAdapter

from executorlib.standalone.command_pysqa import pysqa_execute_command, pysqa_terminate
from executorlib.standalone.hdf import dump, get_queue_id
from executorlib.standalone.inputcheck import check_file_exists
from executorlib.standalone.interactive.spawner import (
    set_current_directory_in_environment,
)


def execute_with_pysqa(
    command: list,
    file_name: str,
    data_dict: dict,
    cache_directory: str,
    task_dependent_lst: list[int] | None = None,
    resource_dict: dict | None = None,
    config_directory: str | None = None,
    backend: str | None = None,
) -> int | None:
    """
    Execute a command by submitting it to the queuing system

    Args:
        command (list): The command to be executed.
        file_name (str): Name of the HDF5 file which contains the Python function
        data_dict (dict): dictionary containing the python function to be executed {"fn": ..., "args": (), "kwargs": {}}
        cache_directory (str): The directory to store the HDF5 files.
        task_dependent_lst (list): A list of subprocesses that the current subprocess depends on. Defaults to [].
        resource_dict (dict): resource dictionary, which defines the resources used for the execution of the function.
                              Example resource dictionary: {
                                  cwd: None,
                              }
        config_directory (str, optional): path to the config directory.
        backend (str, optional): name of the backend used to spawn tasks ["slurm", "flux"].

    Returns:
        int: queuing system ID
    """
    if task_dependent_lst is None:
        task_dependent_lst = []
    qa = QueueAdapter(
        directory=config_directory,
        queue_type=backend,
        execute_command=pysqa_execute_command,
    )
    queue_id = get_queue_id(file_name=file_name)
    # Resubmit unless the recorded job can still produce the output: pysqa reports jobs which
    # failed (timeout, OOM, node failure, scancel, ...) as "error" via the slurm accounting
    # database (sacct) or flux's listing of inactive jobs, rather than as unknown (None).
    status = None if queue_id is None else qa.get_status_of_job(process_id=queue_id)
    resubmit = status is None or status == "error"
    if os.path.exists(file_name) and resubmit:
        os.remove(file_name)
        dump(file_name=file_name, data_dict=data_dict)
    elif not os.path.exists(file_name):
        dump(file_name=file_name, data_dict=data_dict)
    check_file_exists(file_name=file_name)
    if resubmit:
        if resource_dict is None:
            resource_dict = {}
        if "cwd" in resource_dict and resource_dict["cwd"] is not None:
            cwd = resource_dict["cwd"]
        else:
            folder = command[-1].split("_i.h5")[0]
            cwd = os.path.join(cache_directory, folder)
        os.makedirs(cwd, exist_ok=True)
        submit_kwargs = {
            "command": " ".join(command),
            "dependency_list": [str(qid) for qid in task_dependent_lst],
            "working_directory": os.path.abspath(cwd),
            "run_time_max": resource_dict.get("run_time_max"),
        }
        if "cwd" in resource_dict:
            del resource_dict["cwd"]
        if "threads_per_core" in resource_dict:
            resource_dict["cores"] *= resource_dict["threads_per_core"]
            del resource_dict["threads_per_core"]
        unsupported_keys = [
            "gpus_per_core",
            "openmpi_oversubscribe",
            "slurm_cmd_args",
        ]
        for k in unsupported_keys:
            if k in resource_dict:
                del resource_dict[k]
        if "job_name" not in resource_dict:
            resource_dict["job_name"] = os.path.basename(
                os.path.dirname(os.path.abspath(cwd))
            )
        submit_kwargs.update(resource_dict)
        set_current_directory_in_environment()
        try:
            queue_id = qa.submit_job(**submit_kwargs)
        except (ValueError, CalledProcessError) as error:
            dump(file_name=file_name, data_dict={"error": error})
            file_name_out = os.path.splitext(file_name)[0][:-2]
            os.rename(file_name_out + "_i.h5", file_name_out + "_o.h5")
        else:
            dump(file_name=file_name, data_dict={"queue_id": queue_id})
    return queue_id


def terminate_tasks_in_cache(
    cache_directory: str,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
):
    """
    Delete all jobs stored in the cache directory from the queuing system

    Args:
        cache_directory (str): The directory to store cache files.
        pysqa_config_directory (str, optional): path to the pysqa config directory.
        backend (str, optional): name of the backend used to spawn tasks ["slurm", "flux"].
    """
    hdf5_file_lst = []
    for root, _, files in os.walk(cache_directory):
        hdf5_file_lst += [os.path.join(root, f) for f in files if f[-5:] == "_i.h5"]

    for f in hdf5_file_lst:
        queue_id = get_queue_id(f)
        if queue_id is not None:
            pysqa_terminate(
                queue_id=queue_id,
                config_directory=pysqa_config_directory,
                backend=backend,
            )
        os.remove(f)


def terminate_task_in_cache(
    cache_directory: str,
    cache_key: str,
    pysqa_config_directory: str | None = None,
    backend: str | None = None,
):
    """
    Delete a specific job stored in the cache directory from the queuing system

    Args:
        cache_directory (str): The directory to store cache files.
        cache_key (str): The key of the cache file to be deleted.
        pysqa_config_directory (str, optional): path to the pysqa config directory.
        backend (str, optional): name of the backend used to spawn tasks ["slurm", "flux"].
    """
    file_name = os.path.join(cache_directory, cache_key + "_i.h5")
    queue_id = get_queue_id(file_name=file_name)
    if queue_id is not None:
        pysqa_terminate(
            queue_id=queue_id,
            config_directory=pysqa_config_directory,
            backend=backend,
        )
    os.remove(file_name)


def get_queue_system_cache_data(
    cache_dict: list[dict],
    queue_type: str | None = None,
    config_directory: str | None = None,
) -> list[dict]:
    """
    Get the status of the queue system.

    Args:
        cache_dict (list[dict]): List of dictionaries each representing on of the HDF5 files in the cache directory.
        queue_type (str, optional): The type of the queue system ["slurm", "flux"].
        config_directory (str, optional): The directory containing the configuration for the queue system.

    Returns:
        cache_dict (list[dict]): List of dictionaries each representing on of the HDF5 files in the cache directory.
    """
    return _merge_cache_with_queue_status(
        cache_dict=cache_dict,
        dataframe=QueueAdapter(
            directory=config_directory,
            queue_type=queue_type,
        ).get_queue_status(),
    )


def _merge_cache_with_queue_status(
    cache_dict: list[dict], dataframe: DataFrame
) -> list[dict]:
    """
    Merge the cache data with the queue status.

    Args:
        cache_dict (list[dict]): List of dictionaries each representing on of the HDF5 files in the cache directory.
        dataframe (DataFrame): DataFrame containing the status of the queue system.

    Returns:
        cache_dict (list[dict]): List of dictionaries each representing on of the HDF5 files in the cache directory.
    """
    cache_updated_dict = []
    for row in cache_dict:
        if "output" in row and row["output"]:
            row["status"] = "finished"
        elif "queue_id" in row and row["queue_id"] in dataframe["jobid"].values:
            row["status"] = dataframe[dataframe["jobid"] == row["queue_id"]][
                "status"
            ].values[-1]
        elif "queue_id" not in row:
            row["status"] = "running"
        else:
            row["status"] = "aborted"
        cache_updated_dict.append(row)

    return cache_updated_dict
