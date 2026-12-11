import hashlib
import inspect
import pickletools
import re
from collections.abc import Callable
from typing import Any

import cloudpickle

_CLOUDPICKLE_TRACKER_ARG_INDEX: dict[str, int] = {
    "_make_skeleton_class": 4,
    "_make_skeleton_enum": 5,
    "_make_typevar": 5,
}
_PICKLE_STRING_OPCODES: frozenset[str] = frozenset(
    {
        "UNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
    }
)


def cloudpickle_register(ind: int = 2):
    """
    Cloudpickle can either pickle by value or pickle by reference. The functions which are communicated have to
    be pickled by value rather than by reference, so the module which calls the map function is pickled by value.
    https://github.com/cloudpipe/cloudpickle#overriding-pickles-serialization-mechanism-for-importable-constructs
    inspect can help to find the module which is calling executorlib
    https://docs.python.org/3/library/inspect.html
    to learn more about inspect another good read is:
    http://pymotw.com/2/inspect/index.html#module-inspect
    1 refers to 1 level higher than the map function

    Args:
        ind (int): index of the level at which pickle by value starts while for the rest pickle by reference is used
    """
    try:  # When executed in a jupyter notebook this can cause a ValueError - in this case we just ignore it.
        cloudpickle.register_pickle_by_value(inspect.getmodule(inspect.stack()[ind][0]))
    except IndexError:
        cloudpickle_register(ind=ind - 1)
    except ValueError:
        pass


def serialize_funct(
    fn: Callable,
    fn_args: list | None = None,
    fn_kwargs: dict | None = None,
    resource_dict: dict | None = None,
    cache_key: str | None = None,
) -> tuple[str, dict, Exception | None]:
    """
    Serialize a function and its arguments and keyword arguments into an HDF5 file.

    Args:
        fn (Callable): The function to be serialized.
        fn_args (list): The arguments of the function.
        fn_kwargs (dict): The keyword arguments of the function.
        resource_dict (dict): A dictionary of resources required by the task. With the following keys:
                              - cores (int): number of MPI cores to be used for each function call
                              - threads_per_core (int): number of OpenMP threads to be used for each function call
                              - gpus_per_core (int): number of GPUs per worker - defaults to 0
                              - cwd (str/None): current working directory where the parallel python task is executed
                              - openmpi_oversubscribe (bool): adds the `--oversubscribe` command line flag (OpenMPI and
                                                              SLURM only) - default False
                              - slurm_cmd_args (list): Additional command line arguments for the srun call (SLURM only)
                              - error_log_file (str): Name of the error log file to use for storing exceptions raised
                                                      by the Python functions submitted to the Executor.
        cache_key (str, optional): By default the cache_key is generated based on the function hash, this can be
                                   overwritten by setting the cache_key.

    Returns:
        Tuple[str, dict, Optional[Exception]]: A tuple containing the task key, the serialized data and an
                                               exception if the serialization failed.

    """
    if fn_args is None:
        fn_args = []
    if fn_kwargs is None:
        fn_kwargs = {}
    if resource_dict is None:
        resource_dict = {}
    if cache_key is not None:
        task_key = cache_key
    else:
        try:
            binary_all = cloudpickle.dumps(
                {
                    "fn": fn,
                    "args": fn_args,
                    "kwargs": fn_kwargs,
                }
            )
        except Exception as e:
            return "", {}, e
        else:
            task_key = _get_function_name(fn=fn) + _get_hash(binary=binary_all)
    data = {
        "fn": fn,
        "args": fn_args,
        "kwargs": fn_kwargs,
        "resource_dict": resource_dict,
    }
    return task_key, data, None


def _strip_cloudpickle_tracker_ids(binary: bytes) -> bytes:
    """
    Remove non-deterministic cloudpickle class tracker IDs from a pickle byte stream.

    When cloudpickle serializes dynamically defined classes, enums, or ``TypeVar``
    objects by value (such as classes defined in ``__main__``, scripts, or Jupyter
    notebooks), it embeds a random ``uuid4().hex`` ``class_tracker_id`` into the
    arguments of ``_make_skeleton_class``, ``_make_skeleton_enum``, and
    ``_make_typevar``. Removing only those tracker-ID token spans makes hashing
    deterministic across runs without modifying user data.

    Args:
        binary (bytes): Pickled byte stream produced by ``cloudpickle.dumps``.

    Returns:
        bytes: Byte stream with cloudpickle tracker-ID tokens removed.
    """
    if not any(
        name in binary
        for name in (
            b"_make_skeleton_class",
            b"_make_skeleton_enum",
            b"_make_typevar",
        )
    ):
        return binary

    try:
        ops = list(pickletools.genops(binary))
        mark = object()
        stack: list[Any] = []
        memo: dict[Any, Any] = {}
        tracker_spans: set[tuple[int, int]] = set()

        for idx, (op, arg, pos) in enumerate(ops):
            name = op.name
            if name == "MARK":
                stack.append(mark)
            elif name in _PICKLE_STRING_OPCODES:
                next_pos = ops[idx + 1][2] if idx + 1 < len(ops) else len(binary)
                if pos is not None and next_pos is not None:
                    stack.append(("str", arg, pos, next_pos))
                else:
                    stack.append(None)
            elif name == "GLOBAL":
                if isinstance(arg, str):
                    mod, _, attr = arg.partition(" ")
                    stack.append(("global", mod, attr))
                else:
                    stack.append(None)
            elif name == "STACK_GLOBAL":
                attr_item = stack.pop()
                mod_item = stack.pop()
                if (
                    isinstance(mod_item, tuple)
                    and mod_item[0] == "str"
                    and isinstance(attr_item, tuple)
                    and attr_item[0] == "str"
                ):
                    stack.append(("global", mod_item[1], attr_item[1]))
                else:
                    stack.append(None)
            elif name == "MEMOIZE":
                memo[len(memo)] = stack[-1]
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[arg] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                stack.append(memo.get(arg))
            elif name == "DUP":
                stack.append(stack[-1])
            elif name == "EMPTY_TUPLE":
                stack.append(("tuple", ()))
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                count = int(name[-1])
                items = tuple(stack[-count:])
                del stack[-count:]
                stack.append(("tuple", items))
            elif name == "TUPLE":
                mark_idx = len(stack) - 1 - stack[::-1].index(mark)
                items = tuple(stack[mark_idx + 1 :])
                del stack[mark_idx:]
                stack.append(("tuple", items))
            elif name == "REDUCE":
                args_item = stack.pop()
                func_item = stack.pop()
                if (
                    isinstance(func_item, tuple)
                    and func_item[0] == "global"
                    and (
                        func_item[1] == "cloudpickle"
                        or func_item[1].startswith("cloudpickle.")
                    )
                    and func_item[2] in _CLOUDPICKLE_TRACKER_ARG_INDEX
                    and isinstance(args_item, tuple)
                    and args_item[0] == "tuple"
                ):
                    tracker_idx = _CLOUDPICKLE_TRACKER_ARG_INDEX[func_item[2]]
                    if len(args_item[1]) > tracker_idx:
                        tracker_item = args_item[1][tracker_idx]
                        if (
                            isinstance(tracker_item, tuple)
                            and tracker_item[0] == "str"
                            and isinstance(tracker_item[1], str)
                        ):
                            tracker_spans.add((tracker_item[2], tracker_item[3]))
                stack.append(None)
            elif pickletools.markobject in op.stack_before:
                mark_idx = len(stack) - 1 - stack[::-1].index(mark)
                del stack[mark_idx:]
                before_mark = op.stack_before.index(pickletools.markobject)
                for _ in range(len(op.stack_after) - before_mark):
                    stack.append(None)
            else:
                if op.stack_before:
                    del stack[-len(op.stack_before) :]
                for _ in range(len(op.stack_after)):
                    stack.append(None)
    except (IndexError, ValueError):
        return binary

    if not tracker_spans:
        return binary

    chunks: list[bytes] = []
    cursor = 0
    for start, end in sorted(tracker_spans):
        chunks.append(binary[cursor:start])
        cursor = end
    chunks.append(binary[cursor:])
    return b"".join(chunks)


def _get_hash(binary: bytes) -> str:
    """
    Get the hash of a binary.

    Args:
        binary (bytes): The binary to be hashed.

    Returns:
        str: The hash of the binary.

    """
    # Strip random cloudpickle tracker UUIDs for dynamically defined classes before regex normalization
    binary_normalized = _strip_cloudpickle_tracker_ids(binary=binary)
    # Remove specification of jupyter kernel from hash to be deterministic
    binary_no_ipykernel = re.sub(b"(?<=/ipykernel_)(.*)(?=/)", b"", binary_normalized)
    return str(hashlib.md5(binary_no_ipykernel).hexdigest())


def _get_function_name(fn: Callable) -> str:
    """
    Return a human-readable name for a callable.

    For regular functions and methods the ``__name__`` attribute is used. For callable objects
    (classes implementing ``__call__``) the class name is extracted from ``__class__``.

    Args:
        fn (Callable): The callable whose name should be determined.

    Returns:
        str: A short name string suitable for use as part of a cache key prefix.
    """
    if hasattr(fn, "__name__"):
        return fn.__name__
    else:
        return str(fn.__class__).split("'")[-2].split(".")[-1]
