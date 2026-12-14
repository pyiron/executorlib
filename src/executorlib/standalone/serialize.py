import hashlib
import inspect
import io
import pickle
import re
import threading
import typing
import weakref
from collections.abc import Callable
from typing import Any

import cloudpickle
from cloudpickle import cloudpickle as _cloudpickle_internal

_IPYKERNEL_RE = re.compile(rb"(?<=/ipykernel_)(.*)(?=/)")
_TRACKER_PREFIX = "executorlib:"
_PROCESS_CLASS_TRACKER_LOCK = threading.Lock()
_PROCESS_CLASS_TRACKER: weakref.WeakValueDictionary[str, Any] = (
    weakref.WeakValueDictionary()
)


def _get_tracker_id_param_index(func: Callable[..., Any]) -> int | None:
    """Return the positional index of ``class_tracker_id`` for a cloudpickle helper."""
    try:
        params = list(inspect.signature(func).parameters)
        return params.index("class_tracker_id")
    except (TypeError, ValueError):
        return None


_UNPICKLE_TRACKER_NAMES: frozenset[str] = frozenset(
    {"_make_skeleton_class", "_make_skeleton_enum", "_make_typevar"}
)


def _get_cloudpickle_tracker_id(obj: Any) -> str | None:
    """Return the current cloudpickle tracker ID for ``obj``, if tracked."""
    by_class = getattr(_cloudpickle_internal, "_DYNAMIC_CLASS_TRACKER_BY_CLASS", None)
    if by_class is None:
        return None
    lock = getattr(_cloudpickle_internal, "_DYNAMIC_CLASS_TRACKER_LOCK", None)
    if lock is not None:
        with lock:
            tracker_id = by_class.get(obj)
    else:
        tracker_id = by_class.get(obj)
    return tracker_id if isinstance(tracker_id, str) else None


def _unintern_str(value: Any) -> Any:
    """Return a non-interned copy of plain ``str`` (and ``tuple[str, ...]``) values."""
    if type(value) is str:
        return "".join(value)
    if type(value) is tuple and all(type(item) is str for item in value):
        return tuple("".join(item) for item in value)
    return value


def _normalize_str_dict(mapping: dict[Any, Any]) -> dict[Any, Any]:
    """Shallow-copy a dict with non-interned ``str`` keys and ``str`` values."""
    return {_unintern_str(k): _unintern_str(v) for k, v in mapping.items()}


def _clean_class_state(state: Any) -> Any:
    """Canonicalize class state dicts across Python 3.12+ and cloudpickle roundtrips.

    Drops CPython's lazy ``__slotnames__`` cache key, sorts keys so attribute
    re-insertion (such as Python 3.13+'s ``__firstlineno__`` after
    ``_class_setstate``) cannot alter the hash, and uninterns metadata strings
    and string tuples (such as ``__static_attributes__``).
    """
    if isinstance(state, tuple) and len(state) >= 1 and isinstance(state[0], dict):
        cleaned = {
            _unintern_str(k): _unintern_str(v)
            for k, v in sorted(state[0].items(), key=lambda item: str(item[0]))
            if k != "__slotnames__"
        }
        return (cleaned, *state[1:])
    return state


def _normalize_reconstructor_args(
    args: tuple[Any, ...],
    raw_tracker_id: str,
    replacement: str | None,
) -> tuple[Any, ...]:
    """Replace ``raw_tracker_id`` and unintern metadata strings in reconstructor args."""
    normalized: list[Any] = []
    for arg in args:
        if arg is raw_tracker_id:
            normalized.append(_unintern_str(replacement))
        elif type(arg) is str:
            normalized.append("".join(arg))
        elif type(arg) is dict:
            normalized.append(_normalize_str_dict(arg))
        else:
            normalized.append(arg)
    return tuple(normalized)


class _DeterministicCloudPickler(cloudpickle.Pickler):
    """Cloudpickle ``Pickler`` that emits content-based dynamic class tracker IDs.

    When cloudpickle serializes dynamically defined classes, enums, or ``TypeVar``
    objects by value, it embeds a random ``uuid4().hex`` ``class_tracker_id``.
    This pickler replaces each random tracker ID during serialization with a
    deterministic hash of the dynamic type's definition and records a mapping
    from deterministic ID to live local type so cached results can be
    reconstructed with the caller's matching local class.
    """

    def __init__(
        self,
        file: io.BytesIO,
        protocol: int | None = None,
        _in_progress: dict[int, int] | None = None,
    ) -> None:
        super().__init__(file, protocol=protocol)
        self.class_tracker_map: dict[str, Any] = {}
        self._in_progress: dict[int, int] = {} if _in_progress is None else _in_progress
        self._computed_ids: dict[int, str] = {}

    def _compute_tracker_id(
        self,
        obj: Any,
        func: Callable[..., Any],
        args_without_tracker: tuple[Any, ...],
        state: Any,
    ) -> str:
        next_in_progress = dict(self._in_progress)
        next_in_progress[id(obj)] = len(next_in_progress)
        buf = io.BytesIO()
        sub_pickler = _DeterministicCloudPickler(
            buf,
            protocol=pickle.HIGHEST_PROTOCOL,
            _in_progress=next_in_progress,
        )
        sub_pickler.dump((func.__name__, args_without_tracker, state))
        raw_normalized = _IPYKERNEL_RE.sub(b"", buf.getvalue())
        return _TRACKER_PREFIX + hashlib.sha256(raw_normalized).hexdigest()

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, typing.TypeVar):
            typevar_reducer = self.dispatch_table.get(typing.TypeVar)
            rv = typevar_reducer(obj) if typevar_reducer is not None else NotImplemented
        else:
            rv = super().reducer_override(obj)

        if not isinstance(rv, tuple) or len(rv) < 2:
            return rv

        raw_tracker_id = _get_cloudpickle_tracker_id(obj)
        args = rv[1]
        if (
            raw_tracker_id is None
            or not isinstance(args, tuple)
            or not any(arg is raw_tracker_id for arg in args)
        ):
            return rv

        obj_id = id(obj)
        if obj_id in self._in_progress:
            return (tuple, (("__executorlib_cycle__", self._in_progress[obj_id]),))

        clean_state = _clean_class_state(rv[2]) if len(rv) >= 3 else None
        if raw_tracker_id.startswith(_TRACKER_PREFIX):
            det_id = raw_tracker_id
            if not self._in_progress:
                self._computed_ids[obj_id] = det_id
                self.class_tracker_map[det_id] = obj
        elif not self._in_progress and obj_id in self._computed_ids:
            det_id = self._computed_ids[obj_id]
        else:
            args_without_tracker = _normalize_reconstructor_args(
                args=args,
                raw_tracker_id=raw_tracker_id,
                replacement=None,
            )
            det_id = self._compute_tracker_id(
                obj=obj,
                func=rv[0],
                args_without_tracker=args_without_tracker,
                state=clean_state,
            )
            if not self._in_progress:
                self._computed_ids[obj_id] = det_id
                self.class_tracker_map[det_id] = obj

        new_args = _normalize_reconstructor_args(
            args=args,
            raw_tracker_id=raw_tracker_id,
            replacement=det_id,
        )
        if len(rv) >= 3:
            return (rv[0], new_args, clean_state, *rv[3:])
        return (rv[0], new_args)


class _DeterministicCloudUnpickler(pickle.Unpickler):
    """``Unpickler`` that resolves deterministic dynamic class tracker IDs.

    When loading a cached payload in another process, dynamic classes/enums/
    ``TypeVar`` objects whose deterministic tracker ID matches a live local
    definition in ``class_tracker_map`` (or the process-local registry) are
    rebound to that local definition without mutating it via ``_class_setstate``.
    """

    def __init__(
        self,
        file: io.BytesIO,
        class_tracker_map: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(file)
        self._class_tracker_map: dict[str, Any] = (
            {} if class_tracker_map is None else class_tracker_map
        )
        self._reused_objects: dict[int, Any] = {}

    def _lookup_existing(self, tracker_id: Any) -> Any:
        if not isinstance(tracker_id, str):
            return None
        existing = self._class_tracker_map.get(tracker_id)
        if existing is not None:
            return existing
        with _PROCESS_CLASS_TRACKER_LOCK:
            return _PROCESS_CLASS_TRACKER.get(tracker_id)

    def _wrap_reconstructor(
        self, orig_fn: Callable[..., Any], tracker_idx: int
    ) -> Callable[..., Any]:
        def _reconstruct(*args: Any) -> Any:
            if tracker_idx < len(args):
                existing = self._lookup_existing(args[tracker_idx])
                if existing is not None:
                    self._reused_objects[id(existing)] = existing
                    return existing
            return orig_fn(*args)

        return _reconstruct

    def _wrap_class_setstate(
        self, orig_setstate: Callable[..., Any]
    ) -> Callable[..., Any]:
        def _class_setstate(obj: Any, state: Any) -> Any:
            if id(obj) in self._reused_objects:
                return obj
            return orig_setstate(obj, state)

        return _class_setstate

    def find_class(self, module: str, name: str) -> Any:
        if module == "cloudpickle" or module.startswith("cloudpickle."):
            if name in _UNPICKLE_TRACKER_NAMES:
                orig_fn = super().find_class(module, name)
                tracker_idx = _get_tracker_id_param_index(orig_fn)
                if tracker_idx is not None:
                    return self._wrap_reconstructor(orig_fn, tracker_idx)
                return orig_fn
            if name == "_class_setstate":
                return self._wrap_class_setstate(super().find_class(module, name))
        return super().find_class(module, name)


def _deterministic_dumps(
    obj: Any,
    protocol: int | None = None,
    register_classes: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Serialize ``obj`` with deterministic content-based dynamic class tracker IDs."""
    buf = io.BytesIO()
    pickler = _DeterministicCloudPickler(buf, protocol=protocol)
    pickler.dump(obj)
    if register_classes and pickler.class_tracker_map:
        with _PROCESS_CLASS_TRACKER_LOCK:
            for tracker_id, cls_obj in pickler.class_tracker_map.items():
                _PROCESS_CLASS_TRACKER[tracker_id] = cls_obj
    return buf.getvalue(), pickler.class_tracker_map


def _deterministic_loads(
    binary: bytes,
    class_tracker_map: dict[str, Any] | None = None,
) -> Any:
    """Deserialize ``binary``, rebinding matching deterministic dynamic types."""
    return _DeterministicCloudUnpickler(
        io.BytesIO(binary),
        class_tracker_map=class_tracker_map,
    ).load()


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


def _serialize_funct_with_tracker(
    fn: Callable,
    fn_args: list | None = None,
    fn_kwargs: dict | None = None,
    resource_dict: dict | None = None,
    cache_key: str | None = None,
) -> tuple[str, dict, Exception | None, dict[str, Any]]:
    """Serialize a task and also return the deterministic class tracker mapping."""
    if fn_args is None:
        fn_args = []
    if fn_kwargs is None:
        fn_kwargs = {}
    if resource_dict is None:
        resource_dict = {}
    class_tracker_map: dict[str, Any] = {}
    if cache_key is not None:
        task_key = cache_key
    else:
        try:
            binary_all, class_tracker_map = _deterministic_dumps(
                {
                    "fn": fn,
                    "args": fn_args,
                    "kwargs": fn_kwargs,
                },
                register_classes=True,
            )
        except Exception as e:
            return "", {}, e, {}
        else:
            task_key = _get_function_name(fn=fn) + _get_hash(binary=binary_all)
    data = {
        "fn": fn,
        "args": fn_args,
        "kwargs": fn_kwargs,
        "resource_dict": resource_dict,
    }
    return task_key, data, None, class_tracker_map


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
    task_key, data, error, _ = _serialize_funct_with_tracker(
        fn=fn,
        fn_args=fn_args,
        fn_kwargs=fn_kwargs,
        resource_dict=resource_dict,
        cache_key=cache_key,
    )
    return task_key, data, error


def _get_hash(binary: bytes) -> str:
    """
    Get the hash of a binary.

    Args:
        binary (bytes): The binary to be hashed.

    Returns:
        str: The hash of the binary.

    """
    # Remove specification of jupyter kernel from hash to be deterministic
    binary_no_ipykernel = _IPYKERNEL_RE.sub(b"", binary)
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
