from concurrent.futures import Future
from typing import Any

from executorlib.standalone.interactive.arguments import get_exception


def batched(iterable: list[Any], n: int) -> list[list[Any]]:
    """
    Batch items from the iterable into lists of length n. The last batch may be shorter than n.

    Args:
        iterable (list): list of items to batch
        n (int): batch size

    Returns:
        list[list]: list of batches
    """
    return [list(iterable[i : i + n]) for i in range(0, len(iterable), n)]


def batched_futures(
    lst: list[Future], nested_skip_lst: list[Future[list]], n: int
) -> tuple[bool, list[Future]]:
    """
    Batch n completed future objects. If the number of completed futures is smaller than n and the end of the batch is
    not reached yet, then an empty list is returned. If n future objects are done, which are not included in the skip_set
    then they are returned as batch. Failed future objects are only considered once all remaining future objects are done
    and the successful ones are not sufficient to fill the batch.

    Args:
        lst (list): list of all future objects
        nested_skip_lst (list): list of future objects, which contain the list of future objects ids which should be skipped for the batch
        n (int): batch size

    Returns:
        bool, list: False if the batch cannot be filled with successful futures, in this case the list contains only failed
                    futures, True otherwise, and the list of futures in the batch, which is empty if the batch is not
                    complete yet
    """
    skip_set = {fid for f in nested_skip_lst for fid in f.result()}

    done_lst = []
    failed_lst = []
    n_expected = min(n, len(lst) - len(skip_set))
    for v in lst:
        if id(v) not in skip_set and v.done():
            if get_exception(future_obj=v) is not None:
                failed_lst.append(v)
            elif id(v) not in skip_set and v.done():
                done_lst.append(v)
                if len(done_lst) == n_expected:
                    return True, done_lst
    if (len(lst) - len(skip_set)) == len(failed_lst) + len(done_lst):
        # All remaining futures are done, but too few of them succeeded to fill the batch. Waiting any longer
        # does not change this, so raise the exception. Only the failed futures are used up, this way the
        # successful ones remain available for the following batches.
        return False, failed_lst[:n_expected]
    else:
        return True, []
