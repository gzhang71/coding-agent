"""Paging through product lists."""

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def paginate(items: Sequence[T], page: int, per_page: int = 20) -> list[T]:
    """Return one page of items.

    Args:
        items: All items, in display order.
        page: Page number, starting at 1.
        per_page: Items per page; must be positive.

    Returns:
        The items on that page (empty past the last page).

    Raises:
        ValueError: If page < 1 or per_page < 1.
    """
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be at least 1")
    start = (page - 1) * per_page
    return list(items[start : start + per_page])


def page_count(total: int, per_page: int = 20) -> int:
    """Number of pages needed to show total items (at least 1, for an empty first page)."""
    if per_page < 1:
        raise ValueError("per_page must be at least 1")
    if total < 0:
        raise ValueError("total must not be negative")
    return max(1, (total + per_page - 1) // per_page)
