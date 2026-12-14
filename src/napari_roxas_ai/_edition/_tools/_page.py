"""
ToolPage: what one page of the tools panel offers (its toolbar, actions and
options), and ``layout_rows`` to build its toolbar from tool names.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ._controller import CustomTool
from ._toolbar import ToolRows, ToolSpec


@dataclass(frozen=True)
class ToolPage:
    """
    A page of the tools panel, for one kind of edit session.

    - ``rows``: the toolbar (napari's tools, ours, actions; see ``layout_rows``);
    - ``custom_tools``: our tools among them;
    - ``actions``: the handlers of the action buttons, given the edited layer
      (the panel adds the editor's undo);
    - ``action_states``: whether each action can run on the edited layer;
    - ``options``: the tool and layer options under the toolbar (custom
      tools may bring their own, an ``options`` list on the tool).
    """

    rows: ToolRows
    custom_tools: Sequence[CustomTool] = ()
    actions: Mapping[str, Callable] = field(default_factory=dict)
    action_states: Callable[[object], dict[str, bool]] | None = None
    options: Sequence = ()


def layout_rows(
    layout: Sequence[Sequence[str | None]],
    specs: Mapping[str, ToolSpec],
    custom: Sequence[CustomTool] = (),
) -> ToolRows:
    """
    The toolbar rows of ``layout`` (tool names, None: a separator), named
    after ``specs`` or the ``custom`` tools. Custom tools not in the layout
    are added at the end of the last row.
    """
    known = {**specs, **{tool.spec.name: tool.spec for tool in custom}}
    rows = [[None if n is None else known[n] for n in row] for row in layout]
    placed = {n for row in layout for n in row if n is not None}
    extra = [tool.spec for tool in custom if tool.spec.name not in placed]
    if extra:
        if not rows:
            rows.append([])
        rows[-1] += [None, *extra]
    return rows
