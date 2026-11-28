"""Board cursor movement in game mode: one square per arrow, passing over played clues."""

from hypothesis import given
from hypothesis import strategies as st

from jtrainer.tui.game import MOVES, step_cursor

RIGHT, LEFT, UP, DOWN = MOVES["right"], MOVES["left"], MOVES["up"], MOVES["down"]


def test_moves_one_square():
    assert step_cursor((0, 1), RIGHT, 6) == (1, 1)
    assert step_cursor((2, 3), DOWN, 6) == (2, 4)
    assert step_cursor((2, 3), UP, 6) == (2, 2)
    assert step_cursor((2, 3), LEFT, 6) == (1, 3)


def test_clamped_at_the_edges():
    assert step_cursor((5, 1), RIGHT, 6) == (5, 1)
    assert step_cursor((0, 1), UP, 6) == (0, 1)
    assert step_cursor((0, 5), DOWN, 6) == (0, 5)
    assert step_cursor((0, 5), LEFT, 6) == (0, 5)


def test_narrower_board_clamps_column():
    assert step_cursor((5, 2), (0, 0), 4) == (3, 2)


@given(
    st.tuples(st.integers(0, 5), st.integers(1, 5)),
    st.tuples(st.integers(0, 5), st.integers(1, 5)),
)
def test_any_square_reachable_from_any_square(start, target):
    """Played squares never block movement, so every clue is reachable."""
    pos = start
    for _ in range(10):
        dx = (target[0] > pos[0]) - (target[0] < pos[0])
        dy = (target[1] > pos[1]) - (target[1] < pos[1])
        if dx:
            pos = step_cursor(pos, (dx, 0), 6)
        elif dy:
            pos = step_cursor(pos, (0, dy), 6)
    assert pos == target
