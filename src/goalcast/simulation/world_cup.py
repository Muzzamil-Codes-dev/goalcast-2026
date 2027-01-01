"""The 2026 World Cup format: 12 groups, 8 best third-placed teams, 32-team knockout."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

# Team names match the results dataset.
GROUPS_2026: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}
HOSTS = ("United States", "Mexico", "Canada")

# Round of 32: match -> (slot, slot). "1A" is the winner of group A, "2B" the runner-up of
# group B, and "3:ABCDF" a third-placed team from one of those groups.
ROUND_OF_32: dict[int, tuple[str, str]] = {
    73: ("2A", "2B"), 74: ("1E", "3:ABCDF"), 75: ("1F", "2C"), 76: ("1C", "2F"),
    77: ("1I", "3:CDFGH"), 78: ("2E", "2I"), 79: ("1A", "3:CEFHI"), 80: ("1L", "3:EHIJK"),
    81: ("1D", "3:BEFIJ"), 82: ("1G", "3:AEHIJ"), 83: ("2K", "2L"), 84: ("1H", "2J"),
    85: ("1B", "3:EFGIJ"), 86: ("1J", "2H"), 87: ("1K", "3:DEIJL"), 88: ("2D", "2G"),
}

# Later rounds: match -> the two matches whose winners meet.
LATER_ROUNDS: dict[str, dict[int, tuple[int, int]]] = {
    "quarter_final": {
        89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
        93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
    },
    "semi_final": {97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96)},
    "final": {101: (97, 98), 102: (99, 100)},
    "champion": {104: (101, 102)},
}

# Knockout matches outside the United States. A host is only at home in its own country.
VENUE_COUNTRY = {75: "Mexico", 79: "Mexico", 92: "Mexico", 83: "Canada", 85: "Canada", 96: "Canada"}


def venue_country(match: int) -> str:
    return VENUE_COUNTRY.get(match, "United States")


@lru_cache(maxsize=1)
def third_place_slots() -> dict[str, dict[int, str]]:
    """For each set of eight groups with a qualifying third place: match -> group.

    FIFA publishes a fixed table for all 495 sets. This picks the first allocation that
    respects the allowed groups for each match, so a third-placed team can land in a
    different (but still permitted) match from the one in FIFA's table.
    """
    allowed = {m: b[2:] for m, (_, b) in ROUND_OF_32.items() if b.startswith("3:")}

    def assign(matches: list[int], groups: frozenset[str]) -> dict[int, str] | None:
        if not matches:
            return {}
        for group in sorted(groups & set(allowed[matches[0]])):
            rest = assign(matches[1:], groups - {group})
            if rest is not None:
                return {matches[0]: group} | rest
        return None

    slots = {}
    for combo in combinations("ABCDEFGHIJKL", 8):
        result = assign(sorted(allowed), frozenset(combo))
        if result is None:
            raise ValueError(f"No valid round of 32 for third places {combo}")
        slots["".join(combo)] = result
    return slots


def validate_groups(groups: dict[str, list[str]]) -> None:
    teams = [team for group in groups.values() for team in group]
    if sorted(groups) != sorted(GROUPS_2026) or any(len(g) != 4 for g in groups.values()):
        raise ValueError("The 2026 format needs 12 groups, A to L, with 4 teams each.")
    if len(set(teams)) != len(teams):
        raise ValueError("Each team can only be in one group.")
