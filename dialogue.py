"""
The drone's "internal dialogue": short, timestamped notes on why it does what it does.

Entries are written by the simulation at real state changes (a new plan, a replan and its
trigger, a detour around tall trees, a belief update worth mentioning, battery decisions).
The same kind of note is rate-limited so the log stays readable. No pygame here.
"""

from dataclasses import dataclass

MAX_ENTRIES = 300

# Categories, in the order the operator panel colors them.
PLAN = "plan"           # where it decided to go and why
REPLAN = "replan"       # it changed its mind, and what triggered it
BELIEF = "belief"       # what an observation or the operator did to the probability map
OBSTACLE = "obstacle"   # climbing over, or detouring around, terrain and trees
BATTERY = "battery"     # charge decisions
OPERATOR = "operator"   # operator input it reacted to
FOUND = "found"         # detections and the find itself
CATEGORIES = (PLAN, REPLAN, BELIEF, OBSTACLE, BATTERY, OPERATOR, FOUND)


@dataclass
class Thought:
    time: float          # mission seconds
    category: str
    text: str

    @property
    def stamp(self) -> str:
        """Mission time as m:ss (or h:mm:ss)."""
        total = max(0, int(self.time))
        hours, rest = divmod(total, 3600)
        minutes, seconds = divmod(rest, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class Dialogue:
    def __init__(self, max_entries: int = MAX_ENTRIES):
        self.entries = []
        self.max_entries = max_entries
        self._last = {}     # key -> mission time it was last said
        self.version = 0    # goes up with every new entry (for drawing)

    def say(self, time: float, category: str, text: str, key: str = None, cooldown: float = 0.0) -> bool:
        """
        Add a note. key/cooldown: notes with the same key are dropped if one was said less
        than cooldown mission-seconds ago (e.g. "climbing over trees" while crossing a forest).
        A note identical to the last one is never repeated. Returns True if it was added.
        """
        if key is not None and cooldown > 0:
            last = self._last.get(key)
            if last is not None and time - last < cooldown:
                return False
        if self.entries and self.entries[-1].text == text and self.entries[-1].category == category:
            return False
        if key is not None:
            self._last[key] = time
        self.entries.append(Thought(time, category, text))
        if len(self.entries) > self.max_entries:
            del self.entries[:len(self.entries) - self.max_entries]
        self.version += 1
        return True

    def recent(self, n: int) -> list:
        return self.entries[-n:]

    def count(self, category: str) -> int:
        return sum(1 for e in self.entries if e.category == category)

    def __len__(self):
        return len(self.entries)
