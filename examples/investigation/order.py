"""Order in the latest packing support ticket."""

from packing import crates

items = ["water"] * 12
print("Before adding a bottle:", len(items), "bottles,", crates(len(items)), "crate(s)")
items.append("water")
print("After adding a bottle:", len(items), "bottles,", crates(len(items)), "crate(s)")
