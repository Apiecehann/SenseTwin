"""Independent offline checks for one complete native layout group."""
import sys

import group

number, index = map(int, sys.argv[1:])
result = group.evaluate(number, index, 0)
group.write(group.root / "score.json", result)
