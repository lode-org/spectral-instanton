A plain rate with the integral over a soft direction was `ok` with an error that was too
small where another soft vibration of the saddle softens strongly. The `rate` command now
takes the size of such a vibration from energies and forces at three places on each side
of the saddle, and `soft_direction.other_vibrations` has it. Where the potential does not
hold the vibration there, the row is `uncertain` and the warning names it.
