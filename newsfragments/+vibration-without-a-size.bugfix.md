A plain rate with the integral over a soft direction was `ok` with an error that was too
small where another soft vibration of the saddle softens strongly. The `rate` command now
takes the size of each such vibration from its levels in the potential along it, with as
many energies and forces as the size needs to settle, and `soft_direction.other_vibrations`
has it. Where the potential does not hold the vibration, the row is `uncertain` and the
warning names it.
