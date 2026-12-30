`rate` could refuse a temperature above the crossover because "the energy or the
gradient of the engine at one geometry on the path changes from call to call", although
the engine is steady. A search that is given up later had asked for a path far away
from the molecule, where the last digit of the energy is larger than the change that
was allowed. The allowed change now grows with the energy and the gradient.
