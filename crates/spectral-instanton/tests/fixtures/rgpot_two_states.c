/* An rgpot engine whose self-consistent field settles on another electronic state at some
 * calls. The configuration is text: the number of the first such call, from 0, and the
 * number of calls between two of them. No number: every call has the right state. A third
 * number is that of a call that fails. After the word "batched" the engine answers many
 * geometries in one call, and each counts as one. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* sech^2 barrier in eV and angstrom for one hydrogen atom, with a harmonic direction and a
 * softer one across it. */
static const double height = 0.4;
static const double width = 0.35;
static const double stiff = 20.0;
static const double soft = 5.0;

typedef struct {
    long calls;
    long first;
    long every;
    long fails;
    int batched;
} engine;

/* RgpotEngineCaps of rgpot/engine_c_abi.h. */
typedef struct {
    unsigned size;
    int reentrancy;
    int per_image_instances;
    int batched;
    int rest[7];
} capabilities;

int rgpot_engine_abi_version(void)
{
    return 1;
}

engine *rgpot_engine_create(const void *config, size_t size, char *error, size_t error_size)
{
    char text[64] = {0};
    engine *made = calloc(1, sizeof *made);
    if (made == NULL || size >= sizeof text) {
        snprintf(error, error_size, "the configuration is too long");
        free(made);
        return NULL;
    }
    memcpy(text, config, size);
    made->first = -1;
    made->fails = -1;
    made->batched = strncmp(text, "batched", 7) == 0;
    sscanf(text + 7 * made->batched, "%ld %ld %ld", &made->first, &made->every, &made->fails);
    return made;
}

void rgpot_engine_destroy(engine *made)
{
    free(made);
}

int rgpot_engine_force(engine *made, long atoms, const double *x, const int *numbers,
                       double *forces, double *energy, double *variance, const double *box,
                       void *transform, void *user)
{
    (void)numbers, (void)variance, (void)box, (void)transform, (void)user;
    if (atoms != 1) {
        return 1;
    }
    if (made->calls == made->fails) {
        made->calls++;
        return 1;
    }
    double t = tanh(x[0] / width);
    double top = height * (1.0 - t * t);
    *energy = top + 0.5 * (stiff * x[1] * x[1] + soft * x[2] * x[2]);
    forces[0] = 2.0 * top * t / width;
    forces[1] = -stiff * x[1];
    forces[2] = -soft * x[2];
    long since = made->calls++ - made->first;
    if (made->first >= 0 && (since == 0 || (made->every > 0 && since > 0 && since % made->every == 0))) {
        *energy += 4.5;
        forces[0] += 3.0;
        forces[1] -= 5.0;
        forces[2] += 2.0;
    }
    return 0;
}

int rgpot_engine_caps(const engine *made, capabilities *out)
{
    capabilities all = {.size = sizeof all, .batched = made->batched};
    memcpy(out, &all, out->size < sizeof all ? out->size : sizeof all);
    return 0;
}

int rgpot_engine_force_batch(engine *made, long systems, long atoms, const double *x,
                             const int *numbers, double *forces, double *energies,
                             double *variances, const double *boxes, void *transform,
                             void *user)
{
    (void)variances, (void)boxes;
    for (long i = 0; i < systems; i++) {
        int code = rgpot_engine_force(made, atoms, x + 3 * i, numbers, forces + 3 * i,
                                      energies + i, NULL, NULL, transform, user);
        if (code != 0) {
            return code;
        }
    }
    return 0;
}
