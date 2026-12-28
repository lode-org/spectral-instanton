/* A stand-in for libpotlibc.so with the two states of a bath as a molecule that moves and turns
 * freely, see rgpot_turning_bath.c. The coupling grows along the gap of the states,
 *     D = DELTA (1 + CHANGE (V1 - V2) / RISE),
 * where RISE is minus the gap at the minimum of the first state. REACTANT and PRODUCT are the
 * files of the states. */
#include "rgpot_turning_bath.c"
#include <math.h>
#include <stdint.h>

typedef struct {
    const char *surface_id;
    size_t atom_count;
    const int *atomic_numbers;
    const double *reference_geometry;
    const char *atom_ordering;
    const char *length_unit;
    const char *energy_unit;
    const char *force_unit;
    uint32_t capabilities;
} potlibc_metadata;

typedef struct {
    const char *label;
    const char *description;
    int atomic_number;
    int kind;
    double mass;
    int mass_source;
    const char *mass_reference;
} potlibc_atom;

typedef struct {
    int charge;
    int charge_source;
    const char *charge_reference;
    int multiplicity;
    const char *multiplicity_reference;
} potlibc_electronic_state;

typedef struct {
    int source;
    const double *coordinates;
    const char *description;
    const char *reference;
} potlibc_reference_geometry;

enum { SURFACE_UNAVAILABLE = 3, UNSUPPORTED = 5 };

static const int numbers[7] = {2, 6, 7, 8, 9, 10, 18};
static engine *states_of_bath[2];

static engine *read_state(const char *path)
{
    static char text[1 << 16];
    char error[256];
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return NULL;
    }
    size_t size = fread(text, 1, sizeof text - 1, file);
    fclose(file);
    return rgpot_engine_create(text, size, error, sizeof error);
}

int potlibc_create(const char *id, void **handle)
{
    if (strcmp(id, "bath") != 0) {
        return SURFACE_UNAVAILABLE;
    }
    states_of_bath[0] = read_state(REACTANT);
    states_of_bath[1] = read_state(PRODUCT);
    *handle = states_of_bath;
    return states_of_bath[0] != NULL && states_of_bath[1] != NULL ? 0 : SURFACE_UNAVAILABLE;
}

int potlibc_create_sized(const char *id, size_t atoms, void **handle)
{
    (void)atoms;
    return potlibc_create(id, handle);
}

int potlibc_get_metadata(const void *handle, potlibc_metadata *m)
{
    static const double origin[21] = {0.0};
    (void)handle;
    *m = (potlibc_metadata){"bath", 7, numbers, origin, "", "bohr", "hartree", "hartree/bohr", 23};
    return 0;
}

int potlibc_get_atom(const void *handle, size_t i, potlibc_atom *atom)
{
    (void)handle;
    *atom = (potlibc_atom){"", "", numbers[i], 0, NAN, 0, ""};
    return 0;
}

int potlibc_get_electronic_state(const void *handle, potlibc_electronic_state *state)
{
    (void)handle;
    *state = (potlibc_electronic_state){0, 2, "the formula", 0, ""};
    return 0;
}

int potlibc_get_reference_geometry(const void *handle, potlibc_reference_geometry *geometry)
{
    (void)handle;
    *geometry = (potlibc_reference_geometry){0, NULL, "", ""};
    return 0;
}

int potlibc_get_diabatic_state_count(const void *handle, size_t *states)
{
    (void)handle;
    *states = 2;
    return 0;
}

int potlibc_evaluate_diabatic_states(const void *handle, size_t count, const double *x,
                                     double *states, double *coupling, double *states_gradient,
                                     double *coupling_gradient)
{
    double place[21], forces[21];
    (void)handle, (void)count;
    for (int k = 0; k < 21; k++) {
        place[k] = x[k] * bohr;
    }
    for (int state = 0; state < 2; state++) {
        rgpot_engine_force(states_of_bath[state], 7, place, numbers, forces, &states[state], NULL,
                           NULL, NULL, NULL);
        states[state] /= hartree;
        for (int k = 0; k < 21; k++) {
            states_gradient[21 * state + k] = -forces[k] * bohr / hartree;
        }
    }
    coupling[0] = DELTA * (1.0 + CHANGE * (states[0] - states[1]) / RISE);
    for (int k = 0; k < 21; k++) {
        coupling_gradient[k] =
            DELTA * CHANGE / RISE * (states_gradient[k] - states_gradient[21 + k]);
    }
    return 0;
}

int potlibc_evaluate(const void *handle, size_t count, const double *x, double *energy,
                     double *force)
{
    (void)handle, (void)count, (void)x, (void)energy, (void)force;
    return UNSUPPORTED;
}

int potlibc_hessian_vector_product(const void *handle, size_t count, const double *x,
                                   const double *v, double *product)
{
    (void)handle, (void)count, (void)x, (void)v, (void)product;
    return UNSUPPORTED;
}

const char *potlibc_status_string(int status)
{
    return status == UNSUPPORTED ? "the surface has diabatic states only" : "failed";
}
