/* A stand-in for libpotlibc.so with two states of two atoms and a coupling between them. Each is a
 * polynomial of the bond from REST on, in atomic units: REACTANT, PRODUCT and COUPLING are lists of
 * the coefficients from the constant one upwards. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

enum { SURFACE_UNAVAILABLE = 3, UNSUPPORTED = 5, TERMS = 9 };

static const int numbers[2] = {1, 1};
static const double parts[3][TERMS] = {{REACTANT}, {PRODUCT}, {COUPLING}};

int potlibc_create(const char *id, void **handle)
{
    static int one;
    *handle = &one;
    return strcmp(id, "bond") == 0 ? 0 : SURFACE_UNAVAILABLE;
}

int potlibc_create_sized(const char *id, size_t atoms, void **handle)
{
    (void)atoms;
    return potlibc_create(id, handle);
}

int potlibc_get_metadata(const void *handle, potlibc_metadata *m)
{
    static const double origin[6] = {0.0};
    (void)handle;
    *m = (potlibc_metadata){"bond", 2, numbers, origin, "", "bohr", "hartree", "hartree/bohr", 23};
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
    double apart[3], square = 0.0;
    (void)handle, (void)count;
    for (int k = 0; k < 3; k++) {
        apart[k] = x[3 + k] - x[k];
        square += apart[k] * apart[k];
    }
    double bond = sqrt(square), t = bond - REST;
    double *values[3] = {states, states + 1, coupling};
    double *gradients[3] = {states_gradient, states_gradient + 6, coupling_gradient};
    for (int part = 0; part < 3; part++) {
        double value = 0.0, slope = 0.0;
        for (int n = TERMS - 1; n >= 0; n--) {
            slope = slope * t + value;
            value = value * t + parts[part][n];
        }
        *values[part] = value;
        for (int k = 0; k < 3; k++) {
            gradients[part][3 + k] = slope * apart[k] / bond;
            gradients[part][k] = -gradients[part][3 + k];
        }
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
